# SPDX-License-Identifier: Apache-2.0
"""GPT-2 (Hugging Face safetensors weights) in plain numpy, with the weight
matmuls of the 12 blocks routed through a pluggable function. Used by
gpt2_ppl_task.py. Needs numpy and tokenizers."""
import json, os, struct
import numpy as np


def read_safetensors(path, skip_other=False):
    """Minimal safetensors reader (no pickle): float32 tensors only (other dtypes are skipped
    when skip_other is set, an error otherwise)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            if skip_other:
                continue
            raise AssertionError(f"{k}: {v['dtype']}")
        s, e = v["data_offsets"]
        out[k.replace("transformer.", "")] = np.frombuffer(mm[base + s:base + e], np.float32).reshape(v["shape"])
    return out


def gelu_new(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def float_lin(W):
    def lin(name, x, wkey, bkey):
        return x @ W[wkey] + W[bkey]
    return lin


def int8_lin(W, matmul, act="token", pct=99.99):
    """Linear layer on int8 operands. Weights per output channel. Activations scaled
    per token (act='token', one scale per row) or per tensor (act='tensor', clipped
    at the `pct` percentile). matmul(name, A, B) returns the integer dot products."""
    cache = {}

    def lin(name, x, wkey, bkey):
        if wkey not in cache:
            w = W[wkey]                                    # [K, M]
            sb = np.abs(w).max(0) / 127
            cache[wkey] = (np.clip(np.round(w / sb), -127, 127).astype(np.int8), sb)
        wq, sb = cache[wkey]
        flat = x.reshape(-1, x.shape[-1])
        if act == "token":
            sa = np.maximum(np.abs(flat).max(1, keepdims=True), 1e-12) / 127
        else:
            sa = np.percentile(np.abs(flat), pct) / 127
        aq = np.clip(np.round(flat / sa), -127, 127).astype(np.int8)
        y = matmul(wkey, aq, wq).astype(np.float64) * (sa * sb) + W[bkey]
        return y.reshape(x.shape[:-1] + (wq.shape[1],)).astype(np.float32)
    return lin


class GPT2:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.W = read_safetensors(os.path.join(model_dir, "model.safetensors"))
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    def hidden(self, ids, lin=None, capture=None):
        """ids [B,T] -> final-layer-norm hidden states [B,T,768]. capture(li, op, A, B) gets float operands."""
        W = self.W
        lin = lin or float_lin(W)
        B, T = ids.shape
        x = W["wte.weight"][ids] + W["wpe.weight"][:T]
        mask = np.triu(np.full((T, T), -1e9, np.float32), 1)
        for li in range(12):
            p = f"h.{li}."
            h = ln(x, W[p + "ln_1.weight"], W[p + "ln_1.bias"])
            qkv = lin(p + "qkv", h, p + "attn.c_attn.weight", p + "attn.c_attn.bias")
            if capture: capture(li, "qkv", h, W[p + "attn.c_attn.weight"])
            q, k, v = np.split(qkv, 3, axis=-1)
            sp = lambda t: t.reshape(B, T, 12, 64).transpose(0, 2, 1, 3)
            q, k, v = sp(q), sp(k), sp(v)
            s = q @ k.transpose(0, 1, 3, 2) / 8.0 + mask
            s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            ctx = (s @ v).transpose(0, 2, 1, 3).reshape(B, T, 768)
            x = x + lin(p + "out", ctx, p + "attn.c_proj.weight", p + "attn.c_proj.bias")
            if capture: capture(li, "out", ctx, W[p + "attn.c_proj.weight"])
            h2 = ln(x, W[p + "ln_2.weight"], W[p + "ln_2.bias"])
            f1 = gelu_new(lin(p + "fc1", h2, p + "mlp.c_fc.weight", p + "mlp.c_fc.bias"))
            if capture:
                capture(li, "fc1", h2, W[p + "mlp.c_fc.weight"])
                capture(li, "fc2", f1, W[p + "mlp.c_proj.weight"])
            x = x + lin(p + "fc2", f1, p + "mlp.c_proj.weight", p + "mlp.c_proj.bias")
        return ln(x, W["ln_f.weight"], W["ln_f.bias"])

    def nll(self, ids, lin=None, capture=None):
        """Summed next-token negative log-likelihood within each window, and the token count."""
        h = self.hidden(ids, lin, capture)
        wte = self.W["wte.weight"]
        total, n = 0.0, 0
        for b in range(ids.shape[0]):                         # the (tied) output head stays float
            logits = h[b, :-1] @ wte.T
            logits = logits - logits.max(-1, keepdims=True)
            lse = np.log(np.exp(logits).sum(-1))
            tgt = ids[b, 1:]
            total += float((lse - logits[np.arange(len(tgt)), tgt]).sum())
            n += len(tgt)
        return total, n
