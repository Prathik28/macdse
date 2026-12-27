# SPDX-License-Identifier: Apache-2.0
"""ESM-2 (facebook/esm2_t30_150M_UR50D, safetensors) in plain numpy: a protein language
model with rotary position embeddings, pre-layer-norm blocks and token-dropout
scaling. Every weight matmul (q, k, v, output, up and down projection in the 30 blocks,
the LM head's dense layer and the tied decoder) is routed through a pluggable
function. Attention scores, norms and activations stay in float. Needs numpy only."""
import json, os
import numpy as np
from gpt2_np import read_safetensors
from whisper_np import gelu, ln

NL, D, H, HD, FF = 30, 640, 20, 32, 2560
MASK, PAD, CLS, EOS = 32, 1, 0, 2


def rotary(T):
    inv = 1.0 / (10000 ** (np.arange(0, HD, 2) / HD))
    f = np.outer(np.arange(T), inv)
    e = np.concatenate([f, f], -1)
    return np.cos(e)[None, None], np.sin(e)[None, None]


def rot(x, cos, sin):
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + np.concatenate([-x2, x1], -1) * sin


class ESM2:
    def __init__(self, model_dir):
        r = read_safetensors(os.path.join(model_dir, "model.safetensors"), skip_other=True)
        with open(os.path.join(model_dir, "vocab.txt")) as f:
            self.tok = {t.strip(): i for i, t in enumerate(f)}
        self.E = r["esm.embeddings.word_embeddings.weight"]
        self.W, self.B, self.p = {}, {}, {}
        for li in range(NL):
            q = f"esm.encoder.layer.{li}."
            for nm, key in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                            ("o", "attention.output.dense"), ("fc1", "intermediate.dense"), ("fc2", "output.dense")):
                self.W[f"l{li}.{nm}"], self.B[f"l{li}.{nm}"] = r[q + key + ".weight"].T.copy(), r[q + key + ".bias"]
            self.p[f"l{li}.ln1"] = (r[q + "attention.LayerNorm.weight"], r[q + "attention.LayerNorm.bias"])
            self.p[f"l{li}.ln2"] = (r[q + "LayerNorm.weight"], r[q + "LayerNorm.bias"])
        self.p["ln_f"] = (r["esm.encoder.emb_layer_norm_after.weight"], r["esm.encoder.emb_layer_norm_after.bias"])
        self.W["head_dense"], self.B["head_dense"] = r["lm_head.dense.weight"].T.copy(), r["lm_head.dense.bias"]
        self.p["head_ln"] = (r["lm_head.layer_norm.weight"], r["lm_head.layer_norm.bias"])
        self.W["head_dec"], self.B["head_dec"] = self.E.T.copy(), r["lm_head.bias"]     # decoder tied to the embeddings

    def encode(self, seq):
        return [CLS] + [self.tok.get(c, self.tok["<unk>"]) for c in seq] + [EOS]

    def forward(self, ids, mask, lin=None, capture=None):
        """ids [B,T] int, mask [B,T] bool (True = real token). Returns logits [B,T,33].
        lin(name, A [R,K]) -> A @ W[name] + B[name]."""
        W, B, p = self.W, self.B, self.p
        lin = lin or (lambda name, A: A @ W[name] + B[name])

        def mm(name, A):
            if capture:
                capture(name, A)
            return lin(name, A)
        Bn, T = ids.shape
        x = self.E[ids].astype(np.float32)
        masked = ids == MASK
        x[masked] = 0.0
        ratio = masked.sum(1) / mask.sum(1)                              # token-dropout rescaling as in ESM-2
        x = x * (1 - 0.15 * 0.8) / (1 - ratio)[:, None, None]
        x = x * mask[..., None]
        cos, sin = rotary(T)
        neg = np.where(mask[:, None, None, :], 0.0, -1e9).astype(np.float32)
        for li in range(NL):
            h = ln(x, *p[f"l{li}.ln1"]).reshape(Bn * T, D)
            sp = lambda t: t.reshape(Bn, T, H, HD).transpose(0, 2, 1, 3)
            q = rot(sp(mm(f"l{li}.q", h)) * HD ** -0.5, cos, sin)
            k = rot(sp(mm(f"l{li}.k", h)), cos, sin)
            v = sp(mm(f"l{li}.v", h))
            s = q @ k.transpose(0, 1, 3, 2) + neg
            s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            ctx = (s @ v).transpose(0, 2, 1, 3).reshape(Bn * T, D)
            x = x + mm(f"l{li}.o", ctx).reshape(Bn, T, D)
            h2 = ln(x, *p[f"l{li}.ln2"]).reshape(Bn * T, D)
            x = x + mm(f"l{li}.fc2", gelu(mm(f"l{li}.fc1", h2))).reshape(Bn, T, D)
        x = ln(x, *p["ln_f"]).reshape(Bn * T, D)
        h = ln(gelu(mm("head_dense", x)), *p["head_ln"])
        return mm("head_dec", h).reshape(Bn, T, -1)


def int8_lin(model, matmul, act="token", chunk=8192):
    """Weights int8 per output channel; activations one scale per row ('token') or per tensor."""
    cache = {}

    def lin(name, A):
        if name not in cache:
            w = model.W[name]
            sb = np.abs(w).max(0) / 127
            cache[name] = (np.clip(np.round(w / sb), -127, 127).astype(np.int8), sb)
        wq, sb = cache[name]
        sa = (np.maximum(np.abs(A).max(1, keepdims=True), 1e-12) / 127) if act == "token" else np.percentile(np.abs(A), 99.99) / 127
        aq = np.clip(np.round(A / sa), -127, 127).astype(np.int8)
        out = np.empty((len(A), wq.shape[1]), np.float64)
        for i in range(0, len(A), chunk):
            sai = sa[i:i + chunk] if act == "token" else sa
            out[i:i + chunk] = matmul(name, aq[i:i + chunk], wq).astype(np.float64) * (sai * sb)
        return (out + model.B[name]).astype(np.float32)
    return lin
