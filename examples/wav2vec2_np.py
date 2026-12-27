# SPDX-License-Identifier: Apache-2.0
"""wav2vec 2.0 base (facebook/wav2vec2-base-960h, safetensors) in plain numpy, CTC
greedy decoding, with every weight matmul routed through a pluggable function:
the 7 convolutions of the feature extractor, the feature projection, the grouped
positional convolution (16 groups), the 12 transformer blocks (q, k, v, out, up,
down) and the CTC head. Attention scores, norms and activations stay in float.
Needs numpy only."""
import json, os
import numpy as np
from gpt2_np import read_safetensors
from whisper_np import gelu, ln

STRIDES, KERNELS = [5, 2, 2, 2, 2, 2, 2], [10, 3, 3, 3, 3, 2, 2]
CHUNK = 8192                                      # rows per matmul call, to bound memory


def im2col_1d(x, k, stride, pad=0):
    """x [T,C] -> [frames, k*C] windows, ordered (tap, channel)."""
    if pad:
        x = np.pad(x, ((pad, pad), (0, 0)))
    n = (len(x) - k) // stride + 1
    idx = np.arange(n)[:, None] * stride + np.arange(k)[None, :]
    return x[idx].reshape(n, -1)


class Wav2Vec2:
    def __init__(self, model_dir):
        r = read_safetensors(os.path.join(model_dir, "model.safetensors"))
        self.vocab = {v: k for k, v in json.load(open(os.path.join(model_dir, "vocab.json"))).items()}
        P = "wav2vec2."
        self.W, self.B, self.p = {}, {}, {}          # weights [K,M], biases, other params
        for i in range(7):
            w = r[f"{P}feature_extractor.conv_layers.{i}.conv.weight"]          # [out, in, k]
            self.W[f"fe{i}"] = w.transpose(2, 1, 0).reshape(-1, w.shape[0]).astype(np.float32)
            self.B[f"fe{i}"] = np.zeros(w.shape[0], np.float32)
        self.p["gn_w"] = r[P + "feature_extractor.conv_layers.0.layer_norm.weight"]
        self.p["gn_b"] = r[P + "feature_extractor.conv_layers.0.layer_norm.bias"]
        self.p["fp_ln_w"], self.p["fp_ln_b"] = r[P + "feature_projection.layer_norm.weight"], r[P + "feature_projection.layer_norm.bias"]
        self.W["fp"], self.B["fp"] = r[P + "feature_projection.projection.weight"].T.copy(), r[P + "feature_projection.projection.bias"]
        g, v = r[P + "encoder.pos_conv_embed.conv.weight_g"], r[P + "encoder.pos_conv_embed.conv.weight_v"]   # weight norm over dim 2
        w = g * v / np.sqrt((v ** 2).sum((0, 1), keepdims=True))                # [768, 48, 128]
        for gi in range(16):
            wg = w[gi * 48:(gi + 1) * 48]                                        # [48 out, 48 in, 128 k]
            self.W[f"pos{gi}"] = wg.transpose(2, 1, 0).reshape(-1, 48).astype(np.float32)
            self.B[f"pos{gi}"] = r[P + "encoder.pos_conv_embed.conv.bias"][gi * 48:(gi + 1) * 48]
        self.p["enc_ln_w"], self.p["enc_ln_b"] = r[P + "encoder.layer_norm.weight"], r[P + "encoder.layer_norm.bias"]
        for li in range(12):
            q = f"{P}encoder.layers.{li}."
            for nm, key in (("q", "attention.q_proj"), ("k", "attention.k_proj"), ("v", "attention.v_proj"), ("o", "attention.out_proj"),
                            ("fc1", "feed_forward.intermediate_dense"), ("fc2", "feed_forward.output_dense")):
                self.W[f"l{li}.{nm}"], self.B[f"l{li}.{nm}"] = r[q + key + ".weight"].T.copy(), r[q + key + ".bias"]
            for nm, key in (("ln1", "layer_norm"), ("ln2", "final_layer_norm")):
                self.p[f"l{li}.{nm}"] = (r[q + key + ".weight"], r[q + key + ".bias"])
        self.W["head"], self.B["head"] = r["lm_head.weight"].T.copy(), r["lm_head.bias"]

    # ------------------------------------------------------------------
    def forward(self, wav, lin=None, capture=None):
        """wav: float32 mono 16 kHz. Returns CTC logits [frames, 32]. lin(name, A [R,K]) -> A @ W[name] + B[name]."""
        W, B, p = self.W, self.B, self.p
        lin = lin or (lambda name, A: A @ W[name] + B[name])
        mm = lambda name, A: (capture(name, A) if capture else None, lin(name, A))[1]
        x = ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype(np.float32)[:, None]         # [T,1]
        for i in range(7):
            x = mm(f"fe{i}", im2col_1d(x, KERNELS[i], STRIDES[i]))
            if i == 0:                                                                          # group norm: per channel over time
                x = (x - x.mean(0)) / np.sqrt(x.var(0) + 1e-5) * p["gn_w"] + p["gn_b"]
            x = gelu(x)
        x = ln(x, p["fp_ln_w"], p["fp_ln_b"])
        h = mm("fp", x)
        T = len(h)
        pos = np.concatenate([mm(f"pos{g}", im2col_1d(h[:, g * 48:(g + 1) * 48], 128, 1, 64)) for g in range(16)], axis=1)[:T]
        h = ln(h + gelu(pos), p["enc_ln_w"], p["enc_ln_b"])
        for li in range(12):
            q, k, v = (mm(f"l{li}.{n}", h).reshape(T, 12, 64).transpose(1, 0, 2) for n in "qkv")
            s = q @ k.transpose(0, 2, 1) / 8.0
            s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            a = mm(f"l{li}.o", (s @ v).transpose(1, 0, 2).reshape(T, 768))
            h = ln(h + a, *p[f"l{li}.ln1"])
            h = ln(h + mm(f"l{li}.fc2", gelu(mm(f"l{li}.fc1", h))), *p[f"l{li}.ln2"])
        return mm("head", h)

    def decode(self, logits):
        """Greedy CTC: collapse repeats, drop the blank (id 0), '|' is a space."""
        ids = logits.argmax(-1)
        out, prev = [], -1
        for i in ids:
            if i != prev and i != 0:
                out.append(self.vocab[int(i)])
            prev = i
        return "".join(out).replace("|", " ").strip()


def int8_lin(model, matmul, act="token"):
    """lin() for forward(): weights int8 per output channel; activations one scale per row
    ('token') or per tensor; rows go to matmul(name, A, B) in chunks."""
    cache = {}

    def lin(name, A):
        if name not in cache:
            w = model.W[name]
            sb = np.abs(w).max(0) / 127
            cache[name] = (np.clip(np.round(w / sb), -127, 127).astype(np.int8), sb)
        wq, sb = cache[name]
        if act == "token":
            sa = np.maximum(np.abs(A).max(1, keepdims=True), 1e-12) / 127
        else:
            sa = np.percentile(np.abs(A), 99.99) / 127
        aq = np.clip(np.round(A / sa), -127, 127).astype(np.int8)
        out = np.empty((len(A), wq.shape[1]), np.float64)
        for i in range(0, len(A), CHUNK):
            sai = sa[i:i + CHUNK] if act == "token" else sa
            out[i:i + CHUNK] = matmul(name, aq[i:i + CHUNK], wq).astype(np.float64) * (sai * sb)
        return (out + model.B[name]).astype(np.float32)
    return lin
