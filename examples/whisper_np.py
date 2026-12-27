# SPDX-License-Identifier: Apache-2.0
"""Whisper (faster-whisper / CTranslate2 weights) in plain numpy, with the
encoder's weight matmuls routed through a pluggable function. Used by
export_whisper_small.py and whisper_wer_task.py. Needs numpy, tokenizers and
faster_whisper (for the log-mel front end)."""
import json, os, re, struct, wave
import numpy as np


def read_ct2(path):
    f = open(path, "rb")
    assert struct.unpack("<I", f.read(4))[0] >= 5
    f.read(struct.unpack("<H", f.read(2))[0]); f.read(4)
    nv = struct.unpack("<I", f.read(4))[0]
    out = {}
    for _ in range(nv):
        name = f.read(struct.unpack("<H", f.read(2))[0]).rstrip(b"\0").decode()
        rank = struct.unpack("<B", f.read(1))[0]
        dims = struct.unpack("<" + "I" * rank, f.read(4 * rank))
        dt = struct.unpack("<B", f.read(1))[0]
        nb = struct.unpack("<I", f.read(4))[0]
        raw = f.read(nb)
        if dt == 0:
            out[name] = np.frombuffer(raw, np.float32).reshape(dims)
        elif dt == 4:
            out[name] = np.frombuffer(raw, np.float16).reshape(dims).astype(np.float32)
        else:
            out[name] = None
    return out


def gelu(x):  # exact GELU, Abramowitz-Stegun erf (|err| < 1.5e-7)
    z = x / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(z))
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * x * (1 + np.where(z >= 0, y, -y))


def ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def conv1d(x, w, b, stride):  # x [C,T], w [O,C,3], padding 1
    C, T = x.shape
    xp = np.pad(x, ((0, 0), (1, 1)))
    To = (T + 2 - 3) // stride + 1
    cols = np.stack([xp[:, k:k + stride * To:stride] for k in range(3)], 0)
    return np.einsum("kct,ock->ot", cols, w) + b[:, None]


def float_lin(W):
    def lin(name, x, wkey, bkey):
        return x @ W[wkey].T + W[bkey]
    return lin


def int8_lin(W, matmul, pct=99.99):
    """Linear layer on int8 operands: activations per tensor (clipped at the
    `pct` percentile), weights per output channel. `matmul(name, A, B)` returns
    the integer dot products (A [N,K] int8, B [K,M] int8)."""
    cache = {}

    def lin(name, x, wkey, bkey):
        if wkey not in cache:
            w = W[wkey].T
            sb = np.abs(w).max(0) / 127
            cache[wkey] = (np.clip(np.round(w / sb), -127, 127).astype(np.int8), sb)
        wq, sb = cache[wkey]
        flat = x.reshape(-1, x.shape[-1])
        sa = np.percentile(np.abs(flat), pct) / 127
        aq = np.clip(np.round(flat / sa), -127, 127).astype(np.int8)
        y = matmul(wkey, aq, wq).astype(np.float64) * (sa * sb) + W[bkey]
        return y.reshape(x.shape[:-1] + (wq.shape[1],)).astype(np.float32)
    return lin


class Whisper:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        self.dir = model_dir
        self.W = read_ct2(os.path.join(model_dir, "model.bin"))
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        from faster_whisper.feature_extractor import FeatureExtractor
        self._fe = FeatureExtractor()
        t = self.tok.token_to_id
        self.prompt = [t("<|startoftranscript|>"), t("<|en|>"), t("<|transcribe|>"), t("<|notimestamps|>")]
        self.eot = t("<|endoftext|>")

    def mel(self, wav_path):
        with wave.open(wav_path) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16 kHz mono wav"
            wav = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        wav = wav[:480000]                                   # one 30 s window, zero-padded as Whisper does
        return self._fe(wav, padding=480000 - len(wav))[:, :3000].astype(np.float32)

    # ---------------------------------------------------------------- encoder
    def encode(self, mels, lin=None, capture=None):
        """mels: list of [80,3000]. Weight matmuls of the 12 blocks go through
        lin(name, x, weight_key, bias_key); capture(li, op, A, B) is called with
        each matmul's float operands when given. Returns [B,1500,768]."""
        W = self.W
        lin = lin or float_lin(W)
        outs = []
        xs = []
        for mel in mels:
            x = gelu(conv1d(mel, W["encoder/conv1/weight"], W["encoder/conv1/bias"], 1))
            x = gelu(conv1d(x, W["encoder/conv2/weight"], W["encoder/conv2/bias"], 2)).T
            xs.append(x + W["encoder/position_encodings/encodings"])
        x = np.stack(xs)                                       # [B,1500,768]
        for li in range(12):
            p = f"encoder/layer_{li}/"
            h = ln(x, W[p + "self_attention/layer_norm/gamma"], W[p + "self_attention/layer_norm/beta"])
            qkv = lin(p + "qkv", h, p + "self_attention/linear_0/weight", p + "self_attention/linear_0/bias")
            if capture: capture(li, "qkv", h, W[p + "self_attention/linear_0/weight"].T)
            ctxs = []
            for b in range(x.shape[0]):
                q, k, v = np.split(qkv[b], 3, axis=-1)
                sp = lambda t: t.reshape(-1, 12, 64).transpose(1, 0, 2)
                q, k, v = sp(q), sp(k), sp(v)
                s = q @ k.transpose(0, 2, 1) / 8.0
                s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                ctxs.append((s @ v).transpose(1, 0, 2).reshape(-1, 768))
            ctx = np.stack(ctxs)
            x = x + lin(p + "out", ctx, p + "self_attention/linear_1/weight", p + "self_attention/linear_1/bias")
            if capture: capture(li, "out", ctx, W[p + "self_attention/linear_1/weight"].T)
            h2 = ln(x, W[p + "ffn/layer_norm/gamma"], W[p + "ffn/layer_norm/beta"])
            f1 = gelu(lin(p + "fc1", h2, p + "ffn/linear_0/weight", p + "ffn/linear_0/bias"))
            if capture:
                capture(li, "fc1", h2, W[p + "ffn/linear_0/weight"].T)
                capture(li, "fc2", f1, W[p + "ffn/linear_1/weight"].T)
            x = x + lin(p + "fc2", f1, p + "ffn/linear_1/weight", p + "ffn/linear_1/bias")
        return ln(x, W["encoder/layer_norm/gamma"], W["encoder/layer_norm/beta"])

    # ---------------------------------------------------------------- decoder
    def decode(self, enc, max_tokens=224):
        """Greedy decoding (float) from one encoder output [1500,768] -> text."""
        W, nl = self.W, 12
        cross = []
        for l in range(nl):
            p = f"decoder/layer_{l}/attention/"
            kv = enc @ W[p + "linear_1/weight"].T + W[p + "linear_1/bias"]
            k, v = np.split(kv, 2, axis=-1)
            cross.append((k.reshape(-1, 12, 64).transpose(1, 0, 2), v.reshape(-1, 12, 64).transpose(1, 0, 2)))
        sk = [[] for _ in range(nl)]
        sv = [[] for _ in range(nl)]
        emb = W["decoder/embeddings/weight"]
        suppress = np.array(self.cfg["suppress_ids"])
        toks = list(self.prompt)
        out = []
        for t in range(max_tokens + len(self.prompt)):
            if t >= len(toks):
                break
            x = emb[toks[t]] + W["decoder/position_encodings/encodings"][t]
            for l in range(nl):
                p = f"decoder/layer_{l}/"
                h = ln(x, W[p + "self_attention/layer_norm/gamma"], W[p + "self_attention/layer_norm/beta"])
                qkv = h @ W[p + "self_attention/linear_0/weight"].T + W[p + "self_attention/linear_0/bias"]
                q, k, v = np.split(qkv, 3)
                sk[l].append(k.reshape(12, 64)); sv[l].append(v.reshape(12, 64))
                K, V = np.stack(sk[l], 1), np.stack(sv[l], 1)           # [12,t+1,64]
                s = np.einsum("hd,htd->ht", q.reshape(12, 64), K) / 8.0
                s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                a = np.einsum("ht,htd->hd", s, V).reshape(768)
                x = x + a @ W[p + "self_attention/linear_1/weight"].T + W[p + "self_attention/linear_1/bias"]
                h = ln(x, W[p + "attention/layer_norm/gamma"], W[p + "attention/layer_norm/beta"])
                q = (h @ W[p + "attention/linear_0/weight"].T + W[p + "attention/linear_0/bias"]).reshape(12, 64)
                ck, cv = cross[l]
                s = np.einsum("hd,htd->ht", q, ck) / 8.0
                s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
                a = np.einsum("ht,htd->hd", s, cv).reshape(768)
                x = x + a @ W[p + "attention/linear_2/weight"].T + W[p + "attention/linear_2/bias"]
                h = ln(x, W[p + "ffn/layer_norm/gamma"], W[p + "ffn/layer_norm/beta"])
                x = x + gelu(h @ W[p + "ffn/linear_0/weight"].T + W[p + "ffn/linear_0/bias"]) @ W[p + "ffn/linear_1/weight"].T + W[p + "ffn/linear_1/bias"]
            if t < len(self.prompt) - 1:
                continue
            logits = ln(x, W["decoder/layer_norm/gamma"], W["decoder/layer_norm/beta"]) @ emb.T
            logits[suppress] = -np.inf
            logits[self.eot + 1:] = -np.inf                 # specials, languages, timestamps
            if len(out) == 0:
                logits[self.cfg["suppress_ids_begin"]] = -np.inf
            nxt = int(logits.argmax())
            if nxt == self.eot:
                break
            out.append(nxt)
            toks.append(nxt)
        return self.tok.decode(out).strip()


def _decode_batch(self, encs, max_tokens=224):
    """Greedy decoding of several clips in lockstep (weights are read once per
    step for all clips). encs: list of [1500,768]. Returns a list of texts."""
    W, nl, B = self.W, 12, len(encs)
    T = max_tokens + len(self.prompt)
    enc = np.stack(encs)
    cross = []
    for l in range(nl):
        p = f"decoder/layer_{l}/attention/"
        kv = enc @ W[p + "linear_1/weight"].T + W[p + "linear_1/bias"]
        k, v = np.split(kv, 2, axis=-1)
        cross.append((k.reshape(B, -1, 12, 64).transpose(0, 2, 1, 3), v.reshape(B, -1, 12, 64).transpose(0, 2, 1, 3)))
    sk = np.zeros((nl, B, 12, T, 64), np.float32)
    sv = np.zeros_like(sk)
    emb = W["decoder/embeddings/weight"]
    suppress = np.array(self.cfg["suppress_ids"])
    toks = [list(self.prompt) for _ in range(B)]
    out = [[] for _ in range(B)]
    done = [False] * B
    sm = lambda s: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(s - s.max(-1, keepdims=True)))
    for t in range(T):
        if all(done) or t >= len(toks[0]):
            break
        x = emb[[toks[b][t] for b in range(B)]] + W["decoder/position_encodings/encodings"][t]
        for l in range(nl):
            p = f"decoder/layer_{l}/"
            h = ln(x, W[p + "self_attention/layer_norm/gamma"], W[p + "self_attention/layer_norm/beta"])
            qkv = h @ W[p + "self_attention/linear_0/weight"].T + W[p + "self_attention/linear_0/bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            sk[l, :, :, t] = k.reshape(B, 12, 64); sv[l, :, :, t] = v.reshape(B, 12, 64)
            s = np.einsum("bhd,bhtd->bht", q.reshape(B, 12, 64), sk[l, :, :, :t + 1]) / 8.0
            a = np.einsum("bht,bhtd->bhd", sm(s), sv[l, :, :, :t + 1]).reshape(B, 768)
            x = x + a @ W[p + "self_attention/linear_1/weight"].T + W[p + "self_attention/linear_1/bias"]
            h = ln(x, W[p + "attention/layer_norm/gamma"], W[p + "attention/layer_norm/beta"])
            q = (h @ W[p + "attention/linear_0/weight"].T + W[p + "attention/linear_0/bias"]).reshape(B, 12, 64)
            ck, cv = cross[l]
            s = np.einsum("bhd,bhtd->bht", q, ck) / 8.0
            a = np.einsum("bht,bhtd->bhd", sm(s), cv).reshape(B, 768)
            x = x + a @ W[p + "attention/linear_2/weight"].T + W[p + "attention/linear_2/bias"]
            h = ln(x, W[p + "ffn/layer_norm/gamma"], W[p + "ffn/layer_norm/beta"])
            x = x + gelu(h @ W[p + "ffn/linear_0/weight"].T + W[p + "ffn/linear_0/bias"]) @ W[p + "ffn/linear_1/weight"].T + W[p + "ffn/linear_1/bias"]
        if t < len(self.prompt) - 1:
            continue
        logits = ln(x, W["decoder/layer_norm/gamma"], W["decoder/layer_norm/beta"]) @ emb.T
        logits[:, suppress] = -np.inf
        logits[:, self.eot + 1:] = -np.inf
        if t == len(self.prompt) - 1:
            logits[:, self.cfg["suppress_ids_begin"]] = -np.inf
        for b in range(B):
            nxt = int(logits[b].argmax())
            if done[b] or nxt == self.eot:
                done[b] = True
                nxt = self.eot
            else:
                out[b].append(nxt)
            toks[b].append(nxt)
    return [self.tok.decode(o).strip() for o in out]


Whisper.decode_batch = _decode_batch


def words(s):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def wer_counts(ref, hyp):
    """(word errors, reference words) by word-level Levenshtein distance."""
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)
