# SPDX-License-Identifier: Apache-2.0
"""Workloads: the operand data a PE is judged on.

A workload provides
  evaluate(cfg, tab) -> dict with 'loss' (lower is better) plus named metrics
  stream(max_cycles) -> [(clear, en, a_byte, b_byte)] operand stream for power
  loss_label         -> what 'loss' means

Built in: 'digits' (quantized MLP on the UCI 8x8 handwritten digits) and
NpzWorkload (your own int8 tensors).
"""
import gzip, os
import numpy as np
from .model import dot_pe

HERE = os.path.dirname(os.path.abspath(__file__))
B8 = lambda a: np.asarray(a, dtype=np.int64) & 255


def bits_needed(max_abs):
    """Signed two's-complement width that holds +-max_abs."""
    return int(np.ceil(np.log2(float(max_abs) + 1))) + 1


def _stream_from_dots(pairs, max_cycles):
    """pairs: iterable of (a_bytes[K], b_bytes[K]) dot products."""
    out = []
    for a, b in pairs:
        out.append((1, 0, 0, 0))
        out += [(0, 1, int(x), int(y)) for x, y in zip(a, b)]
        if len(out) >= max_cycles:
            break
    return out[:max_cycles]


# ----------------------------------------------------------------- npz
class NpzWorkload:
    """Your own tensors: an npz holding one or more matmuls, each a pair
         A [N,K] int8   activations (one dot product per row and column)
         B [K,M] int8   weights
       Either plain keys 'A' and 'B', or several pairs 'A_<name>' / 'B_<name>'
       (for example one per layer). Loss = mean over the matmuls of the
       relative RMS error of the dot-product outputs vs exact int8, in percent.
       Reported too: per-matmul errors (rel_<name>), the worst one (loss_max),
       and the largest overflow rate over the matmuls (ovf)."""
    loss_label = "output error (RMS % of exact, mean over matmuls)"
    budgets = (0.5, 1.0, 2.0, 5.0)

    def __init__(self, path, max_rows=2000):
        d = np.load(path)
        pairs = [("", d["A"], d["B"])] if "A" in d.files and "B" in d.files else []
        pairs += [(k[2:], d[k], d["B_" + k[2:]]) for k in sorted(d.files) if k.startswith("A_") and "B_" + k[2:] in d.files]
        if not pairs:
            raise ValueError("npz needs arrays 'A' and 'B', or pairs 'A_<name>' and 'B_<name>'")
        self.name = os.path.basename(path)
        self.layers = []
        for nm, A, Bm in pairs:
            if A.ndim != 2 or Bm.ndim != 2 or A.shape[1] != Bm.shape[0]:
                raise ValueError(f"{nm or 'A/B'}: A must be [N,K] and B [K,M]; got {A.shape} and {Bm.shape}")
            for lab, x in (("A", A), ("B", Bm)):
                if x.min() < -128 or x.max() > 127:
                    raise ValueError(f"{nm or 'A/B'}: {lab} has values outside int8 range; quantize first")
            A, Bm = A[:max_rows].astype(np.int64), Bm.astype(np.int64)
            self.layers.append((nm or "mm", A, Bm, A @ Bm))
        self.acc_bits = bits_needed(max(np.abs(l[3]).max() for l in self.layers))
        self.note = (f"{len(self.layers)} matmul(s), K = " + ", ".join(sorted({str(l[1].shape[1]) for l in self.layers}, key=int))
                     + "; loss is output error vs exact int8 products, not task accuracy.")

    def evaluate(self, cfg, tab):
        out, rels, ovfs = {}, [], []
        for nm, A, Bm, exact in self.layers:
            got, ovf = dot_pe(cfg, tab, B8(A), B8(Bm))
            rel = float(np.sqrt(((got - exact) ** 2).sum() / max((exact ** 2).sum(), 1)))
            rels.append(rel); ovfs.append(float(ovf.any(1).mean()))
            out[f"rel_{nm}"] = rel
        out.update(loss=100 * float(np.mean(rels)), loss_max=100 * max(rels), ovf=max(ovfs))
        return out

    def stream(self, max_cycles):
        """Equal cycle budget per matmul; the last dot product of a budget may be cut short."""
        budget = max(2, max_cycles // len(self.layers))
        out = []
        for _, A, Bm, _ in self.layers:
            N, M = A.shape[0], Bm.shape[1]
            pairs = ((B8(A[n]), B8(Bm[:, m])) for n in range(N) for m in range(M))
            out += _stream_from_dots(pairs, budget)
        return out


# -------------------------------------------------------------- digits
H = 24


def _load_digits():
    with gzip.open(os.path.join(HERE, "data", "digits.csv.gz"), "rt") as f:
        d = np.loadtxt(f, delimiter=",")
    return d[:, :64], d[:, 64].astype(int)


def _train(X, y, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    ntest = len(X) // 4
    te, tr = idx[:ntest], idx[ntest:]
    Xtr, ytr, Xte, yte = X[tr] / 16, y[tr], X[te] / 16, y[te]
    W1 = rng.normal(0, 0.2, (64, H)); b1 = np.zeros(H)
    W2 = rng.normal(0, 0.2, (H, 10)); b2 = np.zeros(10)
    params = [W1, b1, W2, b2]
    vel = [np.zeros_like(p) for p in params]
    for _ in range(80):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), 32):
            j = perm[i:i + 32]
            x, t = Xtr[j], ytr[j]
            h = np.maximum(0, x @ W1 + b1)
            o = h @ W2 + b2
            p = np.exp(o - o.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            p[np.arange(len(j)), t] -= 1
            p /= len(j)
            g = [x.T @ ((p @ W2.T) * (h > 0)), ((p @ W2.T) * (h > 0)).sum(0), h.T @ p, p.sum(0)]
            for k in range(4):
                vel[k] = 0.9 * vel[k] - 0.1 * g[k]
                params[k] += vel[k]
    W1, b1, W2, b2 = params
    sx = 127.0
    sw1, sw2 = 127 / np.abs(W1).max(), 127 / np.abs(W2).max()
    w1q, w2q = np.round(W1 * sw1).astype(np.int64), np.round(W2 * sw2).astype(np.int64)
    xq = lambda x: np.round(x * sx).astype(np.int64)
    b1q = np.round(b1 * sx * sw1).astype(np.int64)
    r = 127 / np.maximum(0, xq(Xtr) @ w1q + b1q).max()
    b2q = np.round(b2 * (r * sx * sw1) * sw2).astype(np.int64)
    return dict(xte=xq(Xte), yte=yte, w1=w1q, w2=w2q, b1=b1q, b2=b2q, r=r)


def _forward(cfg, tab, m, exact=False):
    if exact:
        a1 = m["xte"] @ m["w1"]
        ovf = 0.0
    else:
        a1, o1 = dot_pe(cfg, tab, B8(m["xte"]), B8(m["w1"]))
    h = np.clip(np.round(np.maximum(0, a1 + m["b1"]) * m["r"]), 0, 127).astype(np.int64)
    if exact:
        a2 = h @ m["w2"]
    else:
        a2, o2 = dot_pe(cfg, tab, B8(h), B8(m["w2"]))
        ovf = float((o1.any(1) | o2.any(1)).mean())
    return (a2 + m["b2"]).argmax(1), a1, ovf


class DigitsWorkload:
    """64-24-10 MLP on the UCI 8x8 digits, int8-quantized; every dot product
    of both layers runs through the PE model. Loss = accuracy drop vs the
    exact int8 network, in percentage points, averaged over `seeds` splits."""
    name = "digits-mlp"
    loss_label = "accuracy drop (percentage points)"
    budgets = (0.1, 0.3, 0.5, 1.0)

    def __init__(self, seeds=3):
        X, y = _load_digits()
        self.models = [_train(X, y, 100 + i) for i in range(seeds)]
        self.ref = [_forward(None, None, m, exact=True) for m in self.models]
        self.ref_acc = float(np.mean([(p == m["yte"]).mean() for (p, _, _), m in zip(self.ref, self.models)]))
        self.acc_bits = bits_needed(max(max(np.abs(a1).max(), np.abs(m["xte"].max())) for (_, a1, _), m in zip(self.ref, self.models)))
        n = sum(len(m["yte"]) for m in self.models)
        self.note = (f"{seeds} trained network(s), {n} test images in total: one image is {100 / n:.2f} points, "
                     f"so loss differences of a few images are noise.")

    def evaluate(self, cfg, tab):
        accs, l1e, l1r, ovf = [], 0.0, 0.0, []
        for m, (_, a1e, _) in zip(self.models, self.ref):
            pred, a1, o = _forward(cfg, tab, m)
            accs.append((pred == m["yte"]).mean()); ovf.append(o)
            l1e += ((a1 - a1e) ** 2).sum(); l1r += (a1e ** 2).sum()
        acc = float(np.mean(accs))
        return dict(loss=100 * (self.ref_acc - acc), accuracy=acc, rel_rmse=float(np.sqrt(l1e / l1r)), ovf=float(np.mean(ovf)))

    def stream(self, max_cycles):
        m = self.models[0]
        x, w1, w2 = m["xte"], m["w1"], m["w2"]
        h = np.clip(np.round(np.maximum(0, x @ w1 + m["b1"]) * m["r"]), 0, 127).astype(np.int64)

        def pairs():
            for n in range(len(x)):
                for j in range(w1.shape[1]):
                    yield B8(x[n]), B8(w1[:, j])
                for j in range(w2.shape[1]):
                    yield B8(h[n]), B8(w2[:, j])
        return _stream_from_dots(pairs(), max_cycles)


def load(spec, seeds=3):
    if spec == "digits":
        return DigitsWorkload(seeds)
    if os.path.isfile(spec):
        return NpzWorkload(spec)
    raise ValueError(f"unknown workload '{spec}' (use 'digits' or a path to an .npz file)")
