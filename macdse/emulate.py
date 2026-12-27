# SPDX-License-Identifier: Apache-2.0
"""Fast emulation of a PE-based matmul, for whole-model (task-level) runs.

Running every multiply through the cycle model (model.dot_pe) costs N*M*K table
lookups, far too slow for a real network. The emulator instead uses ordinary
BLAS matmuls:

  * operand truncation / rounding (IN_W, B_W, ROUND): exact. The PE product is
    f(a)*f(b), so the matmul of the transformed operands is the PE result.
  * array multiplier with truncated columns (MUL=1, TRUNC>0): exact. The
    Baugh-Wooley partial products are bit-plane products, so the sum over K is
    n matmuls of a 0/1 bit plane with a weighted copy of B.
  * radix-4 Booth (MUL=2), with or without dropped rows: exact. Booth recoding
    of b only changes which value of b the product uses (booth_effective), so it
    is a transform of the weights followed by a plain matmul.
  * accumulator wrap: exact (wrapping commutes with addition).
  * accumulator saturation: the final sum is clamped, then every output that
    could have saturated along the way (final sum beyond a quarter of the
    range) is recomputed with the exact sequential model, up to a cap
    (SAT_EXACT_CAP outputs per call; beyond it the clamp is used).
  * product shift (PSHIFT > 0): statistical. The per-product shift error has
    its mean and standard deviation measured on sampled operand pairs of the
    actual matmul, then K*mean + sqrt(K)*std*noise is added to each output.

`check()` compares the emulator with the exact model on a sample so the
approximation is visible instead of assumed.
"""
import collections, dataclasses, zlib
import numpy as np
from .model import product_table, dot_pe, wrap_np, booth_effective


def _codes(x, cfg, n):
    """int8 values -> n-bit operand codes as the PE sees them (signed)."""
    a = x.astype(np.int64)
    if cfg.ROUND and n < 8:
        a = np.minimum(a + (1 << (7 - n)), 127)
    return a >> (8 - n)


class Emulator:
    SAT_EXACT_CAP = 40000
    PLAN_BUDGET = 512 << 20          # bytes of prepared weights kept between calls

    def __init__(self, cfg, seed=0, noise_samples=20000):
        self.cfg, self.seed, self.S = cfg, seed, noise_samples
        self._tab = product_table(cfg) if cfg.SAT else None
        self.n_out = self.n_ovf = 0          # outputs seen / outputs whose sum left the accumulator range
        self._plan = collections.OrderedDict()      # prepared weights, oldest evicted over PLAN_BUDGET
        self.sh = (8 - cfg.IN_W) + (8 - cfg.B_W)
        if cfg.PSHIFT:
            self._tab0 = product_table(dataclasses.replace(cfg, PSHIFT=0, ACC_W=32))

    # -- weights are constant across calls: prepare once per name -------------
    def _prep(self, name, B):
        c, na, nb = self.cfg, self.cfg.IN_W, self.cfg.B_W
        key = (name, B.shape, zlib.crc32(np.ascontiguousarray(B, dtype=np.int16).tobytes()))   # same name may carry different weights
        if key in self._plan:
            return self._plan[key]
        bq = _codes(B, c, nb)
        if c.MUL == 2:
            plan = ("lin", booth_effective(bq, nb, c.TRUNC).astype(np.float64))
        elif c.MUL == 0 or c.TRUNC == 0:
            plan = ("lin", bq.astype(np.float64))
        else:
            bits = [((bq >> j) & 1) for j in range(nb)]
            planes = []
            for i in range(na):
                bt = np.zeros(bq.shape, dtype=np.float64)
                for j in range(nb):
                    if i + j >= c.TRUNC:
                        sgn = -1.0 if ((i == na - 1) ^ (j == nb - 1)) else 1.0
                        bt += sgn * (1 << j) * bits[j]
                planes.append(bt)
            plan = ("arr", planes)
        self._plan[key] = plan
        size = lambda pl: sum(x.nbytes for x in (pl[1] if pl[0] == "arr" else [pl[1]]))
        while len(self._plan) > 1 and sum(size(v) for v in self._plan.values()) > self.PLAN_BUDGET:
            self._plan.popitem(last=False)
        return plan

    def matmul(self, name, A, B):
        """A [N,K], B [K,M] int8-range ints -> int64 [N,M] approximating the PE."""
        c, na = self.cfg, self.cfg.IN_W
        K = A.shape[1]
        kind, plan = self._prep(name, B)
        aq = _codes(A, c, na)
        if kind == "lin":
            tot = aq.astype(np.float64) @ plan
        else:
            tot = np.zeros((A.shape[0], B.shape[1]), dtype=np.float64)
            for i in range(na):
                tot += (1 << i) * (((aq >> i) & 1).astype(np.float64) @ plan[i])
            if c.TRUNC > 0:
                tot += K * (1 << (c.TRUNC - 1))
        tot = np.rint(tot).astype(np.int64) << self.sh
        if c.PSHIFT:
            tot = tot + self._shift_error(A, B, K, tot.shape)
        acc = np.rint(tot / (1 << c.PSHIFT)).astype(np.int64)
        lo, hi = -(1 << (c.ACC_W - 1)), (1 << (c.ACC_W - 1)) - 1
        self.n_out += acc.size
        self.n_ovf += int(((acc < lo) | (acc > hi)).sum())
        if not c.SAT:
            return wrap_np(acc, c.ACC_W) << c.PSHIFT
        acc = np.clip(acc, lo, hi)
        risky = np.argwhere(np.abs(acc) > (hi >> 2))
        if 0 < len(risky) <= self.SAT_EXACT_CAP:
            acc[risky[:, 0], risky[:, 1]] = self._sequential(A, B, risky, lo, hi)
        return acc << c.PSHIFT

    @property
    def overflow_fraction(self):
        """Share of outputs (so far) whose final sum left the accumulator range;
        a running sum can also overflow and come back, which is not counted."""
        return self.n_ovf / max(self.n_out, 1)

    def _sequential(self, A, B, idx, lo, hi):
        """Exact running-sum saturation for the listed (row, col) outputs."""
        n_i, m_i = idx[:, 0], idx[:, 1]
        a, b = A.astype(np.int64) & 255, B.astype(np.int64) & 255
        acc = np.zeros(len(idx), dtype=np.int64)
        for k in range(A.shape[1]):
            acc = np.clip(acc + self._tab[a[n_i, k], b[k, m_i]], lo, hi)
        return acc

    def _shift_error(self, A, B, K, shape):
        c = self.cfg
        rng = np.random.default_rng(self.seed)
        i = rng.integers(0, A.shape[0], self.S)
        k = rng.integers(0, K, self.S)
        j = rng.integers(0, B.shape[1], self.S)
        x = self._tab0[A[i, k].astype(np.int64) & 255, B[k, j].astype(np.int64) & 255]
        rsh = (1 << (c.PSHIFT - 1)) if c.ROUND else 0
        e = (((x + rsh) >> c.PSHIFT) << c.PSHIFT) - x
        return np.rint(K * e.mean() + np.sqrt(K) * e.std() * rng.standard_normal(shape)).astype(np.int64)


def exact_matmul(name, A, B):
    """The reference: exact int8 x int8 products with a wide accumulator."""
    return np.rint(A.astype(np.float64) @ B.astype(np.float64)).astype(np.int64)   # exact below 2**53 and BLAS-fast


def check(cfg, A, B):
    """Compare the emulator with the exact cycle model on a sample.
    Returns dict(max_abs_diff, rel_rms_diff, rel_bias)."""
    ref, _ = dot_pe(cfg, product_table(cfg), A.astype(np.int64) & 255, B.astype(np.int64) & 255)
    got = Emulator(cfg).matmul("check", A, B)
    d = (got - ref).astype(np.float64)
    scale = max(np.sqrt((ref.astype(np.float64) ** 2).mean()), 1.0)
    return dict(max_abs_diff=float(np.abs(d).max()), rel_rms_diff=float(np.sqrt((d ** 2).mean()) / scale),
                rel_bias=float(d.mean() / scale))
