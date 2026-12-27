# SPDX-License-Identifier: Apache-2.0
"""Bit-accurate Python model of rtl/pe_param.v (numpy)."""
import numpy as np


def s(v, bits):
    """Two's-complement wrap of a Python int to `bits` bits."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def wrap_np(x, bits):
    m = (1 << bits) - 1
    return ((x + (1 << (bits - 1))) & m) - (1 << (bits - 1))


def booth_effective(bq, n, rows_dropped):
    """The value a radix-4 Booth multiplier uses for the n-bit signed multiplier bq
    when its `rows_dropped` lowest rows are removed: sum of d_k * 4**k for k >= rows_dropped."""
    nr = (n + 1) // 2

    def bit(j):                       # sign-extended bit j of bq; bit -1 is 0
        if j < 0:
            return 0
        return (bq >> min(j, n - 1)) & 1

    eff = 0
    for k in range(rows_dropped, nr):
        eff = eff + (-2 * bit(2 * k + 1) + bit(2 * k) + bit(2 * k - 1)) * (4 ** k)
    return eff


def product_table(c):
    """256x256 int64 table: raw byte pair -> value added to the accumulator
    (operand truncation, product variant, shift and ACC_W wrap included)."""
    na, nb = c.IN_W, c.B_W
    sh = (8 - na) + (8 - nb)
    a = wrap_np(np.arange(256), 8)[:, None]      # signed byte values
    b = wrap_np(np.arange(256), 8)[None, :]
    if c.ROUND and na < 8:                       # round to nearest, saturating at 127
        a = np.minimum(a + (1 << (7 - na)), 127)
    if c.ROUND and nb < 8:
        b = np.minimum(b + (1 << (7 - nb)), 127)
    aq, bq = a >> (8 - na), b >> (8 - nb)
    if c.MUL == 0:
        p = aq * bq
    elif c.MUL == 2:
        p = aq * booth_effective(bq, nb, c.TRUNC)
    else:
        p = np.zeros((256, 256), dtype=np.int64)
        for i in range(na):
            for j in range(nb):
                if i + j >= c.TRUNC:
                    t = (((aq >> i) & 1) & ((bq >> j) & 1)) << (i + j)
                    p = p - t if ((i == na - 1) ^ (j == nb - 1)) else p + t
        if c.TRUNC > 0:
            p = p + (1 << (c.TRUNC - 1))
    p = wrap_np(p, 16)
    rsh = (1 << (c.PSHIFT - 1)) if (c.ROUND and c.PSHIFT > 0) else 0
    return wrap_np(((p << sh) + rsh) >> c.PSHIFT, c.ACC_W)


class PE:
    """Scalar cycle model: step(clear, en, a_byte, b_byte) -> (acc, ovf)."""

    def __init__(self, c):
        self.c, self.tab = c, product_table(c).tolist()
        self.acc = self.ovf = 0
        self.lo, self.hi = -(1 << (c.ACC_W - 1)), (1 << (c.ACC_W - 1)) - 1

    def step(self, clear, en, a, b):
        self.ovf = 0
        if clear:
            self.acc = 0
        elif en:
            ex = self.acc + self.tab[a][b]
            o = not (self.lo <= ex <= self.hi)
            self.acc = (self.hi if ex > self.hi else self.lo) if (o and self.c.SAT) else s(ex, self.c.ACC_W)
            self.ovf = int(o)
        return self.acc, self.ovf


def dot_pe(c, tab, A, B):
    """Vectorised PE dot products. A: [N,K] raw bytes (0..255), B: [K,M].
    Returns (sums [N,M] in true units, overflow mask [N,M])."""
    lo, hi = -(1 << (c.ACC_W - 1)), (1 << (c.ACC_W - 1)) - 1
    acc = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    ovf = np.zeros(acc.shape, dtype=bool)
    for k in range(A.shape[1]):
        ex = acc + tab[A[:, k][:, None], B[k][None, :]]
        ovf |= (ex < lo) | (ex > hi)
        acc = np.clip(ex, lo, hi) if c.SAT else wrap_np(ex, c.ACC_W)
    return acc << c.PSHIFT, ovf
