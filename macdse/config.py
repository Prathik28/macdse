# SPDX-License-Identifier: Apache-2.0
"""Design points (one PE arithmetic configuration) and grids of them."""
from dataclasses import dataclass, asdict
import itertools, re


@dataclass(frozen=True)
class Cfg:
    """One PE arithmetic configuration. Parameters match rtl/pe_param.v."""
    IN_W: int = 8      # bits kept of operand a (top bits of the int8)
    MUL: int = 0       # 0 = exact '*', 1 = explicit Baugh-Wooley array, 2 = radix-4 Booth
    TRUNC: int = 0     # array: partial-product columns dropped; Booth: lowest rows dropped
    ACC_W: int = 20    # accumulator width
    SAT: int = 0       # 0 wrap, 1 saturate
    PSHIFT: int = 0    # product >> PSHIFT before accumulating
    ROUND: int = 0     # 1 = round to nearest (operands, product shift) instead of truncating
    B_W: int = 0       # bits kept of operand b (0 = same as IN_W)

    def __post_init__(self):
        if self.B_W == 0:
            object.__setattr__(self, "B_W", self.IN_W)

    @property
    def is_baseline(self):
        return (self.IN_W, self.MUL, self.TRUNC, self.ACC_W, self.SAT, self.PSHIFT, self.ROUND, self.B_W) == (8, 0, 0, 20, 0, 0, 0, 8)

    @property
    def name(self):
        if self.is_baseline:
            return "baseline"
        w = f"i{self.IN_W}" + (f"x{self.B_W}" if self.B_W != self.IN_W else "")
        s = f"{w} T{self.TRUNC} p{self.PSHIFT} a{self.ACC_W} {'sat' if self.SAT else 'wrap'}"
        return s + (" rnd" if self.ROUND else "") + {0: " ex", 1: "", 2: " bth"}[self.MUL]

    @staticmethod
    def from_name(name):
        """Inverse of .name, e.g. 'i6 T0 p4 a18 wrap rnd'."""
        if name == "baseline":
            return Cfg()
        m = re.fullmatch(r"i(\d+)(?:x(\d+))? T(\d+) p(\d+) a(\d+) (wrap|sat)( rnd)?( ex| bth)?", name.strip())
        if not m:
            raise ValueError(f"cannot parse config name '{name}'")
        w, bw, t_, p_, a_, s_, r_, x_ = m.groups()
        return Cfg(int(w), {"": 1, " ex": 0, " bth": 2}[x_ or ""], int(t_), int(a_), int(s_ == "sat"), int(p_), int(bool(r_)), int(bw or 0))

    def valid(self):
        return (2 <= self.IN_W <= 8 and 2 <= self.B_W <= 8 and self.MUL in (0, 1, 2) and self.PSHIFT >= 0
                and ((self.MUL == 0 and self.TRUNC == 0) or (self.MUL == 1 and 0 <= self.TRUNC <= self.IN_W + self.B_W - 2)
                     or (self.MUL == 2 and 0 <= self.TRUNC <= (self.B_W + 1) // 2 - 1))
                and self.ACC_W >= 16 - self.PSHIFT and self.ACC_W <= 32 and self.SAT in (0, 1)
                and self.ROUND in (0, 1) and not (self.ROUND and self.IN_W == 8 and self.B_W == 8 and self.PSHIFT == 0))

    def params(self):
        d = asdict(self)
        return d


BASELINE = Cfg()


def grid(in_w=(8,), trunc=(0,), pshift=(0,), acc_w=(20,), sat=(0,), mul=(1,), rnd=(0,), b_w=(0,)):
    """Cartesian product of the given values; invalid points dropped;
    the baseline (exact int8 multiplier, 20-bit wrapping accumulator) first."""
    seen, out = {BASELINE}, [BASELINE]
    for w, t, p, a, s, m, r, bw in itertools.product(in_w, trunc, pshift, acc_w, sat, mul, rnd, b_w):
        c = Cfg(w, m, t, a, s, p, r, bw)
        if c.valid() and c not in seen:
            seen.add(c)
            out.append(c)
    return out


PRESETS = {
    "quick": dict(in_w=(8, 6), trunc=(0, 4), pshift=(0,), acc_w=(17, 20), sat=(0, 1)),
    "default": dict(in_w=(8, 7, 6), trunc=(0, 2, 4, 6), pshift=(0, 2), acc_w=(15, 16, 17, 18, 20), sat=(0, 1)),
}
