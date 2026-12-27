# SPDX-License-Identifier: Apache-2.0
import os, re, shutil, tempfile, unittest
import numpy as np
from macdse import config, fsutil, libmodel, model, sim, tools


class TestConfig(unittest.TestCase):
    def test_grid_baseline_first_and_valid(self):
        g = config.grid(in_w=(8, 6), trunc=(0, 4), pshift=(0, 2), acc_w=(10, 17), sat=(0, 1))
        self.assertTrue(g[0].is_baseline)
        self.assertTrue(all(c.valid() for c in g))
        self.assertEqual(len(g), len(set(g)))
        self.assertFalse(any(c.ACC_W < 16 - c.PSHIFT for c in g))   # a10 needs PSHIFT >= 6

    def test_name_roundtrip(self):
        for c in config.grid(**config.PRESETS["default"]) + [config.Cfg(6, 0, 0, 18, 1, 4, 1)]:
            self.assertEqual(config.Cfg.from_name(c.name), c, c.name)

    def test_names_unique(self):
        g = config.grid(**config.PRESETS["default"])
        self.assertEqual(len({c.name for c in g}), len(g))


class TestBooth(unittest.TestCase):
    def test_exact_booth_equals_exact_product_for_all_widths(self):
        for n in range(2, 9):
            np.testing.assert_array_equal(model.product_table(config.Cfg(n, 2, 0, 20)), model.product_table(config.Cfg(n, 0, 0, 20)))

    def test_dropped_rows_round_the_multiplier(self):
        for r in (1, 2, 3):
            eff = np.array([model.booth_effective(np.int64(b), 8, r) for b in range(-128, 128)])
            self.assertLessEqual(np.abs(eff - np.arange(-128, 128)).max(), 4 ** r // 2)

    def test_config_validity_and_names(self):
        self.assertTrue(config.Cfg(8, 2, 3, 20).valid())
        self.assertFalse(config.Cfg(8, 2, 4, 20).valid())          # only 4 rows at 8 bits
        self.assertFalse(config.Cfg(7, 2, 4, 20).valid())          # 4 rows at 7 bits too
        for c in (config.Cfg(8, 2, 0, 20), config.Cfg(6, 2, 1, 18, 1, 2, 1)):
            self.assertEqual(config.Cfg.from_name(c.name), c)
            self.assertTrue(c.name.endswith("bth"))


class TestAsymmetricWidths(unittest.TestCase):
    def test_symmetric_is_the_default(self):
        self.assertEqual(config.Cfg(6, 1, 2, 20), config.Cfg(6, 1, 2, 20, 0, 0, 0, 6))
        self.assertEqual(config.Cfg(6).B_W, 6)

    def test_names_validity(self):
        c = config.Cfg(8, 2, 1, 20, 0, 0, 1, 4)
        self.assertEqual(c.name, "i8x4 T1 p0 a20 wrap rnd bth")
        for c in (c, config.Cfg(5, 1, 3, 18, 1, 2, 1, 7), config.Cfg(8, 0, 0, 20, 0, 0, 0, 3)):
            self.assertEqual(config.Cfg.from_name(c.name), c)
        self.assertTrue(config.Cfg(8, 1, 10, 20, 0, 0, 0, 4).valid())       # up to a+b-2 columns
        self.assertFalse(config.Cfg(8, 1, 11, 20, 0, 0, 0, 4).valid())
        self.assertFalse(config.Cfg(8, 2, 2, 20, 0, 0, 0, 4).valid())       # only 2 Booth rows for a 4-bit b
        self.assertFalse(config.Cfg(8, 0, 0, 20, 0, 0, 1, 8).valid())       # rounding with nothing to round

    def test_exact_variants_agree(self):
        for na, nb in ((8, 4), (3, 8), (6, 5), (7, 2)):
            e = model.product_table(config.Cfg(na, 0, 0, 22, 0, 0, 0, nb))
            np.testing.assert_array_equal(model.product_table(config.Cfg(na, 1, 0, 22, 0, 0, 0, nb)), e)
            np.testing.assert_array_equal(model.product_table(config.Cfg(na, 2, 0, 22, 0, 0, 0, nb)), e)

    def test_only_the_narrow_operand_loses_precision(self):
        t = model.product_table(config.Cfg(8, 0, 0, 22, 0, 0, 0, 4))       # a exact, b keeps 4 bits
        a = np.arange(-128, 128)
        for b in (-128, -17, 0, 5, 100):
            row = t[a & 255, b & 255]
            np.testing.assert_array_equal(row, a * ((b >> 4) << 4))          # b truncated to a multiple of 16


class TestModel(unittest.TestCase):
    def test_exact_table(self):
        tab = model.product_table(config.BASELINE)
        a = np.arange(256) - 256 * (np.arange(256) >= 128)
        np.testing.assert_array_equal(tab, np.outer(a, a))

    def test_array_t0_equals_exact(self):
        np.testing.assert_array_equal(model.product_table(config.Cfg(MUL=1)), model.product_table(config.BASELINE))

    def test_truncation_error_is_bounded(self):
        c = config.Cfg(MUL=1, TRUNC=4)
        err = np.abs(model.product_table(c) - model.product_table(config.BASELINE))
        self.assertLess(err.max(), 2 ** 6)       # dropped columns weigh < 2^TRUNC * IN_W, compensated

    def test_rounding_removes_operand_bias(self):
        base = model.product_table(config.BASELINE)
        e_t = model.product_table(config.Cfg(IN_W=6)) - base
        e_r = model.product_table(config.Cfg(IN_W=6, ROUND=1)) - base
        self.assertLess(np.sqrt((e_r ** 2).mean()), np.sqrt((e_t ** 2).mean()))
        self.assertLess(abs(e_r.mean()), abs(e_t.mean()))

    def test_round_noop_is_not_a_distinct_config(self):
        self.assertFalse(config.Cfg(ROUND=1).valid())          # 8-bit operands, no shift: nothing to round

    def test_saturation_and_wrap(self):
        w, sat = model.PE(config.Cfg(ACC_W=16)), model.PE(config.Cfg(ACC_W=16, SAT=1))
        for pe in (w, sat):
            pe.step(1, 0, 0, 0)
            for _ in range(3):
                pe.step(0, 1, 0x7F, 0x7F)       # 16129 each
        self.assertEqual(sat.acc, 32767)
        self.assertEqual(w.acc, model.s(3 * 16129, 16))


class TestWorkloads(unittest.TestCase):
    def test_multi_matmul_npz(self):
        from macdse import workloads
        rng = np.random.default_rng(1)
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "w.npz")
            np.savez(p, A_x=rng.integers(-100, 100, (20, 32)).astype(np.int8), B_x=rng.integers(-100, 100, (32, 6)).astype(np.int8),
                     A_y=rng.integers(-100, 100, (10, 64)).astype(np.int8), B_y=rng.integers(-100, 100, (64, 4)).astype(np.int8))
            w = workloads.load(p)
            r0 = w.evaluate(config.BASELINE, model.product_table(config.BASELINE))
            self.assertEqual(r0["loss"], 0.0)
            self.assertEqual(w.acc_bits, workloads.bits_needed(max(np.abs(l[3]).max() for l in w.layers)))
            c = config.Cfg(IN_W=4, MUL=1)
            r1 = w.evaluate(c, model.product_table(c))
            self.assertGreater(r1["loss"], 0)
            self.assertIn("rel_x", r1); self.assertIn("rel_y", r1)
            self.assertEqual(len(w.stream(1000)), 1000)         # both matmuls fill the stream
        finally:
            shutil.rmtree(d)

    def test_rejects_non_int8(self):
        from macdse import workloads
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "bad.npz")
            np.savez(p, A=np.full((2, 3), 300), B=np.ones((3, 2)))
            with self.assertRaises(ValueError):
                workloads.load(p)
        finally:
            shutil.rmtree(d)


class TestLibertyModels(unittest.TestCase):
    def _eval(self, expr, **env):
        v = libmodel.to_verilog_expr(expr).replace("~", "1^")
        v = re.sub(r"(\d)'b(\d)", r"\2", v)
        return eval(v, {}, env) & 1

    def test_expressions(self):
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    self.assertEqual(self._eval("!((A B) + C)", A=a, B=b, C=c), 1 - ((a & b) | c))
                    self.assertEqual(self._eval("(A1&A2) | !B1", A1=a, A2=b, B1=c), (a & b) | (1 - c))
                    self.assertEqual(self._eval("A^B'", A=a, B=b), a ^ (1 - b))
                    self.assertEqual(self._eval("A*B+C", A=a, B=b, C=c), (a & b) | c)

    def test_cell_generation(self):
        lib = ('library (t) { cell (NAND2) { area : 1; pin (A) { direction : input; } pin (B) { direction : input; } '
               'pin (Y) { direction : output; function : "!(A B)"; timing () { related_pin : "A"; } } } '
               'cell (DFFR) { ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; clear : "!RN"; } '
               'pin (CK) { direction : input; } pin (D) { direction : input; } pin (RN) { direction : input; } '
               'pin (Q) { direction : output; function : "IQ"; } } }')
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "t.lib"); fsutil.write_text(p, lib)
            self.assertEqual(libmodel.cell_names(p), {"NAND2", "DFFR"})
            self.assertIn("assign Y", libmodel.cell_model(p, "NAND2"))
            ff = libmodel.cell_model(p, "DFFR")
            self.assertIn("posedge CK or posedge _clr", ff)
            self.assertIn("assign Q = IQ", ff)
        finally:
            shutil.rmtree(d)

    def test_latch_rejected(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "t.lib")
            fsutil.write_text(p, 'library (t) { cell (L) { latch (IQ, IQN) { enable : "G"; data_in : "D"; } pin (Q) { direction : output; function : "IQ"; } } }')
            with self.assertRaises(tools.ToolError):
                libmodel.cell_model(p, "L")
        finally:
            shutil.rmtree(d)


@unittest.skipUnless(tools.find_tool("iverilog") and tools.find_tool("vvp"), "iverilog not installed")
class TestRtl(unittest.TestCase):
    def test_rtl_matches_model(self):
        d = tempfile.mkdtemp()
        try:
            for c in (config.BASELINE, config.Cfg(MUL=1, TRUNC=4, IN_W=6, ACC_W=17, SAT=1),
                      config.Cfg(MUL=1, TRUNC=2, PSHIFT=2, ACC_W=15), config.Cfg(IN_W=5, ACC_W=18),
                      config.Cfg(IN_W=6, MUL=1, TRUNC=2, ACC_W=18, ROUND=1), config.Cfg(IN_W=7, MUL=1, ACC_W=16, PSHIFT=3, ROUND=1, SAT=1),
                      config.Cfg(IN_W=4, MUL=0, ACC_W=20, ROUND=1),
                      config.Cfg(8, 2, 0, 20), config.Cfg(8, 2, 2, 18, 1), config.Cfg(7, 2, 1, 20, 0, 0, 1), config.Cfg(5, 2, 2, 20), config.Cfg(6, 2, 1, 20, 0, 2, 1),
                      config.Cfg(8, 0, 0, 20, 0, 0, 0, 4), config.Cfg(6, 1, 2, 20, 0, 0, 1, 3), config.Cfg(8, 2, 1, 20, 0, 0, 0, 5),
                      config.Cfg(5, 2, 1, 20, 0, 0, 1, 7), config.Cfg(4, 1, 3, 20, 1, 0, 1, 8), config.Cfg(7, 2, 0, 22, 0, 2, 1, 2)):
                bm, br = sim.rtl_crosscheck(c, d, n=1500)
                self.assertEqual(bm, 0, c.name)
                if c.is_baseline:
                    self.assertEqual(br, 0)            # default PE == original TinyMAC PE
        finally:
            shutil.rmtree(d)


LIB = os.environ.get("MACDSE_LIBERTY")


@unittest.skipUnless(LIB and os.path.isfile(LIB) and tools.find_tool("yosys") and tools.find_tool("iverilog"),
                     "set MACDSE_LIBERTY (and install yosys, iverilog) to run the end-to-end test")
class TestEndToEnd(unittest.TestCase):
    def test_small_sweep(self):
        from macdse import cli
        d = tempfile.mkdtemp()
        try:
            args = ["sweep", "--liberty", LIB, "--out", d, "--in-w", "8,6", "--trunc", "0,4", "--pshift", "0",
                    "--acc-w", "17", "--sat", "0", "--jobs", "2", "--seeds", "1"]
            if tools.find_tool("sta"):
                args += ["--power", "--max-cycles", "3000"]
            cli.main(args)
            rows = fsutil.read_text(os.path.join(d, "results.csv")).splitlines()
            self.assertGreaterEqual(len(rows), 4)
            self.assertTrue(os.path.isfile(os.path.join(d, "report.md")))
            self.assertNotIn("ERROR", fsutil.read_text(os.path.join(d, "report.md")))
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
