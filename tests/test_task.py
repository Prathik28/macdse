# SPDX-License-Identifier: Apache-2.0
import csv, json, os, shutil, tempfile, unittest
import numpy as np
from macdse import config, emulate, model, taskeval, taskreport, tasks

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")


def laplace_data(rng, n=24, k=200, m=10):
    A = np.clip(np.round(rng.laplace(0, 12, (n, k))), -127, 127).astype(np.int64)
    B = np.clip(np.round(rng.laplace(0, 25, (k, m))), -127, 127).astype(np.int64)
    return A, B


class TestEmulator(unittest.TestCase):
    def test_exact_for_operand_truncation_rounding_array_and_wrap(self):
        A, B = laplace_data(np.random.default_rng(1))
        for c in (config.BASELINE, config.Cfg(7, 1, 0, 22), config.Cfg(6, 1, 2, 22), config.Cfg(6, 1, 4, 22, 0, 0, 1),
                  config.Cfg(5, 1, 6, 22, 0, 0, 1), config.Cfg(8, 1, 4, 20), config.Cfg(8, 0, 0, 12), config.Cfg(7, 1, 2, 14, 0, 0, 1),
                  config.Cfg(8, 2, 0, 20), config.Cfg(8, 2, 2, 20), config.Cfg(7, 2, 1, 22, 0, 0, 1), config.Cfg(5, 2, 2, 22),
                  config.Cfg(8, 0, 0, 22, 0, 0, 0, 4), config.Cfg(6, 1, 2, 22, 0, 0, 1, 3), config.Cfg(8, 2, 1, 22, 0, 0, 0, 5), config.Cfg(5, 1, 0, 22, 0, 0, 1, 7)):
            r = emulate.check(c, A, B)
            self.assertEqual(r["max_abs_diff"], 0, c.name)             # includes wrapping accumulators that do overflow

    def test_saturation_without_overflow_is_exact(self):
        A, B = laplace_data(np.random.default_rng(2))
        self.assertEqual(emulate.check(config.Cfg(8, 0, 0, 18, 1), A, B)["max_abs_diff"], 0)

    def test_saturation_with_overflow_is_close(self):
        A, B = laplace_data(np.random.default_rng(3))
        self.assertLess(emulate.check(config.Cfg(8, 0, 0, 15, 1), A, B)["rel_rms_diff"], 0.02)

    def test_product_shift_is_statistically_close(self):
        A, B = laplace_data(np.random.default_rng(4))
        r = emulate.check(config.Cfg(8, 0, 0, 18, 0, 3, 1), A, B)
        self.assertLess(r["rel_rms_diff"], 0.02)
        self.assertLess(abs(r["rel_bias"]), 0.005)

    def test_same_name_different_weights_not_confused(self):
        rng = np.random.default_rng(5)
        A, B1 = laplace_data(rng); B2 = B1[::-1].copy()
        e = emulate.Emulator(config.Cfg(7, 1, 2, 22))
        for B in (B1, B2, B1):
            np.testing.assert_array_equal(e.matmul("w", A, B), emulate.Emulator(config.Cfg(7, 1, 2, 22)).matmul("fresh", A, B))

    def test_exact_matmul_matches_integers(self):
        A, B = laplace_data(np.random.default_rng(6))
        np.testing.assert_array_equal(emulate.exact_matmul("x", A, B), A @ B)


class TestMnistCnnTask(unittest.TestCase):
    def test_runs_with_random_weights_and_emulator_matches_exact(self):
        rng = np.random.default_rng(0)
        d = tempfile.mkdtemp()
        try:
            shapes = {"c1": (16, 1, 3, 3), "c2": (32, 16, 3, 3), "c3": (64, 32, 3, 3), "f1": (128, 3136), "f2": (10, 128)}
            arrs = {}
            for k, s in shapes.items():
                arrs[k + ".weight"] = rng.normal(0, 0.1, s).astype(np.float32)
                arrs[k + ".bias"] = rng.normal(0, 0.1, s[0]).astype(np.float32)
            p = os.path.join(d, "m.npz")
            np.savez(p, xte=rng.integers(0, 256, (30, 28, 28)).astype(np.uint8), yte=rng.integers(0, 10, 30), **arrs)
            t = tasks.load_task(os.path.join(EX, "mnist_cnn_task.py") + ":MnistCnnErrorRate", [f"model={p}", "images=30", "batch=15"])
            exact = t.run(emulate.exact_matmul)
            wide = t.run(emulate.Emulator(config.Cfg(8, 0, 0, 32)).matmul)      # wide accumulator, exact multiplier: identical
            self.assertEqual(exact["score"], wide["score"])
            self.assertEqual(exact["images"], 30)
        finally:
            shutil.rmtree(d)


class TestCifarCnnTask(unittest.TestCase):
    def test_runs_with_random_weights_and_emulator_matches_exact(self):
        rng = np.random.default_rng(1)
        d = tempfile.mkdtemp()
        try:
            shapes = {"c1": (32, 3, 3, 3), "c2": (64, 32, 3, 3), "c3": (128, 64, 3, 3), "f1": (256, 2048), "f2": (10, 256)}
            arrs = {}
            for k, s in shapes.items():
                arrs[k + ".weight"] = rng.normal(0, 0.1, s).astype(np.float32)
                arrs[k + ".bias"] = rng.normal(0, 0.1, s[0]).astype(np.float32)
            p = os.path.join(d, "m.npz")
            np.savez(p, xte=rng.integers(0, 256, (12, 32, 32, 3)).astype(np.uint8), yte=rng.integers(0, 10, 12),
                     mean=np.array([0.49, 0.48, 0.45], np.float32), std=np.array([0.25, 0.24, 0.26], np.float32), **arrs)
            t = tasks.load_task(os.path.join(EX, "cifar_cnn_task.py") + ":CifarCnnErrorRate", [f"model={p}", "images=12", "batch=6"])
            exact = t.run(emulate.exact_matmul)
            wide = t.run(emulate.Emulator(config.Cfg(8, 0, 0, 32)).matmul)
            self.assertEqual(exact["score"], wide["score"])
        finally:
            shutil.rmtree(d)


class TestGpt2Helpers(unittest.TestCase):
    def test_safetensors_reader_and_per_token_scaling(self):
        import json, struct
        sys_path = os.path.join(EX)
        import sys
        sys.path.insert(0, sys_path)
        import gpt2_np
        d = tempfile.mkdtemp()
        try:
            a = np.arange(6, dtype=np.float32).reshape(2, 3)
            raw = a.tobytes()
            head = json.dumps({"transformer.w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, len(raw)]}}).encode()
            p = os.path.join(d, "m.safetensors")
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(head)) + head + raw)
            np.testing.assert_array_equal(gpt2_np.read_safetensors(p)["w"], a)         # prefix stripped
            rng = np.random.default_rng(0)
            x = rng.normal(0, 1, (64, 32)).astype(np.float32)
            x[:, 3] *= 60                                                           # an outlier channel
            W = {"w": rng.normal(0, 0.1, (32, 16)).astype(np.float32), "b": np.zeros(16, np.float32)}
            ref = x @ W["w"]
            err = {}
            for act in ("token", "tensor"):
                y = gpt2_np.int8_lin(W, emulate.exact_matmul, act)("n", x, "w", "b")
                err[act] = float(np.sqrt(((y - ref) ** 2).mean()))
            self.assertLess(err["token"], 1.0)
            self.assertLessEqual(err["token"], err["tensor"] * 1.01)
        finally:
            shutil.rmtree(d)


class TestWav2Vec2Helpers(unittest.TestCase):
    def test_im2col_matches_a_direct_convolution_and_chunking_is_exact(self):
        import sys
        sys.path.insert(0, EX)
        import wav2vec2_np as w2v
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 3)).astype(np.float32)
        wgt = rng.normal(size=(2, 3, 4)).astype(np.float32)            # [out, in, k] as stored in the checkpoint
        cols = w2v.im2col_1d(x, 4, 2)
        y = cols @ wgt.transpose(2, 1, 0).reshape(-1, 2)
        direct = np.array([[sum(x[i * 2 + k] @ wgt[o, :, k] for k in range(4)) for o in range(2)] for i in range(len(y))])
        np.testing.assert_allclose(y, direct, rtol=1e-5, atol=1e-5)
        # per-row scaled int8 linear layer: identical with one chunk or many
        class M:  # minimal stand-in for the model
            W = {"a": rng.normal(0, 0.1, (16, 8)).astype(np.float32)}
            B = {"a": np.zeros(8, np.float32)}
        A = rng.normal(size=(50, 16)).astype(np.float32)
        old = w2v.CHUNK
        try:
            w2v.CHUNK = 10 ** 6
            one = w2v.int8_lin(M, emulate.exact_matmul)("a", A)
            w2v.CHUNK = 7
            many = w2v.int8_lin(M, emulate.exact_matmul)("a", A)
        finally:
            w2v.CHUNK = old
        np.testing.assert_array_equal(one, many)


class TestEsm2Helpers(unittest.TestCase):
    def test_rotary_identity_fasta_and_masking(self):
        import sys
        sys.path.insert(0, EX)
        import esm2_np, esm2_mlm_task
        cos, sin = esm2_np.rotary(5)
        x = np.random.default_rng(0).normal(size=(1, 2, 5, 32)).astype(np.float32)
        np.testing.assert_allclose(esm2_np.rot(x, cos, sin)[:, :, 0], x[:, :, 0], atol=1e-6)        # position 0 is not rotated
        np.testing.assert_allclose(np.linalg.norm(esm2_np.rot(x, cos, sin), axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "s.fasta")
            with open(p, "w") as f:
                f.write(">a\nMKTAYIAKQR\nQISFVK\n>b\nACDEFGHIKLMNPQRSTVWY\n>c\n" + "A" * 300 + "\n")
            seqs = esm2_mlm_task.read_fasta(p, 10, 100)
            self.assertEqual(seqs, ["MKTAYIAKQRQISFVK", "ACDEFGHIKLMNPQRSTVWY"])                       # the long one is skipped

            class M:
                tok = {c: i for i, c in enumerate("<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>".split())}
                encode = esm2_np.ESM2.encode
            ids, true, mask, pos = esm2_mlm_task.make_batches(M(), seqs, 2, 0.15, 0)[0]
            self.assertTrue(((ids == esm2_np.MASK) == pos).all())
            self.assertEqual(int(pos[0].sum()), 2)                                                    # round(0.15 * 16)
            self.assertFalse(pos[:, 0].any())                                                         # never the <cls> position
        finally:
            shutil.rmtree(d)


class TestTasks(unittest.TestCase):
    def test_load_task_from_file(self):
        t = tasks.load_task(os.path.join(EX, "digits_task.py") + ":DigitsErrorRate", ["seeds=1"])
        self.assertEqual(t.score_label, "error rate (%)")
        self.assertRaises(ValueError, tasks.load_task, "no_colon_here")

    def test_eval_task_matches_cycle_model(self):
        """The emulator-driven task score must equal the exact cycle-model accuracy."""
        from macdse import workloads
        d = tempfile.mkdtemp()
        try:
            cfgs = [config.BASELINE, config.Cfg(8, 1, 4, 20), config.Cfg(6, 1, 2, 20, 0, 0, 1), config.Cfg(8, 0, 0, 16, 1)]
            wl = workloads.DigitsWorkload(seeds=1)
            rows = []
            for c in cfgs:
                r = wl.evaluate(c, model.product_table(c))
                rows.append(dict(name=c.name, **c.params(), area_um2=1000 + 10 * len(rows), **r))
            with open(os.path.join(d, "results.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            meta, out = taskeval.run(d, os.path.join(EX, "digits_task.py") + ":DigitsErrorRate", ["seeds=1"], names=[c.name for c in cfgs], log=lambda *_: None)
            self.assertEqual(len(out), 4)
            for r in out:
                self.assertAlmostEqual(r["task_score"], 100 * (1 - r["accuracy"]), places=9, msg=r["name"])
            taskeval.write(d, meta, out)
            taskreport.build(d)
            self.assertTrue(os.path.isfile(os.path.join(d, "task_report.md")))
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
