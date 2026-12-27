# SPDX-License-Identifier: Apache-2.0
"""iverilog runs: RTL-vs-model cross-check and gate-level activity capture."""
import os, random, re
from . import tools, libmodel, fsutil
from .model import PE, s

HERE = os.path.dirname(os.path.abspath(__file__))
RTL, TB = os.path.join(HERE, "rtl"), os.path.join(HERE, "tb")


def _write_vecs(path, vecs):
    with open(path, "w") as f:
        for cl, en, a, b in vecs:
            f.write("%05x\n" % ((cl << 17) | (en << 16) | (a << 8) | b))


def random_vectors(n, seed=7):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a = rng.randrange(256) if rng.random() < 0.5 else (0 if rng.random() < .5 else rng.randrange(128))
        out.append((int(rng.random() < 0.03), int(rng.random() < 0.9), a, rng.randrange(256)))
    return out


def rtl_crosscheck(cfg, workdir, n=2000, iverilog=None, vvp=None):
    """pe_param RTL vs the Python model (and vs the original TinyMAC PE for the
    baseline config). Returns (mismatches_vs_model, mismatches_vs_original|None)."""
    vecs = random_vectors(n)
    vf, out = os.path.join(workdir, "rtl_vec.hex"), os.path.join(workdir, "rtl.vvp")
    _write_vecs(vf, vecs)
    cmd = [tools.need("iverilog", iverilog), "-g2012", "-o", out] + \
          [f"-Ptb_pe.{k}={getattr(cfg, k)}" for k in ("IN_W", "MUL", "TRUNC", "ACC_W", "SAT", "PSHIFT", "ROUND", "B_W")] + \
          [f"-Ptb_pe.N={n}", os.path.join(TB, "tb_pe.v"), os.path.join(RTL, "pe_param.v"), os.path.join(RTL, "pe_ref.v")]
    tools.run(cmd)
    res = tools.run([tools.need("vvp", vvp), out, f"+vec={vf}"])
    lines = [l.split() for l in res.stdout.splitlines() if re.fullmatch(r"[0-9a-f ]+", l)]
    if len(lines) != n:
        raise tools.ToolError(f"RTL sim printed {len(lines)} lines, expected {n}")
    pe, bm, br = PE(cfg), 0, 0
    for (cl, en, a, b), (acc, ov, racc, rov) in zip(vecs, lines):
        macc, mov = pe.step(cl, en, a, b)
        bm += (s(int(acc, 16), cfg.ACC_W), int(ov, 16)) != (macc, mov)
        if cfg.is_baseline:
            br += (s(int(racc, 16), 20), int(rov, 16)) != (macc, mov)
    return bm, (br if cfg.is_baseline else None)


def gate_sim(cfg, netlist, liberty, vecs, workdir, cell_models=None, iverilog=None, vvp=None):
    """Simulate the mapped netlist on `vecs`, dump a VCD, and check every cycle
    against the model. Returns (mismatches, vcd_path)."""
    models = cell_models
    if not models:
        models = os.path.join(workdir, "cells.v")
        libmodel.models_for_netlist(liberty, fsutil.read_text(netlist), models)
    vf, out = os.path.join(workdir, "gl_vec.hex"), os.path.join(workdir, "gl.vvp")
    vcd, accf = os.path.join(workdir, "pe.vcd"), os.path.join(workdir, "gl_acc.txt")
    _write_vecs(vf, vecs)
    tools.run([tools.need("iverilog", iverilog), "-g2012", "-DFUNCTIONAL", "-DUNIT_DELAY=", f"-DACC_W={cfg.ACC_W}",
               f"-Ptb_pwr.N={len(vecs)}", "-o", out, os.path.join(TB, "tb_pwr.v"), netlist, models])
    tools.run([tools.need("vvp", vvp), out, f"+vec={vf}", f"+vcd={vcd}", f"+out={accf}"])
    pe, bad = PE(cfg), 0
    with open(accf) as f:
        for (cl, en, a, b), line in zip(vecs, f):
            acc, ov = line.split()
            bad += (s(int(acc, 16), cfg.ACC_W), int(ov, 16)) != pe.step(cl, en, a, b)
    return bad, vcd
