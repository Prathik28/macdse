# SPDX-License-Identifier: Apache-2.0
"""Run a sweep: per config -> RTL check, area, workload loss, optional power."""
import csv, os, shutil, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from .model import product_table
from . import synth, sim, power as pw

_CTX = {}


def _init(ctx):
    _CTX.update(ctx)


def evaluate(cfg):
    c = _CTX
    row = dict(name=cfg.name, **asdict(cfg))
    t0 = time.time()
    d = tempfile.mkdtemp(prefix="macdse_")
    try:
        netlist = os.path.join(d, "pe_gl.v")
        row.update(synth.synthesize(cfg, c["liberty"], netlist, c["yosys"]))
        if c["rtl_vectors"]:
            row["rtl_mismatch"], row["rtl_vs_orig"] = sim.rtl_crosscheck(cfg, d, c["rtl_vectors"], c["iverilog"], c["vvp"])
            if row["rtl_vs_orig"] is None:
                row["rtl_vs_orig"] = ""
        row.update(c["workload"].evaluate(cfg, product_table(cfg)))
        if c["power"]:
            bad, vcd = sim.gate_sim(cfg, netlist, c["liberty"], c["stream"], d, c["cell_models"], c["iverilog"], c["vvp"])
            row["gl_mismatch"] = bad
            row.update(pw.report_power(c["liberty"], netlist, vcd, d, c["clock_mhz"], c["sta"]))
        row["error"] = ""
    except Exception as e:  # keep sweeping; record the failure
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        if c.get("debug"):
            traceback.print_exc()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def run(configs, ctx, jobs=1, log=print):
    rows = []
    if jobs <= 1:
        _init(ctx)
        it = map(evaluate, configs)
    else:
        ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(ctx,))
        it = ex.map(evaluate, configs)
    for i, r in enumerate(it, 1):
        rows.append(r)
        if r["error"]:
            log(f"[{i}/{len(configs)}] {r['name']:24} ERROR {r['error'].splitlines()[0]}")
        else:
            p = f"  {r['p_total_uW']:7.1f} uW" if "p_total_uW" in r else ""
            log(f"[{i}/{len(configs)}] {r['name']:24} {r['area_um2']:9.1f} um2{p}  loss {r['loss']:7.3f}  ({r['seconds']}s)")
    if jobs > 1:
        ex.shutdown()
    return rows


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
