# SPDX-License-Identifier: Apache-2.0
"""eval-task: run a task-level check on the best configs of an earlier sweep."""
import csv, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor
from . import config, report, tasks, fsutil
from .emulate import Emulator, exact_matmul

_STATE = {}


def _init(spec, args):
    _STATE["task"] = tasks.load_task(spec, args)


def _run(cfg):
    t0 = time.time()
    row = dict(name=cfg.name)
    try:
        emu = Emulator(cfg)
        res = _STATE["task"].run(emu.matmul)
        row["task_ovf_frac"] = emu.overflow_fraction
        row["task_score"] = res["score"]
        for k, v in res.items():
            if k != "score":
                row["task_" + k] = v
        row["task_error"] = ""
    except Exception as e:
        row["task_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        traceback.print_exc()
    row["task_seconds"] = round(time.time() - t0, 1)
    return row


def select(rows, fronts=2, names=None):
    """Candidate configs: the baseline plus the first `fronts` Pareto layers of
    (area, layer loss) among configs that do not overflow; or explicit names."""
    if names:
        keep = set(names) | {"baseline"}
        return [r for r in rows if r["name"] in keep]
    pool = [r for r in rows if r.get("ovf", 0) <= report.OVF_LIMIT]
    keep = {"baseline"}
    for _ in range(fronts):
        f = report.front(pool, "area_um2")
        keep |= {r["name"] for r in f}
        pool = [r for r in pool if r["name"] not in keep]
    return [r for r in rows if r["name"] in keep]


def cfg_of(r):
    return config.Cfg(*(int(r.get(k, 0)) for k in ("IN_W", "MUL", "TRUNC", "ACC_W", "SAT", "PSHIFT", "ROUND", "B_W")))


def run(run_dir, spec, args, fronts=2, names=None, jobs=1, append=False, log=print):
    prev = report.load_rows(os.path.join(run_dir, "results.csv"))
    chosen = select(prev, fronts, names)
    old, old_meta = [], None
    tr, tm = os.path.join(run_dir, "task_results.csv"), os.path.join(run_dir, "task_meta.json")
    if append and os.path.isfile(tr) and os.path.isfile(tm):
        old_meta = fsutil.read_json(tm)
        old = fsutil.read_csv(tr)
        done = {r["name"] for r in old if not r.get("task_error")}
        chosen = [r for r in chosen if r["name"] not in done]
        log(f"append mode: {len(done)} configs already done, {len(chosen)} to run")
    cfgs = sorted((cfg_of(r) for r in chosen), key=lambda c: not c.is_baseline)
    log(f"{len(cfgs)} configs for the task check")
    task = tasks.load_task(spec, args)
    if old_meta:
        exact = old_meta["exact"]
        log(f"exact int8 baseline reused from the earlier run: {exact['score']:.3f}")
    else:
        log("exact int8 baseline ...")
        t0 = time.time()
        exact = task.run(exact_matmul)
        log(f"  {task.score_label} = {exact['score']:.3f}   ({time.time() - t0:.0f}s)   " +
            "  ".join(f"{k}={v}" for k, v in exact.items() if k != "score"))
    meta = dict(task=task.name, score_label=task.score_label, budgets=list(task.budgets), exact=exact)
    del task
    if jobs <= 1:
        _init(spec, args)
        it = map(_run, cfgs)
    else:
        ex = ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(spec, args))
        it = ex.map(_run, cfgs)
    rows = []
    for i, r in enumerate(it, 1):
        rows.append(r)
        write(run_dir, meta, _merge(prev, old, rows, exact))        # progress survives an interrupted run
        if r["task_error"]:
            log(f"[{i}/{len(cfgs)}] {r['name']:26} ERROR {r['task_error']}")
        else:
            log(f"[{i}/{len(cfgs)}] {r['name']:26} {meta['score_label']} {r['task_score']:7.3f}  ({r['task_seconds']}s)")
    if jobs > 1:
        ex.shutdown()
    return meta, _merge(prev, old, rows, exact)


def _merge(prev, old, rows, exact):
    """Earlier task rows (read back from csv) plus new ones, each joined to its sweep row."""
    by = {r["name"]: r for r in prev}
    new_names = {x["name"] for x in rows}
    out = []
    for r in old:
        if r.get("task_error") or r["name"] in new_names:
            continue
        r = dict(r)
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        out.append(r)
    for r in rows:
        m = dict(by[r["name"]])
        m.update(r)
        if not r["task_error"]:
            m["task_delta"] = r["task_score"] - exact["score"]
        out.append(m)
    return out


def task_label(spec):
    return "score"


def write(run_dir, meta, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(run_dir, "task_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    fsutil.write_json(os.path.join(run_dir, "task_meta.json"), meta)
