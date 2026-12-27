# SPDX-License-Identifier: Apache-2.0
"""macdse command line."""
import argparse, datetime, json, os, sys
from . import __version__, config, tools, sweep, report, workloads, tasks, taskeval, taskreport, fsutil


def _ints(s):
    return tuple(int(x) for x in s.split(",") if x != "")


def cmd_check(a):
    ok = True
    for n, (p, v) in tools.versions().items():
        need = "(needed for --power)" if n == "sta" else ""
        print(f"{n:9} {p or 'NOT FOUND':50} {v or ''} {need}")
        ok &= bool(p) or n == "sta"
    return 0 if ok else 1


def _refine_configs(prev_dir):
    """Configs worth a power run: the baseline, the area/loss Pareto front and the best
    config of each loss budget from an earlier (cheap) sweep."""
    meta = fsutil.read_json(os.path.join(prev_dir, "meta.json"))
    rows = report.load_rows(os.path.join(prev_dir, "results.csv"))
    ok = [r for r in rows if r.get("ovf", 0) <= report.OVF_LIMIT]
    keep = {r["name"] for r in report.front(ok, "area_um2")}
    keep |= {r["name"] for _, r in report.picks(rows, "area_um2", meta["budgets"]) if r}
    keep.add("baseline")
    out = []
    for r in rows:
        if r["name"] in keep:
            out.append(config.Cfg(*(int(r.get(k, 0)) for k in ("IN_W", "MUL", "TRUNC", "ACC_W", "SAT", "PSHIFT", "ROUND", "B_W"))))
    return sorted(out, key=lambda c: not c.is_baseline)


def cmd_sweep(a):
    if not os.path.isfile(a.liberty):
        sys.exit(f"liberty file not found: {a.liberty}")
    for n in ("yosys", "iverilog", "vvp"):
        tools.need(n, getattr(a, n, None))
    if a.power:
        tools.need("sta", a.sta)
    grid = dict(config.PRESETS[a.preset])
    for k, flag in (("in_w", a.in_w), ("trunc", a.trunc), ("pshift", a.pshift), ("acc_w", a.acc_w), ("sat", a.sat), ("mul", a.mul), ("rnd", a.round), ("b_w", a.b_w)):
        if flag:
            grid[k] = _ints(flag)
    cfgs = config.grid(**grid)
    if a.refine:
        cfgs = _refine_configs(a.refine)
    if a.only:
        cfgs = [config.Cfg.from_name(n) for n in a.only.split(",")]
        if not any(c.is_baseline for c in cfgs):
            cfgs.insert(0, config.BASELINE)
    print(f"{len(cfgs)} configs; loading workload '{a.workload}'", flush=True)
    wl = workloads.load(a.workload, seeds=a.seeds)
    os.makedirs(a.out, exist_ok=True)
    ctx = dict(workload=wl, liberty=os.path.abspath(a.liberty), yosys=a.yosys, iverilog=a.iverilog, vvp=a.vvp, sta=a.sta,
               rtl_vectors=a.rtl_vectors, power=a.power, cell_models=a.cell_models, clock_mhz=a.clock_mhz,
               stream=wl.stream(a.max_cycles) if a.power else None, debug=a.debug)
    rows = sweep.run(cfgs, ctx, jobs=a.jobs)
    sweep.write_csv(rows, os.path.join(a.out, "results.csv"))
    meta = dict(workload=getattr(wl, "name", a.workload), note=getattr(wl, "note", ""), acc_bits=getattr(wl, "acc_bits", None), loss_label=wl.loss_label, budgets=wl.budgets, version=__version__,
                liberty=os.path.basename(a.liberty), clock_mhz=a.clock_mhz, date=datetime.date.today().isoformat(),
                tools={k: v[1] for k, v in tools.versions().items()}, power=a.power)
    fsutil.write_json(os.path.join(a.out, "meta.json"), meta)
    failed = [r for r in rows if r["error"]]
    if len(failed) == len(rows):
        sys.exit("every config failed; first error:\n" + failed[0]["error"])
    plotted = report.build(a.out)
    print(f"\nwrote {a.out}/results.csv, report.md" + (", pareto.png" if plotted else " (matplotlib missing: no plot)"))
    if failed:
        print(f"{len(failed)} config(s) failed; see the 'error' column")
    print(fsutil.read_text(os.path.join(a.out, "report.md")).split("## Pareto")[0])


def cmd_report(a):
    plotted = True
    if os.path.isfile(os.path.join(a.dir, "results.csv")) and os.path.isfile(os.path.join(a.dir, "meta.json")):
        plotted = report.build(a.dir)
    if os.path.isfile(os.path.join(a.dir, "task_results.csv")):
        plotted = taskreport.build(a.dir) and plotted
    print(f"rebuilt report in {a.dir}" + ("" if plotted else " (matplotlib missing: no plot)"))


def cmd_eval_task(a):
    names = a.names.split(",") if a.names else None
    meta, rows = taskeval.run(a.run_dir, a.task, a.task_arg, fronts=a.fronts, names=names, jobs=a.jobs, append=a.append,
                              log=lambda *x: print(*x, flush=True))
    taskeval.write(a.run_dir, meta, rows)
    plotted = taskreport.build(a.run_dir)
    print(f"\nwrote {a.run_dir}/task_results.csv, task_report.md" + (", task_pareto.png" if plotted else ""))
    print(fsutil.read_text(os.path.join(a.run_dir, "task_report.md")).split("## All configs")[0])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="macdse", description="Arithmetic design-space exploration for MAC/PE datapaths.")
    ap.add_argument("--version", action="version", version=__version__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check-tools", help="show which external tools were found").set_defaults(f=cmd_check)
    s = sp.add_parser("sweep", help="run a sweep and write results.csv, report.md, pareto.png")
    s.add_argument("--workload", default="digits", help="'digits' or path to an .npz with int8 arrays A [N,K] and B [K,M]")
    s.add_argument("--liberty", required=True, help="standard-cell liberty (.lib) file")
    s.add_argument("--out", default="macdse_out")
    s.add_argument("--preset", choices=list(config.PRESETS), default="default")
    for k in ("in-w", "b-w", "trunc", "pshift", "acc-w", "sat", "mul", "round"):
        s.add_argument(f"--{k}", help=("widths of operand b, 0 = same as --in-w (operand a)" if k == "b-w" else f"comma list overriding the preset ({k})"))
    s.add_argument("--refine", metavar="DIR", help="re-run only the front and per-budget picks of an earlier sweep in DIR (use with --power)")
    s.add_argument("--only", help="comma list of config names (as printed in reports) to run instead of a grid")
    s.add_argument("--power", action="store_true", help="gate-level simulation + OpenSTA power (needs sta)")
    s.add_argument("--cell-models", help="Verilog cell models (default: generated from the liberty)")
    s.add_argument("--clock-mhz", type=float, default=20.0)
    s.add_argument("--max-cycles", type=int, default=14000, help="length of the operand stream for power")
    s.add_argument("--rtl-vectors", type=int, default=1000, help="random vectors for the RTL-vs-model check (0 = skip)")
    s.add_argument("--seeds", type=int, default=3, help="digits: number of trained networks to average")
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    for t in ("yosys", "iverilog", "vvp", "sta"):
        s.add_argument(f"--{t}", help=f"path to {t}")
    s.add_argument("--debug", action="store_true")
    s.set_defaults(f=cmd_sweep)
    e = sp.add_parser("eval-task", help="run a task-level check (for example word error rate) on the best configs of a finished sweep")
    e.add_argument("run_dir", help="a sweep output directory (needs results.csv and meta.json)")
    e.add_argument("--task", required=True, help="path/to/file.py:ClassName (see macdse/tasks.py)")
    e.add_argument("--task-arg", action="append", default=[], metavar="KEY=VALUE", help="constructor argument for the task (repeatable)")
    e.add_argument("--fronts", type=int, default=2, help="how many Pareto layers of (area, layer loss) to evaluate")
    e.add_argument("--names", help="comma list of config names to evaluate instead of the fronts")
    e.add_argument("--append", action="store_true", help="keep results already in task_results.csv and only run the missing configs")
    e.add_argument("--jobs", type=int, default=1, help="parallel processes (each loads the task, mind memory)")
    e.set_defaults(f=cmd_eval_task)
    r = sp.add_parser("report", help="rebuild report.md and pareto.png from a finished sweep directory")
    r.add_argument("dir")
    r.set_defaults(f=cmd_report)
    a = ap.parse_args(argv)
    try:
        return a.f(a) or 0
    except (tools.ToolError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    sys.exit(main())
