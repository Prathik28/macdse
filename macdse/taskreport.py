# SPDX-License-Identifier: Apache-2.0
"""Report for eval-task: task-level picks, layer-loss-vs-task proxy check, plot."""
import os
from . import fsutil, report

OVF = report.OVF_LIMIT


def _rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = _rank(x), _rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def load(run_dir):
    meta = fsutil.read_json(os.path.join(run_dir, "task_meta.json"))
    rows = []
    for r in fsutil.read_csv(os.path.join(run_dir, "task_results.csv")):
        if r.get("task_error"):
            continue
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        rows.append(r)
    return meta, rows


def _safe(r):
    """No output of the whole task left the accumulator range (when the task run measured it),
    otherwise fall back to the sweep's own overflow flag."""
    if "task_ovf_frac" in r and isinstance(r["task_ovf_frac"], float):
        return r["task_ovf_frac"] == 0
    return r.get("ovf", 0) <= OVF


def markdown(meta, rows, run_dir):
    base = next(r for r in rows if r["name"] == "baseline")
    unit = meta["score_label"]
    pct = lambda r, k: 100 * (r[k] / base[k] - 1)
    has_p = all("p_total_uW" in r and isinstance(r["p_total_uW"], float) for r in rows)
    ok = [r for r in rows if _safe(r)]
    L = [f"# macdse task-level report: {meta['task']}", "",
         f"- Score: {unit} (lower is better). Exact int8 baseline: **{meta['exact']['score']:.3f}**"
         + "".join(f"; {k} {v}" for k, v in meta["exact"].items() if k != "score") + ".",
         *([f"- The task sample has {int(meta['exact']['words'])} words: one word error is {100 / meta['exact']['words']:.2f} points, so differences of one or two words are noise."]
           if meta["exact"].get("words") else []),
         *([f"- **Warning: the baseline config overflows on {100 * base['task_ovf_frac']:.2g}% of outputs in this task** (its 20-bit accumulator is too narrow), "
            f"so it is not an exact reference; the score above is from exact int8 products."]
           if isinstance(base.get("task_ovf_frac"), float) and base["task_ovf_frac"] > 0 else []),
         f"- {len(rows)} configs were run through the whole task with the PE emulator (see macdse/emulate.py for what is exact and what is approximate).",
         "", f"## Best config within each score budget (increase over the exact int8 baseline, in {unit} points)", "",
         "| Budget | Config | Area | " + ("Power | " if has_p else "") + "Layer loss | Score | Increase |",
         "|---|---|---|" + ("---|" if has_p else "") + "---|---|---|"]
    for b in meta["budgets"]:
        cand = [r for r in ok if r["task_delta"] <= b]
        if not cand:
            L.append(f"| ≤ {b} | none | | " + ("| " if has_p else "") + "| | |")
            continue
        r = min(cand, key=lambda r: r["area_um2"])
        L.append(f"| ≤ {b} | `{r['name']}` | {pct(r, 'area_um2'):+.1f}% | " + (f"{pct(r, 'p_total_uW'):+.1f}% | " if has_p else "") +
                 f"{r['loss']:.2f} | {r['task_score']:.3f} | {r['task_delta']:+.3f} |")
    xs = [r["loss"] for r in ok]; ys = [r["task_delta"] for r in ok]
    rho = spearman(xs, ys)
    L += ["", "## Is the cheap layer-level loss a good proxy?", "",
          (f"Rank correlation between layer-level loss and task-level increase over the {len(ok)} non-overflowing configs: **{rho:.2f}**. "
           + ("The layer-level sweep ranks configs well; the cheap sweep can be trusted to choose candidates." if rho > 0.8 else
              "The proxy is only moderate: evaluate more candidates at the task level." if rho > 0.5 else
              "The proxy is weak for this task: do not choose configs from layer loss alone.")) if rho is not None else "Too few configs to say.",
          "", "## All configs run", "",
          "Overflow = share of all matmul outputs in the task whose sum left the accumulator range (blank if not measured).", "",
          "| Config | Area | Layer loss | Score | Increase | Overflow |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["area_um2"]):
        L.append(f"| `{r['name']}` | {pct(r, 'area_um2'):+.1f}% | {r['loss']:.2f} | {r['task_score']:.3f} | {r['task_delta']:+.3f} | "
                 + ((f"{100 * r['task_ovf_frac']:.2g}% |") if isinstance(r.get("task_ovf_frac"), float) else ("sample: yes |" if r.get("ovf", 0) > OVF else "|")))
    L += ["", "## Limits", "",
          "- The emulator is exact for operand width, truncation, rounding and wrapping accumulators, statistical for the product shift, and approximate where a saturating accumulator saturates (see `macdse/emulate.py`).",
          "- Only the matmuls the task routes through `matmul` use the PE arithmetic; everything else stays in float.",
          "- The score comes from the task's own data sample; a small sample means small differences are noise.", ""]
    fsutil.write_text(os.path.join(run_dir, "task_report.md"), "\n".join(L))


def plot(meta, rows, run_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    BLUE, ORANGE, AQUA, INK, MUTED, GRID, DOT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#c9c9c9"
    base = next(r for r in rows if r["name"] == "baseline")
    top = max(meta["budgets"]) * 8
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    vis = [r for r in rows if -0.05 * top <= r["task_delta"] <= top]
    bad = [r for r in vis if not _safe(r)]
    ax.scatter([r["area_um2"] for r in bad], [r["task_delta"] for r in bad], s=22, color=DOT, zorder=2)
    for grp, col, lab in ((lambda w: w >= 8, BLUE, "narrower operand 8-bit"), (lambda w: w == 7, ORANGE, "narrower operand 7-bit"), (lambda w: w <= 6, AQUA, "narrower operand ≤ 6-bit")):
        pts = [r for r in vis if _safe(r) and grp(min(r["IN_W"], r.get("B_W", r["IN_W"])))]
        ax.scatter([r["area_um2"] for r in pts], [r["task_delta"] for r in pts], s=34, color=col, edgecolors="white", linewidths=0.7, zorder=3, label=lab)
    ok = [r for r in rows if _safe(r) and r["task_delta"] <= top]
    f = report.front(ok, "area_um2", "task_delta")
    ax.step([r["area_um2"] for r in f], [r["task_delta"] for r in f], where="post", color=INK, lw=1.4, zorder=4, label="Pareto front")
    ax.scatter([base["area_um2"]], [0], marker="*", s=140, color=INK, zorder=6)
    ax.annotate("baseline", (base["area_um2"], 0), xytext=(8, -16), textcoords="offset points", fontsize=9, color=INK)
    seen = set()
    for i, b in enumerate(meta["budgets"]):
        cand = [r for r in rows if _safe(r) and r["task_delta"] <= b]
        if cand:
            r = min(cand, key=lambda r: r["area_um2"])
            if r["name"] not in seen:
                seen.add(r["name"])
                ax.scatter([r["area_um2"]], [r["task_delta"]], s=90, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=7)
                ax.annotate(r["name"], (r["area_um2"], r["task_delta"]), xytext=(9, 10 + 14 * (len(seen) % 3)), textcoords="offset points", fontsize=8, color=INK)
    ax.set_ylim(-0.05 * top, top)
    ax.set_xlabel("PE area (µm²)"); ax.set_ylabel(f"increase in {meta['score_label']} over exact int8")
    off = len([r for r in rows if r["task_delta"] > top])
    if off:
        ax.text(0, -0.17, f"{off} configs above {top:.3g} are off-scale", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    ax.set_title(f"macdse task-level: {meta['task']}", loc="left", color=INK, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "task_pareto.png"), dpi=160)
    return True


def build(run_dir):
    meta, rows = load(run_dir)
    markdown(meta, rows, run_dir)
    return plot(meta, rows, run_dir)
