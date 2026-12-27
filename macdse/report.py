# SPDX-License-Identifier: Apache-2.0
"""Pareto fronts, recommended picks, markdown report and plots."""
import os
from . import fsutil

OVF_LIMIT = 0.01  # configs overflowing on more than 1% of dot products are not recommended


def load_rows(path):
    rows = []
    for r in fsutil.read_csv(path):
        if r.get("error"):
            continue
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        rows.append(r)
    return rows


def front(rows, x, y="loss"):
    out, best = [], None
    for r in sorted(rows, key=lambda r: (r[x], r[y])):
        if best is None or r[y] < best - 1e-9:
            out.append(r); best = r[y]
    return out


def picks(rows, cost, budgets):
    ok = [r for r in rows if r.get("ovf", 0) <= OVF_LIMIT]
    res = []
    for b in budgets:
        cand = [r for r in ok if r["loss"] <= b]
        res.append((b, min(cand, key=lambda r: r[cost]) if cand else None))
    return res


def markdown(rows, meta, path):
    base = next(r for r in rows if r["name"] == "baseline")
    has_p = all("p_total_uW" in r for r in rows)
    cost = "p_total_uW" if has_p else "area_um2"
    pct = lambda r, k: 100 * (r[k] / base[k] - 1)
    L = [f"# macdse report: {meta['workload']}", "",
         f"- Library: `{meta['liberty']}`  |  clock for power: {meta['clock_mhz']} MHz" if has_p else f"- Library: `{meta['liberty']}`",
         f"- Loss = {meta['loss_label']}. Configs: {len(rows)}. Generated with macdse {meta['version']} on {meta['date']}.",
         *([f"- Note: {meta['note']}"] if meta.get("note") else []),
         *([f"- The largest exact dot product in this workload needs {meta['acc_bits']} signed accumulator bits. Narrower accumulators overflow somewhere: "
            f"wrapping then fails badly, saturating degrades gracefully."] if meta.get("acc_bits") else []),
         *([f"- **Warning: the baseline's 20-bit accumulator is narrower than this workload needs ({meta['acc_bits']} bits), so the baseline itself overflows; "
            f"compare against a config that does not."] if (meta.get("acc_bits") or 0) > 20 else []),
         f"- Baseline (exact int8 multiplier, 20-bit wrapping accumulator): {base['area_um2']:.0f} µm²"
         + (f", {base['p_total_uW']:.1f} µW" if has_p else "") + ".", "",
         f"## Best config within each loss budget (minimising {'power' if has_p else 'area'})", "",
         "| Loss budget | Config | Area | " + ("Power | " if has_p else "") + "Loss |",
         "|---|---|---|" + ("---|" if has_p else "") + "---|"]
    for b, r in picks(rows, cost, meta["budgets"]):
        if r is None:
            L.append(f"| ≤ {b} | none | | " + ("| " if has_p else "") + "|")
        else:
            L.append(f"| ≤ {b} | `{r['name']}` | {pct(r, 'area_um2'):+.1f}% | " +
                     (f"{pct(r, 'p_total_uW'):+.1f}% | " if has_p else "") + f"{r['loss']:.3f} |")
    L += ["", f"## Pareto front (area vs loss)", "", "| Config | Area (µm²) | " + ("Power (µW) | " if has_p else "") + "Loss |",
          "|---|---|" + ("---|" if has_p else "") + "---|"]
    for r in front([r for r in rows if r.get("ovf", 0) <= OVF_LIMIT], "area_um2"):
        L.append(f"| `{r['name']}` | {r['area_um2']:.0f} | " + (f"{r['p_total_uW']:.1f} | " if has_p else "") + f"{r['loss']:.3f} |")
    bad = [r["name"] for r in rows if r.get("rtl_mismatch", 0) or r.get("gl_mismatch", 0)]
    L += ["", "## Checks", "",
          f"- RTL vs model mismatches: {'none' if not any(r.get('rtl_mismatch', 0) for r in rows) else 'FOUND in ' + ', '.join(bad)}",
          (f"- Gate-level netlist vs model mismatches: {'none' if not any(r.get('gl_mismatch', 0) for r in rows) else 'FOUND'}" if has_p else "- Gate-level power not run (use --power)."),
          "", "## Limits", "",
          "- Area is yosys + abc, not post-route. Power is from zero-delay gate-level simulation: no glitch power, no wire capacitance.",
          "- One PE, not a full array; fixed overhead (SPI, control, clock tree) is not included.",
          "- Loss is measured on the supplied workload only; re-run on your own tensors before relying on a pick.", ""]
    fsutil.write_text(path, "\n".join(L))


def plot(rows, meta, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        return False
    BLUE, ORANGE, AQUA, INK, MUTED, GRID, DOT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#c9c9c9"
    base = next(r for r in rows if r["name"] == "baseline")
    has_p = all("p_total_uW" in r for r in rows)
    panels = [("area_um2", "PE area (µm²)")] + ([("p_total_uW", f"PE power at {meta['clock_mhz']:g} MHz (µW)")] if has_p else [])
    cap = max(meta["budgets"]) * 5
    inside = [r["loss"] for r in rows if r["loss"] <= cap]
    top = min(cap, max(1.25 * max(inside), 1.5 * max(meta["budgets"])))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(panels), figsize=(max(9.5, 6.8 * len(panels)), 5.6), squeeze=False)
    cost = "p_total_uW" if has_p else "area_um2"
    chosen, seen = [], set()
    for _, r in picks(rows, cost, meta["budgets"]):
        if r and r["name"] not in seen:
            seen.add(r["name"]); chosen.append(r)
    for ax, (k, lab) in zip(axes[0], panels):
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        vis = [r for r in rows if -0.05 * top <= r["loss"] <= top]
        bad = [r for r in vis if r.get("ovf", 0) > OVF_LIMIT]
        ax.scatter([r[k] for r in bad], [r["loss"] for r in bad], s=14, color=DOT, zorder=2)
        for grp, col in ((lambda w: w >= 8, BLUE), (lambda w: w == 7, ORANGE), (lambda w: w <= 6, AQUA)):
            pts = [r for r in vis if r.get("ovf", 0) <= OVF_LIMIT and grp(min(r["IN_W"], r.get("B_W", r["IN_W"])))]
            ax.scatter([r[k] for r in pts], [r["loss"] for r in pts], s=24, color=col, edgecolors="white", linewidths=0.6, zorder=3)
        f = front([r for r in rows if r.get("ovf", 0) <= OVF_LIMIT and r["loss"] <= top], k)
        ax.step([r[k] for r in f], [r["loss"] for r in f], where="post", color=INK, lw=1.4, zorder=4)
        ax.scatter([base[k]], [base["loss"]], marker="*", s=130, color=INK, zorder=6)
        ax.annotate("baseline", (base[k], base["loss"]), xytext=(8, -16), textcoords="offset points", ha="left", fontsize=9, color=INK)
        for i, r in enumerate(chosen):
            ax.scatter([r[k]], [r["loss"]], s=70, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=7)
            ax.annotate(r["name"], (r[k], r["loss"]), xytext=(8, 10 + 14 * (i % 3)) if r["name"] != "baseline" else (8, -16), textcoords="offset points", fontsize=8, color=INK, zorder=8)
        ax.set_ylim(-0.05 * top, top)
        ax.set_xlabel(lab); ax.set_ylabel(meta["loss_label"])
        off = len([r for r in rows if r["loss"] > top])
        if off:
            ax.text(0, -0.17, f"{off} configs above {top:.3g} are off-scale", transform=ax.transAxes, fontsize=8, color=MUTED)
    h = [Line2D([], [], marker="o", color="w", markerfacecolor=BLUE, markersize=7, label="narrower operand 8-bit"),
         Line2D([], [], marker="o", color="w", markerfacecolor=ORANGE, markersize=7, label="narrower operand 7-bit"),
         Line2D([], [], marker="o", color="w", markerfacecolor=AQUA, markersize=7, label="narrower operand ≤ 6-bit"),
         Line2D([], [], marker="o", color="w", markerfacecolor=DOT, markersize=6, label="accumulator overflows"),
         Line2D([], [], color=INK, lw=1.4, label="Pareto front"),
         Line2D([], [], marker="o", color="w", markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5, markersize=8, label="best within budget")]
    fig.legend(handles=h, loc="lower center", ncol=3 if len(panels) == 1 else 6, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(f"macdse: {meta['workload']}", x=0.04, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.13 if len(panels) == 1 else 0.08, 1, 0.95))
    fig.savefig(path, dpi=160)
    return True


def build(outdir):
    meta = fsutil.read_json(os.path.join(outdir, "meta.json"))
    rows = load_rows(os.path.join(outdir, "results.csv"))
    markdown(rows, meta, os.path.join(outdir, "report.md"))
    ok = plot(rows, meta, os.path.join(outdir, "pareto.png"))
    return ok
