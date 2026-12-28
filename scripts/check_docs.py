#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit the documentation against the result files. Standard library only.

    python scripts/check_docs.py            # exit status 1 if anything fails

1. Numbers: for each listed claim, the area, power and score of a config are recomputed from the CSVs
   in docs/ and must all appear on ONE line of the named document (a table row), in the formats the
   documents use (rounded to 0 or 1 decimals; the sign is normalised).
2. Links: every relative link and image in the Markdown files, and every link to this repository's
   github.com/.../blob/main or raw.githubusercontent.com/.../main URLs, must point at a file that exists.
3. Structure: package version agrees in pyproject.toml and macdse/__init__.py; every case study is linked
   from docs/summary.md; files named in backticks (*.csv, *.png) exist.
"""
import csv, glob, math, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOCS = os.path.join(ROOT, "docs")

# (document, task csv files, power csv files, [(config name, check area, check power, check score)...])
CLAIMS = [
    ("case-mnist-cnn.md", ["mnist_cnn_task_results.csv"], ["mnist_cnn_power.csv"], [
        "i6 T0 p2 a20 wrap rnd", "i5 T0 p4 a18 wrap rnd", "i4 T0 p4 a18 wrap rnd", "i7 T0 p2 a20 wrap", "i8 T2 p4 a18 wrap rnd"]),
    ("case-booth.md", ["booth_mnist_task_results.csv"], ["booth_mnist_power.csv"], [
        "i8 T0 p0 a22 wrap", "i8 T0 p0 a22 wrap bth", "i6 T0 p0 a22 wrap rnd", "i5 T0 p0 a22 wrap rnd", "i4 T0 p0 a22 wrap rnd",
        "i7 T2 p0 a22 wrap bth", "i6 T1 p0 a22 wrap bth", "i5 T1 p0 a22 wrap bth", "i4 T0 p0 a22 wrap rnd bth"]),
    ("case-booth.md", ["booth_asym_mnist_task_results.csv"], ["booth_asym_mnist_power.csv"], [
        "i6x5 T0 p0 a22 wrap rnd", "i6x5 T0 p0 a22 wrap rnd ex", "i5x4 T0 p0 a22 wrap rnd", "i5x4 T0 p0 a22 wrap rnd ex",
        "i5x8 T2 p0 a22 wrap rnd bth", "i6x5 T1 p0 a22 wrap bth", "i5x7 T2 p0 a22 wrap bth"]),
    ("case-booth.md", ["booth_whisper_task_results.csv"], ["booth_whisper_power.csv"], [
        "i6x4 T0 p0 a22 wrap rnd", "i6x4 T0 p0 a22 wrap rnd bth", "i6x8 T2 p0 a22 wrap rnd bth", "i7x8 T2 p0 a22 wrap rnd bth",
        "i8 T2 p0 a22 wrap bth", "i8 T1 p0 a22 wrap bth", "i8 T0 p0 a22 wrap bth", "i6x3 T0 p0 a22 wrap rnd bth", "i6x5 T1 p0 a22 wrap bth"]),
    ("case-cifar10.md", ["cifar_cnn_task_results.csv"], ["cifar_cnn_power.csv"], [
        "i8 T0 p0 a22 wrap bth", "i6x8 T0 p0 a22 wrap rnd ex", "i6x8 T0 p0 a22 wrap rnd", "i6x8 T0 p0 a22 wrap rnd bth",
        "i5x8 T0 p0 a22 wrap rnd ex", "i6x5 T0 p0 a22 wrap rnd", "i7x4 T0 p0 a22 wrap rnd bth", "i6x4 T0 p0 a22 wrap rnd",
        "i6x4 T0 p0 a22 wrap rnd bth", "i5x4 T0 p0 a22 wrap rnd", "i5x8 T2 p0 a22 wrap rnd bth"]),
    ("case-gpt2.md", ["gpt2_task_results.csv"], ["gpt2_power.csv"], [
        "i8 T0 p0 a22 wrap bth", "i8 T0 p0 a22 wrap", "i8 T0 p0 a22 wrap ex", "i8x7 T0 p0 a22 wrap rnd bth", "i8x6 T0 p0 a22 wrap rnd bth",
        "i8x6 T0 p0 a22 wrap rnd ex", "i8x5 T0 p0 a22 wrap rnd bth", "i8x4 T0 p0 a22 wrap rnd bth", "i7x8 T0 p0 a22 wrap rnd ex"]),
    ("case-wav2vec2.md", ["wav2vec2_task_results.csv"], ["wav2vec2_power.csv"], [
        "i8 T0 p0 a24 wrap", "i8 T0 p0 a24 wrap bth", "i6x8 T0 p0 a24 wrap rnd ex", "i6x8 T0 p0 a24 wrap rnd bth",
        "i7x8 T0 p0 a24 wrap rnd bth", "i7x8 T0 p0 a24 wrap bth", "i8x6 T0 p0 a24 wrap rnd bth"]),
    ("case-esm2.md", ["esm2_task_results.csv"], ["esm2_power.csv"], [
        "i8 T0 p0 a22 wrap bth", "i8x7 T0 p0 a22 wrap bth", "i8x6 T0 p0 a22 wrap rnd bth", "i8x6 T0 p0 a22 wrap rnd ex",
        "i8 T1 p0 a22 wrap bth", "i8x5 T0 p0 a22 wrap rnd bth", "i8x5 T0 p0 a22 wrap rnd ex", "i8x4 T0 p0 a22 wrap rnd bth",
        "i7x8 T0 p0 a22 wrap bth", "i7 T1 p0 a22 wrap bth"]),
]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def norm(s):
    return s.replace("\u2212", "-").replace("\u2013", "-")


def variants(v, signed=True, decimals=(0, 1), pct=True):
    """Strings a document might use for v (rounding either way at 0 decimals; explicit sign for positives)."""
    out = set()
    for d in decimals:
        if d == 0:
            cands = {round(v), math.floor(v), math.ceil(v)}
        else:
            cands = {round(v, d)}
        for c in cands:
            s = f"{c:+.{d}f}" if signed else f"{c:.{d}f}"
            if c == 0:
                out.update({f"{abs(c):.{d}f}", s})
            out.add(s + ("%" if pct else ""))
            if signed and c > 0:
                out.add(f"{c:.{d}f}" + ("%" if pct else ""))
    return out


def score_variants(v):
    """Strings for a task score: 3 or 2 decimals always; 1 decimal for scores of 10 or more; whole numbers from 100."""
    out = {f"{v:.3f}", f"{v:.2f}", f"{round(v, 3):g}", f"{round(v, 2):g}"}
    if v >= 10:
        out.add(f"{v:.1f}")
    if v >= 99.5:
        out.add(f"{v:.0f}")
    return out


def contains(line, s):
    """s occurs in line as a whole number (not inside a longer one)."""
    return re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d])", line) is not None


def check_numbers(errors):
    n_ok = 0
    for doc, tfiles, pfiles, names in CLAIMS:
        path = os.path.join(DOCS, doc)
        lines = [norm(l) for l in open(path).read().splitlines()]
        trows, base_area = {}, None
        for fn in tfiles:
            rows = read(os.path.join(DOCS, fn))
            b = next(num(r["area_um2"]) for r in rows if r["name"] == "baseline")
            for r in rows:
                trows[r["name"]] = (100 * (num(r["area_um2"]) / b - 1), num(r.get("task_score")))
        prows = {}
        for fn in pfiles:
            rows = read(os.path.join(DOCS, fn))
            bp = next(num(r["p_total_uW"]) for r in rows if r["name"] == "baseline")
            for r in rows:
                prows[r["name"]] = 100 * (num(r["p_total_uW"]) / bp - 1)
        for name in names:
            if name not in trows or name not in prows:
                errors.append(f"[numbers] {doc}: config '{name}' missing from the CSVs")
                continue
            area, score = trows[name]
            pw = prows[name]
            a_v, p_v, s_v = variants(area), variants(pw), score_variants(score)
            hit = [l for l in lines if any(contains(l, a) for a in a_v) and any(contains(l, p) for p in p_v) and any(contains(l, s) for s in s_v)]
            if hit:
                n_ok += 1
            else:
                errors.append(f"[numbers] {doc}: no line has area {area:+.1f}%, power {pw:+.1f}% and score {score:.3f} for '{name}'")
    return n_ok


LINK = re.compile(r"(!?)\[([^\]]*(?:\[[^\]]*\][^\]]*)*)\]\(([^)\s]+)\)")
ABS = re.compile(r"^https://(?:github\.com/Prathik28/macdse/blob/main|raw\.githubusercontent\.com/Prathik28/macdse/main)/(.+)$")


def check_links(errors):
    files = [os.path.join(ROOT, f) for f in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "THIRD_PARTY.md", "SECURITY.md") if os.path.exists(os.path.join(ROOT, f))]
    files += sorted(glob.glob(os.path.join(DOCS, "*.md")))
    n = 0
    for f in files:
        text = open(f).read()
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in LINK.finditer(text):
            url = m.group(3).split("#")[0]
            if not url:
                continue
            if url.startswith(("http://", "https://", "mailto:")):
                a = ABS.match(url)
                if not a:
                    continue
                target = os.path.join(ROOT, a.group(1))
            else:
                target = os.path.normpath(os.path.join(os.path.dirname(f), url))
            n += 1
            if not os.path.exists(target):
                errors.append(f"[links] {os.path.relpath(f, ROOT)}: '{m.group(3)}' does not exist")
        for m in re.finditer(r"`([\w./-]+\.(?:csv|png))`", text):
            nm = m.group(1)
            if f.startswith(DOCS) and not any(os.path.exists(os.path.join(d, os.path.basename(nm))) for d in (DOCS, os.path.join(DOCS, "img"), ROOT)) \
                    and "/" not in nm and nm not in ("results.csv", "task_results.csv", "pareto.png", "task_pareto.png"):
                errors.append(f"[files] {os.path.relpath(f, ROOT)}: `{nm}` is not in docs/")
    return n


def check_structure(errors):
    ver = lambda p, pat: (re.search(pat, open(os.path.join(ROOT, p)).read(), re.M) or [None, None])[1]
    v1, v2 = ver("pyproject.toml", r'^version = "([^"]+)"'), ver("macdse/__init__.py", r'__version__ = "([^"]+)"')
    if v1 != v2:
        errors.append(f"[version] pyproject.toml says {v1} but macdse/__init__.py says {v2}")
    cl = open(os.path.join(ROOT, "CHANGELOG.md")).read()
    if f"## {v1} (" not in cl and "## Unreleased" not in cl:
        errors.append(f"[version] CHANGELOG.md has no entry for {v1} and no Unreleased section")
    summary = open(os.path.join(DOCS, "summary.md")).read()
    for cs in sorted(glob.glob(os.path.join(DOCS, "case-*.md"))):
        if os.path.basename(cs) not in summary:
            errors.append(f"[structure] docs/summary.md does not link {os.path.basename(cs)}")


def main():
    errors = []
    n_ok = check_numbers(errors)
    n_links = check_links(errors)
    check_structure(errors)
    total = sum(len(c[3]) for c in CLAIMS)
    print(f"numbers: {n_ok}/{total} table rows match the CSVs; links checked: {n_links}")
    for e in errors:
        print("FAIL", e)
    print("RESULT:", "PASS" if not errors else f"FAIL ({len(errors)} problem(s))")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
