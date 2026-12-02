#!/usr/bin/env python3
"""Generate docs/figures/evidence_matrix.svg and the counts block in
docs/status.md from docs/evidence/evidence.json.

    python docs/figures/make_figures.py          # write the outputs
    python docs/figures/make_figures.py --check  # exit 1 if they are out of date

Standard library only; the output depends only on the JSON, so it is
byte-for-byte reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "evidence.json"
SVG_OUT = ROOT / "docs" / "figures" / "evidence_matrix.svg"
STATUS_MD = ROOT / "docs" / "status.md"
BEGIN = "<!-- BEGIN GENERATED: counts (docs/figures/make_figures.py) -->"
END = "<!-- END GENERATED: counts -->"

# Layout (px)
W, LABEL_W, COL_W = 760, 172, 147
TOP, HEAD_H, ROW_H, LEGEND_H = 56, 40, 32, 44

STATES = {
    # state: (legend text, marker kind)
    "ci": ("Push CI", "filled"),
    "manual": ("Manual run", "half"),
    "none": ("Not run", "ring"),
}


def marker(kind: str, cx: float, cy: float) -> str:
    r = 6
    if kind == "filled":
        return f'<circle class="m-ci" cx="{cx}" cy="{cy}" r="{r}"/>'
    if kind == "half":
        return (
            f'<circle class="m-manual-ring" cx="{cx}" cy="{cy}" r="{r - 0.75}"/>'
            f'<path class="m-manual" d="M{cx} {cy - r}A{r} {r} 0 0 0 {cx} {cy + r}Z"/>'
        )
    return f'<circle class="m-none" cx="{cx}" cy="{cy}" r="{r - 0.75}"/>'


def render_svg(ev: dict) -> str:
    m = ev["matrix"]
    cols, rows = m["columns"], m["rows"]
    grid_top = TOP + HEAD_H
    h = grid_top + ROW_H * len(rows) + LEGEND_H
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        '<title id="t">moe-engine evidence matrix</title>',
        f'<desc id="d">What backs each component, as of {escape(ev["as_of"])}. '
        "Table version: docs/status.md.</desc>",
        "<style>",
        ".bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e1e0d9}"
        ".m-ci{fill:#0ca30c}.m-manual{fill:#c98a00}.m-manual-ring{fill:none;stroke:#c98a00;"
        "stroke-width:1.5}.m-none{fill:none;stroke:#8f8e87;stroke-width:1.5}",
        "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}"
        ".t2{fill:#c3c2b7}.grid{stroke:#2c2c2a}.m-manual{fill:#fab219}"
        ".m-manual-ring{stroke:#fab219}.m-none{stroke:#8f8e87}}",
        "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "</style>",
        f'<rect class="bg" width="{W}" height="{h}" rx="6"/>',
        '<text class="t1" x="16" y="26" font-size="16" font-weight="600">'
        "What backs each component</text>",
        f'<text class="t2" x="16" y="45" font-size="12">As of {escape(ev["as_of"])}. '
        "Push CI runs on every push to main. Source: docs/evidence/evidence.json</text>",
    ]
    for j, c in enumerate(cols):
        x = LABEL_W + j * COL_W + 10
        out.append(
            f'<text class="t2" x="{x}" y="{TOP + 26}" font-size="12" font-weight="600">'
            f"{escape(c)}</text>"
        )
    for i, row in enumerate(rows):
        y0 = grid_top + i * ROW_H
        cy = y0 + ROW_H / 2
        out.append(f'<line class="grid" x1="16" x2="{W - 16}" y1="{y0}" y2="{y0}"/>')
        out.append(
            f'<text class="t1" x="16" y="{cy + 4}" font-size="13">{escape(row["name"])}</text>'
        )
        for j, cell in enumerate(row["cells"]):
            state, label = cell[0], cell[1]
            sub = cell[2] if len(cell) > 2 else ""  # e.g. the commit it was verified on
            if state == "na":
                continue
            x = LABEL_W + j * COL_W + 10
            out.append(marker(STATES[state][1], x + 6, cy - (4 if sub else 0)))
            cls = "t2" if state == "none" else "t1"
            out.append(
                f'<text class="{cls}" x="{x + 18}" y="{cy + (0 if sub else 4)}" font-size="12">'
                f"{escape(label)}</text>"
            )
            if sub:
                out.append(
                    f'<text class="t2" x="{x + 18}" y="{cy + 12}" font-size="10">'
                    f"{escape(sub)}</text>"
                )
    y_end = grid_top + ROW_H * len(rows)
    out.append(f'<line class="grid" x1="16" x2="{W - 16}" y1="{y_end}" y2="{y_end}"/>')
    ly = y_end + 26
    x = 16
    for state in ("ci", "manual", "none"):
        text, kind = STATES[state]
        out.append(marker(kind, x + 6, ly - 4))
        out.append(f'<text class="t2" x="{x + 18}" y="{ly}" font-size="12">{text}</text>')
        x += 120
    out.append(f'<text class="t2" x="{x}" y="{ly}" font-size="12">Blank: not applicable</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


BENCH = ROOT / "moe-engine" / "benchmarks"
ROUTER_SVG = ROOT / "docs" / "figures" / "router_throughput.svg"
GPU_RESULTS = ROOT / "gpu_runs" / "results"
# (panel title, source file). A list of benchmark entries, or a gpu_runs result
# file whose step carries the benchmark output under "bench".
ROUTER_RUNS = [
    ("T4, Google Colab (June 2026)", BENCH / "gpu_results_t4.json"),
    ("T4, Modal (December 2026)", GPU_RESULTS / "t4_smoke-ab6616d.json"),
    ("A100-SXM4-80GB, Lightning AI (July 2026)", BENCH / "gpu_results_a100.json"),
    ("A100-SXM4-80GB, Modal (December 2026)", GPU_RESULTS / "a100_router-2e66221.json"),
    ("H100 80GB HBM3, Modal (December 2026)", GPU_RESULTS / "h100_router-9eb9d14.json"),
]


def _bench_entries(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return next(st["bench"] for st in data["result"]["steps"] if "bench" in st)


def _router_rows(path: Path) -> list:
    """(label, cpu, triton, eager or None) tokens/s per router_fwd shape."""
    cpu, tri, eager = {}, {}, {}
    for r in _bench_entries(path):
        key = (r["N"], r["H"], r["E"], r["K"])
        if r["name"] == "router_fwd":
            (tri if r["device"] == "cuda" else cpu)[key] = r["tokens_per_sec"]
        elif r["name"] == "router_fwd_torch" and r["device"] == "cuda":
            eager[key] = r["tokens_per_sec"]
    return [
        (f"N={k[0]}  H={k[1]}  E={k[2]}  K={k[3]}", cpu[k], tri[k], eager.get(k))
        for k in cpu
        if k in tri
    ]


def render_router_svg() -> str:
    import math

    lo, hi = 0.01, 50.0  # M tokens/s, log axis
    x0, x1 = 222, 560

    def xpos(v: float) -> float:
        return round(
            x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0), 1
        )

    panels = [(title, _router_rows(f)) for title, f in ROUTER_RUNS]
    row_h, panel_head = 30, 34
    top = 110
    h = top + sum(panel_head + row_h * len(rows) + 10 for _, rows in panels) + 104
    c_cpu, c_eager = W - 92, W - 16
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        '<title id="t">Router forward throughput: Triton, eager PyTorch and the CPU path</title>',
        '<desc id="d">Per input shape on a log axis: the CPU reference path, eager '
        "PyTorch fp32 on the GPU (where measured) and the Triton kernel. Sources are listed "
        "at the bottom; the table version is in RESULTS.md.</desc>",
        "<style>",
        ".bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e1e0d9}"
        ".link{stroke:#c3c2b7;stroke-width:2}.gpu{fill:#2a78d6}.cpu{fill:#eb6834}"
        ".eager{fill:#1baf7a}.ring{stroke:#fcfcfb;stroke-width:2}",
        "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}"
        ".t2{fill:#c3c2b7}.grid{stroke:#2c2c2a}.link{stroke:#383835}.gpu{fill:#3987e5}"
        ".cpu{fill:#d95926}.eager{fill:#199e70}.ring{stroke:#1a1a19}}",
        "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "</style>",
        f'<rect class="bg" width="{W}" height="{h}" rx="6"/>',
        '<text class="t1" x="16" y="26" font-size="16" font-weight="600">'
        "Router forward throughput on one GPU</text>",
        '<text class="t2" x="16" y="45" font-size="12">Million tokens/s, log scale. '
        "Ratios are Triton's throughput over the CPU reference path and over eager</text>",
        '<text class="t2" x="16" y="61" font-size="12">PyTorch fp32 on the same GPU. '
        "The June and July runs had no eager GPU baseline.</text>",
        '<circle class="cpu ring" cx="22" cy="86" r="5"/><text class="t2" x="32" y="90" '
        'font-size="12">CPU reference path</text>',
        '<rect class="eager ring" x="157" y="81" width="10" height="10"/>'
        '<text class="t2" x="172" y="90" font-size="12">Eager PyTorch, GPU</text>',
        '<circle class="gpu ring" cx="302" cy="86" r="5"/><text class="t2" x="312" y="90" '
        'font-size="12">Triton kernel, GPU</text>',
        f'<text class="t2" x="{c_cpu}" y="90" font-size="12" text-anchor="end">vs CPU</text>',
        f'<text class="t2" x="{c_eager}" y="90" font-size="12" text-anchor="end">vs eager</text>',
    ]
    y = top
    for title, rows in panels:
        out.append(
            f'<text class="t1" x="16" y="{y + 18}" font-size="13" font-weight="600">'
            f"{escape(title)}</text>"
        )
        y += panel_head
        for tick in (0.01, 0.1, 1, 10):
            tx = xpos(tick)
            out.append(
                f'<line class="grid" x1="{tx}" x2="{tx}" y1="{y - 4}" y2="{y + row_h * len(rows)}"/>'
            )
        for label, cpu, gpu, eager in rows:
            cy = y + row_h / 2
            c, g = xpos(cpu / 1e6), xpos(gpu / 1e6)
            xs = [c, g] + ([xpos(eager / 1e6)] if eager else [])
            out.append(f'<text class="t2" x="16" y="{cy + 4}" font-size="12">{label}</text>')
            out.append(f'<line class="link" x1="{min(xs)}" x2="{max(xs)}" y1="{cy}" y2="{cy}"/>')
            out.append(f'<circle class="cpu ring" cx="{c}" cy="{cy}" r="5"/>')
            if eager:
                e = xpos(eager / 1e6)
                out.append(
                    f'<rect class="eager ring" x="{e - 5}" y="{cy - 5}" width="10" height="10"/>'
                )
            out.append(f'<circle class="gpu ring" cx="{g}" cy="{cy}" r="5"/>')
            out.append(
                f'<text class="t1" x="{c_cpu}" y="{cy + 4}" font-size="12" '
                f'text-anchor="end">{gpu / cpu:.1f}×</text>'
            )
            ratio = f"{gpu / eager:.2f}×" if eager else "—"
            out.append(
                f'<text class="t1" x="{c_eager}" y="{cy + 4}" font-size="12" '
                f'text-anchor="end">{ratio}</text>'
            )
            y += row_h
        for tick, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10")):
            out.append(
                f'<text class="t2" x="{xpos(tick)}" y="{y + 14}" font-size="11" '
                f'text-anchor="middle">{lab}</text>'
            )
        y += 10 + 14
    out.append(
        f'<text class="t2" x="16" y="{h - 30}" font-size="11">Sources: '
        "moe-engine/benchmarks/gpu_results_t4.json, gpu_results_a100.json,</text>"
    )
    out.append(
        f'<text class="t2" x="16" y="{h - 14}" font-size="11">'
        "gpu_runs/results/t4_smoke-ab6616d.json, a100_router-2e66221.json, h100_router-9eb9d14.json.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_counts(ev: dict) -> str:
    c = ev["counts"]
    lines = [
        BEGIN,
        "",
        f"Counted on push CI run `{c['ci_run']}` at commit `{c['commit']}` "
        f"({c['environment']}). Full collection: {c['collected']} items in "
        f"{c['test_files']} test files.",
        "",
        "| CI job | Selection | Result |",
        "|---|---|---|",
    ]
    for j in c["jobs"]:
        lines.append(f"| `{j['job']}` | {j['selection']} | {j['result']} |")
    lines += ["", END]
    return "\n".join(lines)


def render_status(ev: dict, current: str) -> str:
    if BEGIN not in current or END not in current:
        raise SystemExit(f"{STATUS_MD}: generated-block markers not found")
    head, rest = current.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return head + render_counts(ev) + tail


CHAOS = ROOT / "docs" / "evidence" / "chaos_a.json"
CHAOS_SVG = ROOT / "docs" / "figures" / "chaos_a.svg"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score interval for k passes out of n runs."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def render_chaos_svg(data: dict) -> str:
    rows = data["series"]
    x0, x1 = 350, 680
    row_h, top = 46, 84
    h = top + row_h * len(rows) + 62

    def xp(f: float) -> float:
        return round(x0 + f * (x1 - x0), 1)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        '<title id="t">Chaos scenario A recovery rate</title>',
        '<desc id="d">Passes out of N runs with Wilson 95% intervals, from '
        "docs/evidence/chaos_a.json.</desc>",
        "<style>",
        ".bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e1e0d9}"
        ".ci{stroke:#2a78d6;stroke-width:2}.pt{fill:#2a78d6}.ring{stroke:#fcfcfb;stroke-width:2}",
        "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}"
        ".t2{fill:#c3c2b7}.grid{stroke:#2c2c2a}.ci{stroke:#3987e5}.pt{fill:#3987e5}"
        ".ring{stroke:#1a1a19}}",
        "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "</style>",
        f'<rect class="bg" width="{W}" height="{h}" rx="6"/>',
        '<text class="t1" x="16" y="26" font-size="16" font-weight="600">'
        "Chaos scenario A: runs that recovered and finished</text>",
        f'<text class="t2" x="16" y="45" font-size="12">{escape(data["scenario"])}. '
        "Dot: passes/N. Bar: Wilson 95% interval.</text>",
    ]
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(
            f'<line class="grid" x1="{xp(f)}" x2="{xp(f)}" y1="{top - 10}" '
            f'y2="{top + row_h * len(rows)}"/>'
        )
        out.append(
            f'<text class="t2" x="{xp(f)}" y="{top + row_h * len(rows) + 16}" font-size="11" '
            f'text-anchor="middle">{int(f * 100)}%</text>'
        )
    for i, r in enumerate(rows):
        k = sum(1 for o in r["outcomes"] if o == "pass")
        n = len(r["outcomes"])
        lo, hi = wilson(k, n)
        cy = top + i * row_h + row_h / 2
        out.append(
            f'<text class="t1" x="16" y="{cy - 2}" font-size="13">{escape(r["label"])}</text>'
        )
        out.append(
            f'<text class="t2" x="16" y="{cy + 14}" font-size="11">{escape(r["sublabel"])}</text>'
        )
        out.append(f'<line class="ci" x1="{xp(lo)}" x2="{xp(hi)}" y1="{cy}" y2="{cy}"/>')
        for e in (lo, hi):
            out.append(f'<line class="ci" x1="{xp(e)}" x2="{xp(e)}" y1="{cy - 5}" y2="{cy + 5}"/>')
        out.append(f'<circle class="pt ring" cx="{xp(k / n)}" cy="{cy}" r="5"/>')
        out.append(
            f'<text class="t1" x="{W - 16}" y="{cy - 2}" font-size="12" text-anchor="end">'
            f"{k}/{n}</text>"
        )
        out.append(
            f'<text class="t2" x="{W - 16}" y="{cy + 14}" font-size="11" text-anchor="end">'
            f"{lo * 100:.0f}–{hi * 100:.0f}%</text>"
        )
    out.append(
        f'<text class="t2" x="16" y="{h - 14}" font-size="11">Source: docs/evidence/chaos_a.json '
        "(one outcome per run; raw logs are not committed)</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Figure explanations. Every figure shown in a doc gets a collapsible block
# generated from the same data as the figure, so the two cannot drift; --check
# fails when a block is stale or when a figure has no block.
# ---------------------------------------------------------------------------
README_MD = ROOT / "README.md"
EXPLAINED_DOCS = {README_MD: ["evidence", "router"], STATUS_MD: ["evidence", "chaos"]}
FIGURE_FILES = {
    "evidence": "evidence_matrix.svg",
    "router": "router_throughput.svg",
    "chaos": "chaos_a.svg",
}


def _details(summary: str, lines: list) -> str:
    return "\n".join(["<details>", f"<summary>{summary}</summary>", "", *lines, "", "</details>"])


def explain_evidence(ev: dict) -> str:
    cols = ev["matrix"]["columns"]
    rows = ev["matrix"]["rows"]
    tally = []
    for j, col in enumerate(cols):
        states = [r["cells"][j][0] for r in rows]
        parts = [
            f"{states.count(k)} {label}"
            for k, label in (("ci", "push CI"), ("manual", "manual"), ("none", "not run"))
            if states.count(k)
        ]
        tally.append(f"{col}: " + ", ".join(parts))
    return _details(
        "About this figure",
        [
            "Each row is a component; each column is a kind of evidence. A filled "
            "dot means a push CI job checks it on every push to `main`; a half-filled "
            "dot means a run outside CI, recorded in `docs/status.md`; a hollow dot "
            "means it has not been run; a blank cell means the column does not apply. "
            "The label is the configuration that ran (`dp=2` is two data-parallel "
            "ranks; `2-4 T4` is two and four T4 GPUs in one node). A second line `@ ...` "
            "names the commit(s) the GPU run verified.",
            "",
            f"As of {ev['as_of']}, by column: " + "; ".join(tally) + ".",
            "",
            "Generated from `docs/evidence/evidence.json` by "
            "`docs/figures/make_figures.py`, like the figure.",
        ],
    )


def explain_router() -> str:
    lines = [
        "One row per input shape (N tokens, hidden size H, E experts, top-K). On a "
        "log axis of million tokens per second: the orange dot is the CPU reference "
        "path, the blue dot the Triton kernel on the GPU, and the green square eager "
        "PyTorch fp32 on the same GPU where it was measured. Further right is faster. "
        '"vs CPU" is Triton over the CPU path; "vs eager" is Triton over eager '
        "PyTorch, so a value below 1× means the kernel is slower than plain PyTorch.",
        "",
    ]
    for title, f in ROUTER_RUNS:
        rows = _router_rows(f)
        vs_cpu = [g / c for _, c, g, _ in rows]
        line = f"- {title}: Triton {min(vs_cpu):.1f}–{max(vs_cpu):.1f}× the CPU path"
        eager = [g / e for _, _, g, e in rows if e]
        line += (
            f"; {min(eager):.2f}–{max(eager):.2f}× eager PyTorch."
            if eager
            else "; no eager baseline."
        )
        lines.append(line)
    lines += [
        "",
        "The CPU path differs between hosts and slows down as the shape grows, which "
        'drives most of the "vs CPU" ratio. Each panel is one run of 20 timed '
        "iterations on a shared cloud host. Absolute times: `RESULTS.md`.",
    ]
    return _details("About this figure", lines)


def explain_chaos(data: dict) -> str:
    lines = [
        f"Scenario: {data['scenario']}. Each row is one setting and environment; the dot "
        "is the fraction of runs that recovered and finished with exact token counts "
        "and identical weights, and the bar is the Wilson 95% interval for that "
        "fraction given the number of runs.",
        "",
    ]
    for r in data["series"]:
        k = sum(1 for o in r["outcomes"] if o == "pass")
        n = len(r["outcomes"])
        lo, hi = wilson(k, n)
        lines.append(f"- {r['label']} ({r['date']}): {k}/{n}, {lo * 100:.0f}–{hi * 100:.0f}%.")
    lines += [
        "",
        f"Earlier record: {data['historical']}",
        "Per-run outcomes: `docs/evidence/chaos_a.json`.",
    ]
    return _details("About this figure", lines)


def _replace_block(text: str, name: str, body: str, path: Path) -> str:
    begin = f"<!-- BEGIN GENERATED: explain-{name} (docs/figures/make_figures.py) -->"
    end = f"<!-- END GENERATED: explain-{name} -->"
    if begin not in text or end not in text:
        raise SystemExit(f"{path.relative_to(ROOT)}: no explanation block for the {name} figure")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return head + begin + "\n" + body + "\n" + end + tail


def render_explained(path: Path, text: str, ev: dict, chaos: dict | None) -> str:
    bodies = {"evidence": lambda: explain_evidence(ev), "router": explain_router}
    if chaos is not None:
        bodies["chaos"] = lambda: explain_chaos(chaos)
    for name in EXPLAINED_DOCS[path]:
        text = _replace_block(text, name, bodies[name](), path)
    # A figure shown without its block fails, so new figures cannot skip one.
    for name, fname in FIGURE_FILES.items():
        if f"{fname})" in text and name not in EXPLAINED_DOCS[path]:
            raise SystemExit(f"{path.relative_to(ROOT)} shows {fname} without an explanation block")
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if outputs are stale")
    args = ap.parse_args()
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    chaos = json.loads(CHAOS.read_text(encoding="utf-8")) if CHAOS.exists() else None
    status = render_status(ev, STATUS_MD.read_text(encoding="utf-8"))
    status = render_explained(STATUS_MD, status, ev, chaos)
    readme = render_explained(README_MD, README_MD.read_text(encoding="utf-8"), ev, chaos)
    targets = {
        SVG_OUT: render_svg(ev),
        ROUTER_SVG: render_router_svg(),
        **(
            {CHAOS_SVG: render_chaos_svg(json.loads(CHAOS.read_text(encoding="utf-8")))}
            if CHAOS.exists()
            else {}
        ),
        STATUS_MD: status,
        README_MD: readme,
    }
    stale = [p for p, text in targets.items() if not p.exists() or p.read_text("utf-8") != text]
    if args.check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run python docs/figures/make_figures.py)")
        return 1 if stale else 0
    for p in stale:
        p.write_text(targets[p], encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
