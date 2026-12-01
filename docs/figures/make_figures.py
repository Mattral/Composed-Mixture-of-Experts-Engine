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
        for j, (state, label) in enumerate(row["cells"]):
            if state == "na":
                continue
            x = LABEL_W + j * COL_W + 10
            out.append(marker(STATES[state][1], x + 6, cy))
            cls = "t2" if state == "none" else "t1"
            out.append(
                f'<text class="{cls}" x="{x + 18}" y="{cy + 4}" font-size="12">'
                f"{escape(label)}</text>"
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
ROUTER_RUNS = [
    ("T4 (June 2026)", "gpu_results_t4.json"),
    ("A100-SXM4-80GB (July 2026)", "gpu_results_a100.json"),
]


def _router_rows(path: Path) -> list:
    """(label, cpu_tok_s, gpu_tok_s) for each router_fwd shape, in file order."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cpu, gpu = {}, {}
    for r in data:
        if r["name"] != "router_fwd":
            continue
        key = (r["N"], r["H"], r["E"], r["K"])
        (gpu if r["device"] == "cuda" else cpu)[key] = r["tokens_per_sec"]
    return [(f"N={k[0]}  H={k[1]}  E={k[2]}  K={k[3]}", cpu[k], gpu[k]) for k in cpu if k in gpu]


def render_router_svg() -> str:
    import math

    lo, hi = 0.01, 20.0  # M tokens/s, log axis
    x0, x1 = 222, 640

    def xpos(v: float) -> float:
        return round(
            x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0), 1
        )

    panels = [(title, _router_rows(BENCH / f)) for title, f in ROUTER_RUNS]
    row_h, panel_head = 30, 34
    top = 92
    h = top + sum(panel_head + row_h * len(rows) + 10 for _, rows in panels) + 56
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
        f'height="{h}" role="img" aria-labelledby="t d">',
        '<title id="t">Router forward throughput, Triton GPU vs CPU reference path</title>',
        '<desc id="d">Dumbbell chart per input shape on a log axis, from '
        "moe-engine/benchmarks/gpu_results_t4.json and gpu_results_a100.json.</desc>",
        "<style>",
        ".bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.grid{stroke:#e1e0d9}"
        ".link{stroke:#c3c2b7;stroke-width:2}.gpu{fill:#2a78d6}.cpu{fill:#eb6834}"
        ".ring{stroke:#fcfcfb;stroke-width:2}",
        "@media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}"
        ".t2{fill:#c3c2b7}.grid{stroke:#2c2c2a}.link{stroke:#383835}.gpu{fill:#3987e5}"
        ".cpu{fill:#d95926}.ring{stroke:#1a1a19}}",
        "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "</style>",
        f'<rect class="bg" width="{W}" height="{h}" rx="6"/>',
        '<text class="t1" x="16" y="26" font-size="16" font-weight="600">'
        "Router forward throughput: Triton on one GPU vs the CPU reference path</text>",
        '<text class="t2" x="16" y="45" font-size="12">Million tokens/s, log scale. '
        "Speedup is versus the CPU reference path on the same host; no GPU baseline.</text>",
        '<circle class="cpu ring" cx="22" cy="68" r="5"/><text class="t2" x="32" y="72" '
        'font-size="12">CPU reference path</text>',
        '<circle class="gpu ring" cx="172" cy="68" r="5"/><text class="t2" x="182" y="72" '
        'font-size="12">Triton kernel, GPU</text>',
        f'<text class="t2" x="{W - 16}" y="72" font-size="12" text-anchor="end">Speedup</text>',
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
        for label, cpu, gpu in rows:
            cy = y + row_h / 2
            c, g = xpos(cpu / 1e6), xpos(gpu / 1e6)
            out.append(f'<text class="t2" x="16" y="{cy + 4}" font-size="12">{label}</text>')
            out.append(f'<line class="link" x1="{c}" x2="{g}" y1="{cy}" y2="{cy}"/>')
            out.append(f'<circle class="cpu ring" cx="{c}" cy="{cy}" r="5"/>')
            out.append(f'<circle class="gpu ring" cx="{g}" cy="{cy}" r="5"/>')
            out.append(
                f'<text class="t1" x="{W - 16}" y="{cy + 4}" font-size="12" '
                f'text-anchor="end">{gpu / cpu:.1f}×</text>'
            )
            y += row_h
        for tick, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10")):
            out.append(
                f'<text class="t2" x="{xpos(tick)}" y="{y + 14}" font-size="11" '
                f'text-anchor="middle">{lab}</text>'
            )
        y += 10 + 14
    out.append(
        f'<text class="t2" x="16" y="{h - 12}" font-size="11">Source: '
        "moe-engine/benchmarks/gpu_results_t4.json, gpu_results_a100.json</text>"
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if outputs are stale")
    args = ap.parse_args()
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    targets = {
        SVG_OUT: render_svg(ev),
        ROUTER_SVG: render_router_svg(),
        **(
            {CHAOS_SVG: render_chaos_svg(json.loads(CHAOS.read_text(encoding="utf-8")))}
            if CHAOS.exists()
            else {}
        ),
        STATUS_MD: render_status(ev, STATUS_MD.read_text(encoding="utf-8")),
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
