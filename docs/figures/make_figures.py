#!/usr/bin/env python3
"""Generate the figures in docs/figures/, the counts block in docs/status.md and
the "About this figure" blocks, from committed data files.

    python docs/figures/make_figures.py          # write the outputs
    python docs/figures/make_figures.py --check  # exit 1 if any output is out of
                                                 # date or any text overflows

Standard library only; the output depends only on committed files, so it is
byte-for-byte reproducible.

Every text element goes through ``Canvas.text``, which estimates its width and
records it against the box it must fit in (its column, or the canvas). A text
that overflows makes both modes exit 1.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "evidence.json"
SVG_OUT = ROOT / "docs" / "figures" / "evidence_matrix.svg"
STATUS_MD = ROOT / "docs" / "status.md"
README_MD = ROOT / "README.md"
RESULTS_MD = ROOT / "RESULTS.md"
BEGIN = "<!-- BEGIN GENERATED: counts (docs/figures/make_figures.py) -->"
END = "<!-- END GENERATED: counts -->"

W = 760  # default canvas width (px)
FONT = "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}"
LIGHT = ".bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.t3{fill:#8f8e87}.grid{stroke:#e1e0d9}"
DARK = ".bg{fill:#1a1a19}.t1{fill:#f0efec}.t2{fill:#c3c2b7}.t3{fill:#8f8e87}.grid{stroke:#2c2c2a}"

# ---------------------------------------------------------------------------
# Text width estimate and overflow check
# ---------------------------------------------------------------------------
# Per-character advance in em for a typical sans-serif UI font, rounded up so
# the estimate errs wide. Used only to detect overflow, not for layout tricks.
_EM = [
    ("il.,:;|!'·", 0.30),
    ("jtfr()[] -/", 0.38),
    ("mwMW@%", 0.90),
    ("ABCDEFGHJKLNOPQRSTUVXYZ×–—→≤", 0.68),
    ("0123456789", 0.58),
]


def text_w(s: str, size: float, bold: bool = False) -> float:
    w = 0.0
    for ch in s:
        for chars, em in _EM:
            if ch in chars:
                w += em
                break
        else:
            w += 0.56
    # x1.05: calibrated so DejaVu Sans, wider than most UI fonts, also fits.
    return w * size * (1.07 if bold else 1.0) * 1.05


OVERFLOWS: list = []


class Canvas:
    """Collects SVG elements; checks every text against its box."""

    def __init__(self, name: str, width: int):
        self.name, self.w, self.out = name, width, []

    def add(self, s: str) -> None:
        self.out.append(s)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 12,
        cls: str = "t1",
        anchor: str = "start",
        bold: bool = False,
        box: tuple | None = None,
    ) -> float:
        w = text_w(s, size, bold)
        left = {"start": x, "end": x - w, "middle": x - w / 2}[anchor]
        lo, hi = box if box else (0, self.w)
        lo, hi = max(lo, 0), min(hi, self.w)
        if left < lo - 0.5 or left + w > hi + 0.5:
            OVERFLOWS.append(
                f"{self.name}: '{s}' spans {left:.0f}–{left + w:.0f}, box {lo:.0f}–{hi:.0f}"
            )
        weight = ' font-weight="600"' if bold else ""
        anc = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.add(
            f'<text class="{cls}" x="{round(x, 1)}" y="{round(y, 1)}" font-size="{size}"'
            f"{weight}{anc}>{escape(s)}</text>"
        )
        return w

    def svg(self, h: float, title: str, desc: str, style: str, dark: str) -> str:
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {h}" width="{self.w}" '
            f'height="{h}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title>',
            f'<desc id="d">{escape(desc)}</desc>',
            "<style>",
            LIGHT + style,
            "@media (prefers-color-scheme: dark){" + DARK + dark + "}",
            FONT,
            "</style>",
            f'<rect class="bg" width="{self.w}" height="{h}" rx="6"/>',
        ]
        return "\n".join(head + self.out + ["</svg>"]) + "\n"


def wrap(s: str, width: float, size: float) -> list:
    """Greedy word wrap of ``s`` into lines no wider than ``width``."""
    lines, cur = [], ""
    # Keep a count with its "×" ("L4 ×8"): join them with a no-break space.
    s = s.replace(" ×", "\u00a0×")
    for word in s.split(" "):
        cand = f"{cur} {word}" if cur else word
        if cur and text_w(cand, size) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    return lines + ([cur] if cur else [])


# ---------------------------------------------------------------------------
# Evidence matrix
# ---------------------------------------------------------------------------
EV_W = 890
EV_LABEL_W = 166
EV_COLS = [148, 136, 170, 254]  # column widths; label + columns + 16 margin = EV_W
EV_TOP, EV_HEAD_H, EV_LEGEND_H = 56, 40, 44

STATES = {
    # state: (legend text, marker kind)
    "ci": ("Re-checked on every push", "circle"),
    "manual": ("Run once, at the commit shown", "diamond"),
    "none": ("Not run", "ring"),
}


def marker(kind: str, cx: float, cy: float) -> str:
    r = 6
    if kind == "circle":
        return f'<circle class="m-ci" cx="{cx}" cy="{cy}" r="{r}"/>'
    if kind == "diamond":
        d = r + 1
        return (
            f'<path class="m-manual" d="M{cx} {cy - d}L{cx + d} {cy}L{cx} {cy + d}'
            f'L{cx - d} {cy}Z"/>'
        )
    return f'<circle class="m-none" cx="{cx}" cy="{cy}" r="{r - 0.75}"/>'


def render_svg(ev: dict) -> str:
    m = ev["matrix"]
    cols, rows = m["columns"], m["rows"]
    assert EV_LABEL_W + sum(EV_COLS) + 16 == EV_W
    c = Canvas("evidence_matrix.svg", EV_W)
    xs = [EV_LABEL_W + sum(EV_COLS[:j]) for j in range(len(cols))]
    c.text(16, 26, "What backs each component", 16, bold=True)
    c.text(
        16,
        45,
        f"As of {ev['as_of']}. Push CI runs on every push to main. "
        "Source: docs/evidence/evidence.json",
        12,
        "t2",
    )
    for j, col in enumerate(cols):
        c.text(xs[j] + 10, EV_TOP + 26, col, 12, "t2", bold=True, box=(xs[j], xs[j] + EV_COLS[j]))
    # Lay out each cell: label lines (12 px) then commit lines (10 px).
    layout, heights = [], []
    for row in rows:
        cells, hmax = [], 32
        for j, cell in enumerate(row["cells"]):
            state, label = cell[0], cell[1]
            sub = cell[2] if len(cell) > 2 else ""
            avail = EV_COLS[j] - 28 - 4  # text starts 28 px into the column
            lab = wrap(label, avail, 12) if state != "na" else []
            sl = wrap(sub, avail, 10) if (sub and state != "na") else []
            cells.append((state, lab, sl))
            hmax = max(hmax, 12 + 15 * len(lab) + 12 * len(sl))
        layout.append(cells)
        heights.append(hmax)
    grid_top = EV_TOP + EV_HEAD_H
    y0 = grid_top
    for row, cells, rh in zip(rows, layout, heights):
        c.add(f'<line class="grid" x1="16" x2="{EV_W - 16}" y1="{y0}" y2="{y0}"/>')
        first = y0 + 6 + 12  # baseline of the first text line
        c.text(16, first, row["name"], 13, box=(16, EV_LABEL_W - 4))
        for j, (state, lab, sl) in enumerate(cells):
            if state == "na":
                continue
            x = xs[j] + 10
            box = (xs[j], xs[j] + EV_COLS[j])
            c.add(marker(STATES[state][1], x + 6, first - 4))
            y = first
            for ln in lab:
                c.text(x + 18, y, ln, 12, "t2" if state == "none" else "t1", box=box)
                y += 15
            for ln in sl:
                c.text(x + 18, y - 3, ln, 10, "t2", box=box)
                y += 12
        y0 += rh
    c.add(f'<line class="grid" x1="16" x2="{EV_W - 16}" y1="{y0}" y2="{y0}"/>')
    ly = y0 + 26
    x = 16.0
    for state in ("ci", "manual", "none"):
        text, kind = STATES[state]
        c.add(marker(kind, x + 6, ly - 4))
        x += 18 + c.text(x + 18, ly, text, 12, "t2") + 28
    c.text(x, ly, "Blank: not applicable", 12, "t2")
    h = ly + EV_LEGEND_H - 26
    return c.svg(
        h,
        "moe-engine evidence matrix",
        f"What backs each component, as of {ev['as_of']}. Table version: docs/status.md.",
        ".m-ci{fill:#0ca30c}.m-manual{fill:#2a78d6}.m-none{fill:none;stroke:#8f8e87;"
        "stroke-width:1.5}",
        ".m-manual{fill:#3987e5}.m-none{stroke:#8f8e87}",
    )


# ---------------------------------------------------------------------------
# Router: full five-run figure (RESULTS.md) and compact vs-eager chart (README)
# ---------------------------------------------------------------------------
BENCH = ROOT / "moe-engine" / "benchmarks"
ROUTER_SVG = ROOT / "docs" / "figures" / "router_throughput.svg"
ROUTER_EAGER_SVG = ROOT / "docs" / "figures" / "router_vs_eager.svg"
GPU_RESULTS = ROOT / "gpu_runs" / "results"
# December 2026 Modal runs, each with an eager PyTorch baseline on the same GPU.
ROUTER_DEC = [
    ("H100 80GB HBM3, Modal, Dec 2026", "H100", GPU_RESULTS / "h100_router-9eb9d14.json"),
    (
        "A100-SXM4-80GB, Modal, Dec 2026, run 1",
        "A100 run 1",
        GPU_RESULTS / "a100_router-c42acd7.json",
    ),
    (
        "A100-SXM4-80GB, Modal, Dec 2026, run 2",
        "A100 run 2",
        GPU_RESULTS / "a100_router-2e66221.json",
    ),
    ("T4, Modal, Dec 2026", "T4", GPU_RESULTS / "t4_smoke-ab6616d.json"),
]
# Earlier runs, no eager baseline.
ROUTER_EARLY = [
    ("T4, Google Colab, June 2026", BENCH / "gpu_results_t4.json"),
    ("A100-SXM4-80GB, Lightning AI, July 2026", BENCH / "gpu_results_a100.json"),
]


def _bench_entries(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return next(st["bench"] for st in data["result"]["steps"] if "bench" in st)


def _commit(path: Path) -> str:
    return path.stem.rsplit("-", 1)[-1]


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


def _eager_range() -> tuple:
    ratios = [g / e for _, _, f in ROUTER_DEC for _, _, g, e in _router_rows(f) if e]
    return min(ratios), max(ratios)


ROUTER_TITLE = "Eager PyTorch beats the Triton router kernel on the same GPU"
ROUTER_SUB = "Single-device benchmark; multi-GPU runs test correctness, not speed"


def render_router_svg() -> str:
    lo, hi = 0.01, 50.0  # M tokens/s, log axis
    x0, x1 = 222, 560

    def xpos(v: float) -> float:
        return round(
            x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0), 1
        )

    rmin, rmax = _eager_range()
    dec = [(t, _router_rows(f)) for t, _, f in ROUTER_DEC]
    early = [(t, _router_rows(f)) for t, f in ROUTER_EARLY]
    row_h, panel_head = 30, 34
    top = 126
    n_panels = len(dec) + len(early)
    h = top + sum(panel_head + row_h * len(r) + 24 for _, r in dec + early) + 34 + 50
    c = Canvas("router_throughput.svg", W)
    c_eager, c_cpu = W - 92, W - 16
    c.text(16, 26, f"{ROUTER_TITLE} ({rmin:.2f}–{rmax:.2f}×)", 15, bold=True)
    c.text(16, 45, ROUTER_SUB, 12, "t2")
    c.text(16, 61, "Million tokens/s per input shape, log scale.", 12, "t2")
    lx = 16.0
    c.add(f'<rect class="eager ring" x="{lx + 1}" y="81" width="10" height="10"/>')
    lx += 16 + c.text(lx + 16, 90, "Eager PyTorch, GPU", 12, "t2") + 24
    c.add(f'<circle class="gpu ring" cx="{lx + 6}" cy="86" r="5"/>')
    lx += 16 + c.text(lx + 16, 90, "Triton kernel, GPU", 12, "t2") + 24
    c.add(f'<circle class="cpu ring" cx="{lx + 6}" cy="86" r="4"/>')
    c.text(lx + 16, 90, "CPU reference path", 12, "t3", box=(0, c_eager - 70))
    c.text(c_eager, 90, "vs eager", 12, "t1", anchor="end", bold=True)
    c.text(c_cpu, 90, "vs CPU", 12, "t3", anchor="end")
    y = top

    def panel(title: str, rows: list) -> None:
        nonlocal y
        c.text(16, y + 18, title, 13, bold=True, box=(16, x1))
        y += panel_head
        for tick in (0.01, 0.1, 1, 10):
            tx = xpos(tick)
            c.add(
                f'<line class="grid" x1="{tx}" x2="{tx}" y1="{y - 4}" y2="{y + row_h * len(rows)}"/>'
            )
        for label, cpu, gpu, eager in rows:
            cy = y + row_h / 2
            cx, g = xpos(cpu / 1e6), xpos(gpu / 1e6)
            pts = [cx, g] + ([xpos(eager / 1e6)] if eager else [])
            c.text(16, cy + 4, label, 12, "t2", box=(16, x0 - 6))
            c.add(f'<line class="link" x1="{min(pts)}" x2="{max(pts)}" y1="{cy}" y2="{cy}"/>')
            c.add(f'<circle class="cpu ring" cx="{cx}" cy="{cy}" r="4"/>')
            if eager:
                e = xpos(eager / 1e6)
                c.add(f'<rect class="eager ring" x="{e - 5}" y="{cy - 5}" width="10" height="10"/>')
            c.add(f'<circle class="gpu ring" cx="{g}" cy="{cy}" r="5"/>')
            ratio = f"{gpu / eager:.2f}×" if eager else "—"
            c.text(c_eager, cy + 4, ratio, 12, "t1", anchor="end", bold=bool(eager))
            c.text(c_cpu, cy + 4, f"{gpu / cpu:.1f}×", 12, "t3", anchor="end")
            y += row_h
        for tick, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1"), (10, "10")):
            c.text(xpos(tick), y + 14, lab, 11, "t2", anchor="middle")
        y += 24

    for title, rows in dec:
        panel(title, rows)
    y += 8
    c.add(f'<line class="grid" x1="16" x2="{W - 16}" y1="{y}" y2="{y}"/>')
    c.text(16, y + 22, "Earlier runs, no eager baseline", 13, "t2", bold=True)
    y += 34
    for title, rows in early:
        panel(title, rows)
    assert n_panels == len(dec) + len(early)
    c.text(
        16,
        h - 30,
        "Sources: gpu_runs/results/h100_router-9eb9d14.json, a100_router-c42acd7.json,",
        11,
        "t2",
    )
    c.text(
        16,
        h - 14,
        "a100_router-2e66221.json, t4_smoke-ab6616d.json; moe-engine/benchmarks/gpu_results_*.json.",
        11,
        "t2",
    )
    return c.svg(
        h,
        "Router forward throughput: Triton, eager PyTorch and the CPU path",
        "Per input shape on a log axis: eager PyTorch fp32 and the Triton kernel on the "
        "same GPU, and the CPU reference path. December Modal runs first; earlier runs "
        "had no eager baseline. Table version: RESULTS.md.",
        ".link{stroke:#c3c2b7;stroke-width:2}.gpu{fill:#2a78d6}.cpu{fill:#c3c2b7}"
        ".eager{fill:#1baf7a}.ring{stroke:#fcfcfb;stroke-width:2}",
        ".link{stroke:#383835}.gpu{fill:#3987e5}.cpu{fill:#5f5e59}.eager{fill:#199e70}"
        ".ring{stroke:#1a1a19}",
    )


ROUTER_EAGER_TITLE = "Triton router kernel vs eager PyTorch on the same GPU"
ROUTER_EAGER_SUB = (
    "Single-device benchmark, one 20-iteration run per dot; "
    "multi-GPU runs test correctness, not speed"
)


def render_router_eager_svg() -> str:
    lo, hi = 0.15, 1.5  # ratio, log axis
    x0, x1 = 196, 610
    order = [ROUTER_DEC[3], ROUTER_DEC[1], ROUTER_DEC[2], ROUTER_DEC[0]]  # T4, A100 ×2, H100

    def xpos(v: float) -> float:
        return round(
            x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0), 1
        )

    row_h, top = 40, 92
    h = top + row_h * len(order) + 74
    c = Canvas("router_vs_eager.svg", W)
    c.text(16, 26, ROUTER_EAGER_TITLE, 16, bold=True)
    c.text(16, 45, ROUTER_EAGER_SUB, 12, "t2")
    c.text(
        16,
        61,
        "Triton throughput ÷ eager PyTorch throughput, log scale. One dot per input shape.",
        12,
        "t2",
    )
    y_end = top + row_h * len(order)
    for t in (0.2, 0.3, 0.5, 1.0):
        tx = xpos(t)
        cls = "one" if t == 1.0 else "grid"
        c.add(f'<line class="{cls}" x1="{tx}" x2="{tx}" y1="{top - 6}" y2="{y_end}"/>')
        c.text(tx, y_end + 16, f"{t:g}×", 11, "t2", anchor="middle")
    c.text(xpos(1.0) + 6, top + 4, "same speed", 11, "t2")
    c.text(xpos(0.2), y_end + 34, "← kernel slower", 11, "t2")
    for i, (_, short, f) in enumerate(order):
        rows = _router_rows(f)
        ratios = [g / e for _, _, g, e in rows if e]
        cy = top + i * row_h + row_h / 2
        c.text(16, cy, short, 13, box=(16, x0 - 8))
        c.text(16, cy + 14, f"@ {_commit(f)}", 10, "t2", box=(16, x0 - 8))
        c.add(
            f'<line class="link" x1="{xpos(min(ratios))}" x2="{xpos(max(ratios))}" '
            f'y1="{cy}" y2="{cy}"/>'
        )
        for r in ratios:
            c.add(f'<circle class="pt ring" cx="{xpos(r)}" cy="{cy}" r="5"/>')
        c.text(W - 16, cy + 4, f"{min(ratios):.2f}–{max(ratios):.2f}×", 12, anchor="end")
    c.text(
        16,
        h - 14,
        "Sources: gpu_runs/results/t4_smoke-ab6616d.json, a100_router-c42acd7.json, "
        "a100_router-2e66221.json, h100_router-9eb9d14.json",
        10,
        "t2",
    )
    return c.svg(
        h,
        ROUTER_EAGER_TITLE,
        "Ratio of Triton to eager PyTorch throughput per input shape on T4, A100 (two runs) "
        "and H100, December 2026, on a log axis with a line at 1x.",
        ".link{stroke:#c3c2b7;stroke-width:2}.pt{fill:#2a78d6;fill-opacity:0.55}"
        ".ring{stroke:#fcfcfb;stroke-width:1.5}.one{stroke:#0b0b0b;stroke-width:1.5;stroke-dasharray:4 3}",
        ".link{stroke:#383835}.pt{fill:#3987e5}.ring{stroke:#1a1a19}.one{stroke:#f0efec}",
    )


# ---------------------------------------------------------------------------
# Counts block
# ---------------------------------------------------------------------------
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
    out = head + render_counts(ev) + tail
    rows = [ln for ln in out.split("\n") if ln.startswith(TRAIN_ROW)]
    if len(rows) != 1:
        raise SystemExit(f"{STATUS_MD}: expected one row starting {TRAIN_ROW!r}")
    out = out.replace(rows[0], render_train_row(ev))
    rows = [ln for ln in out.split("\n") if ln.startswith(CKPT_ROW)]
    if len(rows) != 1:
        raise SystemExit(f"{STATUS_MD}: expected one row starting {CKPT_ROW!r}")
    return out.replace(rows[0], render_ckpt_row(ev))


# ---------------------------------------------------------------------------
# Chaos scenario A: CPU/Gloo pass rates, NCCL recovery times
# ---------------------------------------------------------------------------
CHAOS = ROOT / "docs" / "evidence" / "chaos_a.json"
CHAOS_SVG = ROOT / "docs" / "figures" / "chaos_a.svg"
CHAOS_NCCL = GPU_RESULTS / "t4x4_chaos2-c9c551c.json"
CHAOS_NCCL_EARLY = GPU_RESULTS / "t4x4_chaos-f0eb056.step0.failed.log"
CHAOS_TEST = ROOT / "moe-engine" / "tests" / "test_chaos.py"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score interval for k passes out of n runs."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _nccl_arms() -> list:
    """(label, limit_s, [seconds], passed, n) per arm of the c9c551c run."""
    steps = json.loads(CHAOS_NCCL.read_text(encoding="utf-8"))["result"]["steps"]
    names = ["Fresh store per restart", "Shared store (torchrun default)"]
    return [
        (
            name,
            st["limit_s"],
            [r["seconds"] for r in st["runs"]],
            sum(1 for r in st["runs"] if r["outcome"] == "pass"),
            len(st["runs"]),
        )
        for name, st in zip(names, steps)
    ]


def _nccl_early() -> tuple:
    """Run outcomes at f0eb056 from the cut-off step's progress line, the
    configured run count, and the per-run limit (test default at that time)."""
    line = CHAOS_NCCL_EARLY.read_text(encoding="utf-8").splitlines()[0].strip()
    groups = [(m.group(0)[0], len(m.group(0))) for m in re.finditer(r"(\.+|F+|E+)", line)]
    word = {".": "passed", "F": "failed (cause lost)", "E": "errored (cause lost)"}
    parts, first = [], 1
    for ch, n in groups:
        runs = f"run {first}" if n == 1 else f"runs {first}–{first + n - 1}"
        parts.append(f"{runs} {word[ch]}")
        first += n
    planned = 20
    if first <= planned:
        parts.append(f"run {first} cut off by the step timeout")
    limit = re.search(r'CHAOS_A_TIMEOUT_S", "(\d+)"', CHAOS_TEST.read_text(encoding="utf-8"))
    return parts, len(line), planned, int(limit.group(1)) if limit else None


def _short_sub(r: dict) -> str:
    env = "GitHub Actions" if r.get("ci_run") else "WSL2"
    return f"{r['date']} · {env} · {r['commit']}"


def render_chaos_svg(data: dict) -> str:
    rows = data["series"]
    arms = _nccl_arms()
    parts, done, planned, early_limit = _nccl_early()
    c = Canvas("chaos_a.svg", W)
    x0, x1 = 350, 680
    row_h = 46
    # Panel 1: CPU, Gloo
    c.text(16, 26, "Chaos scenario A: kill one of four workers mid-training", 16, bold=True)
    c.text(16, 45, "Two backends, two panels; each count is shown with its time limit.", 12, "t2")
    p1 = 76
    c.text(
        16, p1, "CPU, Gloo: runs that recovered and finished (Wilson 95% interval)", 13, bold=True
    )
    top = p1 + 22

    def xp(f: float) -> float:
        return round(x0 + f * (x1 - x0), 1)

    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        c.add(
            f'<line class="grid" x1="{xp(f)}" x2="{xp(f)}" y1="{top - 6}" y2="{top + row_h * len(rows)}"/>'
        )
        c.text(xp(f), top + row_h * len(rows) + 16, f"{int(f * 100)}%", 11, "t2", anchor="middle")
    for i, r in enumerate(rows):
        k = sum(1 for o in r["outcomes"] if o == "pass")
        n = len(r["outcomes"])
        lo, hi = wilson(k, n)
        cy = top + i * row_h + row_h / 2
        c.text(16, cy - 2, r["label"], 13, box=(16, x0 - 10))
        c.text(16, cy + 14, _short_sub(r), 11, "t2", box=(16, x0 - 10))
        c.add(f'<line class="ci" x1="{xp(lo)}" x2="{xp(hi)}" y1="{cy}" y2="{cy}"/>')
        for e in (lo, hi):
            c.add(f'<line class="ci" x1="{xp(e)}" x2="{xp(e)}" y1="{cy - 5}" y2="{cy + 5}"/>')
        c.add(f'<circle class="pt ring" cx="{xp(k / n)}" cy="{cy}" r="5"/>')
        c.text(W - 16, cy - 2, f"{k}/{n}", 12, anchor="end", box=(x1 + 12, W - 16))
        c.text(
            W - 16,
            cy + 14,
            f"{lo * 100:.0f}–{hi * 100:.0f}%",
            11,
            "t2",
            anchor="end",
            box=(x1 + 12, W - 16),
        )
    # Panel 2: NCCL, 4x T4, recovery time per run
    p2 = top + row_h * len(rows) + 46
    c.add(f'<line class="grid" x1="16" x2="{W - 16}" y1="{p2 - 18}" y2="{p2 - 18}"/>')
    c.text(16, p2, "NCCL, 4× T4 at c9c551c: time to recover and finish, per run", 13, bold=True)
    top2 = p2 + 22
    tmax, x1n = 140.0, 590

    def xs(s: float) -> float:
        return round(x0 + s / tmax * (x1n - x0), 1)

    n_rows = len(arms) + 1
    for s in (0, 30, 60, 90, 120):
        c.add(
            f'<line class="grid" x1="{xs(s)}" x2="{xs(s)}" y1="{top2 - 6}" y2="{top2 + row_h * len(arms)}"/>'
        )
        c.text(xs(s), top2 + row_h * len(arms) + 16, f"{s} s", 11, "t2", anchor="middle")
    for i, (name, limit, secs, k, n) in enumerate(arms):
        cy = top2 + i * row_h + row_h / 2
        c.text(16, cy - 2, name, 13, box=(16, x0 - 10))
        c.text(16, cy + 14, f"limit {limit} s per run", 11, "t2", box=(16, x0 - 10))
        lx = xs(limit)
        c.add(f'<line class="lim" x1="{lx}" x2="{lx}" y1="{cy - 12}" y2="{cy + 12}"/>')
        c.text(lx, cy - 16, "limit", 10, "limt", anchor="middle", box=(x0, x1n + 12))
        for j, s in enumerate(secs):
            dy = (j % 3 - 1) * 4
            c.add(f'<circle class="pt2" cx="{xs(s)}" cy="{cy + dy}" r="3.5"/>')
        c.text(
            W - 16, cy - 2, f"{k}/{n} within {limit} s", 12, anchor="end", box=(x1n + 12, W - 16)
        )
        med = (
            sorted(secs)[len(secs) // 2]
            if len(secs) % 2
            else sum(sorted(secs)[len(secs) // 2 - 1 : len(secs) // 2 + 1]) / 2
        )
        c.text(
            W - 16, cy + 14, f"median {med:.1f} s", 11, "t2", anchor="end", box=(x1n + 12, W - 16)
        )
    cy = top2 + len(arms) * row_h + 38
    lim = f", {early_limit} s limit" if early_limit else ""
    c.text(16, cy, f"Earlier, f0eb056 (fresh store{lim}):", 12, bold=True)
    c.text(
        16,
        cy + 16,
        ", ".join(parts) + "; times not recorded",
        12,
        "t2",
    )
    h = cy + 56
    c.text(
        16,
        h - 14,
        "Sources: docs/evidence/chaos_a.json; gpu_runs/results/t4x4_chaos2-c9c551c.json, "
        "t4x4_chaos-f0eb056.step0.failed.log",
        10,
        "t2",
    )
    assert n_rows == len(arms) + 1
    return c.svg(
        h,
        "Chaos scenario A on CPU/Gloo and on NCCL",
        "CPU/Gloo: passes out of N runs with Wilson 95% intervals. NCCL on 4x T4: time to "
        "recover and finish per run, with each arm's limit marked.",
        ".ci{stroke:#2a78d6;stroke-width:2}.pt{fill:#2a78d6}.ring{stroke:#fcfcfb;stroke-width:2}"
        ".pt2{fill:#2a78d6;fill-opacity:0.7}.lim{stroke:#eb6834;stroke-width:2}.limt{fill:#c2501f}",
        ".ci{stroke:#3987e5}.pt{fill:#3987e5}.ring{stroke:#1a1a19}.pt2{fill:#3987e5}"
        ".lim{stroke:#d95926}.limt{fill:#eb6834}",
    )


# ---------------------------------------------------------------------------
# Architecture diagram (README)
# ---------------------------------------------------------------------------
ARCH_SVG = ROOT / "docs" / "figures" / "architecture.svg"
ARCH_TRAIN = ("train.py / moe train", "config → topology → model")
ARCH_LAYER = "DistributedMoELayer"
ARCH_STEPS = [
    ("MoERouter", "top-K gate"),
    ("All-to-all", "dispatch"),
    ("SwiGLU experts", "TP column/row shards"),
    ("All-to-all", "combine"),
]
ARCH_BELOW = [
    ("ElasticTrainerHarness", "async checkpoint: host → NVMe → S3"),
    ("Telemetry", "JSONL, TensorBoard, Prometheus, WandB"),
]


def render_arch_svg() -> str:
    c = Canvas("architecture.svg", W)

    def box(x: float, y: float, w: float, h: float, title: str, sub: str) -> None:
        c.add(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>')
        c.text(x + w / 2, y + 22, title, 13, anchor="middle", bold=True, box=(x + 6, x + w - 6))
        c.text(x + w / 2, y + 40, sub, 11, "t2", anchor="middle", box=(x + 6, x + w - 6))

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        c.add(f'<line class="arr" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" marker-end="url(#ah)"/>')

    c.add(
        '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path class="ahp" d="M0 0L10 5L0 10Z"/>'
        "</marker></defs>"
    )
    bh = 54
    tw = 300
    tx = (W - tw) / 2
    box(tx, 16, tw, bh, *ARCH_TRAIN)
    gy, gh = 16 + bh + 30, bh + 56
    c.add(f'<rect class="grp" x="16" y="{gy}" width="{W - 32}" height="{gh}" rx="8"/>')
    c.text(28, gy + 20, ARCH_LAYER, 12, "t2", bold=True, box=(16, W - 16))
    arrow(W / 2, 16 + bh, W / 2, gy)
    inner_x0, inner_x1, gap = 32, W - 32, 24
    n = len(ARCH_STEPS)
    bw = (inner_x1 - inner_x0 - gap * (n - 1)) / n
    by = gy + 34
    for i, (t, s) in enumerate(ARCH_STEPS):
        x = inner_x0 + i * (bw + gap)
        box(x, by, bw, bh, t, s)
        if i:
            arrow(x - gap + 2, by + bh / 2, x - 2, by + bh / 2)
    ly = gy + gh + 30
    lw = (W - 32 - gap) / 2
    for i, (t, s) in enumerate(ARCH_BELOW):
        x = 16 + i * (lw + gap)
        box(x, ly, lw, bh, t, s)
        arrow(x + lw / 2, gy + gh, x + lw / 2, ly)
    h = ly + bh + 16
    return c.svg(
        h,
        "moe-engine architecture",
        "train.py builds the model and topology; each DistributedMoELayer routes tokens, "
        "dispatches them with an all-to-all, runs SwiGLU experts and combines the results; "
        "the elastic harness checkpoints asynchronously and telemetry records each step.",
        ".box{fill:#f2f1ec;stroke:#c3c2b7;stroke-width:1}.grp{fill:none;stroke:#c3c2b7;"
        "stroke-width:1;stroke-dasharray:5 4}.arr{stroke:#8f8e87;stroke-width:1.5}.ahp{fill:#8f8e87}",
        ".box{fill:#242423;stroke:#4a4a47}.grp{stroke:#4a4a47}.arr{stroke:#8f8e87}"
        ".ahp{fill:#8f8e87}",
    )


def explain_arch() -> str:
    return _details(
        "About this figure",
        [
            f"`{ARCH_TRAIN[0]}` builds the config, the device-mesh topology and the model. "
            f"Inside each `{ARCH_LAYER}` a token goes through "
            + ", then ".join(f"{t} ({s})" for t, s in ARCH_STEPS)
            + ". Below the layer: "
            + "; ".join(f"`{t}`: {s}" for t, s in ARCH_BELOW)
            + ".",
            "",
            "Drawn by `docs/figures/make_figures.py`; box labels are fixed text, checked "
            "for overflow like the other figures.",
        ],
    )


# ---------------------------------------------------------------------------
# Figure explanations. Every figure shown in a doc gets a collapsible block
# generated from the same data as the figure, so the two cannot drift; --check
# fails when a block is stale or when a figure has no block.
# ---------------------------------------------------------------------------
EXPLAINED_DOCS = {
    README_MD: ["evidence", "router-eager", "architecture", "chaos"],
    STATUS_MD: ["evidence", "chaos"],
    RESULTS_MD: ["router"],
}
FIGURE_FILES = {
    "evidence": "evidence_matrix.svg",
    "router": "router_throughput.svg",
    "router-eager": "router_vs_eager.svg",
    "chaos": "chaos_a.svg",
    "architecture": "architecture.svg",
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
            for k, label in (
                ("ci", "re-checked on every push"),
                ("manual", "run once"),
                ("none", "not run"),
            )
            if states.count(k)
        ]
        tally.append(f"{col}: " + ", ".join(parts))
    return _details(
        "About this figure",
        [
            "Each row is a component; each column is a kind of evidence. A filled green "
            "circle means a push CI job re-checks it on every push to `main`; a filled "
            "blue diamond means it was run once, outside CI (recorded in `docs/status.md`), "
            "at the commit on the line below the label when one is given; a hollow grey ring "
            "means it has not been run; a blank cell means the column does not apply. "
            "The label is the configuration that ran: `dp=2, 4` is two and four "
            "data-parallel ranks; `T4 ×2–4, H100 ×4` is two to four T4 GPUs and four "
            "H100 GPUs in one node.",
            "",
            f"As of {ev['as_of']}, by column: " + "; ".join(tally) + ".",
            "",
            "Generated from `docs/evidence/evidence.json` by "
            "`docs/figures/make_figures.py`, like the figure.",
        ],
    )


def explain_router() -> str:
    rmin, rmax = _eager_range()
    lines = [
        "One row per input shape (N tokens, hidden size H, E experts, top-K). On a "
        "log axis of million tokens per second: the green square is eager PyTorch fp32 "
        "on the GPU, the blue dot the Triton kernel on the same GPU, and the small grey "
        'dot the CPU reference path. Further right is faster. "vs eager" is Triton over '
        "eager PyTorch, so a value below 1× means the kernel is slower than plain "
        f'PyTorch ({rmin:.2f}–{rmax:.2f}× across the December runs). "vs CPU" is Triton '
        "over the CPU path and is shown muted: it mostly measures the CPU.",
        "",
    ]
    for title, _, f in ROUTER_DEC:
        rows = _router_rows(f)
        eager = [g / e for _, _, g, e in rows if e]
        vs_cpu = [g / c for _, c, g, _ in rows]
        lines.append(
            f"- {title}: {min(eager):.2f}–{max(eager):.2f}× eager PyTorch; "
            f"{min(vs_cpu):.1f}–{max(vs_cpu):.1f}× the CPU path."
        )
    for title, f in ROUTER_EARLY:
        vs_cpu = [g / c for _, c, g, _ in _router_rows(f)]
        lines.append(
            f"- {title}: no eager baseline; {min(vs_cpu):.1f}–{max(vs_cpu):.1f}× the CPU path."
        )
    lines += [
        "",
        f"{ROUTER_SUB}. Each panel is one run of 20 timed iterations on a shared "
        "cloud host. Absolute times: the tables in this file.",
    ]
    return _details("About this figure", lines)


def explain_router_eager() -> str:
    lines = [
        "Each dot is one input shape: Triton router throughput divided by eager "
        "PyTorch fp32 throughput on the same GPU, on a log axis. Left of the dashed "
        "1× line the kernel is slower than plain PyTorch.",
        "",
    ]
    for title, _, f in [ROUTER_DEC[3], ROUTER_DEC[1], ROUTER_DEC[2], ROUTER_DEC[0]]:
        ratios = [g / e for _, _, g, e in _router_rows(f) if e]
        lines.append(f"- {title} (`{_commit(f)}`): {min(ratios):.2f}–{max(ratios):.2f}×.")
    lines += [
        "",
        f"{ROUTER_EAGER_SUB}. No multi-GPU throughput or scaling has been measured. "
        "Per-shape throughput, the CPU path and the earlier runs: "
        "[`RESULTS.md`](RESULTS.md#router-throughput-figure).",
    ]
    return _details("About this figure", lines)


def explain_chaos(data: dict) -> str:
    lines = [
        f"Top panel, CPU/Gloo ({data['scenario']}): each row is one setting and "
        "environment; the dot is the fraction of runs that recovered and finished with "
        "exact token counts and identical weights, and the bar is the Wilson 95% "
        "interval for that fraction given the number of runs.",
        "",
    ]
    for r in data["series"]:
        k = sum(1 for o in r["outcomes"] if o == "pass")
        n = len(r["outcomes"])
        lo, hi = wilson(k, n)
        lines.append(f"- {r['label']} ({r['date']}): {k}/{n}, {lo * 100:.0f}–{hi * 100:.0f}%.")
    lines += [
        "",
        "Bottom panel, NCCL on 4× T4 at `c9c551c`: one dot per run at its time to "
        "recover and finish; the orange tick is that arm's per-run limit. Every worker "
        "recorded the NCCL backend on a CUDA device.",
        "",
    ]
    for name, limit, secs, k, n in _nccl_arms():
        s = sorted(secs)
        lines.append(
            f"- {name}: {k}/{n} within {limit} s; {s[0]:.1f} / "
            f"{(s[(n - 1) // 2] + s[n // 2]) / 2:.1f} / {s[-1]:.1f} s (min / median / max)."
        )
    parts, done, planned, early_limit = _nccl_early()
    lines += [
        f"- Earlier, `f0eb056`, fresh store, {early_limit} s limit: "
        + ", ".join(parts)
        + ". Per-run times were not recorded.",
        "",
        f"Earlier CPU record: {data['historical']}",
        "Per-run outcomes: `docs/evidence/chaos_a.json` and `gpu_runs/results/`.",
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


def render_explained(path: Path, text: str, ev: dict, chaos: dict) -> str:
    bodies = {
        "evidence": lambda: explain_evidence(ev),
        "router": explain_router,
        "router-eager": explain_router_eager,
        "chaos": lambda: explain_chaos(chaos),
        "architecture": explain_arch,
    }
    for name in EXPLAINED_DOCS[path]:
        text = _replace_block(text, name, bodies[name](), path)
    # A figure shown without its block fails, so new figures cannot skip one.
    for name, fname in FIGURE_FILES.items():
        if f"{fname})" in text and name not in EXPLAINED_DOCS[path]:
            raise SystemExit(f"{path.relative_to(ROOT)} shows {fname} without an explanation block")
    return text


# ---------------------------------------------------------------------------
# "Where it has run" table (README): one row per hardware configuration, read
# from the committed result files listed in evidence.json "runs". The GPU model,
# count, commit and pass/fail counts come from those files; a row whose declared
# hardware does not match its files makes the generator fail.
# ---------------------------------------------------------------------------
WHERE_BEGIN = "<!-- BEGIN GENERATED: where-run (docs/figures/make_figures.py) -->"
WHERE_END = "<!-- END GENERATED: where-run -->"


ENGINE = ROOT / "moe-engine"


def _train_facts(name: str) -> dict:
    """What a training-evidence run directory shows, and which code ran each
    part, checked against the sources: the parity and convergence runs are the
    evidence harness (its ``from train import`` line gives the reused
    ``train.py`` functions); the kill and resume run is ``train.py`` itself,
    launched by ``kill_resume.py`` under torchrun, whose stored output must
    hold ``train.py``'s "Resumed at step" line once per rank."""
    import yaml

    run = GPU_RESULTS / name
    a = json.loads((run / "A.json").read_text(encoding="utf-8"))
    st = json.loads((run / "stage_result.json").read_text(encoding="utf-8"))
    harness = ENGINE / "benchmarks" / "train_evidence.py"
    m = re.search(r"^from train import ([\w, ]+)", harness.read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit(f"{harness.relative_to(ROOT)}: no 'from train import' line")
    reused = sorted(x.strip() for x in m.group(1).split(","))
    driver = (ENGINE / "benchmarks" / "kill_resume.py").read_text(encoding="utf-8")
    log_line = 'logging.info("Resumed at step %d"'
    if 'str(ROOT / "train.py")' not in driver or log_line not in (ENGINE / "train.py").read_text(
        encoding="utf-8"
    ):
        raise SystemExit("kill_resume.py no longer launches train.py, or train.py's resume line changed")
    resumed = re.findall(r"Resumed at step (\d+)", (run / "K" / "torchrun.out").read_text())
    gpus = [g.split(",")[0] for g in st["env"]["nvidia_smi"]]
    if len(resumed) != len(gpus) or len(set(resumed)) != 1:
        raise SystemExit(f"{name}: expected one 'Resumed at step' line per rank, got {resumed}")
    cfg = yaml.safe_load((ENGINE / "configs" / "evidence_t4.yaml").read_text(encoding="utf-8"))
    return {
        "steps": len(a["loss"]),
        "layout": a["layout"],
        "reused": reused,
        "resumed_at": int(resumed[0]),
        "model": cfg["model"],
        "commit": st["commit"][:7],
        "gpus": gpus,
    }


def _train_ran(name: str) -> str:
    f = _train_facts(name)
    return (
        f"**Training:** one {f['steps']}-step run, tiny model. Parity, convergence: evidence "
        "harness. Kill and resume: `train.py`"
    )


TRAIN_ROW = "| `train.py` loop |"


def render_train_row(ev: dict) -> str:
    """The `train.py` row of the status.md component table."""
    run = next(r for r in ev["runs"] if r.get("kind") == "train")
    name = run["files"][0][0]
    f = _train_facts(name)
    smoke = next(r for r in ev["matrix"]["rows"] if r["name"] == "train.py loop")["cells"][2]
    smoke_commits = [c.strip(" `") for c in smoke[2].lstrip("@ ").split(",")]
    lay, md = f["layout"], f["model"]
    reused = ", ".join(f"`{x}`" for x in f["reused"])
    return (
        f"{TRAIN_ROW} ✅ Smoke run: CPU, 1 rank; 1× T4. ✅ {len(f['gpus'])}× T4, NCCL, "
        f"dp={lay['dp']} × ep={lay['ep']}: one {f['steps']}-step run, tiny model | "
        "Manual: `test_smoke_e2e.py`, `moe train --smoke`; 1× T4 smoke run at "
        + " and ".join(f"`{c}`" for c in smoke_commits)
        + f" (`train.py --smoke`, rc 0). {len(f['gpus'])}× T4 at `{f['commit']}`: parity and "
        "convergence ran in the evidence harness (`benchmarks/train_evidence.py`), which reuses "
        f"`train.py`'s {reused}; kill and resume ran `train.py` itself under torchrun "
        f"(`benchmarks/kill_resume.py`), every rank logging \"Resumed at step {f['resumed_at']}\" "
        "([results](evidence/train_evidence_results.md)) | Tiny model: hidden "
        f"{md['hidden_dim']}, {md['num_layers']} layers, {md['num_experts']} experts, float32; "
        "one run. No CI job runs it |"
    )


def _torn_facts(name: str) -> dict:
    """The torn-checkpoint run (gpu_runs/results/<name>.json): run T and its
    control T_ctl, from the launch record with the returned result."""
    d = json.loads((GPU_RESULTS / f"{name}.json").read_text(encoding="utf-8"))
    res = d["result"]
    t, c = res["files"]["T/result.json"], res["files"]["T_ctl/result.json"]
    gpus = [g.split(",")[0] for g in res["env"]["nvidia_smi"]]
    tmp = [f for f in t["kill"]["torn_files"] if f.endswith(".pt.tmp")]
    if len(tmp) != 1:
        raise SystemExit(f"{name}: expected one partial .tmp at the kill, got {tmp}")
    kill_rank = int(re.search(r"rank=(\d+)", tmp[0]).group(1))
    others = sorted(
        f"rank={r:06d}{s}" for r in range(len(gpus)) if r != kill_rank for s in (".pt", ".meta.json")
    )

    def valid(r: dict) -> bool:
        k = r["kill"]
        return (
            bool(k.get("killed"))
            and len(set(r["attempt_dirs"])) == 2
            and sorted(k["torn_files"]) == sorted(others + tmp)
        )

    resumed = {segs[1][0][0] for segs in t["per_rank"].values() if len(segs) > 1}
    rules = [valid(t)] + [t[f"R{i}_pass"] for i in range(1, 5)]
    ov = [v["max_abs"] for v in t["R4_overlap"].values()]
    return {
        "gpus": gpus,
        "commit": d["commit"][:7],
        "kill_rank": kill_rank,
        "torn_step": t["torn_save_step"],
        "resumed_at": resumed.pop() if len(resumed) == 1 else None,
        "rules": rules,
        "control_failed_T2": valid(c) and not c["R2_pass"],
        "max_abs": max(ov) if ov and None not in ov else None,
    }


def _torn_result(name: str) -> str:
    f = _torn_facts(name)
    return (
        f"{sum(f['rules'])}/{len(f['rules'])} rules passed; control "
        + ("failed as required" if f["control_failed_T2"] else "did not fail (invalid)")
    )


def _torn_ran(name: str) -> str:
    f = _torn_facts(name)
    return (
        f"**Recovery:** rank {f['kill_rank']} killed during its checkpoint write, one run, "
        "one kill point"
    )


CKPT_ROW = "| Checkpointing |"


def render_ckpt_row(ev: dict) -> str:
    """The Checkpointing row of the status.md component table."""
    name = next(r for r in ev["runs"] if r.get("kind") == "torn")["files"][0][0]
    f = _torn_facts(name)
    n = len(f["gpus"])
    return (
        f"{CKPT_ROW} ✅ CPU; ✅ {n}× T4, NCCL: one run, rank {f['kill_rank']} killed during its "
        f"step-{f['torn_step']} save | Push CI: `test_elastic*.py`; `test_torn_checkpoint.py` kills "
        "one of 4 Gloo ranks during its save. Manual: `test_smoke_e2e.py`. "
        f"{n}× T4 at `{f['commit']}`: every rank resumed at step {f['resumed_at']}, after the "
        f"newest complete step; re-run losses max \\|Δ\\| {f['max_abs']:.1e}; the control with the "
        "step choice before the fix "
        + ("failed as required" if f["control_failed_T2"] else "did not fail (invalid run)")
        + " ([results](evidence/torn_checkpoint_results.md)) | Local and `file://` tiers in CI; "
        "S3 tier only under moto, manual. A resume uses the newest step every rank wrote "
        "completely ([before and after the fix](evidence/torn_checkpoint/)). GPU scope: one run, "
        f"{n}× T4, rank {f['kill_rank']} only, one kill point. The rule assumes one store that "
        "holds every rank's files (one node, or a filesystem shared by all nodes); node-local "
        "checkpoint directories on several nodes are not covered |"
    )


def _train_run(name: str) -> tuple:
    """(gpus, short commit, result) of a training-evidence run directory."""
    run = GPU_RESULTS / name
    st = json.loads((run / "stage_result.json").read_text(encoding="utf-8"))
    v = json.loads((run / "verdict.json").read_text(encoding="utf-8"))
    k = json.loads((run / "K" / "result.json").read_text(encoding="utf-8"))
    kc = json.loads((run / "K_ctl" / "result.json").read_text(encoding="utf-8"))
    rules = [v["parity"]["P1_pass"], v["parity"]["P2_pass"], v["convergence"]["C1_pass"],
             v["convergence"]["C2_pass"]] + [k[f"R{i}_pass"] for i in range(1, 5)]
    controls = [v["broken_control"]["fails_P1"], kc["fails_R4"]]
    result = (f"{sum(rules)}/{len(rules)} rules passed; {sum(controls)}/{len(controls)} "
              "controls failed as required")
    gpus = [g.split(",")[0] for g in st["env"]["nvidia_smi"]]
    return gpus, st["commit"][:7], result


def _run_result(kind: str, files: list) -> str:
    if kind == "train":
        return "; ".join(_train_run(name)[2] for name, _ in files)
    if kind == "torn":
        return "; ".join(_torn_result(name) for name, _ in files)
    if kind == "per_file":
        each = [_run_result("pytest", [f]) for f in files if f[1]]
        if len(set(each)) == 1:
            return f"{each[0]} in each of {len(each)} runs"
        return "; ".join(each)
    passed = failed = 0
    parts = []
    for name, steps in files:
        d = json.loads((GPU_RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        r = d["result"]
        if kind == "trace":
            s = r["summary"]
            ov = max(x["overlap_us"] for m in ("on", "off") for x in s[m])
            parts.append(
                ("controls valid" if s["controls_valid"] else "controls invalid")
                + f"; layer comm/compute overlap {ov:g} µs"
            )
            continue
        if kind == "chaos":
            names = {0: "fresh store", 1: "torchrun default"}
            for i in steps:
                st = r["steps"][i]
                ok = sum(1 for x in st["runs"] if x["outcome"] == "pass")
                parts.append(f"{names[i]} {ok}/{len(st['runs'])} within {st['limit_s']} s")
            continue
        for i in steps:
            summ = r["steps"][i].get("summary", "")
            per = r["steps"][i].get("per_test")
            if per is not None:
                passed += sum(1 for x in per if x["outcome"] == "passed")
                failed += sum(1 for x in per if x["outcome"] == "failed")
                continue
            m = re.search(r"(\d+) passed", summ)
            f = re.search(r"(\d+) failed", summ)
            passed += int(m.group(1)) if m else 0
            failed += int(f.group(1)) if f else 0
    if kind in ("trace", "chaos"):
        return "; ".join(parts)
    return f"{passed} passed" + (f", {failed} failed" if failed else "")


def _where_rows(ev: dict) -> list:
    """(hardware, what ran, result, commits) per evidence.json run, checked against its files."""
    out = []
    for run in ev["runs"]:
        model, count = run["hardware"].split(" ×")
        commits = []
        for name, _ in run["files"]:
            if run.get("kind") == "train":
                gpus, commit, _ = _train_run(name)
            elif run.get("kind") == "torn":
                f = _torn_facts(name)
                gpus, commit = f["gpus"], f["commit"]
            else:
                d = json.loads((GPU_RESULTS / f"{name}.json").read_text(encoding="utf-8"))
                gpus, commit = d["result"]["env"]["gpus"], d["commit"]
            if len(gpus) != int(count) or not all(model in g for g in gpus):
                raise SystemExit(
                    f"evidence.json runs: {run['hardware']} does not match {name}: {gpus}"
                )
            commits.append(commit)
        kind = run.get("kind")
        first = run["files"][0][0]
        ran = (
            _train_ran(first) if kind == "train" else _torn_ran(first) if kind == "torn" else run["ran"]
        )
        out.append((run["hardware"], ran, _run_result(run.get("kind", "pytest"), run["files"]), commits))
    return out


def render_where_run(ev: dict) -> str:
    rows = ["| Hardware | What ran | Result | Commit |", "|---|---|---|---|"]
    for hw, ran, result, commits in _where_rows(ev):
        rows.append(f"| {hw} | {ran} | {result} | {', '.join(f'`{c}`' for c in commits)} |")
    note = (
        "All GPU runs are on one node (Modal). Counts are tests that ran; tests that need a "
        "different GPU count than the run had were skipped, and full counts are in "
        "`docs/status.md`. Results are read from `gpu_runs/results/`; costs are in "
        "`gpu_runs/ledger.md`."
    )
    return "\n".join([WHERE_BEGIN, "", *rows, "", note, "", WHERE_END])


TPRED = ROOT / "docs" / "evidence" / "tp_grad_reduce_dtype" / "grads.json"
TPRED_SVG = ROOT / "docs" / "figures" / "tp_grad_reduce_dtype.svg"
TPRED_TITLE = "bf16 vs float32 TP gradient all-reduce under FSDP2"
TPRED_SUB = "Tiny MoE model, CPU over Gloo, torch 2.14.1; median of 3 seeds per dot"


def render_tpred_svg() -> str:
    data = json.loads(TPRED.read_text(encoding="utf-8"))
    layouts = []
    for r in data["rows"]:
        if (r["dp"], r["tp"]) not in layouts:
            layouts.append((r["dp"], r["tp"]))

    def med(vals: list) -> float:
        v = sorted(vals)
        return v[len(v) // 2]

    lo, hi = 1e-4, 1e-1
    x0, x1 = 196, 600

    def xpos(v: float) -> float:
        return round(
            x0
            + (math.log10(v) - math.log10(lo))
            / (math.log10(hi) - math.log10(lo))
            * (x1 - x0),
            1,
        )

    row_h, group_gap, top = 24, 30, 112
    classes = [("norm", "Norm weights"), ("router", "Router weights")]
    h = top + len(classes) * (len(layouts) * row_h + group_gap) + 56
    c = Canvas("tp_grad_reduce_dtype.svg", W)
    c.text(16, 26, TPRED_TITLE, 16, bold=True)
    c.text(16, 45, TPRED_SUB, 12, "t2")
    c.text(
        16, 61, "Gradient error relative to a float64 reference, log scale.", 12, "t2"
    )
    c.add('<circle class="pt base" cx="24" cy="80" r="5"/>')
    c.text(34, 84, "error of the bf16 step with a float32 TP all-reduce", 11, "t2")
    c.add('<circle class="pt add" cx="24" cy="96" r="5"/>')
    c.text(
        34,
        100,
        "extra difference from running the TP all-reduce in bf16 (stock)",
        11,
        "t2",
    )
    y = top
    y_end = h - 56
    for t in (1e-4, 1e-3, 1e-2, 1e-1):
        tx = xpos(t)
        c.add(f'<line class="grid" x1="{tx}" x2="{tx}" y1="{top - 8}" y2="{y_end}"/>')
        c.text(
            tx, y_end + 16, f"{t:.0e}".replace("e-0", "e-"), 11, "t2", anchor="middle"
        )
    c.text(W - 16, top - 12, "total error, stock ÷ float32", 11, "t2", anchor="end")
    for key, label in classes:
        c.text(16, y + 4, label, 13, bold=True, box=(16, x0 - 8))
        y += 14
        for dp, tp in layouts:
            rs = [r for r in data["rows"] if (r["dp"], r["tp"]) == (dp, tp)]
            base = med([r[key]["e_B"] for r in rs])
            add = med([r[key]["A_minus_B_over_R"] for r in rs])
            ratio = med([r[key]["ratio_A_over_B"] for r in rs])
            cy = y + row_h / 2
            c.text(28, cy + 4, f"dp {dp} × tp {tp}", 12, box=(16, x0 - 8))
            c.add(
                f'<line class="link" x1="{xpos(add)}" x2="{xpos(base)}" y1="{cy}" y2="{cy}"/>'
            )
            c.add(f'<circle class="pt base" cx="{xpos(base)}" cy="{cy}" r="5"/>')
            c.add(f'<circle class="pt add" cx="{xpos(add)}" cy="{cy}" r="5"/>')
            c.text(W - 16, cy + 4, f"×{ratio:.3f}", 12, anchor="end")
            y += row_h
        y += group_gap - 14
    c.text(
        16, h - 14, "Source: docs/evidence/tp_grad_reduce_dtype/grads.json", 10, "t2"
    )
    return c.svg(
        h,
        TPRED_TITLE,
        "For norm and router weights at five dp x tp layouts, the gradient error of a bf16 step with a "
        "float32 TP all-reduce (about 1e-2 to 7e-2) and the extra difference when that all-reduce runs "
        "in bf16 (1.4e-3 to 3.4e-3), on a log axis, with the ratio of total errors (1.00 to 1.03).",
        ".link{stroke:#c3c2b7;stroke-width:2}.pt{stroke:#fcfcfb;stroke-width:1.5}"
        ".base{fill:#2a78d6}.add{fill:#d97a2a}",
        ".link{stroke:#383835}.pt{stroke:#1a1a19}.base{fill:#3987e5}.add{fill:#e8893a}",
    )


WHERE_SVG = ROOT / "docs" / "figures" / "where_it_ran.svg"
WHERE_TITLE = "Where moe-engine has run on GPUs"


def render_where_svg(ev: dict) -> str:
    """The README "Where it has run" table as a figure, from the same rows."""
    x_hw, x_what, x_res, x_commit = 104, 178, 330, W - 16
    res_w = x_commit - 70 - x_res
    row_h, top = 40, 100
    rows = _where_rows(ev)
    h = top + row_h * len(rows) + 40
    c = Canvas("where_it_ran.svg", W)
    c.text(16, 26, WHERE_TITLE, 16, bold=True)
    c.text(
        16, 45, "One row per hardware and purpose, read from gpu_runs/results/. "
        "All on one node (Modal).", 12, "t2",
    )
    for x, label, anc in ((16, "GPUs", "start"), (x_what, "What it tested", "start"),
                          (x_res, "Result", "start"), (x_commit, "Commit", "end")):
        c.text(x, top - 18, label, 11, "t2", anchor=anc, bold=True)
    c.add(f'<line class="grid" x1="16" x2="{W - 16}" y1="{top - 10}" y2="{top - 10}"/>')
    prev = None
    for i, (hw, ran, result, commits) in enumerate(rows):
        y = top + i * row_h
        cy = y + row_h / 2
        n = int(hw.split(" ×")[1])
        purpose = re.match(r"\*\*(.+?):\*\*", ran).group(1)
        group = "Single GPU" if n == 1 else purpose
        if prev is not None and group != prev:
            c.add(f'<line class="grid" x1="16" x2="{W - 16}" y1="{y}" y2="{y}"/>')
        prev = group
        for k in range(n):
            c.add(f'<rect class="{"gpu" if n > 1 else "gpu1"}" x="{16 + k * 9}" y="{cy - 10}" '
                  f'width="7" height="20"/>')
        c.text(x_hw, cy + 5, hw, 13, bold=True, box=(x_hw, x_what - 6))
        c.text(x_what, cy + 4, purpose, 12, box=(x_what, x_res - 6))
        lines = wrap(result, res_w, 12)
        for j, ln in enumerate(lines):
            c.text(x_res, cy + 4 - 7 * (len(lines) - 1) + 14 * j, ln, 12, box=(x_res, x_res + res_w))
        for j, cm in enumerate(commits):
            c.text(x_commit, cy + 4 - 6 * (len(commits) - 1) + 12 * j, cm, 10, "t2", anchor="end")
    c.text(
        16, h - 14, "Source: docs/evidence/evidence.json and gpu_runs/results/, the same rows as "
        "README \"Where it has run\".",
        10, "t2",
    )
    return c.svg(
        h,
        WHERE_TITLE,
        "Each GPU configuration moe-engine has run on, what the run tested, its result and commit; "
        "one block per GPU.",
        ".gpu{fill:#2a78d6}.gpu1{fill:#2a78d6;fill-opacity:0.55}",
        ".gpu{fill:#3987e5}.gpu1{fill:#3987e5}",
    )


def render_where_block(text: str, ev: dict) -> str:
    if WHERE_BEGIN not in text or WHERE_END not in text:
        raise SystemExit("README.md: where-run block markers not found")
    head, rest = text.split(WHERE_BEGIN, 1)
    _, tail = rest.split(WHERE_END, 1)
    return head + render_where_run(ev) + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check", action="store_true", help="fail if outputs are stale or text overflows"
    )
    args = ap.parse_args()
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    chaos = json.loads(CHAOS.read_text(encoding="utf-8"))
    status = render_status(ev, STATUS_MD.read_text(encoding="utf-8"))
    status = render_explained(STATUS_MD, status, ev, chaos)
    readme = render_explained(README_MD, README_MD.read_text(encoding="utf-8"), ev, chaos)
    readme = render_where_block(readme, ev)
    results = render_explained(RESULTS_MD, RESULTS_MD.read_text(encoding="utf-8"), ev, chaos)
    targets = {
        SVG_OUT: render_svg(ev),
        ROUTER_SVG: render_router_svg(),
        ROUTER_EAGER_SVG: render_router_eager_svg(),
        CHAOS_SVG: render_chaos_svg(chaos),
        ARCH_SVG: render_arch_svg(),
        WHERE_SVG: render_where_svg(ev),
        TPRED_SVG: render_tpred_svg(),
        STATUS_MD: status,
        README_MD: readme,
        RESULTS_MD: results,
    }
    for o in OVERFLOWS:
        print(f"text overflow: {o}")
    stale = [p for p, text in targets.items() if not p.exists() or p.read_text("utf-8") != text]
    if args.check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run python docs/figures/make_figures.py)")
        return 1 if (stale or OVERFLOWS) else 0
    for p in stale:
        p.write_text(targets[p], encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)}")
    return 1 if OVERFLOWS else 0


if __name__ == "__main__":
    sys.exit(main())
