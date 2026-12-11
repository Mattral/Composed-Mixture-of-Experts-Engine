"""Write the ledger's "Running total billed" line from its Billed column.

The total is the sum of every settled amount in the Billed column, with a
breakdown by date. A row whose Billed cell has no dollar amount (for example
"not settled") is counted and named, never estimated.

    python3 gpu_runs/ledger_total.py           # rewrite the line
    python3 gpu_runs/ledger_total.py --check   # exit 1 if the line is out of date
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

LEDGER = Path(__file__).resolve().parent / "ledger.md"
PREFIX = "Running total billed:"
AMOUNT = re.compile(r"^\$(\d+(?:\.\d+)?)")
NO_COST = ("not listed",)  # apps the bill has no line for and that never ran a container


def _rows(text: str):
    head = None
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if head is None:
            head = cells
            continue
        if set(line) <= set("|- "):
            continue
        yield dict(zip(head, cells))


def render(text: str) -> str:
    by_day: dict[str, float] = defaultdict(float)
    unsettled = []
    for row in _rows(text):
        billed, day = row["Billed"], row["Date (UTC)"]
        m = AMOUNT.match(billed)
        if m:
            by_day[day] += float(m.group(1))
        elif billed not in NO_COST:
            unsettled.append(f"{day} {row['Modal app']}")
    total = sum(by_day.values())
    days = ", ".join(f"{d} ${v:.2f}" for d, v in sorted(by_day.items()))
    line = (
        f"{PREFIX} ${total:.2f} (the sum of the Billed column, written by "
        f"`gpu_runs/ledger_total.py`; by date: {days})."
    )
    if unsettled:
        line += f" Not settled, not in the total: {'; '.join(unsettled)}."
    else:
        line += " Every row is settled."
    return line


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = LEDGER.read_text()
    lines = text.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln.startswith(PREFIX)]
    if len(idx) != 1:
        sys.exit(f"expected one line starting with {PREFIX!r} in {LEDGER}, found {len(idx)}")
    new = render(text)
    if args.check:
        if lines[idx[0]] != new:
            print(f"{LEDGER.name}: running total out of date; run gpu_runs/ledger_total.py")
            return 1
        return 0
    lines[idx[0]] = new
    LEDGER.write_text("\n".join(lines))
    print(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
