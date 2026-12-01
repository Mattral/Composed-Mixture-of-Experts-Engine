"""Entry point for the ``moe`` console script.

The Typer CLI lives in ``scripts/cli.py`` and launches ``train.py`` and
``benchmarks/run_benchmark.py`` from the source tree, so the console script
works only for an install from a source checkout (``pip install -e .``).
For any other install it exits with status 1 and says so.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

__all__ = ["main", "cli_script_path"]


def cli_script_path() -> Path:
    """Path of ``scripts/cli.py`` in the source tree this package was installed from."""
    return Path(__file__).resolve().parent.parent / "scripts" / "cli.py"


def main() -> None:
    script = cli_script_path()
    if not script.is_file():
        sys.stderr.write(
            f"moe: {script} not found. The moe command runs from a source checkout; "
            "install with `pip install -e .` from the repository's moe-engine directory.\n"
        )
        sys.exit(1)
    app = runpy.run_path(str(script), run_name="moe_cli")["app"]
    app(prog_name="moe")
