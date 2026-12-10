"""Torn-checkpoint run on Modal: 4x T4, run T and its control T_ctl.

Pre-registration: docs/evidence/torn_checkpoint_prereg.md. A separate app
from ``train_evidence_modal.py`` so that running it creates no Volume (that
app mounts one, and ``modal run`` creates the objects of every function in
the app it runs). Results come back as the function's JSON return value and
are written to ``gpu_runs/results/torn_t4x4-<commit>.json``.

Everything else is shared with ``train_evidence_modal.py``: the image (only
git-tracked files, checked by SHA-256 in the container), the preflight
(clean tree, HEAD = origin/main, CI green, corpus hashes), ``retries=0``,
``max_containers=1``, the hard timeout and the scheduling stop-loss.

    .venv/bin/modal run --detach gpu_runs/torn_checkpoint_modal.py --stop-after 1800
"""

from __future__ import annotations

import modal
import train_evidence_modal as te

app = modal.App(
    "moe-engine-torn-checkpoint",
    image=te.image.add_local_python_source("train_evidence_modal"),
)


@app.function(**te._opts("torn_t4x4"))
def torn_t4x4(commit: str, expected: dict, signal=None) -> str:
    return te._run("torn_t4x4", commit, None, lambda: None, expected, signal)


@app.local_entrypoint()
def main(stop_after: int = te.SCHEDULE_STOP_S):
    """``--stop-after``: seconds to wait for a container before the stop-loss
    cancels the call and stops the app (default 600)."""
    te.launch(app, torn_t4x4, "torn_t4x4", stop_after, None)
