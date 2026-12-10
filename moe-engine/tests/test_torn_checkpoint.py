"""A restart must never pick a checkpoint step that not every rank wrote.

``AsyncCheckpointer`` writes one ``.pt`` and one ``.meta.json`` per rank and
step, each with write-to-``.tmp``-then-rename. A rank killed while saving
leaves the other ranks' files for that step and its own ``.tmp`` file. A
resume has to pick the newest step that every rank completed, and pruning
must never delete that step while a newer one is still incomplete.

``test_kill_rank_during_save_multiprocess`` does this with real processes:
4 Gloo ranks train, checkpoint at step 10, and rank 2 is SIGKILLed in the
middle of its step-20 write. The deterministic tests below build the same
file layouts by hand.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from torch import nn

from pkg.elastic.fault_monitor import AsyncCheckpointer, LocalNVMeAdapter

pytestmark = pytest.mark.cpu

WORKER = Path(__file__).with_name("_torn_ckpt_worker.py")
WORLD = 4


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(phase: str, root: Path) -> list:
    port = _free_port()
    env = dict(os.environ, PYTHONPATH=str(WORKER.parent.parent), GLOO_SOCKET_IFNAME="lo")
    return [
        subprocess.Popen(
            [
                sys.executable,
                str(WORKER),
                phase,
                "--root",
                str(root),
                "--rank",
                str(r),
                "--world",
                str(WORLD),
                "--port",
                str(port),
            ],
            env=env,
        )
        for r in range(WORLD)
    ]


def _wait_for(paths: list, timeout: float) -> None:
    end = time.monotonic() + timeout
    while not all(p.exists() for p in paths):
        if time.monotonic() > end:
            raise AssertionError(
                f"timed out waiting for {[str(p) for p in paths if not p.exists()]}"
            )
        time.sleep(0.05)


def test_kill_rank_during_save_multiprocess(tmp_path: Path) -> None:
    procs = _launch("save", tmp_path)
    try:
        others = [r for r in range(WORLD) if r != 2]
        _wait_for([tmp_path / "stalled"] + [tmp_path / f"saved20_r{r}" for r in others], 120)
        for r in others:
            assert procs[r].wait(timeout=60) == 0
        os.kill(procs[2].pid, signal.SIGKILL)
        procs[2].wait(timeout=30)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()

    step20 = tmp_path / "store" / "ckpts" / "step=000020"
    present = sorted(p.name for p in step20.iterdir())
    # The torn layout: ranks 0, 1, 3 complete, rank 2 only a partial .tmp.
    assert "rank=000002.pt.tmp" in present and "rank=000002.pt" not in present, present
    for r in (0, 1, 3):
        assert f"rank={r:06d}.pt" in present and f"rank={r:06d}.meta.json" in present, present

    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(tmp_path / "store")), None, workers=1)
    latest = ckpt.latest_step()
    ckpt.shutdown(drain=False)
    assert latest == 10, f"resume would pick step {latest}; rank 2 never wrote step 20"

    procs = _launch("resume", tmp_path)
    try:
        for p in procs:
            assert p.wait(timeout=120) == 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    for r in range(WORLD):
        out = json.loads((tmp_path / f"resume_r{r}.json").read_text())
        assert "error" not in out, out
        assert out["latest"] == 10 and out["state_equal"] and out["probe_equal"], out


# ---------------------------------------------------------------------------
# Deterministic layouts, single process
# ---------------------------------------------------------------------------
def _save_ranks(root: Path, step: int, ranks, retention: int = 8) -> AsyncCheckpointer:
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(root)), None, retention=retention, workers=1)
    model = nn.Linear(4, 4)
    for r in ranks:
        ckpt.save(model, None, step, rank=r, extra_meta={"world_size": WORLD})
    ckpt._q.join()
    return ckpt


def _latest(root: Path):
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(root)), None, workers=1)
    try:
        return ckpt.latest_step()
    finally:
        ckpt.shutdown(drain=False)


def test_rank_missing_from_newest_step(tmp_path: Path) -> None:
    _save_ranks(tmp_path, 10, range(WORLD)).shutdown()
    _save_ranks(tmp_path, 20, [0, 1, 3]).shutdown()
    (tmp_path / "ckpts" / "step=000020" / "rank=000002.pt.tmp").write_bytes(b"partial")
    assert _latest(tmp_path) == 10


def test_orphan_tmp_only(tmp_path: Path) -> None:
    _save_ranks(tmp_path, 10, range(WORLD)).shutdown()
    d = tmp_path / "ckpts" / "step=000020"
    d.mkdir(parents=True)
    (d / "rank=000000.pt.tmp").write_bytes(b"partial")
    assert _latest(tmp_path) == 10


def test_meta_missing_for_one_rank(tmp_path: Path) -> None:
    _save_ranks(tmp_path, 10, range(WORLD)).shutdown()
    _save_ranks(tmp_path, 20, range(WORLD)).shutdown()
    (tmp_path / "ckpts" / "step=000020" / "rank=000001.meta.json").unlink()
    assert _latest(tmp_path) == 10


def test_load_fails_without_meta(tmp_path: Path) -> None:
    _save_ranks(tmp_path, 10, range(WORLD)).shutdown()
    (tmp_path / "ckpts" / "step=000010" / "rank=000001.meta.json").unlink()
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(tmp_path)), None, workers=1)
    with pytest.raises(FileNotFoundError):
        ckpt.load(nn.Linear(4, 4), None, 10, rank=1)
    ckpt.shutdown(drain=False)


def test_prune_keeps_newest_complete_step(tmp_path: Path) -> None:
    # retention=1: one checkpointer writes all ranks of step 10, then only
    # rank 0 of step 20. Step 20 is incomplete, so step 10 must survive.
    ckpt = _save_ranks(tmp_path, 10, range(WORLD), retention=1)
    ckpt.save(nn.Linear(4, 4), None, 20, rank=0, extra_meta={"world_size": WORLD})
    ckpt._q.join()
    step10 = tmp_path / "ckpts" / "step=000010"
    assert all((step10 / f"rank={r:06d}.pt").exists() for r in range(WORLD))
    assert _latest(tmp_path) == 10
    # Once every rank has written step 20, step 10 is pruned (retention=1).
    for r in range(1, WORLD):
        ckpt.save(nn.Linear(4, 4), None, 20, rank=r, extra_meta={"world_size": WORLD})
    ckpt._q.join()
    ckpt.shutdown()
    assert _latest(tmp_path) == 20
    assert not list(step10.glob("rank=*.pt")) if step10.exists() else True


def test_single_process_save_without_world_size(tmp_path: Path) -> None:
    # No process group and no world_size in the meta: a one-rank checkpoint.
    ckpt = AsyncCheckpointer(LocalNVMeAdapter(str(tmp_path)), None, workers=1)
    ckpt.save(nn.Linear(4, 4), None, 5)
    ckpt.shutdown()
    assert _latest(tmp_path) == 5


def test_warns_when_no_step_is_complete(tmp_path: Path, caplog) -> None:
    # Only a torn step: the restart would start from step 0, so it must say so
    # and name the step and the missing files.
    _save_ranks(tmp_path, 20, [0, 1, 3]).shutdown()
    (tmp_path / "ckpts" / "step=000020" / "rank=000002.pt.tmp").write_bytes(b"partial")
    with caplog.at_level(logging.WARNING, logger="moe_engine.elastic"):
        assert _latest(tmp_path) is None
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(msgs) == 1, msgs
    assert "newest incomplete step 20" in msgs[0], msgs[0]
    assert "rank 2: .meta.json, .pt (.pt.tmp present)" in msgs[0], msgs[0]
    assert "rank 0" not in msgs[0] and "rank 1" not in msgs[0], msgs[0]


def test_no_warning_when_a_step_is_complete(tmp_path: Path, caplog) -> None:
    _save_ranks(tmp_path, 10, range(WORLD)).shutdown()
    _save_ranks(tmp_path, 20, [0, 1, 3]).shutdown()
    with caplog.at_level(logging.WARNING, logger="moe_engine.elastic"):
        assert _latest(tmp_path) == 10
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_no_warning_on_an_empty_store(tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="moe_engine.elastic"):
        assert _latest(tmp_path) is None
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
