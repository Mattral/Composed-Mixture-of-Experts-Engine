"""A healthy training job must never be sent into recovery by ``train.py``.

With a GPU, ``train.py`` starts its process group on NCCL only. There
``dist.monitored_barrier`` raises at once, because it needs a CPU-capable
backend. A health check built on it therefore fails on every call although
every rank is alive.

This runs the real ``train.main()`` on two Gloo ranks under the same
conditions: the barrier raises NCCL's error, and every clock reading of the
elastic module is an hour after the last one, far past the grace period.
Nobody dies, so the job has to log every step once and exit 0.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.cpu

ROOT = Path(__file__).resolve().parents[1]
WORLD = 2
STEPS = 210  # catches a check that runs at least every 200 steps; it was every 50

WORKER = """
import itertools, sys, time, types
import torch.distributed as dist
from pkg.elastic import fault_monitor

def nccl_only_barrier(*args, **kwargs):
    raise ValueError("monitored_barrier requires a group with a CPU-capable backend (e.g. GLOO).")

hours = itertools.count()
dist.monitored_barrier = nccl_only_barrier
fault_monitor.time = types.SimpleNamespace(
    time=lambda: time.time() + 3600 * next(hours), perf_counter=time.perf_counter
)
import train
sys.argv = ["train.py", *sys.argv[1:]]
train.main()
"""


def _config(work: Path) -> Path:
    d = yaml.safe_load((ROOT / "configs" / "evidence_t4.yaml").read_text())
    d["model"].update(hidden_dim=32, ffn_dim=64, sequence_length=8)
    d["training"].update(micro_batch_size=2, global_batch_size=4, ckpt_interval=20)
    d["parallelism"].update(data_parallel=1, expert_parallel=WORLD)
    d["checkpoint"].update(local_dir=str(work / "ckpts"), remote_uri=f"file://{work / 'remote'}")
    d["telemetry"].update(
        log_dir=str(work / "logs"),
        tensorboard_dir=str(work / "logs" / "tb"),
        json_path=str(work / "step.jsonl"),
    )
    out = work / "config.yaml"
    out.write_text(yaml.safe_dump(d))
    return out


def test_healthy_job_is_never_recovered_multiprocess(tmp_path: Path) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(WORLD),
        GLOO_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="",
    )
    args = ["--config", str(_config(tmp_path)), "--max-steps", str(STEPS), "--no-wandb"]
    logs = [tmp_path / f"rank{r}.log" for r in range(WORLD)]
    procs = []
    try:
        for r, log in enumerate(logs):
            with log.open("w") as f:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-c", WORKER, *args],
                        cwd=ROOT,
                        env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                )
        rcs = []
        for p in procs:
            try:
                rcs.append(p.wait(timeout=120))
            except subprocess.TimeoutExpired:
                rcs.append("timeout")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()

    for r, log in enumerate(logs):
        text = log.read_text()
        assert "entering recovery" not in text, (
            f"rank {r} of a healthy job entered recovery (exit codes {rcs}):\n{text[-3000:]}"
        )
        assert "monitored_barrier failed" not in text, "a check that can never pass still runs"
    assert rcs == [0] * WORLD, logs[0].read_text()[-3000:]
    records = [json.loads(ln) for ln in (tmp_path / "step.jsonl").read_text().splitlines()]
    for r in range(WORLD):
        assert [x["step"] for x in records if x["rank"] == r] == list(range(STEPS))
