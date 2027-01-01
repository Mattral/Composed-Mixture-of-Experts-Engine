"""GPU runs of moe-engine on Modal.

One function per stage. Every function has a hard timeout, no retries, at
most one container, no warm containers and no Volumes. Results come back as
the function's return value and are written to ``gpu_runs/results/``.

    .venv/bin/modal run gpu_runs/modal_app.py --stage cpu_rehearsal
    .venv/bin/modal run gpu_runs/modal_app.py --stage t4_smoke

``modal`` is a tool dependency of this directory only; it is not a
dependency of the ``moe-engine`` package.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "gpu_runs" / "results"

# Prices from `modal billing rates`, read 2027-01-01, unchanged since
# 2026-12-03 (USD per second; the 2026-12-01 figures were T4 0.000164,
# A100-80GB 0.000694, H100 0.001097).
PRICE_DATE = "2027-01-01"
GPU_PER_S = {
    "T4": 0.54 / 3600,
    "L4": 0.74 / 3600,
    "L40S": 1.99 / 3600,
    "A100-80GB": 2.69 / 3600,
    "H100": 4.29 / 3600,
}
CPU_CORE_PER_S = 0.0000131
MEM_GIB_PER_S = 0.00000222

TORCH = "torch==2.14.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"  # sm_75 (T4) to sm_90 (H100)
DEPS = [
    "numpy==2.5.4",
    "pydantic==2.14.1",
    "PyYAML==6.0.3",
    "boto3==1.43.117",
    "botocore==1.43.117",
    "psutil==7.2.2",
    "tensorboard==2.21.0",
    "pytest==9.1.1",
    "pytest-timeout==2.4.0",
    "pytest-mock==3.17.0",
    "pytest-repeat==0.9.4",
    "hypothesis==6.170.5",
    "moto==5.2.4",
    "typer==0.27.3",
]

# Heavy, rarely changing layers first; the source tree last, so a code change
# does not rebuild the torch layer.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(TORCH, index_url=TORCH_INDEX)
    .pip_install(*DEPS)
    # procps: pgrep, used by test_chaos.py's check for leftover workers.
    .apt_install("procps")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    .add_local_dir(
        REPO / "moe-engine",
        remote_path="/root/moe-engine",
        ignore=["**/__pycache__", "**/.pytest_cache", "**/*.egg-info", "_chaos_logs", "notebooks"],
    )
)

app = modal.App("moe-engine-gpu-runs", image=image)

# stage -> (gpu spec, gpu type, gpu count, cpu cores, memory GiB, timeout s, expected s)
STAGES = {
    # Expected durations are from the CPU rehearsal on 2026-12-01 (9 min for the
    # differential suite on 8 cores) plus image pull and CUDA start-up.
    "cpu_rehearsal": (None, None, 0, 8.0, 16, 1200, 600),
    "t4_smoke": ("T4", "T4", 1, 4.0, 16, 360, 120),  # cap about $0.09
    "t4x2_nccl": ("T4:2", "T4", 2, 8.0, 32, 960, 600),
    "t4x4_nccl": ("T4:4", "T4", 4, 8.0, 32, 1800, 1200),
    "a100_router": ("A100-80GB", "A100-80GB", 1, 4.0, 32, 1200, 480),
    "h100_triton": ("H100", "H100", 1, 4.0, 32, 2700, 900),
    # One 4x T4 container: FSDP2 dp=4 and empty-batch EP cases, PP over NCCL,
    # then Chaos A over NCCL x20. Hard cap 2400 s (about $2.00).
    "t4x4_bundle": ("T4:4", "T4", 4, 8.0, 32, 2400, 1150),
    # 4x H100: the 4-rank NCCL correctness suite, the 2-rank empty-batch cases
    # and the PP gradient tests. Hard cap 1400 s (about $6.39, under $6.60).
    "h100x4_nccl": ("H100:4", "H100", 4, 8.0, 32, 1400, 600),
    # Chaos A on 4x T4 over NCCL: 20 runs with a fresh store per restart, then
    # 5 with torchrun's shared store (120 s per run). Hard cap 1700 s ($1.41).
    "t4x4_chaos": ("T4:4", "T4", 4, 8.0, 32, 1700, 1220),
    # Chaos A on 4x T4 over NCCL: 20 runs with the fix (60 s each at most),
    # then 10 with torchrun's shared store (130 s each at most). Step budgets
    # are above the worst case (every run at its limit): 1240 s + 1320 s.
    # Same resources as t4x4_chaos (8 cores, 32 GiB); hard cap 2860 s ($2.38).
    "t4x4_chaos2": ("T4:4", "T4", 4, 8.0, 32, 2860, 1100),
    # 8x T4: the ep=8 degenerate-routing sweep, every case recorded (no
    # --maxfail). Hard cap 640 s ($0.95).
    "t4x8_ep8": ("T4:8", "T4", 8, 8.0, 32, 640, 200),
    # 4x H100: the 4-rank cases that did not run at fcd9582, one retry per
    # store-connect timeout. Hard cap 800 s ($3.95 at the 2026-12-03 rate).
    "h100x4_rerun": ("H100:4", "H100", 4, 8.0, 32, 800, 560),
    # ep=8 on NCCL, one node (2026-12-04 plan): control, SHA check, the 13 ep8
    # tests. Tried in this order, one at a time: T4, L4, L40S. Hard cap 690 s.
    # Profiler trace of one layer step at ep=2 on 2x L4: does any NCCL kernel run
    # at the same time as a compute kernel? Hard cap 300 s.
    "trace_l4x2": ("L4:2", "L4", 2, 4.0, 16, 300, 90),
    "ep8_t4": ("T4:8", "T4", 8, 8.0, 32, 690, 150),
    "ep8_l4": ("L4:8", "L4", 8, 8.0, 32, 690, 150),
    "ep8_l40s": ("L40S:8", "L40S", 8, 8.0, 32, 690, 150),
    # The ep=8 sweep on 8x L4, if 8x T4 cannot be scheduled. Hard cap 640 s.
    "l4x8_ep8": ("L4:8", "L4", 8, 8.0, 32, 640, 200),
    # Kernel tests only; the 75 s timeout plus start-up keeps one run near $0.098.
    "h100_kernels": ("H100", "H100", 1, 2.0, 16, 75, 45),
    # Router benchmark only, capped by its 300 s timeout (about $0.37).
    "h100_router": ("H100", "H100", 1, 2.0, 16, 300, 120),
    # train.py for 2,000 steps with nobody killed, so the run is longer than the
    # 30 s grace period of its old health check. Hard cap 420 s ($0.20).
    "health_t4x2": ("T4:2", "T4", 2, 8.0, 32, 420, 150),
    # benchmarks/kill_resume.py with both attempts longer than that grace
    # period. Hard cap 900 s ($0.70).
    "kill_long_t4x4": ("T4:4", "T4", 4, 8.0, 32, 900, 260),
}


def cost(stage: str, seconds: float) -> float:
    _, gpu, n, cores, mem, *_ = STAGES[stage]
    per_s = (GPU_PER_S[gpu] * n if gpu else 0.0) + cores * CPU_CORE_PER_S + mem * MEM_GIB_PER_S
    return per_s * seconds


# --------------------------------------------------------------------------
# Remote side
# --------------------------------------------------------------------------

WD = "/root/moe-engine"


_RESULT_WORDS = (" PASSED", " FAILED", " ERROR", " SKIPPED", " XFAIL", " XPASS")


def _stream_results(path: str, events: str | None, stop) -> None:
    """Print each test's result line from the pytest output file, and each
    store event, to this function's stdout (the local log) as it appears,
    with the container's UTC time. Only complete lines are consumed: pytest
    writes a test's name first and its result when the test ends, so a
    partial line is kept for the next pass instead of being skipped."""
    import os

    pos = {path: 0, events: 0}
    while True:
        done = stop.is_set()
        for f, tag in ((path, "case"), (events, "store-event")):
            if not f or not os.path.exists(f):
                continue
            with open(f, "rb") as fh:
                fh.seek(pos[f])
                data = fh.read()
            end = data.rfind(b"\n") + 1  # consume only complete lines
            pos[f] += end
            for raw in data[:end].splitlines():
                ln = raw.decode(errors="replace")
                if tag == "store-event" or ("::" in ln and any(w in ln for w in _RESULT_WORDS)):
                    stamp = time.strftime("%H:%M:%S", time.gmtime())
                    print(f"[{tag} live {stamp}Z] {ln.rstrip()}", flush=True)
        if done:
            return
        time.sleep(1)


def replay_results(step: dict) -> list:
    """Every per-test result in a step's JUnit XML, as "[case replay] ..."
    lines: printed by the local side after the run, so the local log holds
    all of them even if some live lines were not delivered."""
    import xml.etree.ElementTree as ET

    out = []
    if step.get("junit_xml"):
        for c in ET.fromstring(step["junit_xml"]).iter("testcase"):
            o = (
                "FAILED"
                if c.find("failure") is not None or c.find("error") is not None
                else "SKIPPED"
                if c.find("skipped") is not None
                else "PASSED"
            )
            out.append(
                f"[case replay] {c.get('classname')}::{c.get('name')} {o} ({c.get('time')} s)"
            )
    return out


def _sh(
    cmd: list,
    env: dict | None = None,
    timeout: int = 1500,
    stream_events: str | None = None,
    cwd: str | None = None,
) -> dict:
    """Run ``cmd``. With ``stream_events`` set (a path, or ""), the output goes
    to a file that a thread follows, printing each test result (and each line
    of the events file, if a path) as it happens."""
    import os
    import threading

    t0 = time.time()
    full_env = {**os.environ, **(env or {})}
    if stream_events is not None:
        full_env["PYTHONUNBUFFERED"] = "1"  # result lines reach the file as they happen
    try:
        if stream_events is None:
            p = subprocess.run(
                cmd, cwd=cwd or WD, env=full_env, capture_output=True, text=True, timeout=timeout
            )
            rc, raw = p.returncode, (p.stdout or "") + (p.stderr or "")
        else:
            out_path = "/tmp/step_output.log"
            stop = threading.Event()
            th = threading.Thread(
                target=_stream_results, args=(out_path, stream_events or None, stop), daemon=True
            )
            with open(out_path, "w") as out:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd or WD,
                    env=full_env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                th.start()
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    stop.set()
                    th.join(timeout=10)
                    raise subprocess.TimeoutExpired(
                        cmd, timeout, output=Path(out_path).read_text(errors="replace")
                    ) from None
            stop.set()
            th.join(timeout=10)
            rc, raw = proc.returncode, Path(out_path).read_text(errors="replace")
    except subprocess.TimeoutExpired as exc:
        # Keep what the step printed; the stage still returns a result.
        def _text(b):
            return b.decode(errors="replace") if isinstance(b, bytes) else (b or "")

        rc = -9
        raw = _text(exc.stdout) + _text(exc.stderr) + f"\n[step timed out after {timeout} s]\n"
    out = raw.replace("/root/moe-engine/", "")
    full = {"full_output": out[-2_000_000:]} if rc != 0 else {}
    return {
        **full,
        "cmd": " ".join(cmd),
        "env": env or {},
        "rc": rc,
        "seconds": round(time.time() - t0, 1),
        "tail": out[-6000:],
        "failure_lines": [
            ln[:400]
            for ln in out.splitlines()
            if ln.startswith(("FAILED", "ERROR")) or "Watchdog caught" in ln
        ][:60],
    }


def _env_info() -> dict:
    import platform

    import torch

    info = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "cuda_available": torch.cuda.is_available(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "capability": [
            ".".join(map(str, torch.cuda.get_device_capability(i)))
            for i in range(torch.cuda.device_count())
        ],
    }
    try:
        import triton

        info["triton"] = str(triton.__version__)
    except Exception as exc:  # noqa: BLE001
        info["triton"] = f"unavailable: {exc}"
    if torch.cuda.is_available():
        info["nccl"] = ".".join(map(str, torch.cuda.nccl.version()))
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        info["nvidia_smi"] = smi.stdout.strip().splitlines()
    return info


def _pytest(
    args: list,
    env: dict | None = None,
    timeout: int = 1500,
    stream_events: str | None = None,
    cwd: str | None = None,
) -> dict:
    r = _sh(
        [
            "python",
            "-m",
            "pytest",
            *args,
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-q",
            "-rfEsxX",
            "--tb=short",
            "--junitxml=/tmp/junit.xml",
        ],
        env=env,
        timeout=timeout,
        stream_events=stream_events,
        cwd=cwd,
    )
    junit = Path("/tmp/junit.xml")
    if junit.exists():
        r["junit_xml"] = junit.read_text().replace("/root/moe-engine/", "")
        junit.unlink()
    lines = [ln for ln in r["tail"].splitlines() if ln.strip()]
    r["summary"] = lines[-1] if lines else ""
    return r


DIFFERENTIAL = [
    "tests/test_differential.py",
    "tests/test_comm_ops.py",
    "tests/test_grad_sync.py",
    "tests/test_train_step.py",
]
# NCCL stages report every failure up to 10 instead of stopping at the first;
# a hung collective fails its test after 60 s.
NCCL_ARGS = ["--maxfail=10", "--timeout=60"]
KERNELS = [
    "tests/test_kernels.py",
    "tests/test_kernels_numerics.py",
    "tests/test_gpu_portability.py",
]


# The 21 tests that passed in step 0 of h100x4_nccl at fcd9582
# (gpu_runs/results/h100x4_nccl-fcd9582.step0.junit.xml); h100x4_rerun skips them.
H100X4_PASSED_AT_FCD9582 = [
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k1-bal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k1-bal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k1-imbal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k1-imbal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k2-bal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k2-bal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k2-imbal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E8-k2-imbal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k1-bal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k1-bal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k1-imbal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k1-imbal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k2-bal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k2-bal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k2-imbal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E5-k2-imbal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E10-k1-bal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E10-k1-bal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E10-k1-imbal-nodrop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E10-k1-imbal-drop]",
    "tests/test_differential.py::test_ep_forward_matches_dense[ep4-E10-k2-bal-nodrop]",
]


def _follow(path: str, stop) -> None:
    """Print each line appended to ``path`` as ``[chaos-run] ...`` until
    ``stop`` is set, so every run's result reaches the local log as it ends."""
    import os

    pos = 0
    while True:
        done = stop.is_set()
        if os.path.exists(path):
            with open(path) as f:
                f.seek(pos)
                for ln in f:
                    print("[chaos-run] " + ln.rstrip(), flush=True)
                pos = f.tell()
        if done:
            return
        time.sleep(2)


def _chaos_backends(step: dict) -> list:
    """Per-run ``[chaos-backend]`` records (backend and device of every
    worker's process group) from the step's JUnit XML."""
    import xml.etree.ElementTree as ET

    out = []
    if not step.get("junit_xml"):
        return out
    for case in ET.fromstring(step["junit_xml"]).iter("testcase"):
        err = case.find("system-err")
        text = err.text if err is not None and err.text else ""
        recs = [
            json.loads(ln.split("[chaos-backend] ", 1)[1])
            for ln in text.splitlines()
            if "[chaos-backend] " in ln
        ]
        passed = all(case.find(k) is None for k in ("failure", "error", "skipped"))
        out.append({"test": case.get("name"), "passed": passed, "records": recs})
    return out


def _run_stage(stage: str) -> dict:
    t_container = time.time()
    steps = []
    nccl = {"MOE_TEST_BACKEND": "nccl", "NCCL_DEBUG": "WARN"}
    if stage == "cpu_rehearsal":
        # Same image, no GPU: the Gloo path that CI runs, plus the kernel
        # tests' CPU path and the benchmark's CPU sweep.
        steps.append(_pytest([*DIFFERENTIAL, "-x", "--timeout=600"], {"GLOO_SOCKET_IFNAME": "lo"}))
        steps.append(_pytest([*KERNELS, "-x"]))
    elif stage in ("t4_smoke", "h100_triton", "a100_router"):
        steps.append(_pytest([*KERNELS, "-m", "cpu or gpu", "-x"]))
        if stage == "t4_smoke":
            steps.append(_sh(["python", "train.py", "--config", "configs/smoke.yaml", "--smoke"]))
        bench = ["python", "benchmarks/run_benchmark.py", "--cuda", "--json", "/tmp/bench.json"]
        if stage == "a100_router":
            bench.append("--baselines")
        steps.append(_sh(bench))
        steps[-1]["bench"] = json.loads(Path("/tmp/bench.json").read_text())
    elif stage == "h100x4_nccl":
        # Every 4-rank case of the differential, comm-op, grad-sync and
        # train-step tests (EP, TP, SP, FSDP2 layouts incl. dp=4, ep=4 empty
        # batch and degenerate routing), then the 2-rank empty-batch cases,
        # then the PP gradient tests. One failure ends a step. Step budgets add
        # up to 1220 s, under the stage's 1400 s hard timeout.
        args = ["--maxfail=1", "--timeout=150", "-o", "junit_logging=system-err"]
        four = {**nccl, "MOE_TEST_MIN_WORLD": "4"}
        steps.append(_pytest([*DIFFERENTIAL, *args], four, timeout=900))
        empty2 = ["tests/test_differential.py", "-k", "empty and ep2"]
        steps.append(_pytest([*empty2, *args], nccl, timeout=120))
        pp = ["tests/test_pipeline_parallel.py", "-k", "grads_match_dense"]
        steps.append(_pytest([*pp, *args], nccl, timeout=200))
    elif stage == "t4x4_chaos":
        # Every run prints the backend and device of each worker's process
        # group; a run whose backend is not CHAOS_BACKEND fails. Step budgets
        # add up to 1500 s, under the stage's 1700 s hard timeout.
        chaos = ["tests/test_chaos.py", "-k", "scenario_a", "-o", "junit_logging=system-err"]
        fixed = {"CHAOS_BACKEND": "nccl", "NCCL_DEBUG": "WARN"}
        steps.append(_pytest([*chaos, "--count=20", "--maxfail=3"], fixed, timeout=800))
        # Baseline: torchrun's default shared store. A hang is the expected
        # failure, so each run is limited to 120 s; all 5 runs are kept.
        shared = {**fixed, "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": "0", "CHAOS_A_TIMEOUT_S": "120"}
        steps.append(_pytest([*chaos, "--count=5"], shared, timeout=700))
        for s in steps:
            s["chaos_backend"] = _chaos_backends(s)
    elif stage == "t4x4_chaos2":
        import threading

        runs = "/tmp/chaos_runs.jsonl"
        stop = threading.Event()
        follower = threading.Thread(target=_follow, args=(runs, stop), daemon=True)
        follower.start()
        chaos = ["tests/test_chaos.py", "-k", "scenario_a", "-o", "junit_logging=system-err"]
        base = {"CHAOS_BACKEND": "nccl", "NCCL_DEBUG": "WARN", "CHAOS_RESULTS_JSONL": runs}
        fixed = {**base, "CHAOS_A_TIMEOUT_S": "60"}
        steps.append(_pytest([*chaos, "--count=20"], fixed, timeout=1240))
        shared = {**base, "CHAOS_A_TIMEOUT_S": "130", "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": "0"}
        steps.append(_pytest([*chaos, "--count=10"], shared, timeout=1320))
        stop.set()
        follower.join(timeout=10)
        lines = Path(runs).read_text().splitlines() if Path(runs).exists() else []
        recs = [json.loads(ln) for ln in lines if ln.strip()]
        steps[0]["runs"] = [r for r in recs if not r["share_store"]]
        steps[1]["runs"] = [r for r in recs if r["share_store"]]
        steps[0]["limit_s"], steps[1]["limit_s"] = 60, 130
        steps[0]["resources_note"] = (
            "8 cores, 32 GiB requested, as t4x4_chaos at f0eb056; both values are the "
            "requested function resources (STAGES), not measured inside the container"
        )
    elif stage in ("t4x8_ep8", "l4x8_ep8"):
        # Every case runs and is recorded; -v -v prints one line per test so
        # the tail keeps each result even if the step is cut off.
        args = ["-k", "ep8", "--timeout=150", "-v", "-v", "-o", "junit_logging=system-err"]
        env = {**nccl, "MOE_TEST_MIN_WORLD": "8"}
        steps.append(_pytest(["tests/test_differential.py", *args], env, timeout=560))
    elif stage == "h100x4_rerun":
        # The 4-rank cases of the 4x H100 run at fcd9582 that did not run, and
        # the one that failed on a store-connect timeout. No --maxfail. A case
        # whose ranks time out connecting to the store is retried once on a
        # new port; each attempt is recorded in store_events.
        deselect = [a for nid in H100X4_PASSED_AT_FCD9582 for a in ("--deselect", nid)]
        events = "/tmp/store_events.jsonl"
        env = {
            **nccl,
            "MOE_TEST_MIN_WORLD": "4",
            "MOE_TEST_STORE_RETRY": "1",
            "MOE_TEST_STORE_TIMEOUT_S": "60",
            "MOE_TEST_STORE_EVENTS": events,
        }
        args = ["--timeout=300", "-v", "-v", "-o", "junit_logging=system-err"]
        steps.append(
            _pytest([*DIFFERENTIAL, *deselect, *args], env, timeout=720, stream_events=events)
        )
        ev = Path(events)
        steps[-1]["store_events"] = (
            [json.loads(ln) for ln in ev.read_text().splitlines() if ln.strip()]
            if ev.exists()
            else []
        )
        timeouts = [e for e in steps[-1]["store_events"] if e["store_timeout"]]
        steps[-1]["store_timeouts"] = len(timeouts)
        steps[-1]["store_retries"] = sum(1 for e in steps[-1]["store_events"] if e["attempt"] == 2)
    elif stage == "h100_kernels":
        steps.append(_pytest([*KERNELS, "-m", "cpu or gpu", "-x"], timeout=60))
    elif stage == "t4x4_bundle":
        # Each step answers its own question, so a failure ends that step
        # only (--maxfail) and the next step still runs. Step budgets add up
        # to 2250 s, under the stage's 2400 s hard timeout. Chaos A gets the
        # most: 3 failures at 240 s plus 17 runs at up to 60 s is 1740 s.
        args = ["--timeout=150", "-o", "junit_logging=system-err"]
        dp4_empty = ["tests/test_differential.py", "-k", "dp4 or empty", "--maxfail=1"]
        steps.append(_pytest([*dp4_empty, *args], nccl, timeout=300))
        pp = ["tests/test_pipeline_parallel.py", "-k", "grads_match_dense", "--maxfail=1"]
        steps.append(_pytest([*pp, *args], nccl, timeout=200))
        # Scenario A x20 (240 s test timeout each); the step stops after 3 failures.
        chaos = ["tests/test_chaos.py", "-k", "scenario_a", "--count=20", "--maxfail=3"]
        chaos_env = {"CHAOS_BACKEND": "nccl", "NCCL_DEBUG": "WARN"}
        steps.append(_pytest([*chaos, "-o", "junit_logging=system-err"], chaos_env, timeout=1750))
    elif stage == "h100_router":
        bench = ["python", "benchmarks/run_benchmark.py", "--cuda", "--json", "/tmp/bench.json"]
        steps.append(_sh([*bench, "--baselines"], timeout=240))
        steps[-1]["bench"] = json.loads(Path("/tmp/bench.json").read_text())
    elif stage == "t4x2_nccl":
        # 2-rank cases; 4-rank cases skip (2 GPUs visible).
        # Stops at the first failure; the step budget keeps under the stage's
        # 960 s timeout (about $0.48 at most).
        args = ["--maxfail=1", "--timeout=150", "-o", "junit_logging=system-err"]
        steps.append(_pytest([*DIFFERENTIAL, *args], nccl, timeout=900))
    elif stage == "t4x4_nccl":
        # Degenerate-routing sweep first (forward, gradient and capacity
        # checks), then the 4-rank cases. Up to 5 failures; 150 s per test so
        # the harness's 120 s store-connect timeout can finish; each test's
        # stderr, including the per-rank [harness-store] lines, goes into the
        # JUnit XML.
        args = ["--maxfail=5", "--timeout=150", "-o", "junit_logging=system-err"]
        sweep = ["-k", "allhot or N1 or N2 or capmin"]
        # Step budgets add up to less than the stage's 1800 s hard timeout,
        # so the stage always returns its results.
        steps.append(_pytest(["tests/test_differential.py", *sweep, *args], nccl, timeout=600))
        steps.append(
            _pytest([*DIFFERENTIAL, *args], {**nccl, "MOE_TEST_MIN_WORLD": "4"}, timeout=1050)
        )
    else:
        raise ValueError(stage)
    # Time inside the container; wall-clock time on the client also counts
    # queueing for GPUs, which is not billed.
    return {"env": _env_info(), "steps": steps, "container_s": round(time.time() - t_container, 1)}


def _opts(stage: str) -> dict:
    gpu, _, _, cores, mem, timeout, _ = STAGES[stage]
    return dict(
        gpu=gpu,
        cpu=cores,
        memory=mem * 1024,
        timeout=timeout,
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=2,
    )


@app.function(**_opts("cpu_rehearsal"))
def cpu_rehearsal() -> dict:
    return _run_stage("cpu_rehearsal")


@app.function(**_opts("t4_smoke"))
def t4_smoke() -> dict:
    return _run_stage("t4_smoke")


@app.function(**_opts("t4x2_nccl"))
def t4x2_nccl() -> dict:
    return _run_stage("t4x2_nccl")


@app.function(**_opts("t4x4_nccl"))
def t4x4_nccl() -> dict:
    return _run_stage("t4x4_nccl")


@app.function(**_opts("a100_router"))
def a100_router() -> dict:
    return _run_stage("a100_router")


@app.function(**_opts("h100_router"))
def h100_router() -> dict:
    return _run_stage("h100_router")


@app.function(**_opts("t4x4_bundle"))
def t4x4_bundle() -> dict:
    return _run_stage("t4x4_bundle")


@app.function(**_opts("h100x4_nccl"))
def h100x4_nccl() -> dict:
    return _run_stage("h100x4_nccl")


@app.function(**_opts("t4x4_chaos"))
def t4x4_chaos() -> dict:
    return _run_stage("t4x4_chaos")


@app.function(**_opts("l4x8_ep8"))
def l4x8_ep8() -> dict:
    return _run_stage("l4x8_ep8")


@app.function(**_opts("t4x4_chaos2"))
def t4x4_chaos2() -> dict:
    return _run_stage("t4x4_chaos2")


@app.function(**_opts("t4x8_ep8"))
def t4x8_ep8() -> dict:
    return _run_stage("t4x8_ep8")


@app.function(**_opts("h100x4_rerun"))
def h100x4_rerun() -> dict:
    return _run_stage("h100x4_rerun")


@app.function(**_opts("h100_kernels"))
def h100_kernels() -> dict:
    return _run_stage("h100_kernels")


@app.function(**_opts("h100_triton"))
def h100_triton() -> dict:
    return _run_stage("h100_triton")


# --------------------------------------------------------------------------
# ep=8 on NCCL: deliberately broken control, clean-tree SHA check, the 13 tests
# --------------------------------------------------------------------------
EP8_STAGES = ("ep8_t4", "ep8_l4", "ep8_l40s")
EP8_LAYER = "pkg/distributed/moe_layer.py"
EP8_BREAK_LINE = 269  # SwiGLU expert output; the control multiplies it by 1.01
EP8_CONTROL_TEST = (
    "tests/test_differential.py::test_ep_forward_matches_dense[ep8-E8-k1-allhot-nodrop]"
)


def _sha256(path: str) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_ep8(stage: str, expected_sha: str) -> dict:
    import shutil
    import xml.etree.ElementTree as ET

    import torch

    t_container = time.time()
    steps: list = []
    env = _env_info()
    world = torch.cuda.device_count()
    want = STAGES[stage][1]
    names = env.get("nvidia_smi", [])
    checks = {
        "world_size": world,
        "world_size_is_8": world == 8,
        "gpu_type_requested": want,
        "gpus_match_type": len(names) == 8 and all(want in n for n in names),
    }
    nccl = {"MOE_TEST_BACKEND": "nccl", "NCCL_DEBUG": "WARN", "MOE_TEST_MIN_WORLD": "8"}
    args = ["--timeout=90", "-v", "-v", "-o", "junit_logging=system-err"]
    # 1. Control: a separate copy with the expert output x1.01; must fail on a
    #    numerical mismatch (not a timeout or a skip).
    broken = "/tmp/broken/moe-engine"
    shutil.copytree(WD, broken, ignore=shutil.ignore_patterns("__pycache__"))
    lines = Path(broken, EP8_LAYER).read_text().splitlines(keepends=True)
    old = lines[EP8_BREAK_LINE - 1]
    assert old.strip().startswith("return self.w_down("), old
    lines[EP8_BREAK_LINE - 1] = old.replace("return self.w_down(", "return 1.01 * self.w_down(", 1)
    Path(broken, EP8_LAYER).write_text("".join(lines))
    print(f"[ep8] control: {broken}/{EP8_LAYER}:{EP8_BREAK_LINE} -> x1.01", flush=True)
    ctl = _pytest([EP8_CONTROL_TEST, *args], nccl, timeout=150, cwd=broken)
    out = ctl.get("full_output", ctl["tail"])
    ctl_lines = [ln for ln in out.splitlines() if "output: max_abs" in ln]
    checks["control_failed"] = ctl["rc"] not in (0, -9)
    checks["control_failed_on_mismatch"] = bool(ctl_lines) and "Timeout" not in out
    ctl["mismatch_lines"] = ctl_lines[:16]
    steps.append(ctl)
    print(f"[ep8] control rc={ctl['rc']} mismatch_lines={len(ctl_lines)}", flush=True)
    # 2. Clean tree: moe_layer.py must match the pushed commit.
    sha = _sha256(f"{WD}/{EP8_LAYER}")
    checks["clean_sha256"] = sha
    checks["expected_sha256"] = expected_sha
    checks["clean_matches_commit"] = sha == expected_sha
    print(f"[ep8] clean {EP8_LAYER} sha256={sha} expected={expected_sha}", flush=True)
    if not (checks["control_failed_on_mismatch"] and checks["clean_matches_commit"]):
        print("[ep8] control or SHA check did not hold; real run skipped", flush=True)
        return {
            "env": env,
            "checks": checks,
            "steps": steps,
            "container_start_epoch": t_container,
            "container_s": round(time.time() - t_container, 1),
        }
    # 3. The 13 ep=8 tests on the clean tree; each result is streamed.
    run = _pytest(
        ["tests/test_differential.py", "-k", "ep8", *args], nccl, timeout=420, stream_events=""
    )
    per_test, backends = [], []
    if run.get("junit_xml"):
        for c in ET.fromstring(run["junit_xml"]).iter("testcase"):
            o = (
                "failed"
                if c.find("failure") is not None or c.find("error") is not None
                else "skipped"
                if c.find("skipped") is not None
                else "passed"
            )
            per_test.append({"test": c.get("name"), "outcome": o, "seconds": c.get("time")})
            err = c.find("system-err")
            for ln in (err.text or "").splitlines() if err is not None else []:
                if "[harness-store]" in ln and "pg_ready backend=" in ln:
                    backends.append(ln.split("pg_ready backend=")[1].split()[0])
    run["per_test"] = per_test
    run["rank_backends"] = sorted(set(backends))
    run["rank_backend_lines"] = len(backends)
    steps.append(run)
    checks["tests_collected"] = len(per_test)
    checks["tests_passed"] = sum(1 for p in per_test if p["outcome"] == "passed")
    checks["tests_skipped"] = sum(1 for p in per_test if p["outcome"] == "skipped")
    checks["incomplete"] = run["rc"] == -9
    checks["every_rank_nccl"] = bool(backends) and set(backends) == {"nccl"}
    checks["pass"] = (
        checks["world_size_is_8"]
        and checks["gpus_match_type"]
        and not checks["incomplete"]
        and checks["tests_collected"] == 13
        and checks["tests_passed"] == 13
        and checks["tests_skipped"] == 0
        and checks["every_rank_nccl"]
    )
    return {
        "env": env,
        "checks": checks,
        "steps": steps,
        "container_start_epoch": t_container,
        "container_s": round(time.time() - t_container, 1),
    }


def _run_trace() -> dict:
    import base64
    import gzip

    t_container = time.time()
    env = _env_info()
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    out = "/tmp/ep_trace"
    step = _sh(["python", "benchmarks/ep_overlap_trace.py", "--ep", "2", "--out", out], timeout=240)
    summary = (
        json.loads(Path(out, "summary.json").read_text())
        if Path(out, "summary.json").exists()
        else None
    )
    traces = {}
    for mode in ("on", "off"):
        f = Path(out, f"trace_{mode}_rank0.json")
        if f.exists():
            traces[mode] = base64.b64encode(gzip.compress(f.read_bytes())).decode()
    return {
        "env": env,
        "nvidia_smi_topo": topo,
        "steps": [step],
        "summary": summary,
        "traces_rank0_gz_b64": traces,
        "container_start_epoch": t_container,
        "container_s": round(time.time() - t_container, 1),
    }


@app.function(**_opts("trace_l4x2"))
def trace_l4x2() -> dict:
    return _run_trace()


@app.function(**_opts("ep8_t4"))
def ep8_t4(expected_sha: str) -> dict:
    return _run_ep8("ep8_t4", expected_sha)


@app.function(**_opts("ep8_l4"))
def ep8_l4(expected_sha: str) -> dict:
    return _run_ep8("ep8_l4", expected_sha)


@app.function(**_opts("ep8_l40s"))
def ep8_l40s(expected_sha: str) -> dict:
    return _run_ep8("ep8_l40s", expected_sha)


# --------------------------------------------------------------------------
# train.py for longer than the 30 s grace period of its old health check
# --------------------------------------------------------------------------
GRACE_S = 30.0  # the old elastic.drop_grace_period_s
LOG_COUNTS = (
    "monitored_barrier failed",
    "Rank drop",
    "entering recovery on rank",
    "resumed from step",
    "no checkpoint found",
    "Resumed at step",
)


def _train_log(path: Path) -> dict:
    """Counts of the lines of interest, and the log without the per-step
    lines (rank 0's step line is kept at every 50th step)."""
    import re

    text = path.read_text(errors="replace").replace("/root/moe-engine/", "")
    kept = []
    for ln in text.splitlines():
        m = re.search(r" INFO root step=(\d+) ", ln)
        if '"wall_clock_ms"' in ln or (m and int(m[1]) % 50):
            continue
        kept.append(ln)
    return {
        "log_counts": {k: sum(k in ln for ln in kept) for k in LOG_COUNTS},
        "log": "\n".join(kept) + "\n",
    }


def _segment(seg: list) -> dict:
    """One worker generation of one rank, from its [(step, loss, ts), ...]."""
    steps, t0 = [s for s, _, _ in seg], seg[0][2]
    return {
        "first_step": steps[0],
        "last_step": steps[-1],
        "records": len(steps),
        "every_step_once": steps == list(range(steps[0], steps[-1] + 1)),
        "seconds": round(seg[-1][2] - t0, 1),
        # Multiples of 50 logged after the grace period: where the old health
        # check of train.py could misfire.
        "multiples_of_50_after_grace": sum(s % 50 == 0 and t - t0 > GRACE_S for s, _, t in seg),
        "loss_every_50": {s: v for s, v, _ in seg if s % 50 == 0},
    }


def _checks(step: dict, segments: list, passed: bool) -> dict:
    """The stage's verdict. ``status`` in the record only says that the stage
    returned; a run too short to reach the old misfire does not pass."""
    out = {
        "run_passed": passed,
        "every_step_once": bool(segments) and all(s["every_step_once"] for s in segments),
        "long_enough": bool(segments)
        and all(s["multiples_of_50_after_grace"] > 0 for s in segments),
        "no_recovery_lines": not any(step["log_counts"][k] for k in LOG_COUNTS[:3]),
    }
    out["pass"] = all(out.values())
    step["summary"] = f"pass={out['pass']} {out}"
    return out


def _run_health(steps: int = 2000, limit: int = 300) -> dict:
    """train.py under torchrun on every GPU of the container, no fault
    injected. The output goes to a file, and on a timeout torchrun and its
    workers are killed, so a hang still returns its log; SIGABRT first, because
    PYTHONFAULTHANDLER then prints where each worker was."""
    import os
    import signal

    import psutil
    import torch

    t_container = time.time()
    print("[stage] container started", flush=True)
    out = Path("/tmp/torchrun.out")
    cmd = ["python", "-m", "torch.distributed.run", "--standalone", "--max-restarts=0"]
    cmd += [f"--nproc-per-node={torch.cuda.device_count()}", "train.py", "--no-wandb"]
    cmd += ["--config", "configs/evidence_t4.yaml", "--max-steps", str(steps)]
    env = {
        "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": "1",  # as scripts/launch.sh sets it
        "PYTHONFAULTHANDLER": "1",
        "NCCL_DEBUG": "WARN",
    }
    t0 = time.time()
    with out.open("w") as f:
        proc = subprocess.Popen(
            cmd, cwd=WD, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT
        )
        try:
            rc = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            torchrun = psutil.Process(proc.pid)
            tree = [*torchrun.children(recursive=True), torchrun]
            for sig in (signal.SIGABRT, signal.SIGKILL):
                for p in tree:
                    try:
                        p.send_signal(sig)
                    except psutil.NoSuchProcess:
                        pass
                time.sleep(5)
            proc.wait()
    step = {"cmd": " ".join(cmd), "env": env, "rc": rc, "seconds": round(time.time() - t0, 1)}
    step.update(_train_log(out))
    ranks: dict = {}
    jsonl = Path("/tmp/moe-evidence/logs/step.jsonl")
    for ln in jsonl.read_text().splitlines() if jsonl.exists() else []:
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue  # a line cut off by a kill
        ranks.setdefault(r["rank"], []).append((r["step"], r["loss"], r["ts"]))
    per_rank = {r: _segment(v) for r, v in sorted(ranks.items())}
    done = len(per_rank) == torch.cuda.device_count() and all(
        (s["first_step"], s["last_step"]) == (0, steps - 1) for s in per_rank.values()
    )
    return {
        "env": _env_info(),
        "checks": _checks(step, list(per_rank.values()), rc == 0 and done),
        "steps": [step],
        "max_steps": steps,
        "per_rank": per_rank,
        "container_start_epoch": t_container,
        "container_s": round(time.time() - t_container, 1),
    }


def _run_kill_long(steps: int = 3000, ckpt: int = 1500) -> dict:
    """benchmarks/kill_resume.py with rank 2 killed 10 steps after a checkpoint
    half-way: each attempt then runs 1,500 steps, longer than the grace period.
    The training bytes are the package's own source files: this run checks the
    restart and equal losses, not what the model learns."""
    t_container = time.time()
    print("[stage] container started", flush=True)
    corpus, work = Path("/tmp/corpus"), Path("/tmp/K")
    corpus.mkdir()
    sources = sorted(Path(WD, "pkg").rglob("*.py"))
    (corpus / "train.bin").write_bytes(b"".join(f.read_bytes() for f in sources))
    cmd = ["python", "benchmarks/kill_resume.py", "run", "--config", "configs/evidence_t4.yaml"]
    cmd += ["--corpus", str(corpus), "--workdir", str(work), "--steps", str(steps)]
    cmd += ["--ckpt-step", str(ckpt), "--kill-step", str(ckpt + 10), "--timeout", "700"]
    step = _sh(cmd, timeout=780)
    if (work / "torchrun.out").exists():
        step.update(_train_log(work / "torchrun.out"))
    res, checks = None, {"pass": False}
    if (work / "result.json").exists():
        res = json.loads((work / "result.json").read_text())
        res["per_rank"] = {r: [_segment(x) for x in v if x] for r, v in res["per_rank"].items()}
        r1_to_r4 = all(res[f"R{i}_pass"] for i in (1, 2, 3, 4))
        checks = _checks(step, [s for v in res["per_rank"].values() for s in v], r1_to_r4)
    return {
        "env": _env_info(),
        "checks": checks,
        "steps": [step],
        "kill_resume": res,
        "container_start_epoch": t_container,
        "container_s": round(time.time() - t_container, 1),
    }


@app.function(**_opts("health_t4x2"))
def health_t4x2() -> dict:
    return _run_health()


@app.function(**_opts("kill_long_t4x4"))
def kill_long_t4x4() -> dict:
    return _run_kill_long()


FUNCTIONS = {
    "cpu_rehearsal": cpu_rehearsal,
    "t4_smoke": t4_smoke,
    "t4x2_nccl": t4x2_nccl,
    "t4x4_nccl": t4x4_nccl,
    "a100_router": a100_router,
    "h100_triton": h100_triton,
    "h100_router": h100_router,
    "t4x4_bundle": t4x4_bundle,
    "h100_kernels": h100_kernels,
    "h100x4_nccl": h100x4_nccl,
    "t4x4_chaos": t4x4_chaos,
    "t4x8_ep8": t4x8_ep8,
    "t4x4_chaos2": t4x4_chaos2,
    "l4x8_ep8": l4x8_ep8,
    "ep8_t4": ep8_t4,
    "trace_l4x2": trace_l4x2,
    "ep8_l4": ep8_l4,
    "ep8_l40s": ep8_l40s,
    "h100x4_rerun": h100x4_rerun,
    "health_t4x2": health_t4x2,
    "kill_long_t4x4": kill_long_t4x4,
}


# --------------------------------------------------------------------------
# Local side
# --------------------------------------------------------------------------


@app.local_entrypoint()
def main(stage: str):
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")
    gpu, _, n, cores, mem, timeout, expected = STAGES[stage]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--", "moe-engine"],
            cwd=REPO,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    print(
        f"stage={stage} gpu={gpu or 'none'} cpu={cores} mem={mem}GiB timeout={timeout}s "
        f"commit={commit}{'+dirty' if dirty else ''}"
    )
    print(
        f"estimated cost (prices {PRICE_DATE}): expected ~${cost(stage, expected):.2f} "
        f"(~{expected // 60} min), ceiling ${cost(stage, timeout):.2f} at the {timeout // 60} min timeout"
    )
    t0 = time.time()
    status, payload = "ok", None
    try:
        if stage in EP8_STAGES:
            expected_sha = hashlib.sha256(
                subprocess.run(
                    ["git", "show", f"HEAD:moe-engine/{EP8_LAYER}"],
                    cwd=REPO,
                    capture_output=True,
                    check=True,
                ).stdout
            ).hexdigest()
            print(f"expected {EP8_LAYER} sha256 at {commit}: {expected_sha}")
            payload = FUNCTIONS[stage].remote(expected_sha)
        else:
            payload = FUNCTIONS[stage].remote()
    except Exception as exc:  # noqa: BLE001 - recorded, not retried
        status, payload = f"error: {type(exc).__name__}: {exc}", None
    elapsed = time.time() - t0
    record = {
        "stage": stage,
        "status": status,
        "commit": commit,
        "tree_dirty": dirty,
        "started_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 1),
        "gpu_spec": gpu,
        "gpu_count": n,
        "backend": "nccl" if n > 1 else ("gloo/cpu" if gpu is None else "single-gpu"),
        "cpu_cores": cores,
        "memory_gib": mem,
        "timeout_s": timeout,
        "modal_app_id": app.app_id,
        # Elapsed is wall-clock time and includes queueing. With no result
        # (e.g. the container never started) it is not a cost: none is given.
        "cost_estimate_usd": round(cost(stage, payload.get("container_s", elapsed)), 4)
        if payload
        else None,
        "cost_note": None
        if payload
        else "no result returned; elapsed may be queue time; billed amount: settled Modal bill",
        "price_date": PRICE_DATE,
        # Seconds from launch until the container started (queueing), when known.
        "queue_s": round(payload["container_start_epoch"] - t0, 1)
        if payload and "container_start_epoch" in payload
        else None,
        "result": payload,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = f"{stage}-{commit}"
    n = 2
    while (RESULTS / f"{base}.json").exists():
        base = f"{stage}-{commit}-run{n}"
        n += 1
    out = RESULTS / f"{base}.json"
    # JUnit XML and the full output of failed steps go to their own files, so
    # no failure is ever cut to the tail kept in the JSON.
    for mode, b64 in ((payload or {}).pop("traces_rank0_gz_b64", None) or {}).items():
        import base64

        path = RESULTS / f"{base}.trace_{mode}_rank0.json.gz"
        path.write_bytes(base64.b64decode(b64))
        payload.setdefault("trace_files", []).append(path.name)
    for step in (payload or {}).get("steps", []):
        for ln in replay_results(step):
            print(ln)
    for i, step in enumerate((payload or {}).get("steps", [])):
        if "junit_xml" in step:
            path = RESULTS / f"{base}.step{i}.junit.xml"
            path.write_text(step.pop("junit_xml"))
            step["junit_file"] = path.name
        if "full_output" in step:
            path = RESULTS / f"{base}.step{i}.failed.log"
            path.write_text(step.pop("full_output"))
            step["full_output_file"] = path.name
        if "log" in step:
            path = RESULTS / f"{base}.step{i}.log"
            path.write_text(step.pop("log"))
            step["log_file"] = path.name
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"status={status} elapsed={elapsed:.0f}s (wall clock incl. image build and queue)")
    if payload:
        print(f"cost at that elapsed time: ~${record['cost_estimate_usd']:.2f}")
    else:
        print(f"no result returned: {record['cost_note']}")
    if payload:
        for s in payload["steps"]:
            print(f"  rc={s['rc']} {s['seconds']:>6}s  {s['cmd'][:90]}  {s.get('summary', '')}")
    print(f"wrote {out.relative_to(REPO)}")
