"""Kill one rank of a train.py run and check the resume (runs K and K-ctl).

Pre-registration: docs/evidence/train_evidence_prereg.md.

``run``      Launches ``train.py`` under torchrun (``--max-restarts=1``, a fresh
             rendezvous store per restart). When all ranks' files of the
             ``--ckpt-step`` checkpoint exist and rank ``--kill-rank`` has logged
             ``--kill-step``, that rank's worker is SIGKILLed once. Writes a
             JSON with per-rank losses before and after the restart, the
             torchrun return code, the restart count and the R1-R4 checks.
``run --torn-save-step N``  The torn-checkpoint variant (prereg:
             docs/evidence/torn_checkpoint_prereg.md). Rank ``--kill-rank``'s
             write of step N is made to stall half-way (benchmarks/torn_patch);
             the rank is SIGKILLed once its partial ``.tmp`` and every other
             rank's step-N files exist. ``--ckpt-step`` is then the step the
             resume is expected to use (the last complete one).
             ``--legacy-latest`` runs the control: the resume uses the
             step-selection rule from before the fix.
``control``  Copies the ``--ckpt-step`` checkpoint of a finished ``run`` workdir,
             applies the corruption of ``--level`` (0: optimiser state removed;
             1, 2, 3: also every model weight x1.01, x1.05, x1.1), resumes
             ``train.py`` from it up to the kill step without killing anything,
             and compares with the ``run``'s pre-kill losses (R4 rule).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
R4_BOUND = 1e-4
CONTROL_CLEAR = 10 * R4_BOUND
LEVEL_SCALE = {0: None, 1: 1.01, 2: 1.05, 3: 1.1}


def _config(base: str, work: Path, corpus: Path, steps: int) -> Path:
    d = yaml.safe_load(Path(base).read_text())
    d["training"]["data_path"] = str(corpus / "train.bin")
    d["training"]["max_steps"] = steps
    d["checkpoint"]["local_dir"] = str(work / "ckpts")
    d["checkpoint"]["remote_uri"] = f"file://{work / 'remote'}"
    d["telemetry"]["log_dir"] = str(work / "logs")
    d["telemetry"]["tensorboard_dir"] = str(work / "logs" / "tb")
    d["telemetry"]["json_path"] = str(work / "step.jsonl")
    out = work / "config.yaml"
    out.write_text(yaml.safe_dump(d))
    return out


def _torchrun(
    cfg: Path, work: Path, nproc: int, restarts: int, steps: int, extra_env: dict | None = None
) -> subprocess.Popen:
    env = dict(os.environ, TORCH_DISABLE_SHARE_RDZV_TCP_STORE="1", WANDB_MODE="disabled")
    env.update(extra_env or {})
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={nproc}",
        f"--max-restarts={restarts}",
        "--log-dir",
        str(work / "torchrun_logs"),
        "--tee",
        "3",
        str(ROOT / "train.py"),
        "--config",
        str(cfg),
        "--max-steps",
        str(steps),
        "--no-wandb",
    ]
    log = (work / "torchrun.out").open("w")
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def _records(path: Path) -> tuple:
    recs, bad = [], 0
    if not path.exists():
        return recs, bad
    for line in path.read_text().splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return recs, bad


def _by_rank(recs: list) -> dict:
    """Per rank: the records in file order, split where the step goes back
    (the restart). Returns {rank: [segment, ...]} with segment = [(step, loss, ts)]."""
    out: dict = {}
    for r in recs:
        segs = out.setdefault(int(r["rank"]), [[]])
        if segs[-1] and r["step"] <= segs[-1][-1][0]:
            segs.append([])
        segs[-1].append((int(r["step"]), float(r["loss"]), float(r.get("ts", 0.0))))
    return out


def _worker_pid(local_rank: int, parent: int) -> int | None:
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\0")
            env = (d / "environ").read_bytes().split(b"\0")
            stat = (d / "stat").read_text().split()
        except OSError:
            continue
        if not any(c.endswith(b"train.py") for c in cmd):
            continue
        if f"LOCAL_RANK={local_rank}".encode() not in env:
            continue
        # torchrun -> elastic agent -> worker; accept any ancestor match.
        pid, ok = int(stat[3]), False
        for _ in range(4):
            if pid == parent:
                ok = True
                break
            try:
                pid = int((Path("/proc") / str(pid) / "stat").read_text().split()[3])
            except OSError:
                break
        if ok:
            return int(d.name)
    return None


def run(a) -> dict:
    work = Path(a.workdir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    cfg = _config(a.config, work, Path(a.corpus), a.steps)
    torn = getattr(a, "torn_save_step", 0)
    extra = None
    if torn:
        extra = {
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "benchmarks" / "torn_patch"), os.environ.get("PYTHONPATH", "")]
            ),
            "TORN_ROOT": str(ROOT),
            "TORN_STALL_STEP": str(torn),
            "TORN_STALL_RANK": str(a.kill_rank),
            "TORN_FLAG": str(work / "stalled"),
            "TORN_LEGACY_LATEST": "1" if a.legacy_latest else "0",
        }
    proc = _torchrun(cfg, work, a.nproc, 1, a.steps, extra)
    ckdir = work / "ckpts" / "ckpts" / f"step={a.ckpt_step:06d}"
    torndir = work / "ckpts" / "ckpts" / f"step={torn:06d}"
    state = {"killed": False}

    def ready() -> bool:
        if not torn:
            files = list(ckdir.glob("rank=*.pt")) if ckdir.exists() else []
            seen = [r["step"] for r in recs if int(r["rank"]) == a.kill_rank]
            if len(files) >= a.nproc and seen and max(seen) >= a.kill_step:
                state["kill_seen_step"] = max(seen)
                return True
            return False
        if not (work / "stalled").exists():
            return False
        others = [r for r in range(a.nproc) if r != a.kill_rank]
        need = [torndir / f"rank={r:06d}{s}" for r in others for s in (".pt", ".meta.json")]
        if not all(p.exists() for p in need):
            return False
        seen = [r["step"] for r in recs if int(r["rank"]) == a.kill_rank]
        state["kill_seen_step"] = max(seen) if seen else None
        state["torn_files"] = sorted(p.name for p in torndir.iterdir())
        return True

    def watch() -> None:
        nonlocal recs
        while proc.poll() is None:
            recs, _ = _records(work / "step.jsonl")
            if not state["killed"]:
                if ready():
                    pid = _worker_pid(a.kill_rank, proc.pid)
                    if pid is not None:
                        shutil.copytree(ckdir, work / f"ckpt_copy/ckpts/step={a.ckpt_step:06d}")
                        os.kill(pid, signal.SIGKILL)
                        state.update(killed=True, kill_ts=time.time(), pid=pid)
            elif "resume_ts" not in state:
                segs = _by_rank(recs).get(a.kill_rank, [[]])
                if len(segs) > 1 and segs[1]:
                    state["resume_ts"] = segs[1][0][2]
            time.sleep(0.05 if torn else 0.2)

    recs: list = []
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        rc = proc.wait(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = "timeout"
    th.join(timeout=5)
    recs, bad = _records(work / "step.jsonl")
    ranks = _by_rank(recs)
    attempts = (
        sorted(p.name for p in (work / "torchrun_logs").rglob("attempt_*"))
        if (work / "torchrun_logs").exists()
        else []
    )
    resumed = {}
    for f in (work / "torchrun_logs").rglob("stderr.log"):
        if "attempt_1" in f.parts:
            resumed[f.parent.name] = f"Resumed at step {a.ckpt_step + 1}" in f.read_text()
    checks = _checks(a, ranks, rc, attempts, resumed, state)
    res = {
        "mode": "run",
        "torn_save_step": torn or None,
        "legacy_latest": bool(getattr(a, "legacy_latest", False)),
        "kill": {k: v for k, v in state.items() if k != "pid"},
        "recovery_seconds_informational": (state["resume_ts"] - state["kill_ts"])
        if "resume_ts" in state and "kill_ts" in state
        else None,
        "torchrun_rc": rc,
        "attempt_dirs": attempts,
        "malformed_lines": bad,
        "per_rank": {r: segs for r, segs in ranks.items()},
        **checks,
    }
    return res


def _checks(a, ranks, rc, attempts, resumed, state) -> dict:
    out = {}
    out["R1_pass"] = rc == 0 and state.get("killed") is True and len(set(attempts)) == 2
    out["R2_resumed"] = resumed
    out["R2_pass"] = len(resumed) == a.nproc and all(resumed.values())
    r3, r4, overlap = True, True, {}
    for r in range(a.nproc):
        segs = ranks.get(r, [])
        if len(segs) != 2:
            r3 = r4 = False
            continue
        pre, post = dict((s, v) for s, v, _ in segs[0]), dict((s, v) for s, v, _ in segs[1])
        if sorted(pre) != list(range(0, max(pre) + 1)) or min(post) != a.ckpt_step + 1:
            r3 = False
        if sorted(post) != list(range(a.ckpt_step + 1, a.steps)):
            r3 = False
        if set(range(a.steps)) - (set(pre) | set(post)):
            r3 = False
        both = sorted(set(pre) & set(post))
        diffs = [abs(pre[s] - post[s]) for s in both]
        overlap[r] = {
            "steps": [both[0], both[-1]] if both else [],
            "max_abs": max(diffs) if diffs else None,
        }
        if not diffs or max(diffs) > R4_BOUND:
            r4 = False
    out["R3_pass"] = r3
    out["R4_overlap"] = overlap
    out["R4_pass"] = r4
    return out


def control(a) -> dict:
    src = Path(a.from_run)
    base = json.loads((src / "result.json").read_text())
    work = Path(a.workdir)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(src / "ckpt_copy", work / "ckpts")
    scale = LEVEL_SCALE[a.level]
    for f in (work / "ckpts" / "ckpts").rglob("rank=*.pt"):
        obj = torch.load(f, map_location="cpu", weights_only=False)
        obj["optim"] = {}
        if scale is not None:
            for v in obj["model"].values():
                t = getattr(v, "_local_tensor", v)
                if torch.is_tensor(t) and t.is_floating_point():
                    t.mul_(scale)
        torch.save(obj, f)
    kill_step = base["kill"]["kill_seen_step"]
    cfg = _config(a.config, work, Path(a.corpus), a.steps)
    proc = _torchrun(cfg, work, a.nproc, 0, kill_step + 1)
    rc = proc.wait(timeout=a.timeout)
    recs, bad = _records(work / "step.jsonl")
    post = _by_rank(recs)
    diffs, per = [], {}
    for r in range(a.nproc):
        pre = dict((s, v) for s, v, _ in base["per_rank"][str(r)][0])
        got = dict((s, v) for s, v, _ in post.get(r, [[]])[-1])
        d = [abs(pre[s] - got[s]) for s in sorted(set(pre) & set(got))]
        per[r] = max(d) if d else None
        diffs += d
    mx = max(diffs) if diffs else None
    return {
        "mode": "control",
        "level": a.level,
        "corruption": "optimiser state removed" + (f", weights x{scale}" if scale else ""),
        "rc": rc,
        "malformed_lines": bad,
        "max_abs_per_rank": per,
        "max_abs": mx,
        "fails_R4": mx is not None and mx > R4_BOUND,
        "fails_R4_clearly": mx is not None and mx >= CONTROL_CLEAR,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("run", "control"):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        s.add_argument("--corpus", required=True)
        s.add_argument("--workdir", required=True)
        s.add_argument("--steps", type=int, default=300)
        s.add_argument("--nproc", type=int, default=4)
        s.add_argument("--timeout", type=float, default=2400)
    r = sub.choices["run"]
    r.add_argument("--kill-rank", type=int, default=2)
    r.add_argument("--kill-step", type=int, default=175)
    r.add_argument("--ckpt-step", type=int, default=150)
    r.add_argument("--torn-save-step", type=int, default=0)
    r.add_argument("--legacy-latest", action="store_true")
    c = sub.choices["control"]
    c.add_argument("--from-run", required=True, help="workdir of a finished run")
    c.add_argument("--level", type=int, choices=sorted(LEVEL_SCALE), default=0)
    a = ap.parse_args()
    res = run(a) if a.mode == "run" else control(a)
    out = Path(a.workdir) / "result.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_rank"}, indent=1))


if __name__ == "__main__":
    main()
