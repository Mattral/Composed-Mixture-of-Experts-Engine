"""Multi-GPU training evidence on Modal (4x T4, NCCL).

Pre-registration: docs/evidence/train_evidence_prereg.md. Two stages:

    # attached; results come back as the return value
    .venv/bin/modal run gpu_runs/train_evidence_modal.py --stage train_smoke_t4x4
    # detached; results are written to the task's Volume as each run finishes
    .venv/bin/modal run --detach gpu_runs/train_evidence_modal.py --stage train_main_t4x4 \\
        --stop-after 1800

Unlike ``modal_app.py`` this app uses one Volume, ``VOLUME`` below, for this
task only: both stages copy their result files there after each step, so
results survive a lost local connection or an unreadable return value. The
remote returns its result as JSON text, and the launch record holds the Modal
function call ID (written before waiting), so a lost return can be fetched
again. Key result lines are printed to stdout as each step finishes.
It is deleted after the results are ingested (see
``gpu_runs/ingest_train_evidence.py``).

Preflight (local, before anything is sent): the whole tree is clean, HEAD is
``origin/main``, every GitHub Actions run on that commit concluded success, and
the corpus built from the tree hashes to the pre-registered values.

Only git-tracked files of ``docs/`` and ``moe-engine/`` are uploaded. In the
container, the SHA-256 of every uploaded file is compared with the pinned
commit's blobs; any extra, missing or different file stops the stage before
the first run. Each function has ``retries=0``, ``max_containers=1``,
``min_containers=0`` and a hard timeout. If no container has started
``--stop-after`` seconds after launch (default 600), the call is cancelled and
the app is stopped (a cancel alone leaves a detached app live with the request
queued); the result record then holds the app state, the call's state and the
number of running containers, checked after the stop.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "gpu_runs" / "results"

# Prices: Modal pricing page, read 2026-12-09 (USD per second).
PRICE_DATE = "2026-12-09"
T4_PER_S = 0.000150
CPU_CORE_PER_S = 0.0000131
MEM_GIB_PER_S = 0.00000222
# Same pins as modal_app.py.
TORCH = "torch==2.14.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
DEPS = [
    "numpy==2.5.4",
    "pydantic==2.14.1",
    "PyYAML==6.0.3",
    "boto3==1.43.117",
    "botocore==1.43.117",
    "psutil==7.2.2",
    "tensorboard==2.21.0",
    "typer==0.27.3",
]

VOLUME = "moe-train-evidence-2026-12"
# From docs/evidence/train_evidence_prereg.md (commit ef2d1fc).
TRAIN_SHA = "37b4d0348fabc8f98f81df991fdad6b49f67a5141f0df2a9378c24370304df91"
HELD_SHA = "c0aa901b19edc66f39499674525352a9edb3f56973e7e26fd4d7d6e5943ec597"
CTL_SCALE = "1.05"  # parity control, chosen by the pre-registered ladder
KCTL_LEVEL = "0"  # resume control: optimiser state removed
UPLOAD_DIRS = ("docs", "moe-engine")  # sent to /root/<dir>; git-tracked files only
SCHEDULE_STOP_S = 600  # default stop-loss: no container started this long after launch


def _tracked() -> set:
    """Git-tracked files under UPLOAD_DIRS (repo-relative POSIX paths)."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *UPLOAD_DIRS],
        cwd=REPO,
        capture_output=True,
        check=True,
    ).stdout
    return {f.decode() for f in out.split(b"\0") if f}


def _ignore_untracked(tracked: set, base: Path):
    """``add_local_dir`` ignore callable: skip anything that is not tracked."""
    dirs = {str(Path(f).parent.as_posix()) for f in tracked}
    dirs |= {"/".join(d.split("/")[:i]) for d in list(dirs) for i in range(1, d.count("/") + 1)}

    def ignore(path) -> bool:
        p = Path(path)
        p = p if p.is_absolute() else base / p
        rel = p.relative_to(REPO).as_posix()
        return rel not in tracked and rel not in dirs

    return ignore


def _manifest(root: Path) -> dict:
    """SHA-256 of every file under root/<UPLOAD_DIRS>, keyed by relative path."""
    out = {}
    for d in UPLOAD_DIRS:
        for f in sorted((root / d).rglob("*")):
            if f.is_file():
                out[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(TORCH, index_url=TORCH_INDEX)
    .pip_install(*DEPS)
    .apt_install("procps")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": "1",
            "WANDB_MODE": "disabled",
        }
    )
)
# Only the local side uploads; in the container the list is not needed (no git there).
_TRACKED = _tracked() if modal.is_local() else set()
for _d in UPLOAD_DIRS:
    image = image.add_local_dir(
        REPO / _d, remote_path=f"/root/{_d}", ignore=_ignore_untracked(_TRACKED, REPO / _d)
    )
app = modal.App("moe-engine-train-evidence", image=image)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)

# stage -> (gpu spec, gpu count, cores, memory GiB, timeout s, expected s)
STAGES = {
    # 20-step parity trio and a short kill/resume (80 steps, kill at 60): checks
    # the harness on NCCL. Not evidence. Hard cap 600 s ($0.47).
    "train_smoke_t4x4": ("T4:4", 4, 8.0, 32, 600, 360),
    # The pre-registered runs. Hard cap 2700 s ($2.10).
    "train_main_t4x4": ("T4:4", 4, 8.0, 32, 2700, 1200),
    # Torn checkpoint (prereg docs/evidence/torn_checkpoint_prereg.md): run T
    # and its control T_ctl. Launched from gpu_runs/torn_checkpoint_modal.py, a
    # separate app with no Volume: results come back in the returned JSON.
    # Hard cap 840 s ($0.65).
    "torn_t4x4": ("T4:4", 4, 8.0, 32, 840, 240),
}


def cost(stage: str, seconds: float) -> float:
    _, n, cores, mem, *_ = STAGES[stage]
    return (T4_PER_S * n + cores * CPU_CORE_PER_S + mem * MEM_GIB_PER_S) * seconds


def _torn_plan() -> list:
    """Run T (the fix) and T_ctl (the step-selection rule before the fix)."""
    kr = "benchmarks/kill_resume.py"
    c = ["--config", "configs/evidence_t4.yaml", "--corpus", "{corpus}"]
    t = ["--steps", "300", "--ckpt-step", "100", "--torn-save-step", "150", "--kill-rank", "2"]
    return [
        ("T", ["python", kr, "run", *c, "--workdir", "{o}/T", *t, "--timeout", "600"]),
        (
            "T_ctl",
            ["python", kr, "run", *c, "--workdir", "{o}/T_ctl", *t, "--legacy-latest"]
            + ["--timeout", "300"],
        ),
    ]


def _plan(steps: int, smoke: bool) -> list:
    """(name, argv) in order. Paths are relative to the output directory."""
    te = "benchmarks/train_evidence.py"
    kr = "benchmarks/kill_resume.py"
    c = ["--config", "configs/evidence_t4.yaml", "--corpus", "{corpus}"]
    tr = ["torchrun", "--standalone"]
    k = (
        ["--steps", "80", "--ckpt-step", "50", "--kill-step", "60", "--timeout", "240"]
        if smoke
        else ["--steps", "300", "--timeout", "1200"]
    )
    s = ["--steps", str(steps)]
    checks = [
        (
            "checks",
            tr
            + ["--nproc-per-node", "4", te, "checks", *c, "--ckpt-dir", "{o}/checks_ckpt"]
            + ["--out", "{o}/checks.json"],
        )
    ]
    return (checks if smoke else []) + [
        (
            "A",
            tr
            + [
                "--nproc-per-node",
                "4",
                te,
                "dist",
                *c,
                *s,
                "--out",
                "{o}/A.json",
                "--init-out",
                "{o}/init.pt",
            ],
        ),
        (
            "ref_fwd",
            tr
            + [
                "--nproc-per-node",
                "1",
                te,
                "ref",
                *c,
                *s,
                "--init",
                "{o}/init.pt",
                "--order",
                "fwd",
                "--out",
                "{o}/ref_fwd.json",
            ],
        ),
        (
            "ref_rev",
            tr
            + [
                "--nproc-per-node",
                "1",
                te,
                "ref",
                *c,
                *s,
                "--init",
                "{o}/init.pt",
                "--order",
                "rev",
                "--out",
                "{o}/ref_rev.json",
            ],
        ),
        *(
            []
            if smoke
            else [
                (
                    "ref64",
                    tr
                    + [
                        "--nproc-per-node",
                        "1",
                        te,
                        "ref",
                        *c,
                        *s,
                        "--init",
                        "{o}/init.pt",
                        "--fp64",
                        "--out",
                        "{o}/ref64.json",
                    ],
                ),
            ]
        ),
        (
            "ctl",
            tr
            + [
                "--nproc-per-node",
                "4",
                te,
                "dist",
                *c,
                *s,
                "--expert-scale",
                CTL_SCALE,
                "--out",
                "{o}/ctl.json",
            ],
        ),
        (
            "verdict",
            [
                "python",
                te,
                "verdict",
                "--dist",
                "{o}/A.json",
                "--ref",
                "{o}/ref_fwd.json",
                "--ref-rev",
                "{o}/ref_rev.json",
                "--control",
                "{o}/ctl.json",
                "--out",
                "{o}/verdict.json",
                *([] if smoke else ["--ref64", "{o}/ref64.json"]),
            ],
        ),
        ("K", ["python", kr, "run", *c, "--workdir", "{o}/K", *k]),
        (
            "K_ctl",
            [
                "python",
                kr,
                "control",
                *c,
                "--workdir",
                "{o}/K_ctl",
                "--from-run",
                "{o}/K",
                "--level",
                KCTL_LEVEL,
                *k[:2],
                "--timeout",
                "600",
            ],
        ),
    ]


def _env() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"torch": str(torch.__version__), "cuda": None, "nccl": None, "nvidia_smi": []}
    smi = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    return {
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "nvidia_smi": smi,
    }


KEEP = [
    "*.json",
    "*.log",
    "K/result.json",
    "K/step.jsonl",
    "K/torchrun.out",
    "K_ctl/result.json",
    "K_ctl/step.jsonl",
    "K_ctl/torchrun.out",
]


def _copy_results(src: Path, dst: Path) -> None:
    """Copy result files (not checkpoints or init weights) from src to dst."""
    import shutil

    for pat in KEEP:
        for f in src.glob(pat):
            (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f.relative_to(src))


def _run(
    stage: str,
    commit: str,
    out_root: str | None,
    persist,
    expected: dict,
    signal=None,
    wd: str = "/root/moe-engine",
    work_root: str = "/tmp/work",
) -> str:
    """Runs everything under ``work_root`` (container disk); after each step the
    result files are copied to ``out_root`` (the Volume) and ``persist`` runs."""
    t0 = time.time()
    if signal is not None:
        try:
            signal["started"] = t0  # read by the local scheduling stop-loss
        except Exception:  # noqa: BLE001 - the local side may be gone (--detach)
            pass
    out = Path(work_root) / stage / commit
    out.mkdir(parents=True, exist_ok=True)
    keep = Path(out_root) / stage / commit if out_root else None

    def save() -> None:
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
            _copy_results(out, keep)
        persist()

    (out / "started.json").write_text(
        json.dumps({"stage": stage, "commit": commit, "epoch": t0}) + "\n"
    )
    save()
    corpus = str(Path(work_root) / "corpus")
    b = subprocess.run(
        ["python", "benchmarks/build_corpus.py", "--out", corpus],
        cwd=wd,
        capture_output=True,
        text=True,
    )
    man = json.loads(Path(corpus, "manifest.json").read_text())
    steps_log = [
        {
            "name": "corpus",
            "rc": b.returncode,
            "train_sha256": man["train_sha256"],
            "heldout_sha256": man["heldout_sha256"],
        }
    ]
    ok_corpus = man["train_sha256"] == TRAIN_SHA and man["heldout_sha256"] == HELD_SHA
    # Uploaded files must be exactly the pinned commit's files, byte for byte.
    got = _manifest(Path(wd).parent)
    mism = sorted(k for k in set(got) | set(expected) if got.get(k) != expected.get(k))
    ok_files = not mism
    steps_log.append(
        {
            "name": "files_sha256",
            "rc": 0 if not mism else 1,
            "files": len(got),
            "mismatches": mism[:50],
            "ok": ok_files,
        }
    )
    ok_corpus = ok_corpus and ok_files
    steps = 20 if stage == "train_smoke_t4x4" else 300
    plan = _torn_plan() if stage == "torn_t4x4" else _plan(steps, stage == "train_smoke_t4x4")
    for name, argv in plan if ok_corpus else []:
        argv = [a.format(o=out, corpus=corpus) for a in argv]
        s0 = time.time()
        try:
            p = subprocess.run(argv, cwd=wd, capture_output=True, text=True, timeout=1500)
            rc, text = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as exc:
            rc = "timeout"
            text = "".join(
                x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
                for x in (exc.stdout, exc.stderr)
            )
        (out / f"{name}.log").write_text(text)
        steps_log.append(
            {"name": name, "rc": rc, "seconds": round(time.time() - s0, 1), "tail": text[-4000:]}
        )
        print(f"[step] {name} rc={rc} {round(time.time() - s0, 1)} s", flush=True)
        _print_key_lines(name, out)
        save()
    files = {}
    for f in [
        "checks.json",
        "verdict.json",
        "K/result.json",
        "K_ctl/result.json",
        "T/result.json",
        "T_ctl/result.json",
        "A.json",
        "ref_fwd.json",
        "ref_rev.json",
        "ref64.json",
        "ctl.json",
    ]:
        if (out / f).exists():
            files[f] = json.loads((out / f).read_text())
    res = {
        "stage": stage,
        "commit": commit,
        "corpus_ok": ok_corpus,
        "files_ok": ok_files,
        "files_checked": len(got),
        "env": _env(),
        "steps": steps_log,
        "files": files,
        "container_start_epoch": t0,
        "container_s": round(time.time() - t0, 1),
    }
    text = json.dumps(res)
    (out / "stage_result.json").write_text(text + "\n")
    save()
    return text  # plain JSON text: nothing that needs torch to unpickle locally


def _print_key_lines(name: str, out: Path) -> None:
    """Key result lines to stdout (streamed to the launching terminal)."""
    try:
        if name == "checks" and (out / "checks.json").exists():
            for x in json.loads((out / "checks.json").read_text())["per_rank"]:
                rm, ro = x["roundtrip_model"], x["roundtrip_optim"]
                print(
                    f"[checks] rank {x['rank']} backend={x['backend']} {x['device_name']} "
                    f"allreduce={x['allreduce_scalar_fp64']}/{x['allreduce_expected']} "
                    f"vec_err={x['allreduce_vec_fp32_max_abs_err']} "
                    f"model {rm['tensors']}t {rm['not_bit_equal']}diff max={rm['max_abs_diff']} "
                    f"optim {ro['tensors']}t {ro['not_bit_equal']}diff max={ro['max_abs_diff']} "
                    f"control={x['control_model_before_load_max_abs_diff']}",
                    flush=True,
                )
        if name == "verdict" and (out / "verdict.json").exists():
            v = json.loads((out / "verdict.json").read_text())
            p, bc = v["parity"], v["broken_control"]
            print(
                f"[verdict] {v['reading']}; P1 {p['P1_max_abs_steps_0_9']} (<= {p['P1_bound']}); "
                f"P2 median {p['P2_median_abs']} (<= {p['P2_median_bound']}), max "
                f"{p['P2_max_abs']} (<= {p['P2_max_bound']}); same_init {p['same_init']}; "
                f"control x{bc['expert_scale']} steps0-9 {bc['max_abs_steps_0_9']} "
                f"fails_P1 {bc['fails_P1']}",
                flush=True,
            )
        for k in ("K", "K_ctl", "T", "T_ctl"):
            f = out / k / "result.json"
            if name == k and f.exists():
                r = json.loads(f.read_text())
                keys = (
                    ["corruption", "rc", "max_abs", "fails_R4"]
                    if k == "K_ctl"
                    else ["torchrun_rc", "R1_pass", "R2_pass", "R3_pass", "R4_pass", "malformed_lines"]
                )
                if k in ("T", "T_ctl"):
                    print(f"[{k}] kill={r.get('kill')}", flush=True)
                print(f"[{k}] " + " ".join(f"{x}={r.get(x)}" for x in keys), flush=True)
                if k == "K":
                    print(f"[K] R4_overlap={r.get('R4_overlap')}", flush=True)
    except Exception as exc:  # noqa: BLE001 - printing must not stop the stage
        print(f"[print] {name}: {type(exc).__name__}: {exc}", flush=True)


def _opts(stage: str, **kw) -> dict:
    gpu, _, cores, mem, timeout, _ = STAGES[stage]
    return dict(
        gpu=gpu,
        cpu=cores,
        memory=mem * 1024,
        timeout=timeout,
        retries=0,
        max_containers=1,
        min_containers=0,
        scaledown_window=2,
        **kw,
    )


@app.function(**_opts("train_smoke_t4x4", volumes={"/vol": vol}))
def train_smoke_t4x4(commit: str, expected: dict, signal=None) -> str:
    return _run("train_smoke_t4x4", commit, "/vol", vol.commit, expected, signal)


@app.function(**_opts("train_main_t4x4", volumes={"/vol": vol}))
def train_main_t4x4(commit: str, expected: dict, signal=None) -> str:
    return _run("train_main_t4x4", commit, "/vol", vol.commit, expected, signal)


FUNCTIONS = {"train_smoke_t4x4": train_smoke_t4x4, "train_main_t4x4": train_main_t4x4}


# --------------------------------------------------------------------------
# Local side
# --------------------------------------------------------------------------
def _git(*a: str) -> str:
    return subprocess.run(
        ["git", *a], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def preflight() -> str:
    """Refuse unless: clean tree, HEAD == origin/main, CI green on HEAD, corpus
    hashes as pre-registered. Returns the full commit SHA."""
    # New, untracked result files (e.g. from the smoke stage) are allowed;
    # any other change, tracked or untracked, is refused.
    dirty = [
        ln
        for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines()
        if not ln.startswith("?? gpu_runs/results/")
    ]
    if dirty:
        raise SystemExit(f"preflight: working tree is not clean: {dirty[:5]}")
    _git("fetch", "-q", "origin", "main")
    head, main = _git("rev-parse", "HEAD"), _git("rev-parse", "origin/main")
    if head != main:
        raise SystemExit(f"preflight: HEAD {head[:7]} is not origin/main {main[:7]}")
    runs = json.loads(
        subprocess.run(
            ["gh", "run", "list", "--commit", head, "--json", "name,status,conclusion"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    if not runs or any(r["status"] != "completed" or r["conclusion"] != "success" for r in runs):
        raise SystemExit(f"preflight: CI on {head[:7]} is not all green: {runs}")
    sys.path.insert(0, str(REPO / "moe-engine" / "benchmarks"))
    import tempfile

    from build_corpus import build

    with tempfile.TemporaryDirectory() as d:
        m = build(Path(d))
    if (m["train_sha256"], m["heldout_sha256"]) != (TRAIN_SHA, HELD_SHA):
        raise SystemExit("preflight: corpus hashes differ from the pre-registration")
    print(
        f"preflight ok: {head[:7]} clean, = origin/main, {len(runs)} CI runs green, corpus hashes match"
    )
    return head


def _expected_manifest(commit: str) -> dict:
    """SHA-256 of every tracked file under UPLOAD_DIRS, read from the commit's
    blobs (not the working tree)."""
    out = {}
    for f in sorted(_tracked()):
        blob = subprocess.run(
            ["git", "show", f"{commit}:{f}"], cwd=REPO, capture_output=True, check=True
        ).stdout
        out[f] = hashlib.sha256(blob).hexdigest()
    return out


def _modal_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "modal", *args], capture_output=True, text=True, timeout=120
    )


def _stop_and_verify(app_id: str, call) -> dict:
    """After a stop-loss cancel: stop the app (a cancel alone leaves a detached
    app live, with the request still queued), then check and record that the
    app is stopped, the call no longer returns, and no container is running."""
    rec: dict = {"app_id": app_id}
    stop = _modal_cli("app", "stop", "-y", app_id)
    rec["app_stop_rc"] = stop.returncode
    rec["app_stop_output"] = (stop.stdout + stop.stderr).strip()[-500:]
    time.sleep(5)
    apps = _modal_cli("app", "list", "--json")
    try:
        mine = [a for a in json.loads(apps.stdout) if a.get("app_id") == app_id]
        rec["app_state"] = mine[0].get("state") if mine else "not listed"
        rec["app_stopped_at"] = mine[0].get("stopped_at") if mine else None
    except (json.JSONDecodeError, IndexError) as exc:
        rec["app_state"] = f"unreadable: {exc}"
    try:
        call.get(timeout=5)
        rec["call_after_stop"] = "returned a result"
    except Exception as exc:  # noqa: BLE001 - the expected outcome is an error
        rec["call_after_stop"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    conts = _modal_cli("container", "list", "--json")
    try:
        rec["containers_running"] = len(json.loads(conts.stdout))
    except json.JSONDecodeError as exc:
        rec["containers_running"] = f"unreadable: {exc}"
    rec["verified"] = (
        rec["app_state"] == "stopped"
        and rec["containers_running"] == 0
        and rec["call_after_stop"] != "returned a result"
    )
    return rec


@app.local_entrypoint()
def main(stage: str, stop_after: int = SCHEDULE_STOP_S):
    """``--stop-after``: seconds to wait for a container before the stop-loss
    cancels the call and stops the app (default 600)."""
    if stage not in FUNCTIONS:
        raise SystemExit(f"unknown stage {stage!r}; choose from {sorted(FUNCTIONS)}")
    launch(app, FUNCTIONS[stage], stage, stop_after, VOLUME)


def launch(the_app, fn, stage: str, stop_after: int, volume: str | None) -> None:
    """Preflight, spawn ``fn`` on ``the_app`` with the scheduling stop-loss, and
    write the started and result records under gpu_runs/results/."""
    commit = preflight()
    gpu, n, cores, mem, timeout, expected = STAGES[stage]
    print(f"stage={stage} gpu={gpu} timeout={timeout}s commit={commit[:7]} volume={volume}")
    print(
        f"estimated cost (prices {PRICE_DATE}): expected ~${cost(stage, expected):.2f}, "
        f"ceiling ${cost(stage, timeout):.2f} at the timeout"
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = RESULTS / f"{stage}-{commit[:7]}"
    t0 = time.time()
    started = {
        "stage": stage,
        "commit": commit,
        "modal_app_id": the_app.app_id,
        "volume": volume,
        "function_call_id": None,
        "started_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(timespec="seconds"),
        "timeout_s": timeout,
        "ceiling_usd": round(cost(stage, timeout), 2),
        "stop_after_s": stop_after,
    }
    Path(f"{base}.started.json").write_text(json.dumps(started, indent=1) + "\n")
    expected = _expected_manifest(commit)
    status, payload, stop_loss = "ok", None, None
    try:
        with modal.Dict.ephemeral() as signal:
            call = fn.spawn(commit, expected, signal)
            started["function_call_id"] = call.object_id
            Path(f"{base}.started.json").write_text(json.dumps(started, indent=1) + "\n")
            print(f"function call id: {call.object_id}", flush=True)
            while signal.get("started") is None:
                if time.time() - t0 > stop_after:
                    call.cancel()
                    stop_loss = _stop_and_verify(the_app.app_id, call)
                    print(f"stop-loss: {json.dumps(stop_loss)}", flush=True)
                    raise TimeoutError(
                        f"no container started within {stop_after} s; call cancelled, app stopped"
                    )
                time.sleep(5)
            print(f"container started after {signal.get('started') - t0:.0f} s")
            payload = json.loads(call.get())
    except Exception as exc:  # noqa: BLE001 - recorded, not retried
        status = f"error: {type(exc).__name__}: {exc}"
    rec = {
        **started,
        "status": status,
        "elapsed_s": round(time.time() - t0, 1),
        "cost_estimate_usd": round(cost(stage, payload["container_s"]), 4) if payload else None,
        "cost_note": "estimate; the billed amount comes from the settled Modal bill",
        "queue_s": round(payload["container_start_epoch"] - t0, 1) if payload else None,
        "stop_loss": stop_loss,
        "result": payload,
    }
    Path(f"{base}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(
        f"status={status} elapsed={rec['elapsed_s']}s wrote {Path(f'{base}.json').relative_to(REPO)}"
    )
    for s in (payload or {}).get("steps", []):
        print(f"  {s['name']:<8} rc={s['rc']} {s.get('seconds', '')}")
