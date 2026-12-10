"""Turn the stored result of the torn-checkpoint GPU run into docs.

Every number in the generated text comes from these files; none is typed:

- ``--result FILE``: the launch record with the returned result,
  ``gpu_runs/results/torn_t4x4-<commit>.json`` (written by
  ``gpu_runs/torn_checkpoint_modal.py``; runs T and T_ctl are under
  ``result.files``).
- ``--billing FILE`` (optional): JSON with the settled amount from ``modal
  billing report`` for the run's app: ``{"app_id", "settled_usd",
  "report_checked"}``. Without it the cost is reported as not settled.
- The run's arguments (steps, kill rank, expected resume step) from the
  launcher's ``_torn_plan`` in ``gpu_runs/train_evidence_modal.py``; the T4
  bound from ``moe-engine/benchmarks/kill_resume.py``; the "not shown" list
  from ``docs/evidence/torn_checkpoint_prereg.md``.

Writes ``docs/evidence/torn_checkpoint_results.md`` and replaces the text
between ``<!-- torn-checkpoint:begin -->`` and ``<!-- torn-checkpoint:end -->``
in ``docs/status.md``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "evidence" / "torn_checkpoint_results.md"
STATUS = REPO / "docs" / "status.md"
PREREG = REPO / "docs" / "evidence" / "torn_checkpoint_prereg.md"
BEGIN, END = "<!-- torn-checkpoint:begin -->", "<!-- torn-checkpoint:end -->"
# Used verbatim on the results page and in the status section.
CONTROL_LIMIT = """The returned file holds the driver's checks, not the workers' logs, so it
does not show which step the control's ranks chose or the error that stopped
them; it shows the exit code and that no step was logged after the restart."""


def _arg(flag: str) -> int:
    src = (REPO / "gpu_runs" / "train_evidence_modal.py").read_text()
    m = re.search(rf'"{flag}", "(\d+)"', src)
    if not m:
        raise SystemExit(f"{flag} not found in _torn_plan")
    return int(m.group(1))


def _bound() -> float:
    src = (REPO / "moe-engine" / "benchmarks" / "kill_resume.py").read_text()
    return float(re.search(r"^R4_BOUND = (.+)$", src, re.M).group(1))


def _not_shown() -> str:
    t = PREREG.read_text()
    body = t.split("## Not shown by this run, even if it passes", 1)[1].split("\n## ", 1)[0]
    return " ".join(body.split())


def _e(x) -> str:
    return "—" if x is None else f"{x:.1e}"


def _ok(b: bool) -> str:
    return "pass" if b else "**fail**"


def _check(r: dict, nproc: int, kill_rank: int, steps: int, resume: int) -> dict:
    """V and T1-T4 for one run, as raw values and outcomes."""
    k = r["kill"]
    expect = sorted(
        [f"rank={x:06d}{s}" for x in range(nproc) if x != kill_rank for s in (".pt", ".meta.json")]
        + [f"rank={kill_rank:06d}.pt.tmp"]
    )
    torn = sorted(k.get("torn_files", []))
    attempts = len(set(r["attempt_dirs"]))
    segs = {rk: [(s[0][0], s[-1][0]) for s in v if s] for rk, v in r["per_rank"].items()}
    after = {rk: (v[1] if len(v) > 1 else None) for rk, v in segs.items()}
    ov = [v["max_abs"] for v in r["R4_overlap"].values() if v["max_abs"] is not None]
    return {
        "V": bool(k.get("killed")) and attempts == 2 and torn == expect,
        "torn": torn,
        "torn_ok": torn == expect,
        "attempts": attempts,
        "rc": r["torchrun_rc"],
        "T1": r["R1_pass"],
        "resumed": sum(1 for v in r["R2_resumed"].values() if v),
        "T2": r["R2_pass"],
        "after": after,
        "T3": r["R3_pass"],
        "overlap": [v["steps"] for v in r["R4_overlap"].values()],
        "max_abs": max(ov) if len(ov) == nproc else None,
        "T4": r["R4_pass"],
        "kill_seen": k.get("kill_seen_step"),
        "recovery": r.get("recovery_seconds_informational"),
        "nproc": nproc,
        "steps": steps,
        "resume": resume,
    }


def _segment(after: dict) -> str:
    vals = set(after.values())
    if vals == {None}:
        return "no rank logged a step after the restart"
    if len(vals) == 1:
        a, b = next(iter(vals))
        return f"every rank: steps {a}–{b}"
    return "; ".join(
        f"rank {rk}: {v[0]}–{v[1]}" if v else f"rank {rk}: none" for rk, v in sorted(after.items())
    )


def render(rec: dict, billing: dict | None) -> tuple:
    res = rec["result"]
    files = res["files"]
    nproc = len(res["env"]["nvidia_smi"])
    gpus = sorted({g.split(",")[0] for g in res["env"]["nvidia_smi"]})
    kill_rank, steps = _arg("--kill-rank"), _arg("--steps")
    resume = _arg("--ckpt-step") + 1
    bound = _bound()
    t = _check(files["T/result.json"], nproc, kill_rank, steps, resume)
    c = _check(files["T_ctl/result.json"], nproc, kill_rank, steps, resume)
    commit = rec["commit"][:7]
    rows = [
        (
            "V: one kill, two attempts, torn layout at the kill",
            f"killed once, {t['attempts']} attempts; layout as pre-registered: {t['torn_ok']}",
            "as pre-registered",
            _ok(t["V"]),
        ),
        (
            "T1: torchrun exit code",
            f"{t['rc']}, {t['attempts']} attempts",
            "0 after one restart",
            _ok(t["T1"]),
        ),
        (
            f'T2: ranks logging "Resumed at step {resume}"',
            f"{t['resumed']} of {nproc}",
            f"{nproc} of {nproc}",
            _ok(t["T2"]),
        ),
        (
            "T3: steps after the restart",
            _segment(t["after"]),
            f"{resume}–{steps - 1} on every rank, none missing",
            _ok(t["T3"]),
        ),
        (
            "T4: max \\|Δloss\\| over the re-run steps, all ranks",
            f"{_e(t['max_abs'])} (steps {t['overlap'][0][0]}–{t['overlap'][0][1]})"
            if t["overlap"]
            else "—",
            f"≤ {_e(bound)}",
            _ok(t["T4"]),
        ),
    ]
    ctl_rows = [
        (
            "V",
            f"killed once, {c['attempts']} attempts; layout as pre-registered: {c['torn_ok']}",
            _ok(c["V"]),
        ),
        ("T1", f"torchrun exit code {c['rc']}", _ok(c["T1"])),
        ("T2", f'{c["resumed"]} of {nproc} ranks logged "Resumed at step {resume}"', _ok(c["T2"])),
        ("T3", _segment(c["after"]), _ok(c["T3"])),
        ("T4", _e(c["max_abs"]), _ok(c["T4"])),
    ]
    valid = t["V"] and c["V"] and not c["T2"]
    if not valid:
        reading = "invalid run (validity check V failed, or the control did not fail T2)"
    elif all(t[x] for x in ("T1", "T2", "T3", "T4")):
        reading = (
            "after one rank was killed while writing a checkpoint, every rank resumed from "
            f"the newest complete step on {nproc}× {', '.join(gpus)} over NCCL, with matching "
            "losses, in this run"
        )
    elif not t["T2"]:
        reading = "the fix failed on GPU: the restart did not resume every rank at the newest complete step"
    elif t["T1"] and t["T2"] and t["T3"]:
        reading = "correct step choice, with an observed loss mismatch of the reported size"
    else:
        reading = "failure (see the table)"
    table = "| Rule | Result | Bound | Outcome |\n|---|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {d} | {o} |" for a, b, d, o in rows
    )
    ctable = "| Rule | Result | Outcome |\n|---|---|---|\n" + "\n".join(
        f"| {a} | {b} | {o} |" for a, b, o in ctl_rows
    )
    container_s = res["container_s"]
    cost = (
        f"${billing['settled_usd']:.2f} settled (Modal billing report, app `{billing['app_id']}`, "
        f"checked {billing['report_checked']})"
        if billing
        else f"not settled yet ({container_s:.0f} s in the container; estimate "
        f"${rec['cost_estimate_usd']:.2f})"
    )
    body = f"""# Kill during a checkpoint write: results

Generated by `gpu_runs/ingest_torn_checkpoint.py` from
`gpu_runs/results/torn_t4x4-{commit}.json` (the launch record with the returned
result). Pre-registration:
[`torn_checkpoint_prereg.md`](torn_checkpoint_prereg.md). One run of T and one of
its control T_ctl, at commit `{commit}`, on {nproc}× {", ".join(gpus)}, torch
{res["env"]["torch"]}, CUDA {res["env"]["cuda"]}, NCCL {res["env"]["nccl"]}; app
`{rec["modal_app_id"]}`, call `{rec["function_call_id"]}`.

**Run T** (the fix). Rank {kill_rank} was killed while writing its step-{files["T/result.json"]["torn_save_step"]} checkpoint;
files of that step at the kill: {", ".join(f"`{x}`" for x in t["torn"])}.

{table}

**Control T_ctl** (the same fault; the step-selection rule before the fix).
It must fail T2.

{ctable}

{CONTROL_LIMIT}
In the CPU rehearsal the control's ranks resumed at the torn step and the killed
rank failed to load it
([`torn_checkpoint_cpu_rehearsal/`](../../gpu_runs/results/torn_checkpoint_cpu_rehearsal/)).

**Reading (pre-registered).** {reading}.
Recovery time (informational, not a criterion): {t["recovery"]:.1f} s from the
kill to the first step logged after the restart.

**Scope.** The complete-step rule assumes one store that holds every rank's
files (one node, or a filesystem shared by all nodes); node-local checkpoint
directories on several nodes are not covered.

**Not shown.** {_not_shown()}

Cost: {cost}. All runs are in [`gpu_runs/ledger.md`](../../gpu_runs/ledger.md).
"""
    ctl_line = (
        "The control (the step choice before the fix, same fault) failed T2, as the "
        f"pre-registration requires: {c['resumed']} of {nproc} ranks resumed at step {resume}, "
        f"torchrun exit code {c['rc']}."
        if not c["T2"]
        else "The control did not fail T2, so the run is invalid."
    )
    status = f"""{BEGIN}
### Kill during a checkpoint write ({nproc}× {", ".join(gpus)}, {commit})

One pre-registered run on {nproc}× {", ".join(gpus)} over NCCL: rank {kill_rank} killed while
writing a checkpoint, the other ranks' files of that step already written.
Reading: {reading} (re-run steps max |Δloss| {_e(t["max_abs"])}, bound {_e(bound)}).
{ctl_line}
{CONTROL_LIMIT}
Assumes one store holding every rank's files. Details:
[`evidence/torn_checkpoint_results.md`](evidence/torn_checkpoint_results.md).
{END}"""
    return body, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--billing")
    a = ap.parse_args()
    rec = json.loads(Path(a.result).read_text())
    billing = json.loads(Path(a.billing).read_text()) if a.billing else None
    body, status = render(rec, billing)
    OUT.write_text(body)
    s = STATUS.read_text()
    if BEGIN not in s or END not in s:
        raise SystemExit(f"{STATUS}: markers {BEGIN} / {END} not found")
    STATUS.write_text(s[: s.index(BEGIN)] + status + s[s.index(END) + len(END) :])
    print(f"wrote {OUT.relative_to(REPO)} and the status.md section")


if __name__ == "__main__":
    main()
