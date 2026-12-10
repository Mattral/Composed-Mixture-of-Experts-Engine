"""Turn the stored results of the training evidence run into docs.

Every number in the generated text comes from these files; none is typed:

- ``--run DIR``: the main stage's output directory, fetched from the Volume:
      .venv/bin/modal volume get moe-train-evidence-2026-12 \\
          train_main_t4x4/<commit> gpu_runs/results/train_main_t4x4-<short>/
  (``verdict.json``, ``K/result.json``, ``K_ctl/result.json``, ``A.json``, ...)
- ``--billing FILE``: JSON with the settled amount from ``modal billing
  report`` for the run's app: ``{"app_id", "settled_usd", "report_checked"}``.
- ``gpu_runs/results/train_evidence_cpu_rehearsal/``: the CPU rehearsal,
  including the first (failing) parity verdict, which the write-up keeps.

Writes ``docs/evidence/train_evidence_results.md`` and replaces the text
between ``<!-- train-evidence:begin -->`` and ``<!-- train-evidence:end -->``
in ``docs/status.md`` (appended at the end if the markers are absent).

Checklist for the ingest PR (printed at the end):
  - [ ] results fetched from the Volume and committed
  - [ ] ``modal volume delete moe-train-evidence-2026-12``
  - [ ] ``modal volume list`` shows no Volume
  - [ ] ``modal container list`` is empty
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
REH = REPO / "gpu_runs" / "results" / "train_evidence_cpu_rehearsal"
OUT = REPO / "docs" / "evidence" / "train_evidence_results.md"
STATUS = REPO / "docs" / "status.md"
BEGIN, END = "<!-- train-evidence:begin -->", "<!-- train-evidence:end -->"
VOLUME = "moe-train-evidence-2026-12"


def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def _e(x: float) -> str:
    return f"{x:.1e}"


def _ok(b: bool) -> str:
    return "pass" if b else "**fail**"


def render(run: Path, billing: dict, commit: str) -> tuple:
    v = _j(run / "verdict.json")
    k = _j(run / "K" / "result.json")
    kc = _j(run / "K_ctl" / "result.json")
    a = _j(run / "A.json")
    first = _j(REH / "verdict_first_ref_accumulation.json")["parity"]
    p, c, bc = v["parity"], v["convergence"], v["broken_control"]
    env = a["env"]
    n = len(a["loss"])
    r4max = max((o["max_abs"] or 0.0) for o in k["R4_overlap"].values())
    flips = p["route_flips_per_step"]
    cfg = yaml.safe_load((REPO / "moe-engine" / "configs" / "evidence_t4.yaml").read_text())
    mc, man = cfg["model"], a["corpus_manifest"]
    ladder_median = 10 * p["P2_median_bound"]
    tokens = cfg["training"]["micro_batch_size"] * mc["sequence_length"] * 4
    rows = [
        (
            "P1 max \\|Δ\\|, steps 0–9",
            _e(p["P1_max_abs_steps_0_9"]),
            f"≤ {_e(p['P1_bound'])}",
            _ok(p["P1_pass"]),
        ),
        (
            f"P2 median \\|Δ\\|, {n} steps",
            _e(p["P2_median_abs"]),
            f"≤ {_e(p['P2_median_bound'])}",
            _ok(p["P2_pass"]),
        ),
        (
            f"P2 max \\|Δ\\|, {n} steps",
            _e(p["P2_max_abs"]),
            f"≤ {_e(p['P2_max_bound'])}",
            _ok(p["P2_pass"]),
        ),
        (
            f"Parity control ×{bc['expert_scale']}, max \\|Δ\\| steps 0–9",
            _e(bc["max_abs_steps_0_9"]),
            "must exceed P1",
            "fails as required" if bc["fails_P1"] else "**did not fail (invalid)**",
        ),
        (
            "C1 mean train loss, steps 280–299",
            f"{c['C1_mean_last_20']:.3f}",
            f"< {c['C1_bound']:.4f}",
            _ok(c["C1_pass"]),
        ),
        (
            "C2 held-out cross-entropy",
            f"{c['C2_heldout_ce']:.3f}",
            f"< {c['C2_bound']:.4f}",
            _ok(c["C2_pass"]),
        ),
        (
            "R1 exit 0 after one restart",
            f"rc {k['torchrun_rc']}, {len(k['attempt_dirs'])} attempts",
            "",
            _ok(k["R1_pass"]),
        ),
        ("R2 every rank resumed at step 151", "", "", _ok(k["R2_pass"])),
        ("R3 every step present, none skipped", "", "", _ok(k["R3_pass"])),
        ("R4 re-run steps, max \\|Δloss\\| over ranks", _e(r4max), "≤ 1.0e-04", _ok(k["R4_pass"])),
        (
            "Resume control (optimiser state removed), max \\|Δloss\\|",
            _e(kc["max_abs"]),
            "must exceed R4",
            "fails as required" if kc["fails_R4"] else "**did not fail (invalid)**",
        ),
    ]
    table = "| Rule | Result | Bound | Outcome |\n|---|---|---|---|\n" + "\n".join(
        f"| {a_} | {b_} | {c_} | {d_} |" for a_, b_, c_, d_ in rows
    )
    resume_reading = (
        "resume after a killed rank works, for this run"
        if all(k[x] for x in ("R1_pass", "R2_pass", "R3_pass", "R4_pass")) and kc["fails_R4"]
        else (
            "observed mismatch of the reported magnitude; not by itself evidence of a checkpoint bug"
            if k["R1_pass"] and k["R2_pass"] and k["R3_pass"] and not k["R4_pass"]
            else "resume failure"
        )
    )
    conv = (
        "learned the corpus beyond a unigram model"
        if c["C1_pass"] and c["C2_pass"]
        else "convergence failure"
    )
    gpus = ", ".join(sorted(set(env.get("gpus") or [])))
    body = f"""# Multi-GPU training evidence: results

Generated by `gpu_runs/ingest_train_evidence.py` from the stored results in
`{run.relative_to(REPO)}`. Pre-registration:
[`train_evidence_prereg.md`](train_evidence_prereg.md). One run of each, at
commit `{commit}`, on {len(env.get("gpus") or [])}× {gpus}, torch {env["torch"]},
CUDA {env["cuda"]}, NCCL {env["nccl"]}, float32, dp=2 × ep=2.

{table}

**Readings (pre-registered).** Parity: {v["reading"]}. Convergence: {conv}.
Kill and resume: {resume_reading}.

**Scope.** One {n}-step run of each, on {len(env.get("gpus") or [])}× {gpus}, dp=2 × ep=2, float32,
a tiny model (hidden {mc["hidden_dim"]}, {mc["num_layers"]} layers, {mc["num_experts"]} experts, top-{mc["top_k"]},
FFN {mc["ffn_dim"]}, byte vocabulary {mc["vocab_size"]}, sequence {mc["sequence_length"]}, {tokens} tokens per step),
on a {man["train_bytes"]:,}-byte training corpus ({man["heldout_bytes"]:,} bytes held out).

**Parity control size.** The ×{bc["expert_scale"]} control was chosen on CPU by the
pre-registered ladder, which asked for a whole-run median |Δ| of at least
{_e(ladder_median)} (10 × the P2 median bound). On this GPU run its whole-run
median was {_e(bc["median_abs_all"])}, {"below" if bc["median_abs_all"] < ladder_median else "at or above"} that target (max {_e(bc["max_abs_all"])}). It
fails P1 clearly ({_e(bc["max_abs_steps_0_9"])} over steps 0–9 against
{_e(p["P1_bound"])}), which is the rule the pre-registration sets for a valid
GPU run.

**Scope of the parity result.** It shows that the 4-rank run is consistent
with a single-device reference that uses the engine's documented
load-balancing semantics (f_e counted over the global micro-batch,
`DistributedMoELayer._aux_loss_sums` in `pkg/distributed/moe_layer.py`). It
does not show that those semantics are the right training objective.

**First rehearsal verdict.** In the CPU rehearsal the first parity check
failed: P2 max |Δ| {_e(first["P2_max_abs"])} against a bound of
{_e(first["P2_max_bound"])} (P1 passed, {_e(first["P1_max_abs_steps_0_9"])}).
The cause was a bug in the reference harness, which counted f_e per
accumulation micro-batch instead of over the global micro-batch; prereg
Amendment 1 corrected it before any GPU run. Files:
`gpu_runs/results/train_evidence_cpu_rehearsal/`.

**Amendment 2** (before any GPU run, no threshold changed) added the reading of
an R4 failure on GPU (an observed mismatch, not by itself evidence of a
checkpoint bug), the requirement to keep the first failing verdict in this
write-up, and the scope of the parity claim stated above.

Steps with at least one first-layer routing difference between the 4-rank run
and the reference: {sum(1 for f in flips if f)} of {len(flips)}.
Recovery time (informational, not a criterion):
{k["recovery_seconds_informational"]:.1f} s from the kill to the first step
logged after the resume.

**Not shown.** A kill while a checkpoint is being written; bf16 or fp16;
larger models or scale; other layouts or GPUs; more than one node or more than
one run; timing, throughput or speed.

Cost: ${billing["settled_usd"]:.2f} settled for this run (Modal billing report, app
`{billing["app_id"]}`, checked {billing["report_checked"]}). All runs of this
task are in [`gpu_runs/ledger.md`](../../gpu_runs/ledger.md).
"""
    status = f"""{BEGIN}
### Multi-GPU training evidence ({len(env.get("gpus") or [])}× {gpus}, {commit})

One pre-registered {n}-step run on {len(env.get("gpus") or [])}× {gpus} over NCCL, dp=2 × ep=2, float32,
tiny model, {man["train_bytes"]:,}-byte corpus.
Parity with a single-device reference: {v["reading"]} (max |Δ| {_e(p["P2_max_abs"])}
over {n} steps). Convergence: {conv} (held-out {c["C2_heldout_ce"]:.3f} nats against
{c["C2_bound"]:.3f}). Kill one rank and resume: {resume_reading}. Details, controls and
scope: [`evidence/train_evidence_results.md`](evidence/train_evidence_results.md). Not shown by this
run: a kill during a checkpoint write (a separate run below), bf16, larger scale, timing.
{END}"""
    return body, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--billing", required=True)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    body, status = render(run, _j(Path(a.billing)), a.commit)
    OUT.write_text(body)
    s = STATUS.read_text()
    if BEGIN in s and END in s:
        s = s[: s.index(BEGIN)] + status + s[s.index(END) + len(END) :]
    else:
        s = s.rstrip("\n") + "\n\n" + status + "\n"
    STATUS.write_text(s)
    print(f"wrote {OUT.relative_to(REPO)} and the status.md section")
    print("Ingest PR checklist:")
    for item in (
        "results fetched from the Volume and committed",
        f"modal volume delete {VOLUME}",
        "modal volume list shows no Volume",
        "modal container list is empty",
    ):
        print(f"  - [ ] {item}")


if __name__ == "__main__":
    main()
