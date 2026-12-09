# Multi-GPU training evidence: pre-registration

Written and committed on 2026-12-09, before the full CPU rehearsal and before
any GPU run. Thresholds in this file do not change after a run. Only the two
broken-control sizes in [Control sizing](#control-sizing) are filled in later,
by the rule written here, in a separate commit before any GPU run.

## Questions

1. **Loss parity.** Does the 4-rank dp=2 × ep=2 configuration produce the same
   per-step loss as a single-device reference, from the same initial weights,
   on the same data?
2. **Convergence.** Does that run learn a small text corpus beyond a unigram
   baseline?
3. **Kill and resume.** Does `train.py`, under torchrun on NCCL, resume after
   one rank is killed, from its latest checkpoint, with the loss curve
   continuing?

No timing or speed claims. Recovery time is recorded for information only.

## Configuration

- Hardware: one node, 4× T4 (Modal). Backend NCCL. CPU rehearsal: 4 Gloo ranks.
- Config: `moe-engine/configs/evidence_t4.yaml`. dp=2, ep=2, tp=1, pp=1;
  hidden 128, 2 layers, 8 experts, top-2, FFN 256, vocabulary 256 (bytes),
  sequence 64, micro-batch 8 per data rank, 1 micro-batch per step (2,048
  tokens per step); float32 (T4 has no bf16); capacity dropping off; AdamW
  lr 1e-3, betas (0.9, 0.95), weight decay 0.1, 20 warm-up steps then cosine
  decay, gradient clip 1.0; router z-loss weight 0, load-balancing weight 1e-2;
  seed 1234; 300 steps; checkpoint every 50 steps.
- Corpus: `moe-engine/benchmarks/build_corpus.py`. All `docs/**/*.md` except
  `docs/evidence/` and `docs/status.md`, sorted by path; a file is held out
  whole when the first byte of SHA-256 of its path is below 26.
  - Training: 25 files, 233,381 bytes, SHA-256
    `37b4d0348fabc8f98f81df991fdad6b49f67a5141f0df2a9378c24370304df91`.
  - Held out: `docs/adr/ADR-005-gpu-architecture-portability.md`,
    `docs/adr/ADR-010-backward-correctness-and-replicated-gradients.md`,
    `docs/benchmarks.md`; 37,984 bytes, SHA-256
    `c0aa901b19edc66f39499674525352a9edb3f56973e7e26fd4d7d6e5943ec597`.
  - 300 steps × 2,048 tokens = 2.63 passes over the training bytes.
  - A run whose corpus hashes differ from these is not a run of this
    pre-registration.

## Runs

| Name | What | Launcher |
|---|---|---|
| A | 4-rank run, 300 steps; writes the dense step-0 weights | `benchmarks/train_evidence.py dist` |
| Ref | single device, loads A's step-0 weights; each step one micro-batch holding the 4 data ranks' rows (32 × 64), in data-rank order (see Amendment 1) | `train_evidence.py ref --order fwd` |
| Ref′ | as Ref, the data ranks' rows in reverse order (rounding control) | `train_evidence.py ref --order rev` |
| Ref64 | as Ref in float64 (informational, not gating) | `train_evidence.py ref --fp64` |
| Ctl | as A, every expert output multiplied by the control scale (broken control) | `train_evidence.py dist --expert-scale` |
| K | `train.py` under torchrun, `--max-restarts=1`, `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`; rank 2 SIGKILLed once | `benchmarks/kill_resume.py` |
| K-ctl | restart from the step-150 checkpoint with the control corruption applied | `benchmarks/kill_resume.py` |

A, Ctl and the references start from identical weights: each rank seeds its
initialisation with `seed × 100 + rank`, and every run records the SHA-256 of
the dense step-0 weights. Different hashes make the comparison invalid.

## Metrics

The loss of a step is the global mean cross-entropy over that step's 2,048
tokens, before the update. Δ(s) = |loss_A(s) − loss_Ref(s)|;
D_ctl(s) = |loss_Ref(s) − loss_Ref′(s)|.

## Rules

**P1 (early parity).** max over steps 0–9 of Δ(s) ≤ 1e-4.
Reason: fp32 unit roundoff u ≈ 6e-8. A reordered sum over n = 2,048 tokens has
a typical relative error near √n·u ≈ 3e-6, about 1.5e-5 on a loss near 5.5;
the worst-case bound n·u is about 7e-4 on the same loss. 1e-4 lies between
the two.

**P2 (whole-run parity).** Over all 300 steps,
median Δ ≤ max(1e-4, 4 × median D_ctl) **and** max Δ ≤ max(1e-3, 4 × max D_ctl).
The number of steps whose first-MoE-layer top-2 expert choices differ between
A and Ref for at least one token is counted and reported.

**C1 (training loss).** mean loss_A over steps 280–299 < 3.5369 nats, the
entropy of the training bytes' unigram distribution.

**C2 (held-out).** After step 299, A's cross-entropy on the held-out bytes
(non-overlapping 65-byte windows, trimmed to a multiple of 32 windows) < 3.5537
nats, the cross-entropy of the held-out bytes under an add-one unigram model
fitted on the training bytes. Both baselines are computed from the bytes alone
by `build_corpus.py`.

**Kill and resume (run K).** The driver waits until all 4 rank files of the
step-150 checkpoint exist, then SIGKILLs rank 2 when rank 2's telemetry
records step 175. Every telemetry line carries its rank; a malformed line is
counted and reported.

- **R1.** torchrun exits 0 after exactly one restart.
- **R2.** After the restart every rank logs "Resumed at step 151".
- **R3.** Every step 0–299 is present on every rank; steps 151 up to the kill
  step appear twice (before and after the kill); no step after the resume is
  skipped.
- **R4.** For every rank and every step that was logged both before the kill
  and after the resume, |Δloss| ≤ 1e-4 (same weights, data and topology; the
  P1 reasoning applies).
- Recovery time, from the kill to the first step logged after the resume, is
  recorded and is not a pass/fail criterion.

## Control sizing

Each broken control must fail clearly; its size is chosen by this rule, from
the full CPU rehearsal, and committed before any GPU run. The thresholds above
are not changed by this step.

- **Parity control (Ctl).** The scale is the smallest of ×1.01, ×1.05, ×1.1,
  ×1.25, ×1.5 for which, in the CPU rehearsal, (a) max over steps 0–9 of
  |loss_Ctl − loss_Ref| ≥ 10 × the P1 bound (1e-3), **and** (b) median and max
  over all steps of |loss_Ctl − loss_Ref| are each ≥ 10 × the corresponding P2
  bound of that rehearsal.
- **Resume control (K-ctl).** The corruption is the first of these, in order,
  for which, in the CPU rehearsal, max over ranks and re-run steps of
  |Δloss| ≥ 10 × the R4 bound (1e-3): (1) optimiser state removed from the
  step-150 checkpoint; (2) as (1), plus every model weight ×1.01; (3) as (1),
  ×1.05; (4) as (1), ×1.1.
- **Chosen by the rule (CPU rehearsal, 2026-12-09, after Amendment 1):**
  parity control scale **×1.05** (×1.01 met the P1 part but not the P2
  median part); resume control **level 0, optimiser state removed**.
- If no entry of a ladder qualifies, that control is unusable: the GPU run is
  not proposed, and this is reported.
- On the GPU the chosen control must fail its rule (P1, or R4). If it does
  not, the matching part of the GPU result is invalid.

## How outcomes are read

| Outcome | Reading |
|---|---|
| P1 and P2 pass, Ctl fails P1 | parity within these tolerances, for this run |
| P1 passes, P2 fails | divergence observed, cause not identified |
| P1 fails | parity failure |
| Ctl passes P1, or init hashes differ | parity comparison invalid |
| C1 and C2 pass | the run learned the corpus beyond a unigram model |
| C1 or C2 fails | convergence failure, reported as such |
| R1–R4 pass, K-ctl fails R4 | resume after a killed rank works, for this run |
| any of R1–R4 fails | resume failure |
| R4 fails on GPU, R1–R3 pass | observed mismatch of the reported magnitude; not by itself evidence of a checkpoint bug (GPU atomics in expert dispatch can make re-run steps differ slightly) |
| K-ctl passes R4 | resume comparison invalid |

A failure is reported as a failure. Tolerances are not retuned and nothing is
rerun to obtain a pass. One rerun is allowed only after an infrastructure or
harness bug that is named before the rerun.

## Not shown by this run

- A kill while a checkpoint is being written. `latest_step()` returns the
  highest step any rank wrote, so a partial step could be chosen on restart;
  run K avoids this by killing after step 150 is complete.
- bf16 or fp16, other layouts (tp, pp, sp), other model sizes, more than one
  node, more than one run of each, and any GPU other than T4.
- Speed, throughput or communication overlap.

## Amendments

**Amendment 1 (2026-12-09, after the CPU rehearsal, before any GPU run).**
The reference as first written fed the 4 data ranks' micro-batches as 4
gradient-accumulation micro-batches. The engine counts the load-balancing
fraction f_e over the global micro-batch (all data ranks, one all-reduce;
`DistributedMoELayer._aux_loss_sums`), so that reference optimised a different
objective. In the CPU rehearsal it failed P2 (max Δ 1.4e-2), and with the
load-balancing weight set to 0 the gap disappeared (max Δ 3.6e-7 over 40
steps). This is a bug in the reference harness, named here before any rerun.
The reference now runs one micro-batch holding all 4 data ranks' rows, so f_e
is counted over the same 2,048 tokens. No threshold, rule or reading changed.

**Amendment 2 (2026-12-09, before any GPU run): reporting and reading.**
No threshold or rule changed.

- The R4 row for a GPU failure in [How outcomes are read](#how-outcomes-are-read)
  was added: the magnitude is reported as an observed mismatch.
- The write-up keeps the first CPU-rehearsal verdict: P2 failed (max Δ 1.4e-2
  against a bound of 1.6e-3); the cause was the reference-harness bug of
  Amendment 1, which corrected it. It is reported in the results, not only in
  version history.
- A parity pass shows that the 4-rank run is consistent with a single-device
  reference that uses the engine's documented load-balancing semantics (f_e
  counted over the global micro-batch, `pkg/distributed/moe_layer.py`,
  `DistributedMoELayer._aux_loss_sums`). It does not show that those semantics
  are the right training objective.
