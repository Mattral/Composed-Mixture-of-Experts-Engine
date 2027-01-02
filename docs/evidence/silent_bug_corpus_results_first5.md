# Which checks catch which silent MoE bugs: results for the first five mutants

Run 2027-01-02, 20:33–21:58 JST, on one laptop (WSL2, 8 cores), torch
2.14.1+cpu, Gloo, at commit `46383a9` of this branch. Rules:
[`silent_bug_corpus_prereg.md`](silent_bug_corpus_prereg.md) with Amendment 1.
Runner: `moe-engine/benchmarks/silent_bug_corpus.py`; planted bugs:
`moe-engine/tests/mutants/`. Raw files (JUnit XML, logs, training JSON,
verdicts, reach records, `matrix.json`):
[`silent_bug_corpus/raw/`](silent_bug_corpus/raw/), with local paths replaced
by `<repo>`, `<out>` and `<tmp>`.

## Baseline (unmutated)

Every check passes on unmutated code: Tier-0 446 of 446 run (5 skipped), the
multi-process job 20 of 20, the differential job 300 of 300 (1 skipped); strict
loss parity P1 and P2 pass. Ten seeds of the unmutated dp2×ep2 run end with
last-20-step mean losses from 2.7548 to 2.7851: C7's bound (seed spread) is
0.0303. The single-process reference ends at 2.7655.

## Matrix

Failing test cases out of those run, per check. "Not reached" (Amendment 1,
A2): the planted code ran but changed no result in that job.

| | C1 Tier-0 | C2 forward | C3 gradients | C4 SGD step | C5 train step | other CI | C6 strict loss parity | C7 loose loss curve | C8 does it train |
|---|---|---|---|---|---|---|---|---|---|
| M1 (F1) EP a2a without autograd | 3 / 446 | 0 / 107 ¹ | 95 / 107 | 26 / 26 | 2 / 5 | 1 / 74 | caught, step 1 | caught: 0.193 > 0.030 | no (2.958) |
| M4 (F14) local clip norm | 0 / 446 ² | 0 / 107 | 7 / 107 | 7 / 26 | 1 / 5 | 0 / 74 | caught (P2), step 13 | no: 0.0004 | no (2.766) |
| M7 (F21) no EP sum of replicated grads | 0 / 446 ² | 0 / 107 | 10 / 107 | 10 / 26 | 0 / 5 | 3 / 74 | caught, step 1 | no: 0.0068 | no (2.772) |
| M8 (F22) per-rank mean objective | not reached | not reached | not reached | not reached | not reached | not reached | caught, step 6 | no: 0.0014 | no (2.764) |
| M10 per-rank load-balance fractions | 0 / 446 ³ | 0 / 107 | 4 / 107 | 4 / 26 | 0 / 5 | 0 / 74 | caught (P2), step 21 | no: 0.0005 | no (2.766) |
| M0 control, experts × 1.05 | not run ⁴ | not run | not run | not run | not run | not run | caught, step 0 | no: 0.0004 | no (2.766) |

C7 column: |last-20 mean − reference| against the seed spread 0.0303. C8
column: last-20 mean against 3.528 nats (unigram entropy of the training
bytes); every run trains. "Other CI" is the multi-process job (20) plus
`test_comm_ops.py` and `test_grad_sync.py` (54).

1. The reach record is kept per CI job, not per test. M1 changed results in the
   differential job; M1 changes only the backward pass, so it cannot change
   a forward (C2) result.
2. Not reached in Tier-0 (the planted code did not run there).
3. Ran in Tier-0 without changing a result.
4. M0 exists only as `train_evidence.py --expert-scale`; the planted-bug module
   has no M0 yet, so C1 to C5 were not run for it.

## Outcome against the predictions (Amendment 1, A4)

- **P-a** (C2 to C5 catch every reached mutant): holds for the four reached
  (M1, M4, M7, M10). M8 was not reached by any test job.
- **P-b** (C6 catches every reached mutant that does not reach the reference,
  most by step 1): C6 catches all four such mutants (M1, M4, M7, M10), and also
  M8, which partly reaches the reference (A1). "Most by step 1" does not hold:
  two of the four at step 1 (M1, M7), M4 at step 13 and M10 at step 21. M4 and
  M10 pass P1 (steps 0–9) and fail P2.
- **P-c** (C7 catches at most half of the reached mutants that do not reach
  the reference): holds, 1 of 4 (M1). C7 also passes M8 and the ×1.05 control.
- **P-d** (C8 catches at most 2): holds, 0 of 5.
- **P-e** (M0 caught by C2, C3, C4 and C6): C6 part holds; C2 to C4 not run
  (note 4).

## Stop rule (A5)

After the first five, C7 caught one of five and C8 none, so the loose checks
are not as good as the strict ones on this corpus. The rule does not fire; the
corpus continues with M2, M3, M5, M6, M9, O1 and O2, and M0 gets a planted-bug
version for C1 to C5.

## Notes on the runs

- Before the matrix, each of the five was checked to change something, on a
  subset of tests: M4 on `test_train_step.py` (reached; the clipped case
  failed), M8 on `test_train_step.py` (ran, changed nothing), M1 and M7 on the
  ep2 layout cases, M10 on the `aux-*` layout cases (8 cases failed). These
  runs are not part of the matrix.
- The first `report` read the wrong keys of the verdict JSON and showed C6 as
  empty. The reading was fixed in the runner and `report` was run again on the
  same files; no training run or test was repeated.
- M8 changes results only in `train.train_step`, which only C5 and C6 to C8
  call. C5 runs at tp = 2 with one data rank; the reach record shows M8 ran
  there and changed no result (with one data rank and equal micro-batch sizes
  the pre-F22 objective equals the global mean).
