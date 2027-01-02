# Which checks catch which silent MoE bugs: pre-registration

Written 2027-01-02, before any mutant is run. Results are reported against
this file as written; any change after this commit is an amendment, dated, at
the end of this file.

## Question

A silent bug lets training run and the loss fall while the model learns
something slightly wrong. For the silent bugs this engine has actually had, and
a few reported elsewhere, which kinds of check catch each one, at how many
ranks, and after how many steps?

The checks range from strict to loose. Other frameworks mostly rely on the
loose end: torchtitan compares loss curves across layouts
(`docs/debugging.md`) and golden loss curves per fixed topology. This engine's
CI compares every layout with a dense single-device reference, tensor by
tensor. The corpus measures what each kind of check buys.

## Mutants

Each mutant re-introduces one bug by patching the engine at run time, from a
test-only module selected by an environment variable. No engine source file
changes. Each is modelled on a bug this engine had (CHANGELOG finding IDs) or
one reported elsewhere.

| ID | Bug put back | Source |
|---|---|---|
| M1 | EP dispatch/combine without autograd: expert weights get no gradient | F1 |
| M2 | Column-parallel input gradient not summed over TP | F2 |
| M3 | Router aux losses read from block 0 only and detached | F5 |
| M4 | Gradient clipping by each rank's local norm | F14 |
| M5 | Replicated parameters not broadcast after construction (ranks start from different replicas) | F14-init; TTrace "router weights not synchronized" |
| M6 | TP peers draw different micro-batches | F18 |
| M7 | Replicated-parameter gradients not summed over EP | F21 |
| M8 | Each rank's own mean loss, averaged, in place of the global-batch mean | F22 |
| M9 | Sequence-parallel marks dropped under FSDP2, so SP weights are not summed over TP at dp > 1 | F26 |
| M10 | Load-balance expert fractions from each rank's own tokens, not the global batch | arXiv 2611.15271 (per-device statistics) |
| M0 | Expert outputs × 1.05 | the control of `train_evidence_prereg.md` |

Before the matrix runs, each mutant is checked to change the engine's
behaviour on at least one layout (a mutant that changes nothing is reported
and dropped, not counted as "escaped").

## Checks

| ID | Check | What it compares |
|---|---|---|
| C1 | Tier-0 unit tests (one process) | as in CI |
| C2 | Differential forward tests | layout vs dense reference, outputs |
| C3 | Differential gradient tests | layout vs dense reference, every parameter gradient |
| C4 | Differential optimizer-step tests | layout vs dense reference, parameters after one step |
| C5 | `test_train_step.py` | one `train.train_step` at tp = 2 vs dense, with clipping and accumulation |
| C6 | Strict loss parity | `train_evidence.py` dist vs ref on CPU, same init and batch, rules P1 and P2 of `train_evidence_prereg.md` |
| C7 | Loose loss curve | the same runs; fails if the mean loss of the last 20 of 300 steps differs from the reference by more than the seed spread of the unmutated run (largest minus smallest of 3 seeds) |
| C8 | Does it train | fails if the loss is not finite or the last-20-step mean is not below the unigram entropy of the training bytes (the threshold of rule C1 in `train_evidence_prereg.md`) |

C1 to C5 run as the CI jobs run them (same files, same selection). C6 to C8
run at dp2×ep2, the layout `train_evidence.py` supports (it has no TP). The TP
mutants M2, M6 and M9 are reported as "not reached" for C6 to C8 unless the
harness gains TP in a dated amendment before their runs. Every check is run on unmutated code first and must pass there; a check
that fails unmutated is reported and excluded.

## Measurements

For each mutant and check: caught or not; for C2 to C5, the smallest rank
count (2 or 4) among the failing cases; for C6, the first step at which Δ
exceeds the P1 bound. The raw pytest JUnit XML and the JSON of every run are
committed.

## Predictions

- P-a: C2 to C5 together catch every mutant except M4 (local clipping only
  matters when clipping is active) and M10 (caught only by the `aux-*` layout
  cases).
- P-b: C6 (strict loss parity) catches every mutant it reaches, most by step 1.
- P-c: C7 (loose loss curve) catches at most half of the mutants it reaches.
- P-d: C8 (does it train) catches at most 2 of the mutants it reaches.
- P-e: M0 is caught by C2, C3, C4 and C6 (it is the known control).

## Stop rule

If every check from C2 to C7 catches every mutant, the matrix cannot tell the
checks apart: the corpus is reported as that result and not extended past
these ten.

## Limits known in advance

CPU and Gloo only; the smoke model and the byte corpus of
`train_evidence_prereg.md`; 300 steps. A bug caught here on a toy model may be
harder to see on a large one, and the reverse.
