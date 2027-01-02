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

## Amendment 1 (2027-01-02, before any mutant has run)

Written after a review of this file; no mutant, baseline or check has run.

**A1. Reference.** Each mutant patches engine code. The dense references of
C2 to C5 are written inside the tests and do not call the patched functions;
C6 to C8 compare with `train_evidence.py ref`, which runs the same engine code
on one process, so a mutant that also acts on one process reaches the
reference too. This matches how the original bugs behaved:

| ID | Reaches the one-process reference? |
|---|---|
| M0 | No (`--expert-scale` is applied in `dist` only, as in the original control) |
| M1, M2, M7, M9 | No (EP, TP or SP collectives only) |
| M3 | Yes (F5 affected every layout, one process included) |
| M4 | No (at one rank the local norm is the global norm) |
| M5 | No (one process has one replica) |
| M6 | No (TP only) |
| M8 | Partly: the per-micro-batch part applies on one process with gradient accumulation, as F22 did |
| M10 | No (at one rank the local fractions are the global ones) |
| O1 | No (at one process FSDP2 leaves the model unwrapped, so the order does not matter) |
| O2 | No (needs dp > 1 with tp > 1) |

Where the reference gets the same bug, C6 to C8 compare two runs that share
it, and a pass there is reported as "shared with the reference", not as
"escaped".

**A2. Reached.** A mutant counts as escaped from a check only if, in that
exact run, it changed something. Each patch records, per process, whether its
code ran and whether its result differed from the unpatched result on the same
input (for M5: whether any replicated parameter differs across ranks after
construction). A run where it changed nothing is written "not reached". This
record is separate from C1 to C8 and is committed with them. For example, C2
runs no backward pass, so M1 (wrong backward only) is "not reached" there.

**A3. Tests written after the bug.** M1 to M10 each have a regression test
written after the original bug was fixed (named in `test_differential.py`,
`test_grad_sync.py`, `test_router_losses.py`, `test_train_step.py`; F2 by the TP
cases of `test_differential.py`; M10 by its `aux-*` layout cases). That biases
C1 to C5 toward catching them. Two outside bugs with no test written for them
in this repo are added:

| ID | Bug | Source |
|---|---|---|
| O1 | The optimizer is built on the parameters before FSDP2 wraps the model, so it updates tensors the model no longer uses | TTrace Table 1 #9, "ZeRO: parameter update failure" (Megatron-LM issue 663, "loss can not decrease") |
| O2 | The TP all-reduce of `RowParallelLinear`'s output runs over the DP group in place of the TP group | TTrace Table 1 #7, "TP: wrong ... communication group" (wrong-communication class) |

A third, FSDP2 units run in a different order on different ranks
(pytorch/pytorch#210490), is not added: it needs a model whose layers run in
a rank-dependent order, which this engine never does. It is a limit.

**A4. Predictions, replacing P-a to P-d.** Counts are over M1 to M10, O1 and
O2, and only over the pairs marked reached (A2); M0 is the control and is not
counted.

- P-a: C2 to C5 together catch every reached mutant among M1 to M10,
  including M4 (C5 runs with clipping active, `clip=0.05`) and M10 (the `aux-*`
  layout cases of C2 to C4). They miss O1 (no test builds the optimizer the way
  `train.py` does).
- P-b: C6 catches every reached mutant that does not reach the reference (A1),
  most by step 1.
- P-c: C7 catches at most half of the reached mutants that do not reach the
  reference.
- P-d: C8 catches at most 2 of the reached mutants; O1 is one of them.
- P-e (unchanged): M0 is caught by C2, C3, C4 and C6.

**A5. Stop rule, replacing the one above.** The old rule could not fire: C6 to
C8 cannot reach M2, M6 and M9, and C2 cannot reach M1. New rule: after the
first five mutants (M1, M4, M7, M8, M10, in that order), if C7 and C8 each catch
every mutant they reach, the loose checks are as good as the strict ones on
this corpus: that is reported as the result and the corpus is not extended.

**A6. C7's bound.** The seed spread of 3 seeds is a weak bound. It becomes the
spread over 10 seeds of the unmutated run, and for every mutant the actual
difference |mean last-20 loss − reference| is reported next to it, so a reader
can apply another bound. This bound is chosen here; it is not torchtitan's
criterion, which this file does not reproduce.

**A7. M5's source.** TTrace Table 1 #6 ("SP: router weights not synchronized",
Megatron-LM issue 599) is classed there as missing communication with wrong
gradients: under sequence parallelism the router's partial gradients were not
summed over the TP group. That is the class of M9 (and of F21's SP part), not
M5. M5's source is F14-init only; the TTrace #6 reference moves to M9, and
TTrace #12 ("SP: layernorm weights not synchronized") is the same class.
