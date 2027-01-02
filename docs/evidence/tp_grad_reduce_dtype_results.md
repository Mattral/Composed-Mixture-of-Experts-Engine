# bf16 vs float32 tensor-parallel gradient all-reduce under FSDP2: results

Measured 2027-01-02 on one laptop (WSL2, 8 cores), torch 2.14.1+cpu, Gloo, one
thread per rank. The rules and predictions are in
[`tp_grad_reduce_dtype_prereg.md`](tp_grad_reduce_dtype_prereg.md), committed and
pushed before the measurement (commit `afdfbac`). Script:
[`moe-engine/benchmarks/tp_grad_reduce_dtype.py`](../../moe-engine/benchmarks/tp_grad_reduce_dtype.py).
Raw numbers: [`tp_grad_reduce_dtype/grads.json`](tp_grad_reduce_dtype/grads.json)
and [`tp_grad_reduce_dtype/train.json`](tp_grad_reduce_dtype/train.json), with
the console logs next to them.

## Outcome against the rules

| Rule | Prediction | Result |
|---|---|---|
| S: TP-sharded (unaffected) gradients of A and B bitwise equal | yes | **Passed**, 15 of 15 layout and seed pairs |
| H1: at tp = 8, median `e_A / e_B` ≥ 1.5 for norm and for router weights | yes, 1.3 to 3 | **Failed**: 1.033 for norm weights, 1.0007 for router weights. The prediction was wrong |
| H2: `\|loss_A − loss_B\|` below the seed spread of B, every seed, both layouts | yes | **Passed**: at most 0.0030, against a spread of 0.044 and 0.046 |

The patch is active: the norm and router gradients of A and B differ in all 15
pairs, while every other gradient is bitwise equal (rule S). So the two variants
differ only in the dtype of the TP all-reduce.

## Gradients

Medians of three seeds. "Error" is `‖g − g_R‖ / ‖g_R‖` against the float64
reference R; "extra" is `‖g_A − g_B‖ / ‖g_R‖`, the part the bf16 all-reduce adds.

| dp × tp | Norm: error of B | Norm: extra | Norm: `e_A / e_B` | Router: error of B | Router: extra | Router: `e_A / e_B` |
|---|---|---|---|---|---|---|
| 1 × 2 | 1.54e-2 | 1.9e-3 | 1.005 | 6.24e-2 | 1.8e-3 | 1.0004 |
| 1 × 4 | 1.18e-2 | 2.5e-3 | 1.030 | 5.75e-2 | 2.6e-3 | 1.0012 |
| 1 × 8 | 1.50e-2 | 3.2e-3 | 1.033 | 7.48e-2 | 3.4e-3 | 1.0007 |
| 2 × 2 | 1.53e-2 | 1.4e-3 | 1.002 | 6.24e-2 | 1.7e-3 | 1.0007 |
| 2 × 4 | 1.18e-2 | 2.3e-3 | 1.017 | 5.75e-2 | 2.4e-3 | 1.0011 |

![Gradient error with a float32 TP all-reduce, and the extra difference from a bf16 one](../figures/tp_grad_reduce_dtype.svg)

The bf16 all-reduce changes these gradients by about 0.2 to 0.3% of their size,
more at larger tp (1.9e-3 at tp 2, 3.2e-3 at tp 8, dp 1). The bf16 forward and
backward already put 1.2 to 1.5% error into the norm gradients and 6 to 7% into
the router gradients, in both variants. The two errors combine close to how two
independent errors would (`sqrt(e_B² + extra²) / e_B` is within 0.01 of the
measured ratio at tp 8), so the total error changes by 0.04% (router, tp 2) to 4% (norm, tp 8, one seed). At tp = 8 the
per-seed norm ratios are 1.022, 1.044 and 1.033.

## Training

300 AdamW steps (lr 1e-3), loss from 5.73 at step 0 to about 2.95. Mean loss
over the last 20 steps:

| dp × tp | Seed | A (stock) | B (upcast) | `\|A − B\|` |
|---|---|---|---|---|
| 1 × 8 | 0 | 2.9325 | 2.9311 | 0.0014 |
| 1 × 8 | 1 | 2.9757 | 2.9752 | 0.0005 |
| 1 × 8 | 2 | 2.9537 | 2.9506 | 0.0030 |
| 2 × 4 | 0 | 2.9319 | 2.9314 | 0.0005 |
| 2 × 4 | 1 | 2.9754 | 2.9776 | 0.0022 |
| 2 × 4 | 2 | 2.9512 | 2.9512 | 0.0001 |

Seed spread of B: 0.0441 at 1 × 8 and 0.0462 at 2 × 4. The A and B losses first
differ at step 1 or 2 and stay within 0.016 of each other at every step.

## Scope

For this model, the bf16 TP all-reduce is a small part of the gradient error of
a bf16 step, and it does not move the loss by more than a seed does. The
reduction error grows with tp, so a tp larger than 8, or parameters whose
partial gradients cancel more than these do, may give larger numbers. Other limits, as listed before the run: Gloo on CPU sums in a different
order from NCCL, the model has no attention, and 300 steps of a 1.1M-parameter
model say little about long runs of large ones.

The router gradients of this model have 6 to 7% error in bf16 with either
all-reduce, so that error comes from the bf16 forward and backward. Its cause
was not measured further here.

## Notes on the runs

- The first gradient run stopped at model construction, before any number was
  computed: `SequenceParallel` applied to the router's wrapper module raised
  `KeyError: parameter name can't contain "."` (the wrapper has a child module
  with parameters). The plan was changed to apply it to the inner `nn.Linear`
  (`moe.router.proj`) and the run was started again. This is the only change
  between the pre-registration and the run.
- The training run was started under a 50-minute `timeout`, which would have
  stopped it before the end (it took 51 minutes). The `timeout` process was
  stopped at minute 10; the training process itself ran on unchanged.
- In the two console logs, the local path of the checkout is replaced by
  `<repo>/`; nothing else in them is changed.

## Reproduce

From `moe-engine/`, on a machine with at least 8 cores:

```bash
python benchmarks/tp_grad_reduce_dtype.py grads --out ../docs/evidence/tp_grad_reduce_dtype
```

```bash
python benchmarks/tp_grad_reduce_dtype.py train --out ../docs/evidence/tp_grad_reduce_dtype
```

The first takes about a minute here, the second about 50 minutes.
