# bf16 vs float32 tensor-parallel gradient all-reduce under FSDP2: pre-registration

Written 2027-01-02, before any measurement. Results are reported against this
file as written; any change after this commit is an amendment, dated, at the end
of this file.

## Background

Under FSDP2 on a 2-D `dp × tp` mesh with
`MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32)`, a parameter
that is `Replicate` on the TP mesh (a norm weight under sequence parallelism, a
router weight used on sequence-sharded tokens) has a `Partial` gradient. FSDP2
turns it into `Replicate` with an all-reduce in the gradient's dtype, bf16,
before `reduce_dtype` takes effect (pytorch/pytorch#190626). On that issue a
maintainer asked for evidence on whether training numerics are sensitive to this
all-reduce being bf16 instead of float32. This measurement answers that question
for one small model on CPU.

Already checked before this file (not the measurement): the issue's bit-exact
reproducer gives the bf16 result on torch 2.14.1+cpu over Gloo, at mesh (1, 2)
and (2, 2). The function involved (`FSDPParam._get_grad_inner_tensor`) has no
upcast on v2.16.0 or on main (source read on 2027-01-02).

## Question

1. **Gradients.** How much does the bf16 TP all-reduce add to the gradient error
   of TP-replicated parameters, compared with the same step where that
   all-reduce runs in float32, both measured against a float64 reference?
2. **Training.** Does it change the training loss by more than a change of seed
   does?

## Variants (same weights, same batch)

- **A, stock:** torch as installed; the TP all-reduce runs in bf16.
- **B, upcast:** the same, with `FSDPParam._get_grad_inner_tensor` patched at
  run time to cast the gradient to `reduce_dtype` first, as in the closed
  pytorch/pytorch#190627. Nothing else differs.
- **R, reference:** the same model and mesh in float64, no mixed precision.

## Model and setup

- Tiny MoE language model built with stock torch TP and FSDP2 APIs only (not
  this repo's engine, whose own TP path does not reduce these parameters):
  vocab 256, hidden 128, 4 blocks, each `x + MoE(RMSNorm(x))`, 8 experts,
  top-2, expert FFN width 128, no attention, no auxiliary loss.
- TP plan in the style of torchtitan: RMSNorm weights and the router weight
  `SequenceParallel` (Replicate on TP, used on sequence shards); experts
  `ColwiseParallel` / `RowwiseParallel(output_layouts=Shard(1))`; embedding
  `RowwiseParallel(output_layouts=Shard(1))`; head `ColwiseParallel` with a
  replicated output. Experts are computed densely for every token and weighted
  by the top-2 gates (zero for the others).
- FSDP2 `fully_shard` on every block and the root, over the `dp` mesh,
  `MixedPrecisionPolicy(param_dtype=bfloat16, reduce_dtype=float32)` for A and B.
- Data: sequences of length 64 from a fixed random first-order Markov chain over
  the 256 tokens (seeded), batch 8. Loss: cross entropy in float32.
- Layouts (dp, tp): (1, 2), (1, 4), (1, 8), (2, 2), (2, 4). Gloo, CPU, one
  thread per rank, this laptop (8 cores), torch 2.14.1+cpu.

## Measurements

- **Gradient error** at the initial weights, seeds 0, 1, 2 (each seed changes
  the weights and the batch): for each parameter class, `e = ‖g − g_R‖ / ‖g_R‖`
  over all parameters of the class, full tensors. Classes: norm weights (the
  affected class), router weights (affected), expert and embedding and head
  weights (TP-sharded, the control).
- **Training:** A and B, 300 AdamW steps (lr 1e-3, weight decay 0), seeds 0, 1,
  2, at (1, 8) and (2, 4). Metric: mean loss over the last 20 steps.

## Pass/fail rules and predictions

- **S (sanity):** the control class gradients of A and B are bitwise equal at
  every layout and seed. Prediction: yes. If not, the patch changes more than
  the TP all-reduce and the comparison is void.
- **H1 (gradients):** at tp = 8, the median over seeds of `e_A / e_B` for norm
  weights is at least 1.5, and the same for router weights. Prediction: yes for
  both, the ratio between 1.3 and 3 and growing with tp.
- **H2 (training):** at each of the two layouts, `|loss_A − loss_B|` of each
  seed is smaller than the seed spread of B (largest minus smallest of the three
  seeds). Prediction: yes at both layouts.

Whatever the outcome of each rule, all numbers are reported: the raw
per-seed, per-layout values are saved as JSON next to the results file.

## Limits known in advance

- Gloo's CPU all-reduce order and algorithm differ from NCCL's; the sizes of
  the rounding errors should be similar, the exact bits will not be.
- One tiny model, no attention, 300 steps. A small H2 effect here does not show
  that large runs are unaffected; a large H1 effect would not by itself show
  that they are.
