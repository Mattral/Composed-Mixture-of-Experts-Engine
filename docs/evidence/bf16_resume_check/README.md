# bf16 resume on CPU: losses repeat bit for bit

Run 2027-01-02 on one laptop (WSL2, 8 cores), torch 2.14.1+cpu, Gloo, at commit
`8ec272d` of this branch.

`config.yaml` is `configs/smoke.yaml` with `dtype: bfloat16`, `max_steps: 10`,
`ckpt_interval: 5`, `data_parallel: 2`, `retention: 5` and run-local paths.

1. `torchrun --standalone --nproc_per_node=2 train.py --config config.yaml`:
   steps 0–9, checkpoints at steps 5 and 10 (`run1.jsonl`, `run1.log`).
2. The step-10 checkpoint was deleted and the same command run again. Both
   ranks log "Resumed at step 6" and run steps 6–9 (`run2.jsonl`, `run2.log`).

Result: the loss of every (rank, step) pair in steps 6–9, 8 of 8, is bitwise
equal between the two runs. Same layout, same thread settings, same machine;
other layouts, thread counts or GPUs are not covered by this check.

Check:

```bash
python3 -c "import json; L=lambda f:{(j.get('rank'),j['step']):j['loss'] for j in map(json.loads,open(f))}; a,b=L('run1.jsonl'),L('run2.jsonl'); print(sum(a[k]==b[k] for k in b), 'of', len(b))"
```
