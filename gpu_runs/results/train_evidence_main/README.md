# Training evidence, GPU results (2026-12-09)

- `run_93009ce/`: the main stage at commit 93009ce (4× T4, NCCL), as written to
  the task Volume: verdict, per-run JSON and logs, kill/resume run and its
  control. Read by `gpu_runs/ingest_train_evidence.py`.
- `billing_2026-12-09.json`: `modal billing report --start 2026-12-09 --end
  2026-12-10 --json`, checked 2026-12-10. `billing_main.json`: the main run's
  row from it, in the form the ingest script reads.
- `smoke1_5bdfada_recovered_fc-01M9CHHHBWH9XSEP892PGDB8XR.json`: the first
  smoke stage's return value, recovered on 2026-12-09 from the Modal function
  call after the launcher could not unpickle it (see `gpu_runs/ledger.md`).
- `smoke2_b0472b0/`: the second smoke stage at commit b0472b0 (4× T4, NCCL; smoke,
  not evidence), as written to the task Volume and downloaded on 2026-12-10
  before the Volume was deleted: per-rank NCCL, all-reduce and save/load checks
  (`checks.json`), the 20-step parity runs and verdict, and the short kill/resume
  run and its control, with logs. Its launch record and returned result are not
  committed; the cost is in `gpu_runs/ledger.md`.
