# CPU rehearsal of the torn-checkpoint run (2026-12-10)

4 Gloo ranks on one CPU host, torch 2.14.1+cpu, `configs/evidence_t4.yaml`,
the byte corpus (train SHA-256 `37b4d034…`). Not GPU evidence: it checks the
driver and the fault injection before any GPU run.

- `T_fixed.json`: `kill_resume.py run --torn-save-step 150 --ckpt-step 100
  --kill-rank 2` on the fixed code.
- `T_ctl_legacy_latest.json`: the same with `--legacy-latest` (the
  step-selection rule before the fix).
- `T_ctl_legacy_latest_attempt1_lines.txt`: the control's "Resumed at" and
  `FileNotFoundError` lines from its second attempt, counted, with the work
  directory replaced by `<workdir>`.
