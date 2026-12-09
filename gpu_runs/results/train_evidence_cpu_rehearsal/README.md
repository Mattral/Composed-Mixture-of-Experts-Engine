# CPU rehearsal of the training evidence run (2026-12-09)

4 Gloo ranks on one CPU host, torch 2.14.1+cpu. Not GPU evidence: it checks the
harness before any GPU run. A and the parity controls ran at commit 4428a5d;
the amended references (one global micro-batch, prereg Amendment 1) at d7cab5f.

- `verdict_first_ref_accumulation.json`: first verdict, reference with 4
  accumulation micro-batches; P2 failed (the harness bug of Amendment 1).
- `verdict_amended_ctl1.01.json`, `verdict_amended_ctl1.05.json`: verdicts with
  the amended reference and the ×1.01 and ×1.05 parity controls (ladder).
- `kill_resume_K.json`, `kill_resume_Kctl_level0.json`: run K and the resume
  control at level 0 (optimiser state removed).
