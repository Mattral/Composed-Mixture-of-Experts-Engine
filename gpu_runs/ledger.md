# Modal cost ledger

Estimates come from `modal_app.py` (per-second prices read 2026-12-01; the
same rates as `modal billing rates`). "Billed" is from
`modal billing report --for today`, summed per app, and can lag the run by
some minutes. Credits only; no charges beyond the monthly credits so far.

| Date (UTC) | Run | Modal app | Elapsed | Estimate before run (expected / ceiling) | Billed | Note |
|---|---|---|---|---|---|---|
| 2026-12-01 | access probe (0.25 CPU) | ap-ftJgaAao61afeHeJxJEJUg | 8 s | — | not listed | |
| 2026-12-01 | cpu_rehearsal, image build | ap-UrNffDGSUKDl1ztsv2sEcx | — | $0.06 / $0.17 | $0.0046 | numpy 2.5.4 needs Python 3.12; image was 3.11 |
| 2026-12-01 | cpu_rehearsal | ap-JTAg0zYfipnElVipRiRRzr | 799 s | $0.06 / $0.17 | $0.1170 | tests ran; result lost to an unpickling bug (`TorchVersion`) |
| 2026-12-01 | cpu_rehearsal | ap-oczwvGWCfe2n6mFCtF3yMd | 561 s | $0.06 / $0.17 | $0.0779 | ok: 243 passed (Gloo), kernels 61 passed, 3 skipped |
| 2026-12-01 | t4_smoke (1× T4), commit ab6616d | ap-laKfowmsq24IjVVekj7Ud3 | 67 s | $0.15 / $0.23 | $0.0111 | passed: kernels 63 passed 1 skipped, train smoke, benchmark with GPU baseline |
| 2026-12-01 | t4x2_nccl (2× T4), commit ab6616d | ap-6gOLYVHUc2V6fh1andmSz3 | 194 s | $0.60 / $0.91 | $0.0692 | failed: `test_ep_forward_matches_dense[ep2-E8-k1-imbal-drop]`, NCCL all-to-all timeout; stopped, no retry, stage 3 not run |
| 2026-12-01 | t4x2_nccl rerun 1 after the EP stream fix, commit 865b322 | ap-UH12tYaOnD461NeFZsBuab | 539 s | $0.60 / $0.91 | $0.2701 | 150 passed, 3 failed, 90 skipped (4-rank). All 2-rank differential cases pass incl. the case that hung. Failures: 2× test_train_step (harness: CPU generator under CUDA default device), 1× test_grad_sync FSDP2 (cause not captured) |

Billed / expected on the rehearsals was 1.9× and 1.3×. The per-second
formula applied to the actual elapsed time was within 5% of the bill; the
expected durations were short. They were raised after these runs (see
`STAGES` in `modal_app.py`).

Running total billed: $0.55 (2026-12-01, `modal billing report`).
