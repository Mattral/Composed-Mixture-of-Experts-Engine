# Modal cost ledger

Estimates come from `modal_app.py` (per-second prices read 2026-12-01; the
same rates as `modal billing rates`). "Billed" is the settled amount from `modal billing report`, summed per
app, checked on 2026-12-03. Credits only; no charges beyond the monthly credits so far.

| Date (UTC) | Run | Modal app | Elapsed | Estimate before run (expected / ceiling) | Billed | Note |
|---|---|---|---|---|---|---|
| 2026-12-01 | access probe (0.25 CPU) | ap-ftJgaAao61afeHeJxJEJUg | 8 s | — | not listed | |
| 2026-12-01 | cpu_rehearsal, image build | ap-UrNffDGSUKDl1ztsv2sEcx | — | $0.06 / $0.17 | $0.0046 | numpy 2.5.4 needs Python 3.12; image was 3.11 |
| 2026-12-01 | cpu_rehearsal | ap-JTAg0zYfipnElVipRiRRzr | 799 s | $0.06 / $0.17 | $0.1170 | tests ran; result lost to an unpickling bug (`TorchVersion`) |
| 2026-12-01 | cpu_rehearsal | ap-oczwvGWCfe2n6mFCtF3yMd | 561 s | $0.06 / $0.17 | $0.0779 | ok: 243 passed (Gloo), kernels 61 passed, 3 skipped |
| 2026-12-01 | t4_smoke (1× T4), commit ab6616d | ap-laKfowmsq24IjVVekj7Ud3 | 67 s | $0.15 / $0.23 | $0.0111 | passed: kernels 63 passed 1 skipped, train smoke, benchmark with GPU baseline |
| 2026-12-01 | t4x2_nccl (2× T4), commit ab6616d | ap-6gOLYVHUc2V6fh1andmSz3 | 194 s | $0.60 / $0.91 | $0.0692 | failed: `test_ep_forward_matches_dense[ep2-E8-k1-imbal-drop]`, NCCL all-to-all timeout; stopped, no retry, stage 3 not run |
| 2026-12-01 | t4x2_nccl rerun 1 after the EP stream fix, commit 865b322 | ap-UH12tYaOnD461NeFZsBuab | 539 s | $0.60 / $0.91 | $0.2701 | 150 passed, 3 failed, 90 skipped (4-rank). All 2-rank differential cases pass incl. the case that hung. Failures: 2× test_train_step (harness: CPU generator under CUDA default device), 1× test_grad_sync FSDP2 (cause not captured) |
| 2026-12-02 | t4x2_nccl rerun 2 (last allowed without asking), commit ed2e243 | ap-T0OsjF4Whj5ZShiz3md9hd | 1000 s (526 s tests; rest queued for GPUs) | $0.60 / $0.91 | $0.2543 | passed: 153 passed, 90 skipped (4-rank). FSDP2 grad-sync and both tp2 train-step cases pass |
| 2026-12-02 | t4x4_nccl (4× T4, 4-rank cases), commit ed2e243 | ap-WWey2sMdNlcrJA0GgbuyiP | 1307 s (732 s tests) | $1.00 / $1.50 | $0.5713 | failed: 6 failed, 85 passed, 152 skipped. 5× EP `ep4-E5-k1-imbal` backward all-to-all hang (empty EP rank, fixed in a629aba); 1× `test_global_token_count_sums_over_data_ranks_only[dp2-tp2]` TCPStore connect timeout, unexplained. Stopped, no retry |
| 2026-12-02 | t4x4_nccl rerun after the empty-rank fix, commit 0bf8eec | ap-ksywDw0xr6uFHQMEY4eun4 | 304 s | $1.00 / $1.50 | $0.2329 | failed at the first failure (--maxfail=1): 23 passed, 1 failed. `ep4-E5-k1-imbal-{nodrop,drop}`, which hung before, completed. `ep4-E10-k2-imbal-drop` failed: TCPStore client connect timeout before the process group formed (second occurrence). A100 stage not run |
| 2026-12-02 | a100_router (1× A100-80GB), commit c42acd7 | ap-3tKwcz4YHfEkjCR99YznJa | 54 s | $0.39 / $0.98 | $0.0435 | passed: kernels 63 passed 1 skipped; router baselines (eager, compile, fp16, bf16) |
| 2026-12-02 | a100_router rerun for the N=1024 Triton figure, commit 2e66221 | ap-elztRlKVcDC9gNPR11X9uD | 63 s | $0.39 / $0.98 | $0.0523 | passed; N=1024 Triton time reproduced (0.509 → 0.527 ms) |
| 2026-12-02 | t4x4_nccl rerun with store diagnostics, commit 2e66221 | ap-znPjEKNfFtZIDxIBQhWi4G | 553 s | $1.00 / $1.50 | $0.4269 | passed: sweep 23 passed; 4-rank set 106 passed, 0 failed. No TCPStore timeout; store connect 1.58 s median, 2.40 s max over 220 rank connects |
| 2026-12-02 | h100_router (1× H100, benchmark only), commit 9eb9d14 | ap-pMtvsAjjfNkJSEtDK0rfQX | 46 s | $0.14 / $0.35 | $0.0551 | ran: Triton router on sm_90; eager PyTorch faster at every shape and dtype. Kernel tests not run on H100 |
| 2026-12-02 | t4x2_nccl final (cap $0.48), commit 12e17cd, stopped by the operator before it finished | ap-TQAGbAYV4AriiQxHL97XXz | — | $0.30 / $0.48 | $0.3156 | no result: the client was stopped on request |
| 2026-12-02 | t4x2_nccl final rerun, commit 12e17cd | ap-ed8u8Jl2558wRKDedkTp6Y | 552 s | $0.30 / $0.48 | $0.2619 | passed: 161 passed, 105 skipped (4-rank); every 2-rank case incl. the degenerate sweep. The last GPU run of this work |
| 2026-12-02 | t4_smoke on PR #5 (router eager default), commit fe2331c | ap-x5l6iqziskf3sRDYGTekAW | 45 s | $0.03 / $0.09 | $0.0100 | passed: kernels 63 passed 1 skipped (Triton, strict); train smoke on CUDA; benchmark rows record router_path: Triton rows "triton", MoE layer on CUDA "eager" |
| 2026-12-03 | t4x4_bundle, commit 0466845 (PR #10 head) | ap-bPSnDQkh7kVxQMaqnJQdaR | 204 s | $0.96 / $2.00 | not settled (≈$0.17 at elapsed) | dp4 + empty-batch 19 passed and PP gradients 3 passed on NCCL. Chaos A: 3 runs passed, then each errored at teardown (`pgrep` not in the image), stopping the step at 3 errors; procps added to the image |
| 2026-12-03 | t4x4_bundle rerun, commit fcd9582 (PR #10 head) | ap-vFi7iln5bSkUYGDrSfgGlZ | 910 s | $0.96 / $2.00 | not settled (≈$0.76 at elapsed) | passed: dp4 + empty-batch 19 passed, PP gradients 3 passed, Chaos A 20/20 (fresh store per restart; `CHAOS_BACKEND=nccl` configured, the backend each worker used was not recorded) |
| 2026-12-03 | h100x4_nccl, commit fcd9582 (PR #10 head) | ap-acEEUtyd5bkA9MwYz662O5 | 461 s | $2.74 / $6.39 | not settled (≈$2.10 at elapsed) | step 1 stopped at its first failure: 21 ep=4 forward cases passed, then `ep4-E10-k2-bal-drop` hit a TCPStore connect timeout (rank 0 never reached `store_connected`); the remaining 4-rank cases did not run. 2-rank empty-batch 6 passed; PP gradients 3 passed |
| 2026-12-03 | t4x4_chaos, commit f0eb056 (PR #10 head) | ap-Casr8wkP1PzAyLrsmeB7E4 | 1208 s | $1.01 / $1.41 | not settled (≈$1.00 at elapsed) | Chaos A over NCCL. With the fix (x20, 240 s limit per run): 17 passed, 1 failed, 1 passed, then the step hit its 800 s budget during run 20; the step's JUnit was lost with it, so the failure detail and backend records are not available. Shared-store baseline (x5): 5 recovered within 120 s, every worker `nccl` on `cuda` |
| 2026-12-03 | No container started (stopped while queued): t4x8_ep8 at d7572ac (8× T4, queued 14:17–14:35 JST); l4x8_ep8 at c9c551c (8× L4, queued 14:37–14:55 JST) | ap-iDEQ5siUAQveMK7cLnntwD; ap-p3fITHqak3hZ3fRqV1r4dp | queue only | $0.28 / $0.88; $0.36 / $1.17 | the settled Modal bill (expected about $0: no container ran) | Not run. The result files show `RemoteError` and `cost_estimate_usd` 1.6666 and 2.0271: the per-second rate applied to queue time, not a cost, not counted in any total |
| 2026-12-03 | h100_kernels, commit da503e4 (PR #10 head) | ap-HALCPzDPUZAxqKYrSDF8jw | 21 s | $0.056 / $0.094 | not settled (≈$0.03 at elapsed) | passed: kernel tests 63 passed, 1 skipped (needs 2+ GPUs, as on T4) on 1× H100, Triton 3.8.0 |
| 2026-12-03 | h100x4_rerun, commit 50b3236 (PR #10 head) | ap-uYc4cfVCgcaDhS1di9wuvZ | 583 s | $2.77 / $3.95 | not settled (≈$2.88 at elapsed) | passed: 98 passed (the 4-rank cases that did not run at fcd9582, incl. `ep4-E10-k2-bal-drop`), 179 skipped (2- and 8-rank), 21 deselected. 52 store setups, 0 store-connect timeouts, 0 retries. Predicted before launch: 31 case spawns, 316–388 s of test time; observed: 52 spawns, 576 s for the pytest step (583 s wall clock for the whole stage) |

Billed / expected on the rehearsals was 1.9× and 1.3×. The per-second
formula applied to the actual elapsed time was within 5% of the bill; the
expected durations were short. They were raised after these runs (see
`STAGES` in `modal_app.py`).

Running total billed: $2.77 (settled amounts from `modal billing report`, checked 2026-12-03; the figures recorded on the day of each run were preliminary, and most settled a few percent lower).
