# Kill during a checkpoint write: pre-registration

Written 2026-12-10, before any GPU run of it. Committed with the fix and the
CPU test; the GPU run needs a separate approval. Results, when there are any,
are reported against this file as written; any change after this commit is
an amendment, dated, at the end of this file.

## Question

When one rank is killed while it is writing a checkpoint, and the other ranks
have already written theirs for that step, does the restart resume every rank
from the newest step that every rank wrote completely, with the same losses as
before the kill, on 4× T4 over NCCL?

Before the fix, `AsyncCheckpointer.latest_step()` returned the highest step
named by any file under `ckpts/`, so the restart chose the torn step and the
killed rank had no file to load. The fix (this PR) counts a step only when
every rank of the step's `world_size` has both its `.pt` and its `.meta.json`
(`.tmp` files do not count), requires the meta file on load, and prunes only
steps older than the oldest retained complete step.

## Configuration

Same as the 2026-12-09 kill-and-resume run K
(`train_evidence_prereg.md`), except where stated:

- Hardware: 4× T4, one node, NCCL, torchrun `--max-restarts=1`, a fresh
  rendezvous store per restart. Commit: the merge commit of this PR on `main`,
  pinned by the launcher's preflight (clean tree, HEAD = origin/main, CI green).
- `moe-engine/configs/evidence_t4.yaml`: dp=2 × ep=2, float32, 300 steps, a
  checkpoint every 50 steps, one async writer per rank, local store shared by
  the four ranks plus a `file://` remote store. Corpus: `build_corpus.py`,
  train SHA-256 `37b4d034…`, held-out `c0aa901b…` (checked in the container).
- Fault: `benchmarks/torn_patch/sitecustomize.py`, loaded into the torchrun
  workers only. On rank 2, first worker generation only, the local write of
  its step-150 `.pt` writes half of the payload to the `.tmp` file and blocks.
  The driver (`benchmarks/kill_resume.py run --torn-save-step 150
  --ckpt-step 100 --kill-rank 2`) SIGKILLs rank 2's worker once that `.tmp`
  exists and ranks 0, 1 and 3 have both files of step 150. No engine code is
  changed for the run.
- Launch: `gpu_runs/torn_checkpoint_modal.py`, stage `torn_t4x4`, a separate
  Modal app with no Volume; the result comes back as the function's JSON
  return value. `retries=0`, `max_containers=1`, hard timeout 840 s,
  scheduling stop-loss `--stop-after 1800`.

## Runs

- **T**: the fault above, on the fixed code.
- **T_ctl (control)**: the same fault, with `--legacy-latest`: the patch
  replaces `latest_step()` by the rule before the fix (highest step named by
  any file). Nothing else differs. It shows that the fault produces the
  hazard the rule used to mishandle; it is not a run of the whole pre-fix
  code (load and pruning are the fixed versions).

## Rules

**V (validity, both runs).** The kill happened once (`kill.killed` true,
two attempt directories), and the files of step 150 recorded at the kill
(`kill.torn_files`) are exactly: `.pt` and `.meta.json` of ranks 0, 1 and 3,
and `rank=000002.pt.tmp`. If V fails in either run, the GPU run is invalid:
neither a pass nor a fail.

**T1.** torchrun exits 0 after exactly one restart.

**T2.** Every rank's log of the second attempt contains "Resumed at step
101" (step 100 is the newest complete step).

**T3.** Per rank, the logged steps form two segments: the first contiguous
from step 0 up to the last step before the kill, the second exactly steps
101–299. Together they cover every step 0–299.

**T4.** For every rank, over the steps in both segments (101 up to the last
step before the kill), max |loss after restart − loss before kill| ≤ 1e-4.

**Control rule.** T_ctl must fail T2. Expected from the CPU rehearsal: ranks
0, 1 and 3 resume at step 151 and rank 2 fails to load step 150
(`FileNotFoundError`), so torchrun exits non-zero. If T_ctl passes T2, the
fault did not exercise the hazard and the GPU run is invalid.

## How outcomes are read

- V holds, T1–T4 pass, T_ctl fails T2: "after one rank was killed while
  writing a checkpoint, every rank resumed from the newest complete step on
  4× T4 over NCCL, with matching losses, in this run".
- T2 fails in T (with V holding): a failure of the fix on GPU, reported as
  such.
- T1–T3 pass and T4 fails: an observed loss mismatch of the reported size
  after a correct step choice; not by itself evidence that the step choice is
  wrong (as Amendment 2 of `train_evidence_prereg.md`).
- Every outcome, including a failed or invalid run, is reported with its
  result file.

## Cost

Rates as in the launcher (`cost()`, prices of 2026-12-09): 4× T4, 8 cores,
32 GiB is about $0.00078 per second in the container. On 2026-12-09 the
300-step kill-and-resume step took 72.1 s on 4× T4; T restarts from step 101
instead of 151 and T_ctl stops after its failed restart, so the expected
container time is about 240 s, about $0.19.

- Cap: $0.70 for the run. The hard timeout of 840 s is $0.65 at these rates.
- One rerun, also capped at $0.70, only for a named infrastructure bug (the
  container fails before the first step, a launcher defect, a Modal error),
  never because a rule failed. Worst case for this item: $1.40.
- A call that never gets a container is stopped by the stop-loss and costs
  about $0 (as on 2026-12-09).
- The billed amount is taken from the settled `modal billing report`.

## CPU rehearsal (2026-12-10, before this file was committed)

4 Gloo ranks, torch 2.14.1+cpu, same config, corpus and driver
(`gpu_runs/results/torn_checkpoint_cpu_rehearsal/`): T passed V and T1–T4
(re-run steps 101–150, max |Δloss| 0.0); T_ctl failed T1–T4 (three ranks
resumed at step 151, rank 2 `FileNotFoundError`, torchrun exit 1). Not GPU
evidence.

## Not shown by this run, even if it passes

A kill during the mirror to the remote store; ranks on several nodes with
node-local disks; killing rank 0 or more than one rank; other kill points;
bf16; more than one run. An atomic commit marker is not implemented.

## Amendments

None.
