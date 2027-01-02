# Quickstart

**Version:** v0.3.4  
**Last updated:** July 2026

Get from zero to a running MoE training step in under 5 minutes — no GPU required.

---

## Prerequisites

- Python ≥ 3.10
- pip ≥ 23
- 4 GB RAM (smoke config)

No CUDA, no GPU, no Docker needed for steps 1–5.

---

## Step 1 — Install

**From git:**

```bash
git clone https://github.com/Mattral/Composed-Mixture-of-Experts-Engine
cd Composed-Mixture-of-Experts-Engine/moe-engine/
pip install -e ".[dev]"
```

**Verify installation:**

```bash
python scripts/cli.py info
# Expected output:
#   Python:    3.12.x
#   PyTorch:   2.x.x
#   CUDA:      not available  (or: device name if GPU present)
#   Pydantic:  2.x.x
#   moe-engine: 0.3.4        (pkg/__init__.py __version__)
#   Configs:
#     [OK] default.yaml: H=4096 E=64
#     [OK] smoke.yaml: H=32 E=4
```

**Install pre-commit hooks (optional, recommended):**

```bash
pip install pre-commit && pre-commit install
```

---

## Step 2 — Validate configs

```bash
make validate-config
# or: python scripts/cli.py validate configs/
```

Expected output:

```
Validating 4 config file(s):

  [OK]  default.yaml                   H=4096  E=64  K=2  world_size=64   dtype=float32
  [OK]  evidence_t4.yaml               H=128   E=8   K=2  world_size=4    dtype=float32
  [OK]  large_scale.yaml               H=4096  E=256 K=8  world_size=128  dtype=float32
  [OK]  smoke.yaml                     H=32    E=4   K=2  world_size=1    dtype=float32

All 4 config(s) valid.
```

---

## Step 3 — Run the smoke test

```bash
make smoke
# or: python train.py --config configs/smoke.yaml --smoke
```

On CPU the router uses the fp64 reference path. Rank 0 logs one
`step=<n> loss=<value> ...` line per logged step (format in `train.py`), and
the run exits with code 0.

MFU is near zero because the CPU reference path is not GPU hardware.

Outputs in `/tmp/moe-engine/logs/step.jsonl` and `/tmp/moe-engine/ckpts/`.

---

## Step 4 — Run the test suite

```bash
# Same selection as the CI Tier-0 job
pytest tests/ \
  --ignore=tests/test_chaos.py \
  --ignore=tests/test_smoke_e2e.py \
  --ignore=tests/test_differential.py \
  --ignore=tests/test_comm_ops.py \
  --ignore=tests/test_grad_sync.py \
  --ignore=tests/test_train_step.py \
  -m cpu \
  -k "not (2rank or multiprocess or distributed_invariants)" \
  -q
```

That is the Tier-0 CI selection. The expected result for it, and for the
other CI jobs, is in [`docs/status.md`](status.md). `make test-cpu` also runs
the four differential files, so its summary differs from the Tier-0 line.

---

## Step 5 — Explore the CLI

```bash
# All commands
python scripts/cli.py --help

# Validate a specific config
python scripts/cli.py validate configs/smoke.yaml

# Run benchmark (CPU)
python scripts/cli.py benchmark --json /tmp/bench.json

# Environment info
python scripts/cli.py info
```

---

## Step 6 (optional) — GPU smoke on T4

If you have a T4 GPU (e.g. Google Colab free tier):

1. Install from git as in Step 1.
2. Run the kernel tests and the smoke run:
   `pytest tests/test_kernels.py tests/test_kernels_numerics.py tests/test_gpu_portability.py -m "cpu or gpu" -x`
   and `python train.py --config configs/smoke.yaml --smoke`.

These are the steps of the `t4_smoke` stage in `gpu_runs/modal_app.py`; its
recorded results are in [status.md](status.md#gpu-runs-modal). The June 2026
notebook `moe-engine/notebooks/moe_engine_v032_T4_validation.ipynb` needs a
zip that is not in the repository, so it cannot be re-run from a checkout.

---

## Step 7 (optional) — Multi-GPU

With 4 × GPUs available locally:

`configs/default.yaml` is a production-scale shape (H=4096, E=64, dp=8, ep=8). That configuration has not been run.

```bash
torchrun --standalone --nproc_per_node=4 \
  train.py --config configs/default.yaml --max-steps 20
```

---

## Configuration in code

```python
from pkg.utils.config import MoEConfig, ConfigValidationError

cfg = MoEConfig.from_yaml("configs/smoke.yaml")
print(cfg.model.num_experts, cfg.parallelism.world_size)

try:
    MoEConfig.from_dict({"model": {"top_k": 99, "num_experts": 4}})
except ConfigValidationError as e:
    print(e)  # field path and the violated constraint
```

Environment overrides use `MOE_<SECTION>__<FIELD>`, for example
`MOE_TRAINING__LEARNING_RATE=1e-4`. Schema: `pkg/utils/config.py`.

## Key files for new contributors

| File | Purpose |
|------|---------|
| `configs/smoke.yaml` | Toy config (H=32, E=4) — fast development |
| `configs/default.yaml` | Production-scale shape (H=4096, E=64, dp=8, ep=8). Has not been run. |
| `pkg/distributed/` | 7 focused modules + backward-compat shim |
| `pkg/kernels/moe_router.py` | Router: eager PyTorch by default on GPU, fused Triton kernel opt-in (`MOE_ROUTER_BACKEND=triton`), fp64 reference on CPU |
| `pkg/utils/config.py` | Pydantic MoEConfig (start here for config changes) |
| `pkg/models/registry.py` | Model registry and factory |
| `tests/test_config.py` | 38 config system tests |
| `tests/test_properties.py` | Property-based invariant tests |
| `docs/ARCHITECTURE.md` | Component map with sequence diagrams |
| `docs/LIMITED_HARDWARE_GUIDE.md` | Developing without a GPU cluster |
| `docs/adr/` | Why major design decisions were made |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'pkg'`**

Run from the `moe-engine/` directory, or `pip install -e ".[dev]"` first.

**`ConfigValidationError: [model] top_k (4) must be <= num_experts (4)`**

Your config has `top_k` greater than `num_experts`. Reduce `top_k` or increase
`num_experts`. The Pydantic validator catches this at load time.

**`triton.compiler.errors.CompilationError: K must be constexpr`**

This is the v0.3.1 → v0.3.2 Triton fix. Update your checkout from git; the
test `test_kernels.py::test_triton_kernels_declare_k_as_constexpr` checks it.

**Smoke test fails with `NaN in output`**

Gate weight initialisation may be too large. Try:
```python
# In pkg/models/moe.py, reduce init scale
nn.init.normal_(self.w_gate.weight, std=0.01)
```

**Pre-commit `detect-secrets` fails on first run**

```bash
detect-secrets scan > .secrets.baseline
git add .secrets.baseline && git commit -m "chore: init secrets baseline"
```
