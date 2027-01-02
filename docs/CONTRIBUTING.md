# Contributing to moe-engine

**Version:** v0.3.4  
**Last updated:** July 2026

moe-engine is a research-grade runtime for Mixture-of-Experts training.
Validation: CPU/Gloo in push CI; NCCL on one node with 2, 4 and 8 GPUs (8 GPUs:
EP tests only); single-GPU kernel tests on T4, A100 and H100. No multi-node run.
Details: [status.md](status.md). Contributions should improve correctness, observability,
reproducibility, or operational resilience — or reduce the structural and DX
debt identified in MOE instructions v2.1.

---

## Getting started in 5 minutes (no GPU required)

```bash
# 1. Clone the repository
git clone https://github.com/Mattral/Composed-Mixture-of-Experts-Engine
cd Composed-Mixture-of-Experts-Engine/moe-engine/

# 2. Install in editable mode with dev dependencies
pip install -e ".[dev]"
pip install pre-commit && pre-commit install

# 3. Verify setup
python scripts/validate_config.py configs/   # both configs should pass
make smoke                                    # ~5s smoke run
make test-cpu                                 # wider than CI Tier-0; see docs/testing.md

# 4. Verify your environment
python scripts/cli.py info
```

No GPU. No Docker. No cluster. You're ready to develop.

---

## Essential reading (in order)

1. [`README.md`](../README.md) — what is built, key results; counts in [`status.md`](status.md)
2. [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — component map, token lifecycle, design principles
3. [`docs/LIMITED_HARDWARE_GUIDE.md`](LIMITED_HARDWARE_GUIDE.md) — how to develop without a GPU cluster
4. [`docs/testing.md`](testing.md) — four-tier test model, markers, fixtures
5. [`docs/benchmarks.md`](benchmarks.md) — MFU, routing quality, collective latency
6. [`docs/adr/README.md`](adr/README.md) — why major design decisions were made
7. [`RESULTS.md`](../RESULTS.md) — all real numbers with reproduction commands

---

## Development workflow

### Standard loop

```bash
# Make changes to pkg/
make test-cpu                # must pass before any PR
make smoke                   # must pass
make validate-config         # if you changed configs/ or pkg/utils/config.py
make lint                    # ruff is required. mypy is continue-on-error in CI and reported errors on the latest push.
```

### Before opening a PR

```bash
make format                  # auto-fix formatting
make test-cpu                # wider than the CI Tier-0 job
make lint                    # zero ruff errors. mypy is continue-on-error in CI and reported errors on the latest push.
make validate-config         # configs valid
python scripts/cli.py info   # environment summary for PR description
```

### If you modified Triton kernels

Run the GPU kernel tests, for example with the `t4_smoke` stage of
`gpu_runs/modal_app.py` (see `gpu_runs/README.md`), and attach the result file
to the PR. The June 2026 T4 notebook
(`moe-engine/notebooks/moe_engine_v032_T4_validation.ipynb`) needs a zip that
is not in the repository, so it cannot be re-run from a checkout.

---

## What to work on

### P0 — Complete ✅

- Monolith split (6 focused distributed modules)
- Pydantic MoEConfig with 38 tests
- Model extracted from train.py
- `__all__` on all packages
- Markers (`@pytest.mark.cpu/gpu/chaos`)
- Makefile, CLI, validate_config.py
- GPU numbers in `RESULTS.md` and `docs/status.md`, with their result files

### P1 — In progress

- `sequence_parallel.py` extracted ✅
- ADRs (001–004) ✅
- Mocked collective backend ✅
- Pre-commit hooks ✅
- Limited Hardware Guide ✅
- CI updated to use `-m cpu` ✅
- Property-based tests (Hypothesis) ✅
- Model registry/factory pattern ✅ (`pkg/models/registry.py`; `train.py` does not use it yet)

### P2 — Planned

- 8-GPU throughput data (the 8-GPU runs so far are EP correctness tests)
- Nsight/CUPTI roofline integration
- Expert capacity overflow re-routing

See [`roadmap.md`](../roadmap.md) for the full plan.

---

## Code standards

### Python style

- `ruff` for linting and formatting (line length 100)
- Type hints on all public functions
- Docstrings on all public classes and functions (NumPy style)
- No `print()` in library code — use `logging.getLogger(__name__)`

### Test requirements

Every PR that adds functionality must include tests:

```python
import pytest
pytestmark = pytest.mark.cpu   # module-level, after all imports

def test_my_feature():
    from pkg.distributed.mesh import build_topology
    topo = build_topology(dp_size=1, ep_size=1)
    # ... assert something meaningful
```

Minimum coverage expectations:
- New config fields: add to `tests/test_config.py`
- New distributed primitives: add to relevant test file, test at `ep_size=1`
- New CLI commands: test via `scripts/cli.py` import + function call
- New Triton kernel changes: GPU kernel tests (see "If you modified Triton kernels") + smoke test

### Invariant checking

All critical mathematical properties must be asserted in the forward path,
not just in tests:

```python
# In production code:
assert not torch.isnan(output).any(), "NaN in output — check gate weight init"
assert int(dispatch_cnt.sum()) == N * K, f"Token conservation violated: {dispatch_cnt.sum()} != {N*K}"
```

This makes errors fire immediately at the layer where they occur, not
mysteriously downstream.

### Documentation

- Update `docs/ARCHITECTURE.md` if you add a new module or change a design decision
- Add an ADR (`docs/adr/ADR-NNN-title.md`) for any significant architectural choice
- Update `RESULTS.md` if your change affects benchmark numbers
- Update `docs/testing.md` if you add new test categories or fixtures
- Figures and test counts are generated: edit `docs/evidence/*.json` or the
  result files, then run `python docs/figures/make_figures.py`. Every figure in
  the README and `docs/status.md` has a collapsible explanation generated from
  the same data; the lint job fails if a figure, its explanation or the counts
  are stale, or if a figure is shown without an explanation block

---

## Commit message format

```
<type>(<scope>): <short description>

[Optional body — explain WHY, not WHAT]

[Optional footer — references, breaking changes]
```

Types: `feat`, `fix`, `perf`, `test`, `docs`, `refactor`, `chore`

Examples:
```
feat(distributed): extract sequence_parallel.py as own module

P1.1 per MOE instructions v2.1. SP functions remain importable from
tensor_parallel.py (backward-compat re-exports) and pkg.distributed.

fix(kernels): declare K as tl.constexpr in both Triton kernels

Without constexpr, tl.static_range fails at compile time on real GPU
hardware. Not reproducible on CPU, which masked it until T4 validation.

test(mock_dist): add MockDistEnv for multi-rank simulation

Allows testing ep_size>1 dispatch/combine logic without spawning
multiple processes. See tests/test_mock_dist.py for examples.
```

---

## Pull request checklist

```
- [ ] make test-cpu passes
- [ ] make lint passes (zero ruff errors)
- [ ] make validate-config passes
- [ ] make smoke passes
- [ ] New tests added (with pytestmark = pytest.mark.cpu)
- [ ] Docstrings on new public functions/classes
- [ ] ARCHITECTURE.md updated if new module added
- [ ] ADR added if significant design decision made
- [ ] RESULTS.md updated if numbers changed
- [ ] GPU kernel tests run if Triton/GPU paths modified
- [ ] Commit message follows format above
```

---

## Architecture Decision Records

Before making a significant design change, check `docs/adr/` to understand
why existing decisions were made. If your change reverses or supersedes an
ADR, create a new ADR explaining why.

See [`docs/adr/README.md`](adr/README.md) for the ADR index and template.

---

## Getting help

- Open an issue on GitHub describing the problem, your environment (`python scripts/cli.py info`), and the exact error.
- For Triton/GPU issues, attach the output of `python scripts/cli.py info` and the GPU kernel test output.
- For test failures, attach the full `pytest --tb=long` output.
