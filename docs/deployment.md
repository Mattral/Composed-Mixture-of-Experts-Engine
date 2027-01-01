# Deployment Guide

**Version:** v0.3.4  
**Last updated:** July 2026

---

## Supported Deployment Modes

| Mode | Status | Entry point |
|---|---|---|
| CPU single-process | Run (smoke test, CI) | `python train.py --smoke` |
| Single-node multi-GPU | Run on up to 4 GPUs with `train.py` ([status.md](status.md)) | `torchrun --standalone` |
| Multi-node (c10d rendezvous) | Launch example (not run) | `scripts/launch.sh` + c10d |
| Multi-node (etcd rendezvous) | Launch example (not run) | `scripts/launch.sh` + etcd |
| Docker (single-node) | Launch example (not run) | `docker compose run` |
| Kubernetes (single-node Job) | Launch example (not run) | `deploy/k8s/training-job.yaml` |
| Kubernetes (multi-node Indexed Job) | Launch example (not run) | `deploy/k8s/training-job-multinode.yaml` |

---

## Runtime Requirements

### Python packages (minimum)

```
torch >= 2.14.1      # CI tests 2.14.1 (pinned) and the newest release
triton >= 3.0.0       # GPU kernel path; CPU fallback always available
numpy >= 1.26.0
pyyaml >= 6.0.1
tensorboard >= 2.16.0
psutil >= 5.9.0
```

### Optional packages

```
boto3, botocore        # S3/MinIO remote checkpoint tier
prometheus-client      # /metrics endpoint (--prometheus-port)
```

### Infrastructure

| Resource | Required | Notes |
|---|---|---|
| GPU | No (CPU fallback) | CUDA 12.4+ for Triton kernel path |
| NVMe storage | Recommended | Local checkpoint staging; HDD works but is slower |
| Rendezvous endpoint | Multi-node only | c10d: head-node TCP; etcd: dedicated service |
| S3 / object storage | No | Remote checkpoint durability tier |
| etcd | Only for etcd rendezvous (not run) | torchrun `--rdzv_backend=etcd` (`scripts/launch.sh` takes it from `RDZV_BACKEND` or `elastic.rdzv_backend`) |

---

## Environment Variables

### Required for multi-node

| Variable | Purpose |
|---|---|
| `WORLD_SIZE` | Total GPU count across all nodes |
| `RANK` | Global rank of this process |
| `MASTER_ADDR` | Rendezvous host address |
| `MASTER_PORT` | Rendezvous port |

`torchrun` sets these automatically. Only set manually for custom launchers.

### For `scripts/launch.sh`

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `NUM_NODES` | ✅ | — | Number of nodes |
| `GPUS_PER_NODE` | ✅ | — | GPUs per node |
| `RDZV_ENDPOINT` | ✅ | — | `host:port` for rendezvous |
| `RDZV_ID` | ✅ | — | Unique run identifier |
| `MAX_RESTARTS` | No | `10` | TorchElastic max restarts |
| `CONFIG` | No | `configs/default.yaml` | Path to YAML config. The production-scale shape (H=4096, E=64, dp=8, ep=8) has not been run. |

### For S3 / MinIO checkpoint tier

| Variable | Purpose |
|---|---|
| `S3_ENDPOINT_URL` | MinIO or custom S3 endpoint |
| `AWS_ACCESS_KEY_ID` | Access key |
| `AWS_SECRET_ACCESS_KEY` | Secret key |

### For NCCL tuning (set by Docker/K8s manifests automatically)

```bash
TORCH_NCCL_ASYNC_ERROR_HANDLING=1
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=30
TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
NCCL_IB_DISABLE=0
NCCL_NET_GDR_LEVEL=5     # GPUDirect RDMA level
OMP_NUM_THREADS=8
```

### For chaos testing

| Variable | Purpose |
|---|---|
| `CHAOS_FAULT_TOLERANT` | Set to `1` to enable exponential-backoff retries in `_safe_all_reduce` |
| `CHAOS_LATENCY_STEP` | Step at which to inject storage stall |
| `CHAOS_LATENCY_SECONDS` | Duration of injected stall (Scenario B) |
| `GLOO_SOCKET_IFNAME` | Set to `lo` for local single-machine chaos tests |

---

## Local Development

### Minimal smoke test (no GPU, no Docker)

```bash
cd moe-engine
pip install -e ".[dev]"
python train.py --config configs/smoke.yaml --smoke
```

### Single-node 8-GPU with profiling

```bash
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=8 \
  train.py \
    --config configs/default.yaml \
    --profile \
    --prometheus-port 9102
```

---

## Docker Deployment

### Build the image

```bash
# GPU image (default target: runtime)
docker build -f deploy/docker/Dockerfile -t moe-engine:v0.3.4 \
  --build-arg PYTORCH_VERSION=2.14.1 \
  --build-arg CUDA_VERSION=12.6 \
  moe-engine/

# CPU-only image (for CI smoke-testing without a GPU image pull)
docker build -f deploy/docker/Dockerfile -t moe-engine:v0.3.4-cpu \
  --target runtime-cpu \
  moe-engine/
```

The `Dockerfile` uses a three-stage build:
- **`builder`:** full `pytorch/pytorch:*-devel` image; installs all Python
  deps including Triton; runs one `MoERouter` forward if a GPU is available at
  build time. The router's default backend on CUDA is eager PyTorch, so this
  step does not compile the Triton kernel; the Triton kernel compiles on first
  use when `MOE_ROUTER_BACKEND=triton` is set.
- **`runtime`:** minimal `pytorch/pytorch:*-runtime` image with only
  installed packages, the builder's `/root/.triton` directory, and source copied in.
- **`runtime-cpu`:** `python:3.11-slim` (no CUDA toolkit); used by CI to
  smoke-test the installed package without pulling a multi-GB GPU image.
  Default command runs the Tier-0 CPU test suite.

Key environment variables are baked into the `runtime` stage (NCCL tuning, OMP,
PYTHONUNBUFFERED). A HEALTHCHECK imports the package and validates
`configs/smoke.yaml` to verify the image is functional.

### Run with docker compose

```bash
# CPU smoke test (no GPU required)
docker compose -f deploy/docker/docker-compose.yml run --rm smoke

# 4-GPU training run
docker compose -f deploy/docker/docker-compose.yml run --rm train-4gpu

# 8-GPU with full monitoring stack (Prometheus + Grafana)
docker compose -f deploy/docker/docker-compose.yml \
  --profile monitoring up -d train-8gpu prometheus grafana

# Run test suite inside container
docker compose -f deploy/docker/docker-compose.yml run --rm test
```

The `docker-compose.yml` mounts the source tree read-only and a named volume
`moe_checkpoints` for persistent checkpoint storage.

### Access monitoring

```
Prometheus:  http://localhost:9090
Grafana:     http://localhost:3000  (admin / admin)
Metrics:     http://localhost:9102/metrics  (from training container)
```

---

## Kubernetes Deployment

### Single-node 8-GPU Job

```bash
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/pvc.yaml         # ReadWriteMany PVC for checkpoints
kubectl apply -f deploy/k8s/configmap.yaml   # NCCL + rendezvous env vars
kubectl apply -f deploy/k8s/training-job.yaml

# Monitor
kubectl logs -n moe-engine -l job-name=moe-training -f

# Watch pod status
kubectl get pods -n moe-engine -w
```

The Job spec (`deploy/k8s/training-job.yaml`):
- Requests 8× `nvidia.com/gpu` and `64` CPUs.
- Mounts `/dev/shm` (64 GiB `Memory` emptyDir) for NCCL shared memory.
- Mounts the PVC at `/mnt/ckpts`.
- Declares container port 9102 for Prometheus; the command must also pass
  `--prometheus-port 9102` for `train.py` to serve `/metrics` (it doesn't today).
- Has a liveness probe: `python -c "import torch; torch.zeros(1)"`.

### Multi-node Indexed Job (launch example, not run)

```bash
kubectl apply -f deploy/k8s/training-job-multinode.yaml
```

The multi-node Job (`training-job-multinode.yaml`):
- Uses `completionMode: Indexed` so each pod gets a stable index.
- The manifest runs `torchrun --nnodes=16 --nproc_per_node=8` with etcd
  rendezvous at `etcd-headless.moe-engine:2379`; adjust both for your cluster.
- `--max_restarts=10` allows TorchElastic to restart failed pods up to 10 times.
- The PVC is `ReadWriteMany` (requires EFS/GlusterFS/Longhorn — set
  `storageClassName` in `pvc.yaml` appropriately for your cluster).

### S3 credentials as a Kubernetes secret

```bash
kubectl create secret generic moe-engine-s3 -n moe-engine \
  --from-literal=endpoint=http://minio.internal:9000 \
  --from-literal=access_key_id=<key> \
  --from-literal=secret_access_key=<secret>
```

The Job spec reads these via `secretKeyRef` into environment variables.
If the secret does not exist, the S3 keys are optional and local-only
checkpointing is used.

---

## Multi-Node via `scripts/launch.sh`

`configs/default.yaml` is a production-scale shape (H=4096, E=64, dp=8, ep=8). That configuration has not been run.

```bash
# Launch example (not run); set NUM_NODES and GPUS_PER_NODE for your cluster
NUM_NODES=<nodes> \
GPUS_PER_NODE=<gpus per node> \
RDZV_ENDPOINT=head-node:29500 \
RDZV_ID=moe-run-001 \
MAX_RESTARTS=10 \
CONFIG=configs/default.yaml \
S3_ENDPOINT_URL=http://minio.internal:9000 \
AWS_ACCESS_KEY_ID=<key> \
AWS_SECRET_ACCESS_KEY=<secret> \
bash scripts/launch.sh
```

To use etcd rendezvous (not run here):

```bash
RDZV_BACKEND=etcd RDZV_ENDPOINT=etcd.internal:2379 ... bash scripts/launch.sh
```

torchrun does the rendezvous. `scripts/launch.sh` passes `--rdzv_backend` from
`RDZV_BACKEND`, or from the config's `elastic.rdzv_backend` when that variable
is unset, and `--rdzv_endpoint` from `RDZV_ENDPOINT` (`elastic.rdzv_endpoint`
is not read). When `RDZV_BACKEND=etcd`, `ElasticTrainerHarness` tries to read the rendezvous epoch from etcd (`RDZV_ENDPOINT`, `RDZV_ID`), but the module it imports is not in torch 2.14.1, so it logs a warning and falls back to its c10d label; torchrun's rendezvous is unaffected. The harness takes the backend from the environment, not from the config.

---

## Rendezvous Backends

### c10d (default)

- Uses a TCP store on the head node.
- No external dependency.
- After a rank failure, torchrun's default shared rendezvous store can keep the
  dead workers' process-group keys, and the restarted workers may fail to form
  their group. Set `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1` (the shipped
  launchers do); see [status.md](status.md#chaos-scenario-a).

### etcd (not run)

- Distributed key-value store outside the job.
- torchrun does the rendezvous itself. `ElasticTrainerHarness` only tries to
  read the epoch for logging, and on torch 2.14.1 falls back to c10d (the etcd
  module it imports is not in that version).
- Deploy etcd as a StatefulSet or use a managed etcd service.
- Point `RDZV_ENDPOINT` at the etcd client endpoint (`host:2379`).

---

## Checkpoint Deployment Notes

The elastic checkpoint stack writes in two tiers:

| Tier | Path | Durability |
|---|---|---|
| Local NVMe | `checkpoint.local_dir` | Node-local |
| Remote S3/MinIO | `checkpoint.remote_uri` | Durable |

On resume, `train.py` looks for the newest complete step in the local tier only.
If the node is replaced after a failure, copy the checkpoints back from the
remote tier first; otherwise the job starts at step 0. With several nodes,
`checkpoint.local_dir` has to be a directory that all of them share. The
Kubernetes manifests mount that volume at `/mnt/ckpts` but leave `local_dir` at
its `configs/default.yaml` value; set `MOE_CHECKPOINT__LOCAL_DIR=/mnt/ckpts`.

**PVC sizing:** A checkpoint holds the weights and the AdamW state. Both are
float32, also with `model.dtype: bfloat16`, so that is about 12 bytes per parameter (4 for the weight, 8 for
the two AdamW moments). For a model with P parameters, each rank's shard is
approximately `P / (dp_size × ep_size) × 12 bytes`. The PVC should hold at
least `retention × world_size × shard_size` bytes. For a 70B model at 128
GPUs with retention=10: about 8.4 TB. This is arithmetic, not a measurement.

---

## Deployment Validation Checklist

Before a production run:

```bash
# 1. Validate config
python scripts/cli.py validate configs/default.yaml

# 2. Smoke test the image / environment
python train.py --config configs/smoke.yaml --smoke

# 3. CPU tests. This command matches `make test-cpu` (wider than CI Tier-0).
#    The CI Tier-0 job also ignores the four differential files.
#    Per-job counts: docs/status.md.
pytest tests/ -m cpu \
  -k "not (2rank or multiprocess or distributed_invariants)" \
  --ignore=tests/test_chaos.py --ignore=tests/test_smoke_e2e.py -v

# 4. Verify checkpoint round-trip (including schema versioning)
pytest tests/test_elastic.py tests/test_elastic_v02.py -v

# 5. Verify capacity dropping behaves correctly if enabled
#    (skip if model.capacity_dropping: false in your config)
pytest tests/test_capacity_dropping.py -v

# 6. Verify telemetry fields
pytest tests/test_telemetry.py tests/test_smoke_e2e.py -v

# 7. Run benchmark suite to establish baseline
python benchmarks/run_benchmark.py --json baseline.json

# 8. Chaos Scenario B (storage stall — must pass before production)
GLOO_SOCKET_IFNAME=lo pytest tests/test_chaos.py -v -k "scenario_b" -m chaos
```
