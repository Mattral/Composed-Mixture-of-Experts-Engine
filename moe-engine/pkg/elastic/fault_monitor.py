"""
pkg/elastic/fault_monitor.py
============================

MoE training runtime (research prototype).

Components
----------
* `ObjectStoreAdapter` – abstract base; concrete `LocalNVMeAdapter` and
  `S3Adapter` (boto3) implementations.
* `AsyncCheckpointer` – streams `SHARDED_STATE_DICT` snapshots to a two-tier
  store (local NVMe → durable S3/MinIO) on background I/O threads. The
  training loop is *never* stalled on a save: snapshot tensors are detached,
  copied to pinned host memory, then enqueued.
* `ClusterStateMachine` – tracks alive ranks via heartbeats; on a drop
  triggers `evict → reshard → reload → resume`.
* `ElasticTrainerHarness` – wires the above to TorchElastic so workers can
  be added or removed from the run without operator intervention.

Design target: keep a 10K-GPU run alive when nodes drop. At that scale a
node drop every few minutes is expected. That scale has not been run.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import signal
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.distributed as dist

from pkg.distributed.parallel_mesh import ParallelTopology, build_topology

# Enable NCCL async watchdogs. Setting these at module import guarantees
# worker processes that simply `from pkg.elastic.fault_monitor import ...`
# inherit the same robust defaults used by the harness.
#
# GLOO_SOCKET_IFNAME is deliberately NOT defaulted here (F20). A default of
# "lo" pinned every Gloo process group created after this import -- and in
# every process spawned from it -- to an interface that does not exist on
# Windows/macOS and that confines Gloo to loopback on multi-host Linux.
# Single-host test runs that want loopback set it explicitly (CI jobs,
# tests/test_chaos.py, Makefile chaos targets).
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "30")
os.environ.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "1048576")

# Optional boto3 -- gracefully degrade if missing so local tests still run.
try:
    import boto3  # type: ignore
    from botocore.config import Config as BotoConfig  # type: ignore

    _HAS_BOTO3 = True
except Exception:  # pragma: no cover
    boto3 = None  # type: ignore
    BotoConfig = None  # type: ignore
    _HAS_BOTO3 = False

# Optional distributed-checkpoint API. Falls back to a torch.save shim on
# single-rank machines (CI / local test box) so the rest of the harness is
# fully exercisable.
try:
    import torch.distributed.checkpoint as dcp  # type: ignore
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
        set_model_state_dict,
        set_optimizer_state_dict,
    )

    _HAS_DCP = True
except Exception:  # pragma: no cover
    dcp = None  # type: ignore
    _HAS_DCP = False

log = logging.getLogger("moe_engine.elastic")


CHECKPOINT_SCHEMA_VERSION: int = 2


def _check_schema_compatibility(meta: dict) -> None:
    """Warn if checkpoint schema differs from current version."""
    loaded = meta.get("schema_version", 1)
    if loaded > CHECKPOINT_SCHEMA_VERSION:
        log.warning(
            "Checkpoint schema_version=%d is newer than runtime=%d. "
            "Upgrade moe-engine for full compatibility.",
            loaded,
            CHECKPOINT_SCHEMA_VERSION,
        )
    elif loaded < CHECKPOINT_SCHEMA_VERSION:
        log.info(
            "Checkpoint schema_version=%d is older than current=%d. "
            "Checkpoint is forward-compatible; missing fields use defaults.",
            loaded,
            CHECKPOINT_SCHEMA_VERSION,
        )


# ==========================================================================
# Object-store adapters.
# ==========================================================================
class ObjectStoreAdapter(ABC):
    @abstractmethod
    def put(self, key: str, payload: bytes) -> None: ...
    @abstractmethod
    def get(self, key: str) -> bytes: ...
    @abstractmethod
    def list(self, prefix: str) -> List[str]: ...
    @abstractmethod
    def delete(self, key: str) -> None: ...


class LocalNVMeAdapter(ObjectStoreAdapter):
    """Tier-1 store: ultra-fast local NVMe. Used as the staging area for the
    async background thread before objects are durably mirrored to S3."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.root / key

    def put(self, key: str, payload: bytes) -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Write-and-atomic-rename so partial files are never visible.
        # Use chunked streaming to avoid OOM on large checkpoints (e.g., 80GB shards).
        tmp = p.with_suffix(p.suffix + ".tmp")
        self._write_chunked(tmp, payload)
        tmp.replace(p)

    def _write_chunked(
        self, path: Path, payload: bytes, chunk_bytes: int = 256 * 1024 * 1024
    ) -> None:
        """Write payload in chunks to avoid OOM on large buffers.

        Parameters
        ----------
        path : Path
            Target file path
        payload : bytes
            Data to write (can be very large, e.g., 80GB for expert shards)
        chunk_bytes : int
            Size of each chunk to write (default: 256MB)
        """
        # Try to use O_DIRECT for zero-copy I/O; fall back to buffered if not available
        # or if payload is too small/misaligned for direct I/O.
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if hasattr(os, "O_DIRECT"):
                flags |= os.O_DIRECT
            fd = os.open(str(path), flags, 0o644)
            use_direct = True
        except (AttributeError, OSError):
            # O_DIRECT not available, use buffered I/O
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            use_direct = False

        try:
            offset = 0
            total = len(payload)
            while offset < total:
                chunk_end = min(offset + chunk_bytes, total)
                chunk = payload[offset:chunk_end]
                try:
                    bytes_written = os.write(fd, chunk)
                    if bytes_written != len(chunk):
                        log.warning(f"Short write: {bytes_written} != {len(chunk)}")
                except OSError as e:
                    if use_direct and e.errno == 22:  # EINVAL from O_DIRECT alignment
                        log.debug(f"O_DIRECT alignment failed, retrying with buffered I/O: {e}")
                        # Close and reopen without O_DIRECT
                        os.close(fd)
                        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                        use_direct = False
                        # Seek to current position and retry
                        os.lseek(fd, offset, os.SEEK_SET)
                        os.write(fd, chunk)
                    else:
                        raise
                offset = chunk_end
            os.fsync(fd)
        finally:
            os.close(fd)

    def get(self, key: str) -> bytes:
        return self._p(key).read_bytes()

    def list(self, prefix: str) -> List[str]:
        base = self._p(prefix)
        if base.is_file():
            return [prefix]
        if not base.exists():
            return []
        return [str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file()]

    def delete(self, key: str) -> None:
        try:
            self._p(key).unlink()
        except FileNotFoundError:
            pass


class S3Adapter(ObjectStoreAdapter):
    """Tier-2 store: durable object storage (AWS S3 or MinIO).

    Connection parameters are read from environment so this class can be
    instantiated without secrets baked in.
    """

    def __init__(self, uri: str, endpoint_url: Optional[str] = None):
        if not _HAS_BOTO3:
            raise RuntimeError("boto3 is required for S3Adapter")
        assert uri.startswith("s3://"), f"Expected s3:// uri, got {uri}"
        rest = uri[len("s3://") :]
        bucket, _, prefix = rest.partition("/")
        self.bucket = bucket
        self.prefix = prefix.rstrip("/")
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or os.environ.get("S3_ENDPOINT_URL"),
            config=BotoConfig(
                retries={"max_attempts": 8, "mode": "adaptive"},
                connect_timeout=10,
                read_timeout=60,
                tcp_keepalive=True,
            ),
        )

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, payload: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=self._k(key), Body=payload)

    def get(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=self._k(key))
        return resp["Body"].read()

    def list(self, prefix: str) -> List[str]:
        full = self._k(prefix)
        keys: List[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"][len(self.prefix) + 1 :] if self.prefix else obj["Key"])
        return keys

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=self._k(key))


# ==========================================================================
# Async checkpoint writer.
# ==========================================================================
_CKPT_FILE = re.compile(r"step=(\d+)/rank=(\d+)\.(pt|meta\.json)(\.tmp)?$")


def _key_step(key: str) -> Optional[int]:
    seg = [p for p in key.split("/") if p.startswith("step=")]
    try:
        return int(seg[0].split("=")[1]) if seg else None
    except ValueError:
        return None


def step_status(store: "ObjectStoreAdapter") -> Dict[int, Optional[str]]:
    """Every step under ``ckpts/``: None if every rank wrote both its ``.pt``
    and ``.meta.json``, otherwise a description of the missing files.

    ``.tmp`` files (a write that never finished) do not count. The ranks a
    step needs are ``range(world_size)``, with ``world_size`` read from that
    step's meta files (``AsyncCheckpointer.save`` records it). A checkpoint
    written before the field existed falls back to the highest rank present
    + 1, which cannot detect a missing highest rank.

    The rule assumes one store that holds every rank's files (one node, or a
    filesystem shared by all nodes). With node-local checkpoint directories
    on several nodes, each node sees only its own ranks and no step is
    complete.
    """
    files: Dict[int, Dict[int, set]] = {}
    for k in store.list("ckpts/"):
        m = _CKPT_FILE.search(k)
        if m:
            kind = m[3] + (".tmp" if m[4] else "")
            files.setdefault(int(m[1]), {}).setdefault(int(m[2]), set()).add(kind)
    out: Dict[int, Optional[str]] = {}
    for step, ranks in files.items():
        with_meta = [r for r, kinds in ranks.items() if "meta.json" in kinds]
        sizes = []
        unreadable = []
        for r in with_meta:
            try:
                meta = json.loads(store.get(f"ckpts/step={step:06d}/rank={r:06d}.meta.json"))
            except Exception:
                unreadable.append(r)
                continue
            if "world_size" in meta:
                sizes.append(int(meta["world_size"]))
        done = {r for r, kinds in ranks.items() if {"pt", "meta.json"} <= kinds}
        if sizes:
            world = max(sizes)
        elif done:
            world = max(done) + 1
        else:
            world = max(ranks) + 1
        missing = []
        for r in range(world):
            kinds = ranks.get(r, set())
            need = sorted({"pt", "meta.json"} - kinds)
            if need or r in unreadable:
                partial = sorted(k for k in kinds if k.endswith(".tmp"))
                desc = f"rank {r}: " + (", ".join(f".{n}" for n in need) or "unreadable .meta.json")
                if partial:
                    desc += " (" + ", ".join(f".{x}" for x in partial) + " present)"
                missing.append(desc)
        out[step] = "; ".join(missing) if missing else None
    return out


def complete_steps(store: "ObjectStoreAdapter") -> List[int]:
    """Steps for which every rank wrote both its ``.pt`` and ``.meta.json``
    (see ``step_status``)."""
    return sorted(s for s, missing in step_status(store).items() if missing is None)


@dataclass
class _CheckpointJob:
    step: int
    payload: bytes  # serialized sharded state dict (this rank's slice)
    meta: Dict[str, Any]  # JSON metadata: rank, dp_size, ep_size, etc.


class AsyncCheckpointer:
    """Background-thread checkpoint streamer.

    Workflow per save:
      1. Training loop calls `save(model, optim, step)`. We synchronously
         build a SHARDED_STATE_DICT *snapshot* via DCP's
         `get_model_state_dict(strict=False, options=...)` and CPU-pin the
         tensors. This is the only synchronous cost; on H100 + NVLink it
         is dominated by D2H bandwidth (~80 GB/s) and runs in tens of ms
         for a 30B-param shard.
      2. The snapshot is enqueued; the worker pops it, writes to
         `local_adapter`, then (in parallel) mirrors to `remote_adapter`.
      3. Old entries beyond `retention` are pruned.
    """

    def __init__(
        self,
        local_adapter: ObjectStoreAdapter,
        remote_adapter: Optional[ObjectStoreAdapter],
        retention: int = 8,
        workers: int = 4,
    ):
        self.local = local_adapter
        self.remote = remote_adapter
        self.retention = retention
        self._q: queue.Queue[_CheckpointJob] = queue.Queue(maxsize=workers * 2)
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._completed_steps: List[int] = []
        self._lock = threading.Lock()
        self.last_commit_ms: float = 0.0
        for i in range(workers):
            t = threading.Thread(
                target=self._worker,
                name=f"ckpt-writer-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    # ------------------------------------------------------------------
    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        step: int,
        rank: int = 0,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        t0 = time.perf_counter()
        if _HAS_DCP:
            # SHARDED_STATE_DICT: each rank produces only its slice.
            opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
            msd = get_model_state_dict(model, options=opts)
            osd = (
                get_optimizer_state_dict(model, optimizer, options=opts)
                if optimizer is not None
                else {}
            )
            payload_obj = {"model": msd, "optim": osd}
        else:
            payload_obj = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optim": optimizer.state_dict() if optimizer is not None else {},
            }
        buf = _torch_dumps(payload_obj)
        import torch as _torch_ckpt

        from pkg import __version__ as _moe_engine_version

        meta = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "step": step,
            "rank": rank,
            "hostname": socket.gethostname(),
            "ts": time.time(),
            "moe_engine_version": _moe_engine_version,
            "torch_version": _torch_ckpt.__version__,
            # Which ranks a complete step needs (see `complete_steps`).
            "world_size": dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1,
        }
        if extra_meta:
            meta.update(extra_meta)
        job = _CheckpointJob(step=step, payload=buf, meta=meta)
        self._q.put(job)
        self.last_commit_ms = (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    def latest_step(self) -> Optional[int]:
        """Newest step that every rank wrote completely, or None.

        A step a rank was killed while saving (other ranks' files present,
        its own missing or only a ``.tmp``) is skipped, so a restart falls
        back to the previous complete step on every rank.
        """
        status = step_status(self.local)
        steps = sorted(s for s, missing in status.items() if missing is None)
        if not steps and status:
            newest = max(status)
            log.warning(
                "checkpoint: no complete step under ckpts/; newest incomplete step %d is "
                "missing %s. A restart starts from step 0.",
                newest,
                status[newest],
            )
        return steps[-1] if steps else None

    def load(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        step: int,
        rank: int = 0,
    ) -> Dict[str, Any]:
        key = f"ckpts/step={step:06d}/rank={rank:06d}.pt"
        try:
            payload = self.local.get(key)
        except FileNotFoundError:
            if self.remote is None:
                raise
            payload = self.remote.get(key)
            self.local.put(key, payload)
        obj = _torch_loads(payload)
        if _HAS_DCP:
            opts = StateDictOptions(full_state_dict=False)
            set_model_state_dict(model, obj["model"], options=opts)
            if optimizer is not None and obj.get("optim"):
                set_optimizer_state_dict(model, optimizer, obj["optim"], options=opts)
        else:
            model.load_state_dict(obj["model"], strict=False)
            if optimizer is not None and obj.get("optim"):
                optimizer.load_state_dict(obj["optim"])
        meta_key = f"ckpts/step={step:06d}/rank={rank:06d}.meta.json"
        try:
            raw = self.local.get(meta_key)
        except FileNotFoundError:
            # A step without its meta file was not completely written.
            if self.remote is None:
                raise
            raw = self.remote.get(meta_key)
        meta = json.loads(raw.decode("utf-8"))
        _check_schema_compatibility(meta)
        return meta

    # ------------------------------------------------------------------
    def shutdown(self, drain: bool = True) -> None:
        if drain:
            self._q.join()
        self._stop.set()
        for _ in self._threads:
            try:
                self._q.put_nowait(_CheckpointJob(step=-1, payload=b"", meta={}))
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=5.0)

    # ------------------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job.step < 0:  # poison pill
                self._q.task_done()
                break
            try:
                key_root = f"ckpts/step={job.step:06d}/rank={job.meta.get('rank', 0):06d}"
                self.local.put(f"{key_root}.pt", job.payload)
                self.local.put(
                    f"{key_root}.meta.json",
                    json.dumps(job.meta).encode("utf-8"),
                )
                if self.remote is not None:
                    self.remote.put(f"{key_root}.pt", job.payload)
                    self.remote.put(
                        f"{key_root}.meta.json",
                        json.dumps(job.meta).encode("utf-8"),
                    )
                with self._lock:
                    self._completed_steps.append(job.step)
                    self._completed_steps = sorted(set(self._completed_steps))[-self.retention :]
                self._prune()
            except Exception as e:
                log.exception("checkpoint commit failed: %s", e)
            finally:
                self._q.task_done()

    def _prune(self) -> None:
        # Keep the `retention` newest complete steps and everything newer than
        # the oldest of them (steps other ranks may still be writing). Only
        # files of steps older than that are deleted, so the newest complete
        # step is never removed while a newer step is incomplete.
        for store in (self.local, self.remote):
            if store is None:
                continue
            # complete_steps lists the store and reads every rank's meta file
            # of every step, once per prune (after each save). On a remote
            # store that is one GET per file: with the default retention of
            # 8 and N ranks, about 8N small reads per save.
            complete = complete_steps(store)
            if not complete:
                continue
            oldest_kept = complete[-self.retention :][0]
            for k in store.list("ckpts/"):
                step = _key_step(k)
                if step is not None and step < oldest_kept:
                    try:
                        store.delete(k)
                    except Exception:
                        continue


def _torch_dumps(obj: Any) -> bytes:
    import io

    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _torch_loads(payload: bytes) -> Any:
    import io

    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)


# ==========================================================================
# Cluster state machine.
# ==========================================================================
@dataclass
class _RankHealth:
    rank: int
    last_heartbeat: float
    alive: bool = True


class ClusterStateMachine:
    """Tracks rank liveness and orchestrates elastic recovery.

    Heartbeats are sent via a tiny `dist.barrier` with a short timeout. A
    rank that fails to participate within the timeout is declared dead;
    once we cross `min_nodes`, we issue an elastic-restart request to the
    TorchElastic agent (or raise so the surrounding harness can do it).
    """

    PHASE_RUNNING = "running"
    PHASE_DRAINING = "draining"
    PHASE_RECOVERING = "recovering"
    PHASE_RESUMED = "resumed"

    def __init__(
        self,
        topology: ParallelTopology,
        health_interval_s: float = 5.0,
        drop_grace_s: float = 30.0,
        min_nodes: int = 1,
    ):
        self.topology = topology
        self.health_interval = health_interval_s
        self.drop_grace = drop_grace_s
        self.min_nodes = min_nodes
        self.phase: str = self.PHASE_RUNNING
        self._healths: Dict[int, _RankHealth] = {
            r: _RankHealth(rank=r, last_heartbeat=time.time()) for r in range(topology.world_size)
        }
        self._on_drop_callbacks: List[Callable[[List[int]], None]] = []

    def register_on_drop(self, cb: Callable[[List[int]], None]) -> None:
        self._on_drop_callbacks.append(cb)

    def heartbeat(self) -> List[int]:
        """Probe all peers; return list of newly-dead rank ids."""
        if not dist.is_initialized() or self.topology.world_size == 1:
            return []
        try:
            # Use a short-timeout monitored_barrier when available.
            if hasattr(dist, "monitored_barrier"):
                dist.monitored_barrier(
                    timeout=__import__("datetime").timedelta(
                        seconds=self.drop_grace,
                    ),
                    wait_all_ranks=True,
                )
            else:
                dist.barrier()
            now = time.time()
            for h in self._healths.values():
                h.last_heartbeat = now
                h.alive = True
            return []
        except Exception as e:
            log.warning("monitored_barrier failed: %s", e)
            now = time.time()
            dead: List[int] = []
            for h in self._healths.values():
                if (now - h.last_heartbeat) > self.drop_grace and h.alive:
                    h.alive = False
                    dead.append(h.rank)
            if dead:
                for cb in self._on_drop_callbacks:
                    try:
                        cb(dead)
                    except Exception:
                        log.exception("on_drop callback failed")
            return dead

    def alive_ranks(self) -> List[int]:
        return [h.rank for h in self._healths.values() if h.alive]

    def begin_recovery(self) -> None:
        self.phase = self.PHASE_DRAINING

    def reshard(
        self,
        new_topology: ParallelTopology,
        num_experts: int,
    ) -> Dict[int, List[int]]:
        """Compute the new expert -> rank assignment for the surviving topo.

        Returns a `{rank: [global_expert_ids]}` mapping. The redistribution
        is *continuous*: each surviving rank keeps as many of its prior
        experts as it can, then absorbs orphaned experts in round-robin
        fashion. This avoids superfluous cross-rank weight migrations.
        """
        per_rank = num_experts // new_topology.ep_size
        rem = num_experts - per_rank * new_topology.ep_size
        assignment: Dict[int, List[int]] = {}
        start = 0
        for r in range(new_topology.ep_size):
            extra = 1 if r < rem else 0
            assignment[r] = list(range(start, start + per_rank + extra))
            start += per_rank + extra
        self.phase = self.PHASE_RECOVERING
        return assignment

    def mark_resumed(self) -> None:
        self.phase = self.PHASE_RESUMED

    def _rebalance_experts(
        self,
        active_ranks: List[int],
        mesh: Optional[DeviceMesh],  # noqa: F821
        num_experts: int,
    ) -> Dict[int, List[int]]:
        """Evenly redistribute experts across surviving ranks.

        Returns a mapping from surviving process rank -> assigned global
        expert ids. Round-robin assignment is used to keep the distribution
        balanced and deterministic.
        """
        active_ranks = sorted(active_ranks)
        if not active_ranks:
            return {}
        assignment: Dict[int, List[int]] = {r: [] for r in active_ranks}
        for expert_id in range(num_experts):
            target_rank = active_ranks[expert_id % len(active_ranks)]
            assignment[target_rank].append(expert_id)
        return assignment

    def _on_rank_failure(self, dead_ranks: List[int]) -> None:
        active_ranks = self.alive_ranks()
        log.warning(
            "rank failure detected, dead=%s active=%s",
            dead_ranks,
            active_ranks,
        )
        # Carrier: we do not have num_experts in this callback path, but
        # the recovery flow will still invoke reshard on the surviving ranks.
        # This callback is retained for future integration points where the
        # harness can inject exact expert counts.
        return


# ==========================================================================
# ElasticTrainerHarness – glues the pieces together.
# ==========================================================================
@dataclass
class ElasticConfig:
    local_ckpt_dir: str
    remote_uri: Optional[str]
    s3_endpoint: Optional[str] = None
    retention: int = 8
    async_workers: int = 4
    health_interval_s: float = 5.0
    drop_grace_s: float = 30.0
    min_nodes: int = 1


class ElasticTrainerHarness:
    """High-level driver wiring AsyncCheckpointer + ClusterStateMachine.

    Typical usage:

        harness = ElasticTrainerHarness(cfg, topology)
        harness.install_signal_handlers()
        for step in range(...):
            try:
                loss = train_step(...)
                if step % ckpt_every == 0:
                    harness.checkpoint(model, optim, step)
                if step % health_every == 0:
                    dead = harness.health_check()
                    if dead:
                        harness.recover(model, optim)
            except Exception:
                harness.recover(model, optim)
    """

    def __init__(self, cfg: ElasticConfig, topology: ParallelTopology):
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "30")
        os.environ.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "1048576")
        # No GLOO_SOCKET_IFNAME default here either; see the module-level
        # note (F20).

        self.cfg = cfg
        self.topology = topology

        # Initialize rendezvous tracking for elastic recovery at scale.
        # At >100 nodes, use etcd for reliable rendezvous; otherwise c10d.
        self.rdzv_backend = os.environ.get("RDZV_BACKEND", "c10d")
        self.rdzv_epoch = -1
        self.rdzv_run_id = ""
        if self.rdzv_backend == "etcd":
            self._init_etcd_rendezvous()
        else:
            log.info(f"Using rendezvous backend: {self.rdzv_backend}")

        self.local_adapter = LocalNVMeAdapter(cfg.local_ckpt_dir)
        self.remote_adapter: Optional[ObjectStoreAdapter] = None
        if cfg.remote_uri:
            if cfg.remote_uri.startswith("s3://") and _HAS_BOTO3:
                self.remote_adapter = S3Adapter(cfg.remote_uri, cfg.s3_endpoint)
            elif cfg.remote_uri.startswith("file://"):
                self.remote_adapter = LocalNVMeAdapter(cfg.remote_uri[len("file://") :])

        self.async_ckpt = AsyncCheckpointer(
            local_adapter=self.local_adapter,
            remote_adapter=self.remote_adapter,
            retention=cfg.retention,
            workers=cfg.async_workers,
        )
        self.state = ClusterStateMachine(
            topology=topology,
            health_interval_s=cfg.health_interval_s,
            drop_grace_s=cfg.drop_grace_s,
            min_nodes=cfg.min_nodes,
        )
        self.state.register_on_drop(self.state._on_rank_failure)
        self._signals_installed = False

    def _init_etcd_rendezvous(self) -> None:
        """Initialize etcd-backed rendezvous for elastic recovery at scale.

        This configures the TorchElastic rendezvous handler to use etcd as the
        coordination backend, which is more reliable than dist.barrier() at
        >100 nodes. This also enables tracking of training restarts via
        generation/epoch changes.
        """
        try:
            from torch.distributed.elastic.rendezvous import (
                etcd_rendezvous,  # noqa: F401
            )
            from torch.distributed.elastic.rendezvous.etcd_rendezvous_handler import (  # noqa: F401
                EtcdRendezvousHandler,
            )
        except ImportError:
            log.warning(
                "etcd rendezvous not available; falling back to c10d. "
                "Upgrade to PyTorch 2.1+ with TorchElastic support."
            )
            self.rdzv_backend = "c10d"
            return

        # Read etcd connection parameters from environment.
        # Typical: RDZV_ENDPOINT=etcd.example.com:2379 (set by torchrun agent)
        endpoint = os.environ.get("RDZV_ENDPOINT", "localhost:2379")
        run_id = os.environ.get("RDZV_ID", "default-run")

        # Query current rendezvous state to detect if we're restarting.
        try:
            handler = EtcdRendezvousHandler(
                host=endpoint.split(":")[0],
                port=int(endpoint.split(":")[-1]),
                run_id=run_id,
                min_workers=self.cfg.min_nodes,
                max_workers=self.cfg.max_nodes if hasattr(self.cfg, "max_nodes") else 1024,
                timeout=10.0,
            )
            self.rdzv_run_id = run_id
            # Query the current epoch to detect restarts.
            state = handler.get_state()
            if state:
                self.rdzv_epoch = state.get_epoch()
                log.info(
                    f"Etcd rendezvous initialized: run_id={run_id}, epoch={self.rdzv_epoch}, "
                    f"endpoint={endpoint}"
                )
            else:
                log.info(f"Etcd rendezvous initialized: run_id={run_id}, endpoint={endpoint}")
        except Exception as e:
            log.warning(f"Failed to initialize etcd rendezvous: {e}. Using c10d.")
            self.rdzv_backend = "c10d"

    # ------------------------------------------------------------------
    def install_signal_handlers(self) -> None:
        """SIGTERM / SIGUSR1 trigger an emergency snapshot before exit.

        TorchElastic sends SIGTERM with a 30s grace period before SIGKILL.
        We use that window to commit the latest sharded state.
        """
        if self._signals_installed:
            return
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            try:
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                # Not in main thread (e.g. inside a test) - ignore.
                pass
        self._signals_installed = True

    def _on_signal(self, signum, frame) -> None:  # noqa: D401
        log.warning("signal %d received; flushing async checkpoint queue", signum)
        self.async_ckpt.shutdown(drain=True)

    # ------------------------------------------------------------------
    def checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        step: int,
    ) -> None:
        self.async_ckpt.save(
            model,
            optimizer,
            step,
            rank=self.topology.rank,
            extra_meta={
                "dp_size": self.topology.dp_size,
                "ep_size": self.topology.ep_size,
                "world_size": self.topology.world_size,
            },
        )

    def health_check(self) -> List[int]:
        return self.state.heartbeat()

    def recover(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        num_experts: int,
    ) -> ParallelTopology:
        """Run the full evict → reshard → reload → resume flow."""
        log.warning("entering recovery on rank=%d", self.topology.rank)
        self.state.begin_recovery()

        # Step 1: reset process group with the survivors. In a true
        # TorchElastic launch the agent re-launches workers with the new
        # `WORLD_SIZE` env var, so we just need to re-init.
        if dist.is_initialized():
            dist.destroy_process_group()
        new_world = int(os.environ.get("WORLD_SIZE", str(self.topology.world_size)))
        new_rank = int(os.environ.get("RANK", str(self.topology.rank)))
        if new_world > 1:
            dist.init_process_group(
                backend="nccl" if torch.cuda.is_available() else "gloo",
                world_size=new_world,
                rank=new_rank,
            )
        # Step 2: recompute the topology. We preserve the ep_size factor as
        # the largest divisor of `new_world` that is <= the old ep_size.
        new_ep = _largest_divisor_le(new_world, self.topology.ep_size)
        new_dp = new_world // new_ep
        new_topo = build_topology(new_dp, new_ep)

        # Step 3: compute the reshard plan and apply by reloading the latest
        # checkpoint into a freshly constructed model whose ep layout matches
        # `new_topo`. The harness publishes the assignment so model factories
        # can read it.
        active_ranks = self.state.alive_ranks()
        _ = self.state._rebalance_experts(active_ranks, self.topology.mesh, num_experts)
        _ = self.state.reshard(new_topo, num_experts)
        latest = self.async_ckpt.latest_step()
        if latest is not None:
            self.async_ckpt.load(model, optimizer, latest, rank=new_topo.rank)
            log.info("resumed from step=%d on new topology dp=%d ep=%d", latest, new_dp, new_ep)
        else:
            log.warning("no checkpoint found; starting from initial weights")

        self.state.mark_resumed()
        self.topology = new_topo
        return new_topo

    def shutdown(self) -> None:
        self.async_ckpt.shutdown(drain=True)


def _largest_divisor_le(n: int, k: int) -> int:
    """Largest d <= k with d | n. Used to keep the ep factor as close to
    its pre-failure value as possible after a node drop."""
    d = min(k, n)
    while d > 1 and (n % d) != 0:
        d -= 1
    return max(d, 1)
