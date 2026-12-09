"""Build the byte corpus for the multi-GPU training evidence run.

Corpus: every ``docs/**/*.md`` file except ``docs/evidence/`` and
``docs/status.md`` (both change with each result ingest), sorted by path.
A file is held out whole when the first byte of SHA-256 of its path
(as a POSIX path relative to the repo root) is below 26, about 10%. The
training bytes are the remaining files concatenated in path order; the
held-out bytes are the held-out files concatenated in path order.

Writes ``train.bin``, ``heldout.bin`` and ``manifest.json`` (file lists,
sizes, SHA-256 of each output, and the two convergence baselines computed
from the bytes alone, before any training) to ``--out``.

    python benchmarks/build_corpus.py --out /tmp/corpus
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_BELOW = 26  # first byte of sha256(path) < 26  ->  held out


def corpus_files(root: Path = ROOT) -> tuple:
    files = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "docs").rglob("*.md")
        if "evidence" not in p.relative_to(root).parts and p.name != "status.md"
    )
    held = [f for f in files if hashlib.sha256(f.encode()).digest()[0] < HOLDOUT_BELOW]
    train = [f for f in files if f not in held]
    return train, held


def baselines(train: bytes, held: bytes) -> dict:
    """Unigram baselines in nats: the entropy of the training bytes, and the
    cross-entropy of the held-out bytes under an add-one unigram model fit
    on the training bytes (vocabulary 256)."""
    c = collections.Counter(train)
    n = len(train)
    h1 = -sum(v / n * math.log(v / n) for v in c.values())
    ce = -sum(math.log((c.get(b, 0) + 1) / (n + 256)) for b in held) / len(held)
    return {"train_unigram_entropy_nats": h1, "heldout_unigram_ce_nats": ce}


def build(out: Path, root: Path = ROOT) -> dict:
    train_f, held_f = corpus_files(root)
    tb = b"".join((root / f).read_bytes() for f in train_f)
    hb = b"".join((root / f).read_bytes() for f in held_f)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.bin").write_bytes(tb)
    (out / "heldout.bin").write_bytes(hb)
    manifest = {
        "rule": "docs/**/*.md minus docs/evidence/ and docs/status.md; held out if "
        f"sha256(path)[0] < {HOLDOUT_BELOW}",
        "train_files": train_f,
        "heldout_files": held_f,
        "train_bytes": len(tb),
        "heldout_bytes": len(hb),
        "train_sha256": hashlib.sha256(tb).hexdigest(),
        "heldout_sha256": hashlib.sha256(hb).hexdigest(),
        **baselines(tb, hb),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    m = build(Path(ap.parse_args().out))
    print(json.dumps({k: v for k, v in m.items() if not k.endswith("_files")}, indent=2))
