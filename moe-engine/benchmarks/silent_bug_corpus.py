"""Silent-bug corpus runner (``docs/evidence/silent_bug_corpus_prereg.md``).

    python benchmarks/silent_bug_corpus.py baseline --out DIR
    python benchmarks/silent_bug_corpus.py mutant M4 --out DIR
    python benchmarks/silent_bug_corpus.py report --out DIR

``baseline`` runs the unmutated checks: the three CI test jobs (C1 to C5 and
the other CI tests), and ``train_evidence.py`` at dp2×ep2 for 10 seeds (C7's
bound), plus the reference, the reordered reference and the ×1.05 control at
the first seed (C6, and M0 for C6 to C8).

``mutant NAME`` runs the same with ``MOE_MUTANT=NAME`` and the planted-bug
module on ``PYTHONPATH``, with a reach record per job (Amendment 1, A2).

Every command, its exit code, its output, the pytest JUnit XML and the
harness JSON are kept in ``DIR``; ``report`` builds ``matrix.json`` from them.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
PY = sys.executable
TORCHRUN = str(Path(PY).with_name("torchrun"))
CONFIG = ENGINE / "configs" / "evidence_t4.yaml"
SEEDS = list(range(1234, 1244))  # 10 seeds; the first is the mutants' seed
STEPS = 300
LAST = 20

IGNORE = [
    "--ignore=tests/test_chaos.py",
    "--ignore=tests/test_smoke_e2e.py",
    "--ignore=tests/test_differential.py",
    "--ignore=tests/test_comm_ops.py",
    "--ignore=tests/test_grad_sync.py",
    "--ignore=tests/test_train_step.py",
]
# The three CI test jobs of .github/workflows/ci.yml, same files and selection.
JOBS = {
    "tier0": [
        "tests/",
        *IGNORE,
        "-m",
        "cpu",
        "-k",
        "not (2rank or multiprocess or distributed_invariants)",
    ],
    "multiprocess": [
        "tests/",
        *IGNORE,
        "-m",
        "cpu",
        "-k",
        "2rank or multiprocess or distributed_invariants",
        "--timeout=300",
    ],
    "differential": [
        "tests/test_differential.py",
        "tests/test_comm_ops.py",
        "tests/test_grad_sync.py",
        "tests/test_train_step.py",
        "--timeout=600",
    ],
}


def check_of(classname: str, name: str, job: str) -> str:
    """Which pre-registered check a test case belongs to."""
    if job == "tier0":
        return "C1"
    if "test_train_step" in classname:
        return "C5"
    if "test_differential" in classname:
        if "sgd_step" in name:
            return "C4"
        if "gradients" in name:
            return "C3"
        if "forward" in name:
            return "C2"
    return "other_ci"


def _run(cmd, log: Path, env=None, cwd=ENGINE, timeout=None) -> int:
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        try:
            rc = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            rc = -999
        f.write(f"\n# exit {rc} after {time.time() - t0:.1f} s\n")
    return rc


def _env(mutant: "str | None", reach: "Path | None") -> dict:
    env = dict(os.environ)
    env.pop("MOE_MUTANT", None)
    if mutant:
        env["MOE_MUTANT"] = mutant
        env["PYTHONPATH"] = (
            str(ENGINE / "tests" / "mutants") + os.pathsep + env.get("PYTHONPATH", "")
        )
        env["MOE_MUTANT_REACH_DIR"] = str(reach)
    return env


def _config(out: Path, seed: int, tag: str) -> Path:
    text = CONFIG.read_text().replace("seed: 1234", f"seed: {seed}")
    text = text.replace("/tmp/moe-evidence", str(out / "work" / f"{tag}-s{seed}"))
    p = out / "work" / f"{tag}-s{seed}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _corpus(out: Path) -> Path:
    c = out / "corpus"
    if not (c / "manifest.json").exists():
        _run([PY, "benchmarks/build_corpus.py", "--out", str(c)], out / "corpus.log")
    return c


def run_tests(out: Path, tag: str, mutant=None) -> None:
    for job, args in JOBS.items():
        reach = out / tag / f"reach-{job}"
        xml = out / tag / f"junit-{job}.xml"
        xml.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                PY,
                "-m",
                "pytest",
                *args,
                "-q",
                "-p",
                "no:cacheprovider",
                "--tb=line",
                f"--junitxml={xml}",
            ],
            out / tag / f"{job}.log",
            env=_env(mutant, reach),
        )


def run_train(out: Path, tag: str, seed: int, mutant=None, extra=()) -> Path:
    corpus = _corpus(out)
    cfg = _config(out, seed, tag)
    js = out / tag / f"dist-s{seed}.json"
    js.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            TORCHRUN,
            "--standalone",
            "--nproc_per_node=4",
            "benchmarks/train_evidence.py",
            "dist",
            "--config",
            str(cfg),
            "--corpus",
            str(corpus),
            "--steps",
            str(STEPS),
            "--out",
            str(js),
            "--init-out",
            str(out / tag / f"init-s{seed}.pt"),
            *extra,
        ],
        out / tag / f"dist-s{seed}.log",
        env=_env(mutant, out / tag / "reach-train"),
        timeout=1800,
    )
    return js


def baseline(out: Path) -> None:
    run_tests(out, "baseline")
    for s in SEEDS:
        run_train(out, "baseline", s)
    s0, corpus = SEEDS[0], _corpus(out)
    cfg = _config(out, s0, "baseline")
    init = out / "baseline" / f"init-s{s0}.pt"
    for order in ("fwd", "rev"):
        _run(
            [
                TORCHRUN,
                "--standalone",
                "--nproc_per_node=1",
                "benchmarks/train_evidence.py",
                "ref",
                "--config",
                str(cfg),
                "--corpus",
                str(corpus),
                "--steps",
                str(STEPS),
                "--init",
                str(init),
                "--order",
                order,
                "--out",
                str(out / "baseline" / f"ref-{order}-s{s0}.json"),
            ],
            out / "baseline" / f"ref-{order}-s{s0}.log",
            env=_env(None, None),
            timeout=1800,
        )
    # M0, the control: expert outputs x 1.05 in dist only.
    run_train(out, "M0", s0, extra=("--expert-scale", "1.05"))


def mutant(out: Path, name: str) -> None:
    run_tests(out, name, mutant=name)
    run_train(out, name, SEEDS[0], mutant=name)


def _junit(xml: Path, job: str) -> dict:
    res = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0], "C4": [0, 0], "C5": [0, 0], "other_ci": [0, 0]}
    failed = {k: [] for k in res}
    if not xml.exists():
        return {"missing": True}
    for tc in ET.parse(xml).getroot().iter("testcase"):
        c = check_of(tc.get("classname", ""), tc.get("name", ""), job)
        bad = any(ch.tag in ("failure", "error") for ch in tc)
        skipped = any(ch.tag == "skipped" for ch in tc)
        if skipped:
            continue
        res[c][0] += 1
        if bad:
            res[c][1] += 1
            failed[c].append(tc.get("name"))
    return {"counts_run_failed": res, "failed": failed}


def _reach(d: Path, name: str) -> dict:
    ran = changed = False
    for f in d.glob("reach-*.jsonl") if d.exists() else []:
        for line in f.read_text().splitlines():
            j = json.loads(line)
            if j["mutant"] != name:
                continue
            ran = True
            changed = changed or j["event"] == "changed"
    return {"ran": ran, "changed": changed}


def _last(js: Path) -> "float | None":
    if not js.exists():
        return None
    loss = json.loads(js.read_text())["loss"]
    return sum(loss[-LAST:]) / LAST


def report(out: Path) -> dict:
    base = out / "baseline"
    s0 = SEEDS[0]
    seed_means = [m for m in (_last(base / f"dist-s{s}.json") for s in SEEDS) if m is not None]
    spread = max(seed_means) - min(seed_means) if len(seed_means) > 1 else None
    ref = base / f"ref-fwd-s{s0}.json"
    ref_mean = _last(ref)
    manifest = json.loads((out / "corpus" / "manifest.json").read_text())
    entropy = manifest.get("train_unigram_entropy_nats")
    rows = {}
    for tag in ["baseline", "M0"] + sorted(
        p.name for p in out.glob("M*") if p.is_dir() and p.name != "M0"
    ):
        d = out / tag
        if not d.exists():
            continue
        row = {"tests": {}, "reach": {}}
        for job in JOBS:
            if (d / f"junit-{job}.xml").exists():
                row["tests"][job] = _junit(d / f"junit-{job}.xml", job)
                row["reach"][job] = _reach(d / f"reach-{job}", tag)
        js = d / f"dist-s{s0}.json"
        if js.exists():
            row["reach"]["train"] = _reach(d / "reach-train", tag)
            v = out / tag / "verdict.json"
            _run(
                [
                    PY,
                    "benchmarks/train_evidence.py",
                    "verdict",
                    "--dist",
                    str(js),
                    "--ref",
                    str(ref),
                    "--ref-rev",
                    str(base / f"ref-rev-s{s0}.json"),
                    "--control",
                    str(out / "M0" / f"dist-s{s0}.json"),
                    "--out",
                    str(v),
                ],
                out / tag / "verdict.log",
            )
            vd = json.loads(v.read_text()) if v.exists() else {}
            loss = json.loads(js.read_text())["loss"]
            m = _last(js)
            row["C6"] = {
                "P1_pass": vd.get("parity", {}).get("P1_pass"),
                "P2_pass": vd.get("parity", {}).get("P2_pass"),
                "first_step_over_P1": next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(loss, json.loads(ref.read_text())["loss"]))
                        if abs(a - b) > 1e-4
                    ),
                    None,
                ),
            }
            row["C7"] = {
                "abs_diff_last20": abs(m - ref_mean),
                "seed_spread": spread,
                "caught": abs(m - ref_mean) > spread if spread is not None else None,
            }
            finite = all(x == x and abs(x) != float("inf") for x in loss)
            row["C8"] = {
                "last20": m,
                "threshold": entropy,
                "caught": (not finite) or (entropy is not None and not m < entropy),
            }
        rows[tag] = row
    result = {
        "seeds": SEEDS,
        "seed_last20_means": seed_means,
        "seed_spread": spread,
        "ref_last20": ref_mean,
        "rows": rows,
    }
    (out / "matrix.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=["baseline", "mutant", "report"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "baseline":
        baseline(out)
    elif a.part == "mutant":
        mutant(out, a.name)
    else:
        print(json.dumps(report(out), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
