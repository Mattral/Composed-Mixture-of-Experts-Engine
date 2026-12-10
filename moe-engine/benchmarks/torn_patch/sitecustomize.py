"""Fault injection for the torn-checkpoint run (benchmarks/kill_resume.py --torn-save-step).

Python imports ``sitecustomize`` at start-up from the first directory on
``sys.path`` that has one; ``kill_resume.py`` puts this directory first on
``PYTHONPATH`` of the torchrun workers only for a torn run. It changes
nothing unless ``TORN_STALL_STEP`` is set, and only in torchrun workers
(``RANK`` set).

- On rank ``TORN_STALL_RANK``, first worker generation only: the local write
  of that rank's ``.pt`` for step ``TORN_STALL_STEP`` writes half of the
  payload to the ``.tmp`` file, creates ``TORN_FLAG`` and blocks. The driver
  SIGKILLs the rank while it is blocked there.
- ``TORN_LEGACY_LATEST=1`` (the control): ``AsyncCheckpointer.latest_step``
  is replaced by the rule before the fix, the highest step named by any file
  under ``ckpts/``.
"""

import os
import sys
import time
from pathlib import Path

if os.environ.get("TORN_STALL_STEP") and os.environ.get("RANK") is not None:
    sys.path.insert(0, os.environ["TORN_ROOT"])
    from pkg.elastic import fault_monitor as _fm

    if os.environ.get("TORN_LEGACY_LATEST") == "1":

        def _legacy_latest_step(self):
            steps = []
            for k in self.local.list("ckpts/"):
                try:
                    seg = [p for p in k.split("/") if p.startswith("step=")][0]
                    steps.append(int(seg.split("=")[1]))
                except Exception:
                    continue
            return max(steps) if steps else None

        _fm.AsyncCheckpointer.latest_step = _legacy_latest_step

    _first_generation = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0") == "0"
    if _first_generation and os.environ["RANK"] == os.environ["TORN_STALL_RANK"]:
        _orig_put = _fm.LocalNVMeAdapter.put
        _target = f"step={int(os.environ['TORN_STALL_STEP']):06d}/"

        def _stalling_put(self, key, payload):
            if _target in key and key.endswith(".pt"):
                tmp = self._p(key).with_suffix(".pt.tmp")
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with open(tmp, "wb") as f:
                    f.write(payload[: len(payload) // 2])
                    f.flush()
                Path(os.environ["TORN_FLAG"]).touch()
                time.sleep(3600)
            return _orig_put(self, key, payload)

        _fm.LocalNVMeAdapter.put = _stalling_put
