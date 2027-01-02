"""Applies one planted bug (``tests/mutants/moe_mutants.py``) to every Python
process of a run, including spawned and torchrun workers.

Active only when ``MOE_MUTANT`` is set and this directory is on ``PYTHONPATH``.
See ``docs/evidence/silent_bug_corpus_prereg.md``.
"""

import os

if os.environ.get("MOE_MUTANT"):
    import moe_mutants

    moe_mutants.install(os.environ["MOE_MUTANT"])
