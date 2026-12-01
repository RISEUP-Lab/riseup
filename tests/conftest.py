"""Session-wide test setup.

Torch is loaded before anything else is collected: on macOS, ``skdh`` (imported
by ``riseup.preprocessing``) loading first makes torch's first threaded CPU
operation segfault, and a full session collects the preprocessing tests long
before the models ones. See ``riseup/models/openmp.py``. A no-op without torch.

XGBoost's OpenMP runtime is then guarded the same way, before any test can import
it: several tests call ``pytest.importorskip("xgboost")`` before building a model,
and the guard only acts before XGBoost's first import, so whichever such test ran
first decided whether the session crashed (``openmp.guard_second_runtime``).

Every child process a test starts writes its output in UTF-8, as the tests read it
(``encoding="utf-8"``, held by ``tests/test_portability.py``): Python on Windows would
otherwise write a pipe in the code page. The dashboard's ``jobs.launch`` does the same
for the runners it starts. macOS and Linux write UTF-8 already.
"""

import os
import sys

import pytest

from riseup.models import openmp

os.environ["PYTHONIOENCODING"] = "utf-8"
openmp.load_torch_first()
openmp.guard_second_runtime("xgboost")

#: The attributes of ``__main__`` a spawned worker reads to re-run it, kept by :func:`_keep_main_module`.
_MAIN_ATTRIBUTES: tuple[str, ...] = ("__file__", "__spec__")


@pytest.fixture(autouse=True)
def _keep_main_module():
    """Put ``__main__`` (and its ``__file__`` and ``__spec__``) back after each test: Streamlit's ``AppTest`` leaves
    its temporary script there, which every spawned process-pool worker started later re-runs, and fails on."""
    main = sys.modules.get("__main__")
    kept = {name: getattr(main, name) for name in _MAIN_ATTRIBUTES if hasattr(main, name)}
    yield
    if main is None:
        return
    sys.modules["__main__"] = main
    for name in _MAIN_ATTRIBUTES:
        if name in kept:
            setattr(main, name, kept[name])
        elif hasattr(main, name):
            delattr(main, name)
