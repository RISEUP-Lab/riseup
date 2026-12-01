"""Load torch before ``skdh`` -- on macOS the other order segfaults.

``skdh`` (a core dependency of ``riseup.preprocessing``, imported by that
package's ``__init__``) and ``torch`` each ship an OpenMP runtime. On macOS,
when ``skdh``'s is loaded first, torch's first multi-threaded CPU operation
crashes the interpreter (exit 139, no traceback). Measured on torch 2.13 /
Apple silicon: ``import skdh, torch; torch.log1p(torch.rand(64,
168))`` dies; the reverse order runs; so does the crashing order with one
OpenMP thread.

So anything that brings the two together calls :func:`load_torch_first` before
it imports ``riseup.preprocessing``:

- torch not yet loaded, ``skdh`` not yet loaded -> import torch now (the fast,
  multi-threaded path);
- ``skdh`` already loaded (a notebook that used preprocessing first) -> pin
  torch to one OpenMP thread before importing it, and say so. Slower on the
  CPU, and it does not crash. MPS and CUDA work is unaffected;
- both already loaded, ``skdh`` first -> ``torch.set_num_threads(1)``, and say so;
- torch not installed (no ``riseup[models]``) -> nothing to protect: no warning,
  and ``OMP_NUM_THREADS`` is left alone.

``tests/conftest.py`` calls it before anything is collected, so a full test
session -- which imports preprocessing long before the models tests -- runs
torch at full speed.

Stdlib only, and importing this module imports nothing else.
"""

from __future__ import annotations

import os
import sys
import warnings


def _skdh_loaded_before_torch() -> bool:
    # ``sys.modules`` keeps insertion order, and a module is inserted when its
    # import starts, so the order of the two names is the order they loaded in.
    names = list(sys.modules)
    return "skdh" in sys.modules and names.index("skdh") < names.index("torch")


def load_torch_first() -> None:
    """Make torch safe to use beside ``skdh``'s OpenMP runtime. No-op without torch.

    Three cases: neither loaded -> import torch now, at full speed; ``skdh``
    loaded and torch not -> one OpenMP thread, then import; both loaded in the
    crashing order (something imported torch itself, after preprocessing) ->
    ``torch.set_num_threads(1)``. The last two warn.
    """
    if sys.platform != "darwin":
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
        return

    message = (
        "riseup.preprocessing (skdh) was imported before torch; on macOS that order crashes "
        "multi-threaded torch CPU operations, so torch is limited to one CPU thread for this "
        "process. Import riseup.models (or torch) first to avoid this."
    )
    if "torch" in sys.modules:
        import torch

        if _skdh_loaded_before_torch() and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return
    import importlib.util

    if importlib.util.find_spec("torch") is None:  # the models extra is absent: nothing to protect
        return
    if "skdh" in sys.modules and "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "1"
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    try:
        import torch  # noqa: F401
    except ImportError:  # the models extra is absent; whoever needs torch will say so
        pass


def guard_second_runtime(package: str) -> None:
    """Before importing ``package`` (XGBoost), keep its OpenMP runtime from crashing beside torch's.

    The same family of failure as above, with a different partner: on macOS,
    with torch loaded, XGBoost's first multi-threaded fit crashes the
    interpreter (measured on torch 2.13 / XGBoost 3.4.1 / Apple
    silicon: a segmentation fault in ``xgboost.data``; importing XGBoost before
    torch deadlocks instead). Setting ``OMP_NUM_THREADS=1`` before XGBoost is
    first imported runs. So on macOS, with torch loaded, ``package`` not yet
    loaded and ``OMP_NUM_THREADS`` unset, this sets it to 1 and says so. Slower,
    and it does not crash. Elsewhere it does nothing.
    """
    if sys.platform != "darwin" or "torch" not in sys.modules or package in sys.modules:
        return
    if "OMP_NUM_THREADS" in os.environ:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.warn(
        f"torch is loaded, and on macOS {package}'s OpenMP runtime crashes beside torch's; "
        "OpenMP is limited to one thread for this process.",
        RuntimeWarning, stacklevel=2,
    )

