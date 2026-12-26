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
  torch to one OpenMP thread (``OMP_NUM_THREADS=1`` before the import, then
  ``torch.set_num_threads(1)``), and say so. Slower on the CPU, and it does
  not crash. MPS and CUDA work is unaffected;
- both already loaded, ``skdh`` first -> ``torch.set_num_threads(1)``, and say so;
- torch not installed (no ``riseup[models]``) -> nothing to protect: no warning,
  and ``OMP_NUM_THREADS`` is left alone.

**A value the user set is pinned too.** ``OMP_NUM_THREADS`` above one crashes
in the crashing order exactly as the unset default does (measured with 4), so
wherever the guards pin the variable (here, and :func:`guard_second_runtime`
before XGBoost), a value other than 1 is replaced by 1 for this process, and
the warning names the value given (:func:`_pin_one_thread`). Pinning takes
effect: an OpenMP runtime reads the variable no earlier than when it is
loaded, and the guards pin it before the import that loads the runtime at
risk (torch's, or XGBoost's), the moment the unset case has always been
pinned at. A value of exactly 1 is kept as it is.

``tests/conftest.py`` calls it before anything is collected, so a full test
session -- which imports preprocessing long before the models tests -- runs
torch at full speed.

Stdlib only, and importing this module imports nothing else.
"""

from __future__ import annotations

import os
import sys
import warnings


#: The one value of ``OMP_NUM_THREADS`` that runs in the crashing orders: one OpenMP thread.
_ONE_THREAD: str = "1"


def _pin_one_thread() -> str | None:
    """Set ``OMP_NUM_THREADS`` to 1 for this process; return what the user had set it to, where that was not 1.

    ``None`` where the variable was unset or exactly 1; any other value -- a larger count, 0, or one OpenMP cannot
    read, on which it falls back to its multi-threaded default -- is replaced and returned, so the caller's
    warning can name it (module docstring).
    """
    given = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = _ONE_THREAD
    if given is None or given == _ONE_THREAD:
        return None
    return given


def _given_words(given: str | None) -> str:
    """The clause naming a value of ``OMP_NUM_THREADS`` the user set and the guard replaced; empty where none was."""
    return "" if given is None else f" (OMP_NUM_THREADS was {given!r}; it is now 1)"


def _skdh_loaded_before_torch() -> bool:
    # ``sys.modules`` keeps insertion order, and a module is inserted when its
    # import starts, so the order of the two names is the order they loaded in.
    names = list(sys.modules)
    return "skdh" in sys.modules and names.index("skdh") < names.index("torch")


def load_torch_first() -> None:
    """Make torch safe to use beside ``skdh``'s OpenMP runtime. No-op without torch.

    Three cases: neither loaded -> import torch now, at full speed; ``skdh``
    loaded and torch not -> import torch on one OpenMP thread, ``OMP_NUM_THREADS``
    set to 1 before the import whatever it said (more than one crashes; a value
    the user gave is named in the warning); both loaded in the crashing order
    (something imported torch itself, after preprocessing) ->
    ``torch.set_num_threads(1)``. The last two warn.
    """
    if sys.platform != "darwin":
        if "torch" not in sys.modules:
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
        return

    def message(given: str | None = None) -> str:
        return ("riseup.preprocessing (skdh) was imported before torch; on macOS that order crashes "
                "multi-threaded torch CPU operations, so torch is limited to one CPU thread for this "
                f"process{_given_words(given)}. Import torch (or call riseup.models.openmp.load_torch_first()) "
                "first to avoid this.")

    if "torch" in sys.modules:
        import torch

        if _skdh_loaded_before_torch() and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
            warnings.warn(message(), RuntimeWarning, stacklevel=2)
        return
    import importlib.util

    if importlib.util.find_spec("torch") is None:  # the models extra is absent: nothing to protect
        return
    skdh_first = "skdh" in sys.modules
    given, changed = None, False
    if skdh_first:
        unset = "OMP_NUM_THREADS" not in os.environ
        given = _pin_one_thread()
        changed = unset or given is not None
    try:
        import torch
    except ImportError:  # torch is found but does not import; whoever needs it will say so
        if changed:  # the variable stays pinned for this process, so say why
            warnings.warn(message(given), RuntimeWarning, stacklevel=2)
        return
    if skdh_first:
        torch.set_num_threads(1)
        warnings.warn(message(given), RuntimeWarning, stacklevel=2)


def guard_second_runtime(package: str) -> None:
    """Before importing ``package`` (XGBoost), keep its OpenMP runtime from crashing beside torch's.

    The same family of failure as above, with a different partner: on macOS,
    with torch loaded, XGBoost's first multi-threaded fit crashes the
    interpreter (measured on torch 2.13 / XGBoost 3.4.1 / Apple
    silicon: a segmentation fault in ``xgboost.data``; importing XGBoost before
    torch deadlocks instead). Setting ``OMP_NUM_THREADS=1`` before XGBoost is
    first imported runs. So on macOS, with torch loaded and ``package`` not yet
    loaded, this sets it to 1 and says so, naming a value the user had set
    (module docstring: a set value above one crashes as the unset default
    does); a value of 1 is kept, and nothing is said. Slower, and it does not
    crash. Elsewhere it does nothing.
    """
    if sys.platform != "darwin" or "torch" not in sys.modules or package in sys.modules:
        return
    unset = "OMP_NUM_THREADS" not in os.environ
    given = _pin_one_thread()
    if not unset and given is None:  # the user's own 1: already safe
        return
    warnings.warn(
        f"torch is loaded, and on macOS {package}'s OpenMP runtime crashes beside torch's; "
        f"OpenMP is limited to one thread for this process{_given_words(given)}.",
        RuntimeWarning, stacklevel=2,
    )

