"""A stand-in for LightGBM where its native library cannot load, so that scikit-digital-health imports.

scikit-digital-health (``skdh``) imports all of its subpackages when it is imported, and two of
them, its gait and ambulation classifiers, import LightGBM at module level. LightGBM's native
library needs an OpenMP runtime that not every computer has: its macOS build links
``libomp.dylib``, which macOS does not include (Homebrew's ``libomp`` provides it). There
``import lightgbm`` raises ``OSError``, and so, without this module, would every RISE UP module
that reads ``skdh``: the dashboard would not start.

RISE UP calls neither classifier, nor LightGBM anywhere. So where LightGBM cannot load,
:func:`stand_in_if_unloadable` registers a placeholder module under its name, and any use of the
placeholder raises :class:`AttributeError` carrying LightGBM's own error. Where LightGBM loads,
nothing changes. ``riseup/preprocessing/__init__.py`` calls it before anything imports ``skdh``,
so LightGBM now loads at the start of that package's import, still after torch wherever torch is
loaded first (``riseup.models.openmp``).
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

#: The module name the placeholder is registered under.
LIGHTGBM: str = "lightgbm"


class UnloadableLightGBM(types.ModuleType):
    """The placeholder for LightGBM: any attribute read raises :class:`AttributeError` saying why it is absent.

    Parameters
    ----------
    reason : str
        LightGBM's own error, as ``import lightgbm`` raised it.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(LIGHTGBM)
        self.reason = reason
        self.__spec__ = importlib.machinery.ModuleSpec(LIGHTGBM, loader=None)

    def __getattr__(self, name: str) -> object:
        # Dunder probes (``__path__``, ``__file__``, ...) get the ordinary answer, so that
        # importlib and inspect treat the placeholder as a plain module. Every other name raises
        # AttributeError too (so ``hasattr`` and ``pickle`` behave), saying why it is absent.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise AttributeError(
            f"LightGBM could not be loaded on this computer, so lightgbm.{name} is not available. "
            "RISE UP does not use LightGBM; scikit-digital-health's gait and ambulation classifiers do. "
            "On macOS, installing the OpenMP library (brew install libomp) lets it load. "
            f"LightGBM's error: {self.reason}"
        )


def stand_in_if_unloadable() -> bool:
    """Import LightGBM, or register :class:`UnloadableLightGBM` in its place where it cannot load.

    Only the ``OSError`` of a native library that cannot load is answered; a LightGBM that is not
    installed at all raises as before (scikit-digital-health requires it, so an installation
    without it is broken).

    Returns
    -------
    bool
        ``True`` when the placeholder stands in for LightGBM, ``False`` when LightGBM loaded.
    """
    present = sys.modules.get(LIGHTGBM)
    if present is not None:
        return isinstance(present, UnloadableLightGBM)
    try:
        import lightgbm  # noqa: F401
    except OSError as error:
        # The failed import can leave LightGBM's submodules that did load; drop them all, so that
        # nothing finds half a package.
        for name in [n for n in sys.modules if n == LIGHTGBM or n.startswith(LIGHTGBM + ".")]:
            del sys.modules[name]
        sys.modules[LIGHTGBM] = UnloadableLightGBM(str(error))
        return True
    return False
