"""RISE UP: an open-source platform for research with wearable data.

``preprocessing`` brings each dataset to one common format, the canonical tables; ``models``, ``analysis`` and
``experiments`` fit, score and record models on them; ``run`` holds the commands, ``dashboard`` the no-code app (its
views in ``viz``) and ``demo`` the invented demo datasets.
"""

from importlib.metadata import version as _version

#: The installed release, read from the package's metadata, so ``pyproject.toml`` is the one place it is written.
__version__: str = _version("riseup")

del _version
