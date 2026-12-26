"""Explanations of a kept model: what it relies on, over everyone and for one unit.

One module per method, each **pure**: it takes a fitted model and its inputs
(a frame of columns, or ``data.arrays.ArrayInputs``) and returns frames; it
reads and writes nothing. Which kept model, on whom, and the run that holds the
answers are :mod:`.explanations`' (which reads a kept model as ``models.apply``
does); the tables' contract is :mod:`.tables`.

- :mod:`.permutation` -- every model: the loss of score when an input, or a
  group of inputs (a feature family, an array channel), is shuffled across
  units (scikit-learn's ``permutation_importance``);
- :mod:`.trees` -- the tree models: SHAP's ``TreeExplainer``;
- :mod:`.linear` -- the linear models: coefficients on the standardised
  inputs, and coefficient times standardised value per unit;
- :mod:`.gradients` -- the array networks: Captum's integrated gradients;
- :mod:`.effects` -- the table models: which way an input moves the
  prediction (accumulated local effects, with their spread, and centred ICE
  lines through scikit-learn's ``partial_dependence``);
- :mod:`.occlusion` -- the unit-level array networks: the output lost when a
  channel, an hour of the day or a day of the window is marked missing
  (Captum's ``FeatureAblation``).

SHAP and Captum are the optional extra ``riseup[explain]``, imported inside the
functions that need them (:func:`require`): a missing extra is a refusal naming
it, never an import error when this package is imported.
"""

from __future__ import annotations

import importlib
import types

__all__ = ["EXTRA", "ExplainRefused", "require"]

#: The optional extra holding the explanation libraries (``pyproject.toml``).
EXTRA: str = "riseup[explain]"


class ExplainRefused(ValueError):
    """A kept model that cannot be explained as asked: a method that does not apply to it, a missing extra,
    people it cannot be explained on. The message names what is refused, and why."""


def require(module: str) -> types.ModuleType:
    """Import ``module`` (``"shap"``, ``"captum.attr"``) or refuse, naming the extra that installs it.

    Raises
    ------
    ExplainRefused
        The module is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ExplainRefused(f"this explanation needs {module.split('.')[0]!r}, which is not installed: install the "
                             f"optional extra {EXTRA} (pip install '{EXTRA}')") from error
