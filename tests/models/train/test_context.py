"""The trial context and its scalar names, and the pre-training engine's seam.

What it pins:

- ``riseup/models/train/context.py`` ships ``TrialContext`` (a ``typing.Protocol``:
  ``directory``, ``report(step, scalars, *, epoch=None)``), ``NullContext`` (takes
  every report, keeps nothing), ``ContextFactory`` (``(round directory, the round's
  identity labels) -> TrialContext``) and ``scalar_name(set, name)``: ``<set>/<name>``,
  matching ``wandb_sink.SCALAR_NAME`` (``^[a-z]+/[a-z0-9_]+$``), a per-class name such
  as ``auroc_ovr:case`` sanitised to ``[a-z0-9_]`` (``inner/auroc_ovr_case``);
- the pre-training engine's seam is ``test_engine_context.py``'s.
"""

from __future__ import annotations

import collections.abc
import inspect
import typing as t

import pytest

from riseup.models.train import meters
from riseup.models.train.logging import wandb_sink


def _context():
    """The module under test, imported per test so each test fails on its own while it is missing."""
    from riseup.models.train import context

    return context


# --- scalar_name ---------------------------------------------------------------------------


@pytest.mark.parametrize("set_name, name, expected", [
    ("select", "auroc", "select/auroc"),
    ("fit", "loss", "fit/loss"),
    ("inner", "auroc_ovr:case", "inner/auroc_ovr_case"),
    ("val", "loss", "val/loss"),
])
def test_scalar_name_joins_a_set_and_a_name(set_name, name, expected):
    assert _context().scalar_name(set_name, name) == expected


@pytest.mark.parametrize("name", ["auroc_ovr:Case", "auroc_ovr:group b", "f1-score", "LOG_LOSS",
                                  "auroc_ovr:case/control", "brier"])
@pytest.mark.parametrize("set_name", ["fit", "select", "inner", "val"])
def test_every_scalar_name_matches_the_sinks_pattern(set_name, name):
    """One function names every reported scalar, and its every output is a name the W&B sink lets through."""
    out = _context().scalar_name(set_name, name)
    assert wandb_sink.SCALAR_NAME.match(out), out
    assert out.startswith(f"{set_name}/")


# --- the protocol, the null context, the factory --------------------------------------------


def test_trial_context_is_a_protocol_with_the_pinned_report():
    context = _context()
    assert getattr(context.TrialContext, "_is_protocol", False), "TrialContext is a typing.Protocol"
    parameters = inspect.signature(context.TrialContext.report).parameters
    assert list(parameters)[:3] == ["self", "step", "scalars"]
    assert parameters["epoch"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["epoch"].default is None


def _null(directory):
    null = _context().NullContext
    try:
        return null()
    except TypeError:
        return null(directory)


def test_the_null_context_takes_every_report_and_keeps_nothing(tmp_path):
    null = _null(tmp_path)
    assert hasattr(null, "directory")
    scalars = [meters.Scalar("fit/loss", 0.69, 1, 12), meters.Scalar("select/auroc", 0.61, 1, 10)]
    assert null.report(1, scalars, epoch=1) is None
    assert null.report(2, [], epoch=None) is None
    assert null.report(3, iter(scalars)) is None
    assert list(tmp_path.iterdir()) == []


def test_the_null_context_reports_as_the_protocol_says():
    parameters = inspect.signature(_context().NullContext.report).parameters
    assert list(parameters)[:3] == ["self", "step", "scalars"]
    assert parameters["epoch"].kind is inspect.Parameter.KEYWORD_ONLY and parameters["epoch"].default is None


def test_a_context_factory_takes_a_round_directory_and_its_labels():
    """``ContextFactory = Callable[[StorePath, Mapping[str, Any]], TrialContext]``."""
    context = _context()
    factory = context.ContextFactory
    assert t.get_origin(factory) is collections.abc.Callable
    arguments, returned = t.get_args(factory)
    assert len(arguments) == 2
    assert t.get_origin(arguments[1]) in (collections.abc.Mapping, t.Mapping) or arguments[1] in (
        collections.abc.Mapping, t.Mapping)
    assert returned is context.TrialContext or getattr(returned, "__forward_arg__", None) == "TrialContext"
