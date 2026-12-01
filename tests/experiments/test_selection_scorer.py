"""The lent scorer, widened to every metric a trial records.

``riseup/models``
computes no metric: what a fit scores its selection data with is lent to it by
``riseup.experiments`` (``pipeline.run_rounds`` -> ``run_experiment(...,
selection_scorer=...)``). The lent callable takes several metrics, not one:

    selection_scorer(names) -> (fn, directions)
    fn(rows, *, threshold=None) -> {name: value}

``fn`` computes the target and every tracked metric on the selection data at the
experiment's selection level through ``riseup.analysis.selection.score`` -- the same
numbers, so what a model is chosen on and what it is judged on cannot drift apart --
and ``directions`` come from the metric registry, never from the user.
Threshold metrics only when the fit passes the threshold (a ``fixed`` or
``train_prevalence`` policy); with none (a ``tuned`` policy) there is no threshold
metric per trial, and no other metric is lost for it.

The callable is read as ``run_rounds`` lends it, from a plan of a binary task scored
per participant (selection ``auroc`` at level ``participant``, aggregation
``mean_probability``), so the test pins the seam and not a factory's name.
``directions`` may take any form (a mapping or a sequence; ``"max"``/``"min"`` or
``greater_is_better``); :func:`_greater` reads any of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis import selection
from riseup.models import experiment as ex
from riseup.models import schema
from tests.models import _parts_root as pr

pytest.importorskip("sklearn")

NAMES = ["auroc", "brier", "log_loss", "recall", "specificity"]
THRESHOLD_METRICS = {"recall", "specificity"}
#: Each metric's direction, as the registry declares it.
GREATER = {"auroc": True, "brier": False, "log_loss": False, "recall": True, "specificity": True}


class _Captured(Exception):
    pass


@pytest.fixture(scope="module")
def lent(tmp_path_factory):
    """The scorer ``run_rounds`` lends ``run_experiment``, taken before anything is fitted."""
    directory = tmp_path_factory.mktemp("a6-scorer")
    root = pr.write_parts_root(directory / "root")
    plan = experiments.prepare(root, experiments.load(pr.spec(
        directory, "single_split", rungs={"prior": {"model": "dummy_prior", "sources": []}})))

    def capture(plan, **kwargs):
        raise _Captured(kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ex, "run_experiment", capture)
        with pytest.raises(_Captured) as caught:
            experiments.run_rounds(plan, progress=False)
    kwargs = caught.value.args[0]
    assert kwargs.get("selection_scorer") is not None, "run_rounds lends run_experiment no selection_scorer"
    return kwargs["selection_scorer"]


def _rows(seed: int = 0, n_per_class: int = 10, units: int = 3) -> pd.DataFrame:
    """One rung's unit-level scored rows on invented people, the cases scoring a little higher."""
    rng = np.random.default_rng(seed)
    records = []
    for cls in pr.CLASSES:
        for i in range(n_per_class):
            pid = f"sc-{cls}-{i:02d}"
            for u in range(units):
                start = pd.Timestamp("2031-02-03") + pd.Timedelta(7 * u, "D")
                records.append({
                    "rung": "boost", "analysis": "unmatched", "fold": 0, "participant_id": pid,
                    "session_id": "ses-1", "occasion_id": pd.NA, "window_start": start,
                    "window_end": start + pd.Timedelta(7, "D"), "set_id": pd.NA, "role": pd.NA,
                    "representative": True, "label_state": cls, "target": cls, "output": pr.POSITIVE,
                    "output_kind": "probability",
                    "value": float(rng.uniform(0.2, 0.7) + (0.15 if cls == pr.POSITIVE else 0.0)),
                })
    return pd.DataFrame(records, columns=schema.SCORED_ROW_COLUMNS).astype(schema.SCORED_ROW_DTYPES)


def _expected(rows, name, threshold=None) -> float:
    return selection.score(rows, metric=name, level=pr.SELECTION["level"], task_level=pr.TASK["level"],
                           task_kind="binary", positive_class=pr.POSITIVE, aggregation="mean_probability",
                           threshold=threshold)


def _greater(directions, name: str, names: list[str]) -> bool:
    value = directions[name] if isinstance(directions, dict) or hasattr(directions, "keys") else (
        list(directions)[names.index(name)])
    if isinstance(value, str):
        assert value in ("max", "min"), value
        return value == "max"
    return bool(value)


def test_it_scores_every_metric_named_as_analysis_selection_does(lent):
    names = ["auroc", "brier", "log_loss"]
    fn, _ = lent(names)
    rows = _rows()
    got = fn(rows)
    assert set(got) == set(names)
    for name in names:
        assert isinstance(got[name], float)
        assert got[name] == pytest.approx(_expected(rows, name), rel=1e-12, abs=1e-15), name


def test_directions_come_from_the_metric_registry(lent):
    _, directions = lent(NAMES)
    for name in NAMES:
        assert _greater(directions, name, NAMES) is GREATER[name], name


def test_threshold_metrics_are_scored_at_the_threshold_the_fit_passes(lent):
    fn, _ = lent(NAMES)
    rows = _rows(seed=1)
    got = fn(rows, threshold=0.45)
    assert set(got) == set(NAMES)
    for name in NAMES:
        expected = _expected(rows, name, threshold=0.45 if name in THRESHOLD_METRICS else None)
        assert got[name] == pytest.approx(expected, rel=1e-12, abs=1e-15), name


def test_without_a_threshold_no_threshold_metric_is_scored_and_no_other_is_lost(lent):
    """Under a tuned policy no threshold is passed, and a trial records no threshold metric."""
    fn, _ = lent(NAMES)
    rows = _rows(seed=2)
    got = fn(rows)
    for name in THRESHOLD_METRICS:
        assert got.get(name) is None, f"{name} scored per trial with no threshold"
    for name in set(NAMES) - THRESHOLD_METRICS:
        assert got[name] == pytest.approx(_expected(rows, name), rel=1e-12, abs=1e-15), name


def test_an_unknown_metric_is_refused_naming_it(lent):
    with pytest.raises(ValueError, match="nonsense"):
        fn, _ = lent(["auroc", "nonsense"])
        fn(_rows())
