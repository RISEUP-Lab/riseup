"""The folded time axis: the actigram's gap rule, applied to a figure drawn over time.

Held on the stranger recording as an E4 study holds it (two sessions 66 days
apart on an episodic root) and as All of Us holds one (no session, a
continuous root), where a month-long hole folds and a ten-day one does not.
"""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pandas as pd
import pytest
from matplotlib import dates as mdates

from riseup.viz.render import mpl
from riseup.viz.views import actigram
from riseup.viz.views import features
from riseup.viz.views import recording
from riseup.viz.views import sleep as sleep_view
from tests.viz import _fixtures as fx

DAY = pd.Timedelta(days=1)


@pytest.fixture
def root(tmp_path) -> pathlib.Path:
    return fx.write_recording_root(tmp_path / "rec", declare_regime=True)


@pytest.fixture
def rec(root) -> recording.Recording:
    return recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def _continuous(rec: recording.Recording, *, shift_days: int = 0,
                regime: str | None = "continuous") -> recording.Recording:
    """No session, as All of Us; the second stretch moved ``shift_days`` earlier."""
    epochs = rec.epochs.copy()
    late = epochs["timestamp"] >= pd.Timestamp("2026-04-01")
    epochs.loc[late, "timestamp"] = epochs.loc[late, "timestamp"] - shift_days * DAY
    epochs["session_id"] = pd.array([pd.NA] * len(epochs), dtype=rec.epochs["session_id"].dtype)
    return dataclasses.replace(rec, epochs=epochs, deployment_regime=regime)


def test_a_gap_between_sessions_on_an_episodic_root_folds_and_is_named(rec):
    assert rec.deployment_regime == "episodic"
    axis = actigram.folded_axis(rec)
    [fold] = axis.folds
    assert (fold.gap.first_date, fold.gap.n_days) == (pd.Timestamp("2026-03-05"), 66)
    assert fold.gap.kind == actigram.GAP_NO_DEVICE
    # The stretches keep a day per day; the fold takes one day (8 % of 5 days is less).
    first, second = axis.stretches
    assert (first.x1 - first.x0, second.x1 - second.x0) == (3.0, 2.0)
    assert fold.x1 - fold.x0 == 1.0
    assert axis.x([pd.Timestamp("2026-05-10")])[0] == pytest.approx(4.0)


def test_a_month_long_hole_in_a_continuous_record_folds_a_short_one_does_not(rec):
    [fold] = actigram.folded_axis(_continuous(rec)).folds
    assert fold.gap.kind == actigram.GAP_NO_DATA and fold.gap.n_days == 66
    # Ten empty days are under the actigram's 30: they keep their true width.
    short = actigram.folded_axis(_continuous(rec, shift_days=56))
    assert short.folds == ()
    assert short.x([pd.Timestamp("2026-03-15")])[0] == pytest.approx(13.0)


def test_an_undeclared_root_follows_the_continuous_rule(rec):
    [fold] = actigram.folded_axis(_continuous(rec, regime=None)).folds
    assert fold.gap.kind == actigram.GAP_UNDECLARED


def test_the_mapping_never_runs_backwards(rec):
    axis = actigram.folded_axis(rec)
    times = pd.date_range("2026-02-25", "2026-05-20", freq="6h")
    x = axis.x(times)
    assert np.all(np.diff(x) > 0)
    assert np.isnan(axis.x([pd.NaT])[0])


def test_both_figures_fold_the_gap_and_name_it(root, rec):
    axis = actigram.folded_axis(rec)
    view = sleep_view.sleep_view(rec, bounds=None)
    series = [sleep_view.measure_series(view, k) for k in view.measures]
    folded = mpl.sleep_measures_figure(view, series, axis=axis)
    assert "66 days:\nno device issued" in [t.get_text() for t in folded.axes[0].texts]
    # Nothing folds without an axis: the calendar, as before.
    plain = mpl.sleep_measures_figure(view, series)
    assert isinstance(plain.axes[-1].xaxis.get_major_formatter(), mdates.ConciseDateFormatter)

    fx.write_feature_sets(root)
    windows = features.feature_windows(
        features.read_person_windows(root, fx.RECORDING_ID, fx.FEATURE_SLUG))
    fig = mpl.feature_figure(windows, features.panels(windows, ["mean"]), labels=rec.labels,
                             label_states=rec.label_states, axis=axis)
    assert "66 days:\nno device issued" in [t.get_text() for t in fig.axes[0].texts]
    ticks = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
    assert ticks[0].endswith("2026"), "the first date shown says its year"


def test_an_axis_with_nothing_to_fold_draws_the_calendar(rec):
    one = recording.only_session(rec, "ses-01")
    axis = actigram.folded_axis(one)
    assert axis.folds == ()
    view = sleep_view.sleep_view(one, bounds=None)
    series = [sleep_view.measure_series(view, k) for k in view.measures]
    fig = mpl.sleep_measures_figure(view, series, axis=axis)
    assert isinstance(fig.axes[-1].xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
