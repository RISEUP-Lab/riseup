"""The recording views' figures: the sleep diary, the per-night measures, the feature series."""

from __future__ import annotations


from riseup.viz import palette
from riseup.viz.render import mpl
from riseup.viz.views import features
from riseup.viz.views import recording
from riseup.viz.views import sleep

from . import _fixtures as fx


def _texts(fig) -> list[str]:
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
        out += [ax.get_title(loc="left"), ax.get_title(loc="right"), ax.get_ylabel()]
        out += [t.get_text() for t in ax.get_yticklabels()]
    for legend in fig.legends:
        out += [t.get_text() for t in legend.get_texts()]
    return out


def _rec(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    return root, recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def test_the_diary_names_a_flagged_night_and_the_gap(tmp_path):
    _, rec = _rec(tmp_path)
    intervals = rec.intervals.copy()
    intervals["night_qc_pass"] = [True, False]
    intervals["night_qc_flags"] = ["", "TSO_TOO_SHORT"]
    rec = recording.Recording(**{**rec.__dict__, "intervals": intervals})
    view = sleep.sleep_view(rec, bounds={"min_tso_duration_min": 180.0})
    texts = _texts(mpl.sleep_diary_figure(view))
    assert "sleep window under 3 h" in texts
    # The gap in the actigram's own words and count: days, not nights.
    assert "66 days: no device issued" in texts
    assert "no sleep window detected" in texts
    # A recorded day whose night was not recorded is not "no sleep detected".
    assert sleep.ENDED_WORDS in texts
    assert "Night flagged by the checks" in texts


def test_the_measures_figure_draws_one_panel_per_measure(tmp_path):
    _, rec = _rec(tmp_path)
    view = sleep.sleep_view(rec, bounds=None)
    series = [sleep.measure_series(view, k) for k in view.measures]
    fig = mpl.sleep_measures_figure(view, series)
    assert len(fig.axes) == len(series)
    assert "Total sleep time (h)" in _texts(fig)


def test_the_feature_figure_carries_the_slug_and_the_rhythm_lane(tmp_path):
    root, rec = _rec(tmp_path)
    fx.write_feature_sets(root)
    view = features.feature_windows(features.read_person_windows(root, fx.RECORDING_ID, fx.FEATURE_SLUG))
    fig = mpl.feature_figure(view, features.panels(view, ["mean", "IS"]), labels=rec.labels,
                             label_states=rec.label_states)
    texts = _texts(fig)
    assert any(t.startswith(fx.FEATURE_SLUG) for t in texts)
    assert "Circadian features" in texts
    assert palette.WINDOW_QC_REASON["INSUFFICIENT_VALID_DAYS"].label in texts
    assert "Clock change inside the window" in texts


def test_a_set_that_never_asked_draws_no_rhythm_lane(tmp_path):
    root, rec = _rec(tmp_path)
    fx.write_feature_sets(root)
    view = features.feature_windows(
        features.read_person_windows(root, fx.RECORDING_ID, fx.NOT_APPLICABLE_SLUG)
    )
    texts = _texts(mpl.feature_figure(view, features.panels(view, ["mean"])))
    assert "Circadian features" not in texts
    assert palette.WINDOW_QC_REASON["CIRCADIAN_NOT_APPLICABLE"].label not in texts


def test_the_cohort_distribution_names_each_group_its_size_and_median():
    import numpy as np

    from riseup.viz.views import cohort_summary

    d = cohort_summary.Distribution(
        "recorded_days", "Recorded days", "arm",
        [("a", np.array([1, 2, 3, 4, 9])), ("b", np.array([1, 2])), ("Missing", np.array([3]))],
        8, True)
    fig = mpl.cohort_distribution(d)
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert ticks == ["a\nn = 5\nmedian 3 (IQR 2–4)", "b\nn = 2\nmedian 1.5 (IQR 1.2–1.8)",
                     "Missing\nn = 1\nmedian 3"]
    # Only the group of five is a box: matplotlib draws one median line per box.
    medians = [line for line in fig.axes[0].get_lines() if line.get_color() == palette.INK]
    assert len(medians) == 1
    assert "a sample of the cohort" in fig.axes[0].get_title(loc="left")
