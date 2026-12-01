"""``views.compare`` and ``recording.only_session``, and the comparison figures."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.viz.render import mpl
from riseup.viz.views import actigram
from riseup.viz.views import compare
from riseup.viz.views import coverage
from riseup.viz.views import recording
from riseup.viz.views import signals

from . import _fixtures as fx


@pytest.fixture
def rec(tmp_path) -> recording.Recording:
    root = fx.write_recording_root(tmp_path / "rec")
    return recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def test_a_session_keeps_only_its_own_epochs_nights_and_days(rec):
    second = recording.only_session(rec, "ses-02")
    assert set(second.epochs["session_id"]) == {"ses-02"}
    assert second.first_date == pd.Timestamp("2026-05-10")
    assert (pd.to_datetime(second.daily["date"]) >= pd.Timestamp("2026-05-10")).all()
    assert second.intervals.empty  # both fixture nights are in ses-01
    with pytest.raises(ValueError, match="no session"):
        recording.only_session(rec, "ses-99")


def test_slots_must_be_two_to_four_and_never_overlap():
    a, b = compare.Slot("P1", "v1"), compare.Slot("P1", "v2")
    compare.check_slots([a, b])  # one person's two sessions is a comparison
    with pytest.raises(ValueError, match="at least two"):
        compare.check_slots([a])
    with pytest.raises(ValueError, match="twice"):
        compare.check_slots([a, compare.Slot("P1", "v1")])
    # The whole recording holds every session, so it overlaps each of them.
    with pytest.raises(ValueError, match="P1 · v2 is in the comparison twice: P1's whole"):
        compare.check_slots([compare.Slot("P1"), b])
    with pytest.raises(ValueError, match="at most 4"):
        compare.check_slots([compare.Slot(f"P{i}") for i in range(5)])


def test_a_slot_is_offered_only_what_no_other_slot_shows():
    sessions = ("v1", "v2", "v3")
    # A person with two or more sessions is always shown one of them, never whole.
    assert compare.session_options("P1", sessions, []) == ("v1", "v2", "v3")
    assert compare.session_options("P1", sessions, [compare.Slot("P1", "v2")]) == ("v1", "v3")
    assert compare.session_options("P1", sessions, [compare.Slot("P1")]) == ()
    # One session, or none (All of Us), is the whole recording: nothing to choose.
    assert compare.session_options("P2", ("v1",), []) == (None,)
    assert compare.session_options("P2", (), [compare.Slot("P2")]) == ()

    others = [compare.Slot("P1", "v1"), compare.Slot("P2")]
    offered = compare.people_options(["P1", "P2", "P3"], {"P1": sessions, "P2": ()}, others)
    assert offered == ("P1", "P3")  # P1 still has v2 and v3; P2 is shown whole
    full = [compare.Slot("P1", s) for s in sessions]
    assert compare.people_options(["P1", "P3"], {"P1": sessions}, full) == ("P3",)


def test_a_slot_that_overlaps_an_earlier_one_moves_and_the_first_never_does():
    sessions_of = {"P1": ("v1", "v2", "v3"), "P2": ()}
    resolve = compare.resolve_slots
    S = compare.Slot
    assert resolve([S("P1", "v1"), S("P2")], sessions_of, ["P1", "P2"]) == [S("P1", "v1"), S("P2")]
    # The same person whole beside one of their sessions: the later slot takes a free session...
    assert resolve([S("P1", "v1"), S("P1")], sessions_of, ["P1", "P2"]) == [S("P1", "v1"), S("P1", "v2")]
    # ...one no later slot holds either, so an untouched slot stays where it is.
    assert resolve([S("P1", "v1"), S("P1"), S("P1", "v2")], sessions_of, ["P1"]) == [
        S("P1", "v1"), S("P1", "v3"), S("P1", "v2")]
    # A person with nothing free gives way to somebody in no slot.
    assert resolve([S("P2"), S("P2")], sessions_of, ["P2", "P3", "P4"]) == [S("P2"), S("P3")]
    # A session the person does not have, or none, means their first session nobody else
    # names, or their whole recording when they have fewer than two.
    assert resolve([S("P2", "v9"), S("P1", "v9")], sessions_of, ["P1", "P2"]) == [S("P2"), S("P1", "v1")]
    assert resolve([S("P1"), S("P1", "v1")], sessions_of, ["P1"]) == [S("P1", "v2"), S("P1", "v1")]
    # The Cohort tab's Compare names no session: each person opens on their first.
    assert resolve([S("P1"), S("P2")], sessions_of, ["P1", "P2"]) == [S("P1", "v1"), S("P2")]
    # A typed id is kept, and nowhere to go is left for check_slots to refuse.
    kept = resolve([S("P2"), S("P2")], sessions_of, ["P2", "P3"], keep_people=True)
    assert kept == [S("P2"), S("P2")]
    with pytest.raises(ValueError, match="twice"):
        compare.check_slots(kept)


def test_only_shared_channels_are_offered_and_who_lacks_one_is_named(rec):
    other = dataclasses.replace(rec, participant_id="NK-02", channels=("hr_avg",))
    shared = compare.shared_channels([rec, other])
    assert shared.channels == ("hr_avg",)
    assert shared.missing == {"temp_avg": ("NK-02",)}
    assert "NK-02 has no values for it" in shared.note()


def test_the_value_range_is_the_extent_of_what_is_on_screen(rec):
    first = signals.signal_window(rec, ["hr_avg"], start=pd.Timestamp("2026-03-02"), n_days=3)
    second = signals.signal_window(rec, ["hr_avg"], start=pd.Timestamp("2026-05-10"), n_days=3)
    lo, hi = compare.value_limits([first, second])["hr_avg"]
    both = np.concatenate([first.panels[0].values.dropna(), second.panels[0].values.dropna()])
    assert lo < both.min() and hi > both.max()  # nothing clipped
    assert hi - lo < (both.max() - both.min()) * 1.2


def test_different_devices_are_said(rec):
    assert compare.devices_differ([rec, rec]) is None
    other = dataclasses.replace(rec, sources=("vendor_b",))
    assert "different devices" in compare.devices_differ([rec, other])


def test_the_actigram_note_names_the_fixed_scale():
    note = compare.actigram_note("enmo", 60)
    assert "0–0.3 g" in note and "same fixed one for everyone" in note


def test_comparison_figures_draw_one_subfigure_per_slot(rec):
    sessions = [recording.only_session(rec, s) for s in ("ses-01", "ses-02")]
    windows = [signals.signal_window(r, ["hr_avg"], start=r.first_date, n_days=1) for r in sessions]
    fig = mpl.compare_signal_figure(windows, ["NK-01 · ses-01", "NK-01 · ses-02"],
                                    ylims=compare.value_limits(windows))
    assert len(fig.subfigs) == 2
    limits = {ax.get_ylim() for sub in fig.subfigs for ax in sub.axes[:1]}
    assert len(limits) == 1  # one value axis for the channel, across slots
    titles = [sub._suptitle.get_text() for sub in fig.subfigs]
    assert titles == ["NK-01 · ses-01", "NK-01 · ses-02"]

    side = mpl.compare_signal_figure(windows, ["a", "b"], ylims=compare.value_limits(windows),
                                     per_row=compare.LAYOUTS[compare.LAYOUT_SIDE_BY_SIDE])
    assert len(side.subfigs) == 2 and side.get_size_inches()[1] < fig.get_size_inches()[1]

    grams = [actigram.actigram(r, "hr_avg", scale=actigram.SCALE_FIXED_KIND) for r in sessions * 2]
    fig = mpl.compare_actigram_figure(grams[:3], ["a", "b", "c"])
    assert [bool(sub.axes) for sub in fig.subfigs] == [True, True, True]  # one above the other
    fig = mpl.compare_actigram_figure(grams[:3], ["a", "b", "c"], per_row=2)
    # Two per row: three slots fill a 2 x 2 grid with one cell left empty.
    assert [bool(sub.axes) for sub in fig.subfigs] == [True, True, True, False]

    covs = [coverage.coverage(r, max_gap_days=None) for r in sessions]
    assert len(mpl.compare_coverage_figure(covs, ["a", "b"]).subfigs) == 2


def test_a_figure_of_one_session_says_which_in_its_title(rec):
    from riseup.viz.views import sleep

    first = recording.only_session(rec, "ses-01")
    title = compare.Slot(rec.participant_id, "ses-01").label()
    assert title == "NK-01 · ses-01"
    view = sleep.sleep_view(first, bounds={})
    assert mpl.sleep_diary_figure(view, title=title)._suptitle.get_text() == title
    gram = actigram.actigram(first, "hr_avg", scale=actigram.SCALE_PERCENTILE_KIND)
    assert mpl.actigram_figure(gram, title=title)._suptitle.get_text() == title
    assert mpl.actigram_figure(gram)._suptitle.get_text() == "NK-01"  # all sessions


def test_a_recording_confined_to_dates_keeps_only_those_epochs_nights_and_days(rec):
    first = recording.only_dates(rec, pd.Timestamp("2026-03-03"), 2)
    assert first.first_date == pd.Timestamp("2026-03-03")
    assert first.last_date == pd.Timestamp("2026-03-04")
    nights = pd.to_datetime(first.intervals["night_date"])
    assert ((nights >= pd.Timestamp("2026-03-03")) & (nights <= pd.Timestamp("2026-03-04"))).all()
    days = pd.to_datetime(first.daily["date"])
    assert days.between(pd.Timestamp("2026-03-03"), pd.Timestamp("2026-03-04")).all()
    # Days that sit in a hole of the recording are refused, not drawn empty.
    with pytest.raises(ValueError, match="no recording from 2026-04-01 to 2026-04-07"):
        recording.only_dates(rec, pd.Timestamp("2026-04-01"), 7)


def test_only_a_recording_too_long_to_draw_whole_gets_dates(rec):
    assert recording.recorded_days(rec) <= recording.LEGIBLE_DAYS
    assert not recording.needs_dates(rec)  # two sessions months apart are still short
    hours = pd.date_range("2026-01-01", periods=24 * 120, freq="h")
    long = dataclasses.replace(rec, epochs=pd.DataFrame({
        "timestamp": hours, "session_id": pd.array([pd.NA] * len(hours), dtype="string"),
        "source": "x"}))
    assert recording.needs_dates(long)
    assert recording.span_lengths(long) == (14, 28, 56, 84, None)  # a year is longer than it
    assert [recording.span_words(n) for n in (14, 84, 365, None)] == [
        "2 weeks", "12 weeks", "1 year", "Whole recording"]


def test_a_short_stretch_draws_taller_rows_and_a_long_one_never_thinner(rec):
    short = actigram.actigram(recording.only_dates(rec, pd.Timestamp("2026-03-02"), 3), "hr_avg")
    rows = len(mpl._expand_rows(short))
    assert (mpl.actigram_figure_height(short) - 1.8) / rows == pytest.approx(mpl.MAX_ROW_HEIGHT)
    assert mpl._row_height(56, fill=mpl.ROW_FILL, least=mpl.ROW_HEIGHT,
                           most=mpl.MAX_ROW_HEIGHT) == mpl.ROW_HEIGHT


def test_other_sessions_fill_the_free_slots_and_more_than_four_is_said():
    S = compare.Slot
    sessions = ("v1", "v2", "v3", "v4", "v5", "v6")
    assert compare.sessions_to_add("P1", sessions, [S("P1", "v2"), S("P2")]) == ("v1", "v3")
    assert compare.sessions_to_add("P1", sessions[:2], [S("P1", "v1"), S("P1", "v2")]) == ()
    assert compare.sessions_to_add("P1", sessions, [S(f"P{i}") for i in range(4)]) == ()
    assert compare.too_many_sessions_note(4) is None
    assert compare.too_many_sessions_note(5) == (
        "Compare shows up to 4 sessions at once: pick which 4.")


def test_coverage_draws_each_person_once():
    S = compare.Slot
    assert compare.coverage_slots([S("P1", "v1"), S("P1", "v2"), S("P2"), S("P1", "v3")]) == [0, 2]


def test_what_every_slot_offers_and_who_lacks_the_rest():
    shared = compare.shared_items([("tst", "waso", "prv"), ("tst", "waso")], ["a", "b"])
    assert shared.items == ("tst", "waso")
    assert shared.missing == {"prv": ("b",)}
    assert shared.note(str.upper) == "PRV is not offered: b has no values for it."
    assert compare.shared_items([("x",), ("x",)], ["a", "b"]).note(str) is None


def test_sleep_measures_and_features_share_one_range_per_measure(rec):
    from riseup.viz.views import sleep

    first = sleep.sleep_view(rec, bounds={})
    key = first.measures[0]
    series = sleep.measure_series(first, key)
    other = dataclasses.replace(series, values=series.values + 100.0)
    lo, hi = compare.measure_limits([[series], [other]], recomputed=False)[key]
    assert lo < np.nanmin(series.values) and hi > np.nanmax(other.values)
    assert compare.diary_hours([first, dataclasses.replace(first, axis_hours=(-2.0, 30.0))]) == (
        min(first.axis_hours[0], -2.0), max(first.axis_hours[1], 30.0))

    from riseup.viz.views import features

    clock = features.FeaturePanel("acrophase", "Peak time", np.array([3.0, 4.0]), True)
    mean = features.FeaturePanel("mean", "Mean", np.array([60.0, 70.0]), False)
    louder = dataclasses.replace(mean, values=np.array([80.0, np.nan]))
    limits = compare.feature_limits([[clock, mean], [louder]])
    assert set(limits) == {"mean"}  # a clock feature is always the whole day
    assert limits["mean"][0] < 60.0 and limits["mean"][1] > 80.0


def test_sleep_and_feature_comparisons_draw_one_subfigure_per_slot(rec, tmp_path):
    from riseup.viz.views import features
    from riseup.viz.views import sleep

    views = [sleep.sleep_view(rec, bounds={})] * 2
    hours = compare.diary_hours(views)
    fig = mpl.compare_sleep_diary_figure(views, ["a", "b"], hours=hours)
    assert len(fig.subfigs) == 2
    nights = [ax for sub in fig.subfigs for ax in sub.axes
              if ax.get_title(loc="left").startswith("Sleep windows")]
    assert len(nights) == 2 and {ax.get_xlim() for ax in nights} == {hours}
    # A diary with a flagged night and one without draw the same columns, so the clocks line up.
    flagged = dataclasses.replace(views[0], rows=[dataclasses.replace(r, passed=False, words="x")
                                                  if isinstance(r, sleep.NightRow) else r
                                                  for r in views[0].rows])
    fig = mpl.compare_sleep_diary_figure([views[0], flagged], ["a", "b"], hours=hours)
    assert len({len(sub.axes) for sub in fig.subfigs}) == 1
    key = views[0].measures[0]
    series = [[sleep.measure_series(v, key)] for v in views]
    fig = mpl.compare_sleep_measures_figure(
        views, series, ["a", "b"], ylims=compare.measure_limits(series, recomputed=False),
        axes=[None, None], per_row=2)
    assert len(fig.subfigs) == 2
    assert len({sub.axes[0].get_ylim() for sub in fig.subfigs}) == 1

    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "f"))
    view = features.feature_windows(
        features.read_person_windows(root, fx.RECORDING_ID, fx.FEATURE_SLUG))
    panels = [features.panels(view, ["mean"])] * 2
    fig = mpl.compare_feature_figure(
        [view, view], panels, ["a", "b"], ylims=compare.feature_limits(panels),
        axes=[None, None], labels=[None, None], label_states=[(), ()])
    assert len(fig.subfigs) == 2
    assert len({sub.axes[0].get_ylim() for sub in fig.subfigs}) == 1
