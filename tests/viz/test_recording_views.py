"""``views.recording`` and ``views.signals``, on the awkward fixture recording."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.viz.views import recording
from riseup.viz.views import signals

from . import _fixtures as fx


@pytest.fixture
def root(tmp_path) -> pathlib.Path:
    return fx.write_recording_root(tmp_path / "rec")


@pytest.fixture
def rec(root) -> recording.Recording:
    return recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


# --- loading ---------------------------------------------------------------------


def test_a_recording_carries_only_this_person_and_their_populated_channels(rec):
    assert set(rec.epochs["participant_id"]) == {fx.RECORDING_ID}
    assert rec.channels == ("hr_avg", "temp_avg")  # enmo exists and is all-null
    assert rec.deployment_regime == "episodic"
    assert {t for t, _ in rec.files} == {"epochs", "intervals", "daily"}


def test_labels_come_back_as_runs_with_the_cohort_vocabulary(rec):
    assert list(rec.labels["state"]) == ["stabil", "episode"]
    assert rec.labels["start"].iloc[0] == pd.Timestamp("2026-03-02")
    assert rec.labels["end"].iloc[1] == pd.Timestamp("2026-05-11")
    assert rec.label_states == ("episode", "stabil")
    assert rec.labels_problem is None
    assert recording.labels_note(rec) is None


def test_a_root_with_no_participants_file_still_loads(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    (root / "participants.parquet").unlink()
    rec = recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    assert rec.labels.empty
    assert rec.labels_problem is None  # no file is no labels, not a problem


def test_a_participants_file_its_check_refuses_gives_no_labels_and_says_why(tmp_path):
    """Spans with no state: the participants check refuses the label layout.

    The recording still loads -- one malformed supplied file must not cost the
    reader every participant's recording -- and says why no label is drawn.
    """
    root = fx.write_recording_root(tmp_path / "rec")
    supplied = pd.read_parquet(root / "participants.parquet")
    supplied.drop(columns=["label_state"]).to_parquet(root / "participants.parquet", index=False)

    rec = recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)

    assert rec.labels.empty and rec.label_states == ()
    assert rec.labels_problem.startswith("the participants file cannot be used:")
    assert "label_state" in rec.labels_problem
    # The page says it where the labels would be.
    assert recording.labels_note(rec) == f"Labels are not shown: {rec.labels_problem}."


def test_labels_that_cannot_be_placed_are_reported_not_shown_as_no_labels(tmp_path):
    """A mistyped century makes the timeline longer than the guard, which refuses it."""
    root = fx.write_recording_root(tmp_path / "rec")
    supplied = pd.read_parquet(root / "participants.parquet")
    labelled = (supplied["participant_id"] == fx.RECORDING_ID) & supplied["label_state"].notna()
    supplied.loc[supplied.index[labelled][0], "label_start"] = pd.Timestamp("1980-01-01")
    supplied.to_parquet(root / "participants.parquet", index=False)

    rec = recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)

    assert rec.labels.empty
    assert rec.labels_problem.startswith("this person's labels could not be placed")
    assert "max_timeline_days" in rec.labels_problem


def test_no_file_is_recorded_for_a_sharded_table_that_holds_nothing_of_this_person(tmp_path):
    """A figure's sidecar fingerprints the files read, and a read of no rows opened none.

    A person with no nights is in no shard of `intervals`, so the read opens no
    shard of it; naming shard 0 would put a file holding nothing of theirs into
    the provenance of their figure.
    """
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "root", with_store=False)
    ids = fx.participant_ids(4)
    tables = fx.make_tables(ids)
    nightless = ids[-1]
    tables["intervals"] = tables["intervals"][tables["intervals"]["participant_id"] != nightless]
    canonical.write_canonical_tables(tables, root, persons_per_shard=2)
    assert nightless not in set(canonical.cohort_participants(root, "intervals")["participant_id"])

    rec = recording.load_recording(root, nightless, epoch_length_s=60)
    recorded = dict(rec.files)

    assert rec.intervals.empty
    assert "intervals" not in recorded, recorded
    assert {"epochs", "daily"} <= set(recorded)


def test_a_stale_store_is_refused_with_the_reason(tmp_path):
    root = fx.write_root(tmp_path / "nk", stale=True)
    with pytest.raises(recording.StoreNotReadable, match="being rebuilt"):
        recording.list_participants(root, epoch_length_s=60)


def test_a_missing_resolution_is_refused(root):
    with pytest.raises(recording.StoreNotReadable, match="does not exist"):
        recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=60)


def test_listing_participants_reads_no_epoch_rows(root, monkeypatch):
    from riseup.preprocessing.io import canonical

    def refuse(*args, **kwargs):
        raise AssertionError("listing must not read the epoch table")

    monkeypatch.setattr(canonical, "read_canonical_tables", refuse)
    assert fx.RECORDING_ID in recording.list_participants(root, epoch_length_s=3600)


# --- whom Recording opens on -------------------------------------------------------


def test_recording_opens_on_the_first_person_in_order_with_a_valid_day():
    asked = []

    def has_valid_day(pid):
        asked.append(pid)
        return pid in {"c", "e"}

    assert recording.opening_participant(("a", "b", "c", "d", "e"), has_valid_day) == "c"
    assert asked == ["a", "b", "c"]  # in the picker's order, and no further than the first match


def test_with_nobody_valid_or_no_evidence_it_opens_on_the_first_person():
    assert recording.opening_participant(("a", "b"), lambda pid: False) == "a"
    assert recording.opening_participant(("a", "b"), None) == "a"
    assert recording.opening_participant((), lambda pid: True) is None


def _store_whose_first_people_have_no_valid_day(directory, n_invalid, *, n_people=6, persons_per_shard=2):
    from riseup.preprocessing.io import canonical

    root = fx.write_root(directory, n_participants=n_people, with_store=False)
    ids = fx.participant_ids(n_people)
    tables = fx.make_tables(ids)
    tables["daily"].loc[tables["daily"]["participant_id"].isin(ids[:n_invalid]), "is_valid_day"] = False
    canonical.write_canonical_tables(tables, root, persons_per_shard=persons_per_shard)
    return root, ids


def test_the_lookup_reads_daily_a_batch_at_a_time_and_stops_at_the_first_match(tmp_path, monkeypatch):
    from riseup.preprocessing.io import canonical

    root, ids = _store_whose_first_people_have_no_valid_day(tmp_path / "root", n_invalid=3)
    reads = []
    real = canonical.read_canonical_tables

    def counted(*args, **kwargs):
        reads.append((tuple(kwargs["tables"]), tuple(kwargs["participant_ids"]), tuple(kwargs["columns"])))
        return real(*args, **kwargs)

    monkeypatch.setattr(canonical, "read_canonical_tables", counted)
    lookup = recording.valid_day_lookup(root, tuple(ids), batch=2)

    assert recording.opening_participant(tuple(ids), lookup) == ids[3]
    # Two reads of two people each, of daily's validity column only; the last two people are never read.
    assert reads == [(("daily",), tuple(ids[0:2]), ("is_valid_day",)),
                     (("daily",), tuple(ids[2:4]), ("is_valid_day",))]
    assert lookup(ids[0]) is False and len(reads) == 2  # answered from what was read


def test_a_person_daily_holds_no_row_of_has_no_valid_day(tmp_path):
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "root", with_store=False)
    ids = fx.participant_ids(3)
    tables = fx.make_tables(ids)
    tables["daily"] = tables["daily"][tables["daily"]["participant_id"] != ids[0]]
    canonical.write_canonical_tables(tables, root, persons_per_shard=1)

    lookup = recording.valid_day_lookup(root, tuple(ids))
    assert lookup(ids[0]) is False
    assert recording.opening_participant(tuple(ids), lookup) == ids[1]


def test_without_a_finished_daily_table_there_is_no_evidence_and_nothing_is_read(tmp_path, monkeypatch):
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "root", with_store=False)
    ids = fx.participant_ids(3)
    tables = fx.make_tables(ids)
    del tables["daily"]
    canonical.write_canonical_tables(tables, root)
    stale = fx.write_root(tmp_path / "stale", stale=True)

    def refuse(*args, **kwargs):
        raise AssertionError("no finished daily table, so nothing to read")

    monkeypatch.setattr(canonical, "read_canonical_tables", refuse)
    assert recording.valid_day_lookup(root, tuple(ids)) is None
    assert recording.valid_day_lookup(stale, tuple(fx.participant_ids(6))) is None


def test_temperature_is_labelled_with_its_source_not_a_body_site():
    label = recording.channel_label("temp_avg", ["icl_AX6"])
    assert "icl_AX6" in label
    assert "skin" not in label.lower() and "device" not in label.lower()


# --- the signal window -------------------------------------------------------------


def _window(rec, start="2026-03-02", n_days=3, channels=("hr_avg",)):
    return signals.signal_window(rec, list(channels), start=pd.Timestamp(start), n_days=n_days)


def test_the_window_is_the_full_epoch_grid(rec):
    w = _window(rec)
    assert len(w.grid) == 3 * 24
    assert w.grid[0] == pd.Timestamp("2026-03-02") and w.end == pd.Timestamp("2026-03-05")


def test_missing_epochs_are_nan_so_the_line_breaks(rec):
    values = _window(rec).panels[0].values
    assert values.loc["2026-03-02 00:00":"2026-03-02 13:00"].isna().all()  # before the start
    assert values.loc["2026-03-04 10:00":"2026-03-04 11:00"].isna().all()  # the hole
    assert values.loc["2026-03-04 12:00"] == values.loc["2026-03-04 12:00"]  # back again


def test_wear_keeps_four_things_apart(rec):
    wear = _window(rec).wear
    assert wear.loc["2026-03-02 10:00"] == signals.NO_EPOCH
    assert wear.loc["2026-03-02 15:00"] == signals.WORN
    assert wear.loc["2026-03-03 07:00"] == signals.NOT_WORN
    assert wear.loc["2026-03-03 13:00"] == signals.WEAR_UNKNOWN
    assert wear.loc["2026-03-04 10:00"] == signals.NO_EPOCH


def test_overlays_are_cut_to_the_window(rec):
    w = _window(rec)
    assert len(w.sleep_episodes) == 2
    assert list(w.labels["state"]) == ["stabil", "episode"]
    assert w.labels["end"].iloc[0] == pd.Timestamp("2026-03-04")  # inclusive end + 1 day
    assert list(w.valid_days["is_valid_day"]) == [True, False, True]
    later = _window(rec, start="2026-05-10", n_days=1)
    assert later.sleep_episodes.empty and later.valid_days.empty


@pytest.mark.parametrize(
    "channels, n_days, match",
    [
        ((), 3, "at least one"),
        (("hr_avg", "temp_avg", "hr_avg", "x", "y"), 3, "has no values"),
        (("enmo",), 3, "has no values"),
        (("hr_avg",), 5, "n_days"),
    ],
)
def test_bad_requests_are_refused(rec, channels, n_days, match):
    with pytest.raises(ValueError, match=match):
        _window(rec, channels=channels, n_days=n_days)


def test_no_more_than_four_panels(rec):
    with pytest.raises(ValueError, match="At most"):
        signals.signal_window(rec, ["a", "b", "c", "d", "e"], start=rec.first_date, n_days=1)


# --- sessions and overlays ------------------------------------------------------------


def test_session_spans_run_from_the_first_epoch_to_the_end_of_the_last(rec):
    spans = recording.session_spans(rec)
    assert list(spans["session_id"]) == ["ses-01", "ses-02"]
    assert spans["start"].iloc[0] == pd.Timestamp("2026-03-02 14:00")
    assert spans["end"].iloc[0] == pd.Timestamp("2026-03-05 00:00")  # last epoch + one hour
    assert recording.named_sessions(rec) == ("ses-01", "ses-02")
    words = recording.session_choice_words(rec)
    assert list(words) == ["ses-01", "ses-02"]
    assert words["ses-01"] == "ses-01 · 2026-03-02 to 2026-03-04"  # the calendar days of its first and last epochs


def test_a_window_can_be_confined_to_one_session(rec):
    assert signals.window_starts(rec) == (pd.Timestamp("2026-03-02"), pd.Timestamp("2026-05-11"))
    assert signals.window_starts(rec, "ses-02") == (
        pd.Timestamp("2026-05-10"), pd.Timestamp("2026-05-11")
    )
    with pytest.raises(ValueError, match="no session"):
        signals.window_starts(rec, "ses-99")


def test_the_window_carries_the_sessions_it_overlaps(rec):
    w = _window(rec, start="2026-03-03")
    assert list(w.sessions["session_id"]) == ["ses-01"]
    assert w.session_boundaries == (pd.Timestamp("2026-03-05"),)  # ses-01 ends
    assert _window(rec).session_boundaries == ()  # the recording's start is not a boundary
    assert _window(rec, start="2026-05-10", n_days=1).sessions["session_id"].tolist() == ["ses-02"]


def test_a_single_session_recording_marks_no_sessions(rec):
    one = dataclasses.replace(rec, epochs=rec.epochs.assign(session_id=pd.NA))
    assert recording.named_sessions(one) == ()
    assert _window(one).sessions.empty


def test_only_the_overlays_the_recording_can_fill_are_offered(rec, root):
    # The fixture has sleep episodes, labels and daily rows, and no stager.
    assert signals.available_overlays(rec) == (
        signals.OVERLAY_SLEEP, signals.OVERLAY_LABELS, signals.OVERLAY_VALID_DAYS
    )
    (root / "participants.parquet").unlink()
    unlabelled = recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    assert signals.OVERLAY_LABELS not in signals.available_overlays(unlabelled)


def test_an_overlay_empty_in_this_window_is_named(rec):
    later = _window(rec, start="2026-05-10", n_days=1)
    assert signals.overlays_absent_from(later, signals.available_overlays(rec)) == (
        signals.OVERLAY_SLEEP, signals.OVERLAY_VALID_DAYS
    )
    assert signals.overlays_absent_from(later, [signals.OVERLAY_LABELS]) == ()


# --- the actigram -------------------------------------------------------------------

from riseup.viz.views import actigram  # noqa: E402
from riseup.viz.views import coverage  # noqa: E402


def _days(gram):
    return {r.date: r for r in gram.day_rows}


def test_every_recorded_day_is_one_row_of_a_full_day(rec):
    gram = actigram.actigram(rec, "hr_avg")
    assert [r.date.strftime("%m-%d") for r in gram.day_rows] == ["03-02", "03-03", "03-04", "05-10", "05-11"]
    assert all(len(r.values) == 24 and len(r.wear) == 24 for r in gram.day_rows)


def test_padding_is_marked_where_there_is_no_epoch(rec):
    days = _days(actigram.actigram(rec, "hr_avg"))
    first = days[pd.Timestamp("2026-03-02")]
    assert (first.wear[:14] == actigram.NO_EPOCH).all() and np.isnan(first.values[:14]).all()
    hole = days[pd.Timestamp("2026-03-04")]
    assert (hole.wear[10:12] == actigram.NO_EPOCH).all()


def test_the_actigram_keeps_the_three_wear_states(rec):
    day = _days(actigram.actigram(rec, "hr_avg"))[pd.Timestamp("2026-03-03")]
    assert (day.wear[6:9] == actigram.NOT_WORN).all()
    assert (day.wear[12:18] == actigram.WEAR_UNKNOWN).all()
    assert day.wear[3] == actigram.WORN


def test_the_wear_codes_are_defined_once_for_every_view():
    """The Signal strip and the actigram grid share one set of codes, in `recording`.

    Two copies agree only until one changes; equal values cannot show a second
    definition, so the sweep looks for an assignment to the names.
    """
    import ast

    import riseup.viz as viz_package

    names = {"WORN", "NOT_WORN", "WEAR_UNKNOWN", "NO_EPOCH"}
    viz_root = pathlib.Path(viz_package.__file__).parent
    defined_in = set()
    for path in viz_root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                found = {n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)}
                if found & names:
                    defined_in.add(path.relative_to(viz_root).as_posix())

    assert defined_in == {"views/recording.py"}
    assert (signals.WORN, signals.NO_EPOCH) == (actigram.WORN, actigram.NO_EPOCH) == (
        recording.WORN, recording.NO_EPOCH)


def test_an_episodic_gap_between_sessions_collapses_to_one_divider(rec):
    gaps = [r for r in actigram.actigram(rec, "hr_avg").rows if isinstance(r, actigram.GapRow)]
    assert len(gaps) == 1
    assert (gaps[0].kind, gaps[0].n_days, gaps[0].collapsed) == (actigram.GAP_NO_DEVICE, 66, True)


def test_a_continuous_root_keeps_a_short_gap_as_empty_rows_and_collapses_a_long_one(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    rec = recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    continuous = dataclasses.replace(rec, deployment_regime="continuous")
    gap = [r for r in actigram.actigram(continuous, "hr_avg").rows if isinstance(r, actigram.GapRow)][0]
    assert gap.kind == actigram.GAP_NO_DATA and gap.collapsed  # 66 > 30
    undeclared = dataclasses.replace(rec, deployment_regime=None)
    gap = [r for r in actigram.actigram(undeclared, "hr_avg").rows if isinstance(r, actigram.GapRow)][0]
    assert gap.kind == actigram.GAP_UNDECLARED


def test_labels_validity_and_sleep_land_on_their_days(rec):
    gram = actigram.actigram(rec, "hr_avg")
    days = _days(gram)
    assert days[pd.Timestamp("2026-03-02")].label_state == "stabil"
    assert days[pd.Timestamp("2026-05-10")].label_state == "episode"
    assert days[pd.Timestamp("2026-03-03")].is_valid_day is False
    assert days[pd.Timestamp("2026-05-10")].is_valid_day is None  # no daily row
    # Two nights from 23:00 to 06:00, each split at midnight into two marks.
    assert len(gram.sleep) == 4
    assert gram.sleep[0].start == pytest.approx(23 / 24) and gram.sleep[0].stop == 1.0


def test_the_scale_is_recorded_and_fixed_scales_follow_the_resolution(rec):
    gram = actigram.actigram(rec, "hr_avg")
    assert gram.scale.kind == actigram.SCALE_PERCENTILE_KIND and gram.scale.vmax > gram.scale.vmin
    fixed = actigram.actigram(rec, "hr_avg", scale=actigram.SCALE_FIXED_KIND)
    assert (fixed.scale.vmin, fixed.scale.vmax) == actigram.FIXED_SCALES["hr_avg"]
    assert actigram.fixed_scale("steps", 3600) == (0.0, 150.0 * 60)  # per minute x 60
    assert actigram.fixed_scale("steps", 60) == (0.0, 150.0)


def test_a_channel_with_no_values_is_refused(rec):
    with pytest.raises(ValueError, match="no values"):
        actigram.actigram(rec, "enmo")


# --- the coverage timeline -----------------------------------------------------------


def test_coverage_draws_no_blocks_until_a_budget_is_chosen(rec):
    cov = coverage.coverage(rec, max_gap_days=None)
    assert cov.blocks is None
    assert list(cov.sessions["session_id"]) == ["ses-01", "ses-02"]
    shares = dict(zip(cov.days["date"].dt.strftime("%m-%d"), cov.days["share"]))
    assert shares["03-02"] == pytest.approx(10 / 24)  # the partial first day
    assert shares["03-04"] == pytest.approx(22 / 24)  # the two-hour hole
    assert shares["05-10"] == 1.0


def test_coverage_blocks_follow_the_budget_and_the_sessions(rec):
    blocks = coverage.coverage(rec, max_gap_days=7).blocks
    assert len(blocks) == 2  # the session boundary breaks, whatever the budget
    assert coverage.coverage(rec, max_gap_days=0).blocks["n_days"].sum() == 5


def test_coverage_needs_the_budget_stated():
    with pytest.raises(TypeError):
        coverage.coverage(None)  # max_gap_days is a required keyword


@pytest.mark.parametrize(
    "regime, same_session, n_missing, kind, collapsed",
    [
        ("continuous", True, 5, actigram.GAP_NO_DATA, False),  # a hole may be the signal
        ("continuous", True, 31, actigram.GAP_NO_DATA, True),  # past the collapse limit
        ("episodic", True, 5, actigram.GAP_NO_DATA, False),  # a hole inside one deployment
        ("episodic", False, 1, actigram.GAP_NO_DEVICE, True),  # between deployments, always
        (None, False, 5, actigram.GAP_UNDECLARED, False),
    ],
)
def test_gap_kind_and_collapse(regime, same_session, n_missing, kind, collapsed):
    previous = pd.Series({"last_date": pd.Timestamp("2026-01-01"), "session_id": "s1"})
    block = pd.Series({"first_date": pd.Timestamp("2026-02-01"),
                       "session_id": "s1" if same_session else "s2"})
    gap = actigram._gap(previous, block, n_missing, regime)
    assert (gap.kind, gap.collapsed) == (kind, collapsed)
    assert gap.first_date == pd.Timestamp("2026-01-02")
