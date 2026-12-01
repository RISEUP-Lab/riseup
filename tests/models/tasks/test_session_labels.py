"""Session-mode labellings in the task layer.

A session-mode label file gives one state per recording session; a task attaches
each unit its own session's row by joining ``(participant_id, session_id)``. All
ids are invented: an episodic study of four people, each wearing a device for a
fortnight or two, with a mood rating per deployment.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd
import pytest

from riseup.models.tasks import spec, support, units
from riseup.preprocessing import labeling, schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import splits
from tests.models.data.test_reader import _epochs
from tests.models.tasks._frames import folds, hourly_coverage, split_frame

#: (participant, session, first day, days recorded): two deployments for p1 and p3.
DEPLOYMENTS = [
    ("p1", "dep-11", "2026-01-05", 14),
    ("p1", "dep-12", "2026-03-02", 14),
    ("p2", "dep-21", "2026-01-12", 21),
    ("p3", "dep-31", "2026-02-02", 14),
    ("p3", "dep-32", "2026-04-06", 14),
    ("p4", "dep-41", "2026-02-09", 21),
]

#: A rating per deployment; p3's second deployment was never rated.
RATINGS = [("p1", "dep-11", "low"), ("p1", "dep-12", "high"), ("p2", "dep-21", "low"),
           ("p3", "dep-31", "high"), ("p4", "dep-41", "high")]

ASSIGNMENT = {"p1": 0, "p2": 1, "p3": 0, "p4": 1}

SESSION_SPEC = {
    "task": "trait_supervised",
    "labelling": "mood_by_deployment",
    "labelling_mode": "session",
    "level": "session",
    "classes": {"high": ["high"], "low": ["low"]},
    "positive_class": "high",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": "visits_v1",
}


def _spec(**changes):
    raw = json.loads(json.dumps(SESSION_SPEC))
    raw.update(changes)
    return spec.load(raw)


def _coverage(deployments=DEPLOYMENTS):
    frames = []
    for pid, session, first, n_days in deployments:
        last = pd.Timestamp(first) + pd.Timedelta(n_days, "D")
        frames.append(hourly_coverage({pid: [(first, str(last.date()))]}).assign(session_id=session))
    coverage = pd.concat(frames, ignore_index=True)
    return coverage.astype({"participant_id": schema.ID_DTYPE, "session_id": schema.ID_DTYPE})


def _ratings(rows=RATINGS):
    return pd.DataFrame(rows, columns=list(labeling.LABEL_FILE_SESSION_COLUMNS)).astype(schema.ID_DTYPE)


def _build(s, coverage, rows, assignment=ASSIGNMENT, **kwargs):
    return units.build_units(s, coverage=coverage, label_rows=rows, task_folds=folds(assignment),
                             split_frame=split_frame(assignment), deployment_regime="episodic", **kwargs)


def test_a_session_mode_spec_builds_its_units_on_an_episodic_coverage_table():
    got = _build(_spec(), _coverage(), _ratings())
    units.assert_units(got, matched=False, level="session", task_folds=folds(ASSIGNMENT))
    per_session = got.groupby(["participant_id", "session_id"], observed=True)["target"].agg(["unique", "size"])
    assert {k: list(v) for k, v in per_session["unique"].items()} == {
        ("p1", "dep-11"): ["low"], ("p1", "dep-12"): ["high"], ("p2", "dep-21"): ["low"],
        ("p3", "dep-31"): ["high"], ("p4", "dep-41"): ["high"]}
    # Every whole week of each deployment is a unit: two of a fortnight, three of three weeks.
    assert per_session["size"].to_dict() == {("p1", "dep-11"): 2, ("p1", "dep-12"): 2, ("p2", "dep-21"): 3,
                                             ("p3", "dep-31"): 2, ("p4", "dep-41"): 3}
    assert (got["label_state"] == got["target"]).all()
    counts = units.class_counts(got, level="session").set_index(["outer_fold", "target"])
    assert counts.loc[(0, "high"), "n_sessions"] == 2 and counts.loc[(0, "high"), "n_participants"] == 2


def test_a_unit_whose_session_has_no_row_gives_no_unit():
    got = _build(_spec(), _coverage(), _ratings())
    assert "dep-32" not in set(got["session_id"])
    assert set(got.loc[got["participant_id"] == "p3", "session_id"]) == {"dep-31"}


def test_the_attachment_implies_one_state_over_the_whole_unit():
    coverage = _coverage()
    grid = units.unit_grid(coverage, _spec().unit, deployment_regime="episodic")
    facts = units.session_facts(grid, _ratings(), coverage, target_rule="whole_unit_in_one_state")
    labelled = facts["dominant_state"].notna()
    assert facts.loc[labelled, "n_states_in_window"].eq(1).all()
    assert facts.loc[labelled, "dominant_state_fraction"].eq(1.0).all()
    assert facts.loc[~labelled, "n_states_in_window"].eq(0).all()


def test_a_label_naming_no_recorded_session_is_counted_and_never_named():
    rows = _ratings(RATINGS + [("p2", "visit_2", "high")])
    # Counted exactly on every root (no floor in riseup/), and the session never named.
    with pytest.warns(UserWarning, match=r"1 of the 6 sessions in the label file \(1 participant\) has no recordings") as record:
        got = _build(_spec(), _coverage(), rows)
    assert "visit_2" not in str(record[0].message)
    pd.testing.assert_frame_equal(got, _build(_spec(), _coverage(), _ratings()))


def test_labels_matching_no_recorded_session_at_all_are_refused():
    rows = _ratings([("p1", "visit_1", "low"), ("p3", "visit_1", "high")])
    with pytest.raises(units.UnitsRefused, match="no supplied session label matches"):
        _build(_spec(), _coverage(), rows)


def test_session_labels_on_a_store_without_sessions_are_refused():
    coverage = _coverage().assign(session_id=pd.NA).astype({"session_id": schema.ID_DTYPE})
    with pytest.raises(units.UnitsRefused, match="records no recording sessions"):
        _build(_spec(), coverage, _ratings())


def test_at_participant_level_a_person_rated_differently_per_session_is_refused():
    with pytest.raises(units.UnitsRefused, match="two classes"):
        _build(_spec(level="participant"), _coverage(), _ratings())
    consistent = _ratings([r for r in RATINGS if r[:2] != ("p1", "dep-12")])
    got = _build(_spec(level="participant"), _coverage(), consistent)
    units.assert_units(got, matched=False, level="participant")


def test_span_mode_reading_is_unchanged_by_the_session_branch():
    """A span file of the same days gives the same units as the session file, at session level."""
    coverage = _coverage()
    spans = labeling.session_labels_to_spans(_ratings(), coverage)
    by_span = _build(_spec(labelling_mode="span"), coverage, spans)
    by_session = _build(_spec(), coverage, _ratings())
    pd.testing.assert_frame_equal(by_span, by_session)


# --- on a root: the mode check and the record ------------------------------------------------------------


def _root(tmp_path, *, label_rows=None, sessions=True):
    (tmp_path / "dataset_description.json").write_text(json.dumps(
        {"Acronym": "visits", "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    frames = []
    for pid, session, first, n_days in DEPLOYMENTS:
        frame = _epochs(1, n_days=n_days, start=first)
        frames.append(frame.assign(participant_id=pid, session_id=session if sessions else pd.NA))
    epochs = pd.concat(frames, ignore_index=True).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path)
    (tmp_path / "labels").mkdir()
    rows = _ratings() if label_rows is None else label_rows
    rows.to_parquet(tmp_path / "labels" / "mood_by_deployment.parquet")
    (tmp_path / "splits").mkdir()
    frame = split_frame(ASSIGNMENT)
    frame.to_parquet(tmp_path / "splits" / "visits_v1.parquet")
    record = {"split": "visits_v1", "file": "splits/visits_v1.parquet",
              "assignment_hash": splits.assignment_hash(splits.parts_from_frame(frame)),
              "fold_assignment_hash": splits.fold_assignment_hash(splits.folds_from_frame(frame))}
    (tmp_path / "splits" / "_FROZEN.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return tmp_path


def test_build_task_reads_a_session_mode_file_and_records_its_unmatched_rows(tmp_path):
    root = _root(tmp_path, label_rows=_ratings(RATINGS + [("p2", "visit_2", "high")]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        built = support.build_task(root, _spec())
    assert built.label_spans_off_record == 1
    assert set(built.units["session_id"]) == {"dep-11", "dep-12", "dep-21", "dep-31", "dep-41"}
    assert "n_sessions" in built.counts.columns


def test_a_file_in_another_mode_than_the_spec_is_refused_naming_both(tmp_path):
    root = _root(tmp_path)
    with pytest.raises(support.NotSupported, match=r"in session mode, and the spec reads labelling_mode 'span'"):
        support.build_task(root, _spec(labelling_mode="span"))


def test_a_session_mode_spec_on_a_store_without_sessions_is_not_supported(tmp_path):
    root = _root(tmp_path, sessions=False)
    with pytest.raises(support.NotSupported, match="records no recording sessions"):
        support.build_task(root, _spec())


# --- on the episodic fixture: the session file asks the span file's question ---------------------


@pytest.fixture(scope="module")
def episodic(tmp_path_factory):
    """``tests/models/_episodic.py``'s root, with its labels also written in session mode."""
    from riseup.preprocessing.outcomes import labels
    from tests.models import _episodic

    root = _episodic.write_episodic_root(tmp_path_factory.mktemp("episodic") / "root", n_people=12)
    spans = pd.read_parquet(root / "labels" / f"{_episodic.LABELLING}.parquet")
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=3600,
                                               progress=False)["coverage"]
    first = coverage.groupby(["participant_id", "session_id"], observed=True)["date"].min().reset_index()
    rows = spans.merge(first, left_on=["participant_id", "label_start"], right_on=["participant_id", "date"])
    labels.write_label_file(root, "mood_by_session_visit", rows[list(labeling.LABEL_FILE_SESSION_COLUMNS)],
                            mode="session")
    labels.write_label_file(root, _episodic.LABELLING, spans, mode="span", overwrite=True)
    return root


def test_session_labels_give_the_units_of_spans_that_follow_the_sessions(episodic):
    from tests.models import _episodic

    by_span = support.build_task(episodic, spec.load(dict(_episodic.TASK)))
    by_session = support.build_task(episodic, spec.load({**_episodic.TASK, "labelling": "mood_by_session_visit",
                                                         "labelling_mode": "session"}))
    pd.testing.assert_frame_equal(by_session.units, by_span.units)
    assert by_session.units_hash == by_span.units_hash
    assert by_session.label_spans_off_record == 0


def test_a_session_mode_experiment_runs_end_to_end(episodic, tmp_path):
    pytest.importorskip("sklearn")
    from riseup.run import experiment as runner
    from tests.models import _episodic

    task = {**_episodic.TASK, "labelling": "mood_by_session_visit", "labelling_mode": "session"}
    path = _episodic.experiment_spec(tmp_path, task=task, metrics=("auroc",),
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}})
    assert runner.main(["--data-root", str(episodic), "--experiment", str(path)]) == 0
    (record,) = (episodic / "analysis").glob("*/record.json")
    assert json.loads(record.read_text(encoding="utf-8"))["units"]["task_spec"]["labelling_mode"] == "session"
