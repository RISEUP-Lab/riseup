"""``tasks.units``: the grid from coverage, the target rule, the folds and the matched sets, in memory."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.models import schema as models_schema
from riseup.models.tasks import spec, units
from riseup.preprocessing import labeling, schema
from tests.models.tasks._frames import PRIMARY, folds, hourly_coverage, label_rows, matched_sets, split_frame

QUARTER = [("2026-01-01", "2026-04-01")]


def _spec(**changes):
    raw = json.loads(json.dumps(PRIMARY))
    raw.update(changes)
    return spec.load(raw)


def _build(s, coverage, rows, assignment, **kwargs):
    return units.build_units(
        s,
        coverage=coverage,
        label_rows=rows,
        task_folds=folds(assignment),
        split_frame=kwargs.pop("split", split_frame(assignment)),
        deployment_regime="continuous",
        **kwargs,
    )


def _starts(frame, pid=None):
    if pid is not None:
        frame = frame.loc[frame["participant_id"] == pid]
    return [d.strftime("%d %b") for d in frame["window_start"]]


def test_the_worked_example_gives_exactly_its_five_units():
    """A block from 1 Jan to 31 Mar, a case span 10 Feb-20 Mar."""
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-02-10", "2026-03-20", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    got = _build(_spec(), coverage, rows, {"p1": 0, "p2": 0})
    units.assert_units(got, matched=False, level="participant", task_folds=folds({"p1": 0, "p2": 0}))
    assert _starts(got, "p1") == ["12 Feb", "19 Feb", "26 Feb", "05 Mar", "12 Mar"]
    case = got.loc[got["participant_id"] == "p1"]
    assert (case["window_end"] - case["window_start"]).eq(pd.Timedelta(7, "D")).all()
    assert set(case["target"]) == {"case"} and set(case["label_state"]) == {"present"}
    assert set(got.loc[got["participant_id"] == "p2", "target"]) == {"control"}


@pytest.mark.parametrize(
    ("length", "expected"),
    [(7, ["08 Mar"]), (4, ["05 Mar", "09 Mar", "13 Mar", "17 Mar", "25 Mar"])],
)
def test_the_grid_of_the_coverage_example(length, expected):
    """Data 1 Mar 14:00 to 9 Mar, 11-20 Mar, 25 Mar to 31 Mar 19:00; gap budget 1."""
    coverage = hourly_coverage({"p1": [("2026-03-01 14:00", "2026-03-10"), ("2026-03-11", "2026-03-21"),
                                       ("2026-03-25", "2026-03-31 19:00")]})
    assert len(coverage) == 26
    unit = spec.UnitSpec(epoch_length_s=3600, length=length, step_size=length, max_gap_days=1, anchor="calendar")
    grid = units.unit_grid(coverage, unit, deployment_regime="continuous")
    assert _starts(grid) == expected


def test_a_grid_is_refused_on_coverage_of_another_resolution():
    coverage = hourly_coverage({"p1": QUARTER})
    unit = spec.UnitSpec(epoch_length_s=60, length=7, step_size=7, max_gap_days=1, anchor="calendar")
    with pytest.raises(units.UnitsRefused, match="one resolution per grid"):
        units.unit_grid(coverage, unit, deployment_regime="continuous")


def test_a_state_in_no_class_is_excluded_never_a_negative():
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER, "p3": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-03-31", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b"),
                       ("p3", "2026-01-01", "2026-03-31", "control")])
    got = _build(_spec(), coverage, rows, {"p1": 0, "p2": 0, "p3": 1})
    assert "p3" not in set(got["participant_id"])
    assert set(got["target"]) == {"case", "control"}


def test_every_kept_unit_lies_in_one_span_of_its_state():
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-03", "2026-01-20", "present"),
                       ("p1", "2026-02-02", "2026-03-15", "present"),
                       ("p2", "2026-01-10", "2026-03-31", "control_a")])
    got = _build(_spec(), coverage, rows, {"p1": 0, "p2": 1})
    timeline = labeling.build_label_timeline(rows, max_timeline_days=3660, mode="span")
    facts = labeling.label_facts(got, timeline)
    assert facts["n_states_in_window"].eq(1).all()
    assert facts["dominant_state_fraction"].eq(1.0).all()
    assert facts["dominant_state"].astype(str).tolist() == got["label_state"].tolist()


def test_a_person_in_two_classes_is_refused_with_a_count():
    coverage = hourly_coverage({"p1": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-01-31", "present"),
                       ("p1", "2026-02-01", "2026-03-31", "control_b")])
    with pytest.raises(units.UnitsRefused, match="two classes"):
        _build(_spec(), coverage, rows, {"p1": 0})


def test_the_representative_flag_follows_the_split_column():
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-03-31", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    assignment = {"p1": 0, "p2": 0}
    split = split_frame(assignment, subsample={"p1": "random", "p2": "other"})
    s = _spec(representative={"column": "subsample", "values": ["random"]})
    got = _build(s, coverage, rows, assignment, split=split)
    assert got.groupby("participant_id")["representative"].unique().map(list).to_dict() == {
        "p1": [True], "p2": [False]}
    plain = _build(_spec(), coverage, rows, assignment, split=split)
    assert not plain["representative"].any()


def _matched_world():
    people = ["c1", "c2", "k1", "k2"]
    coverage = hourly_coverage({p: QUARTER for p in people})
    rows = label_rows([("c1", "2026-01-01", "2026-03-31", "present"),
                       ("c2", "2026-01-01", "2026-03-31", "present"),
                       ("k1", "2026-01-01", "2026-03-31", "control_b"),
                       ("k2", "2026-01-01", "2026-03-31", "control_a")])
    sets = matched_sets([
        (0, "case", "present", "c1", 0, "2026-02-01", "2026-02-28"),
        (0, "control", "present", "k1", 1, "2026-02-01", "2026-02-28"),
        (0, "control", "present", "k2", 2, "2026-02-01", "2026-02-28"),
        (1, "case", "present", "c2", 0, "2026-03-01", "2026-03-31"),
        (1, "control", "present", "k1", 1, "2026-03-01", "2026-03-31"),
    ])
    return coverage, rows, sets, {p: 0 for p in people}


def test_a_matched_member_gives_only_its_units_within_its_sets_dates():
    coverage, rows, sets, assignment = _matched_world()
    got = _build(_spec(matched=True), coverage, rows, assignment, matched_sets=sets)
    units.assert_units(got, matched=True, level="participant", task_folds=folds(assignment))
    first = got.loc[got["set_id"] == 0]
    assert _starts(first, "c1") == _starts(first, "k1") == _starts(first, "k2") == ["05 Feb", "12 Feb", "19 Feb"]
    second = got.loc[got["set_id"] == 1]
    assert _starts(second, "c2") == _starts(second, "k1") == ["05 Mar", "12 Mar", "19 Mar"]
    # A control drawn into two sets gives its units once per set, each over that set's dates.
    assert got.loc[got["participant_id"] == "k1", "set_id"].value_counts().to_dict() == {0: 3, 1: 3}
    assert set(zip(got["role"], got["target"])) == {("case", "case"), ("control", "control")}


def test_a_set_member_counts_only_its_own_side_of_the_set():
    """The days of a case's other case kind belong to neither side of its set."""
    coverage = hourly_coverage({"c1": QUARTER, "k1": QUARTER})
    rows = label_rows([("c1", "2026-01-01", "2026-01-31", "possible"),
                       ("c1", "2026-02-01", "2026-03-31", "present"),
                       ("k1", "2026-01-01", "2026-03-31", "control_b")])
    sets = matched_sets([(0, "case", "present", "c1", 0, "2026-01-01", "2026-03-31"),
                         (0, "control", "present", "k1", 1, "2026-01-01", "2026-03-31")])
    pooled = _spec(matched=True, classes={"case": ["present", "possible"],
                                          "control": ["control_b", "control_a"]})
    got = _build(pooled, coverage, rows, {"c1": 0, "k1": 0}, matched_sets=sets)
    assert set(got.loc[got["participant_id"] == "c1", "label_state"]) == {"present"}


def test_matched_without_sets_for_the_labelling_is_refused():
    coverage, rows, sets, assignment = _matched_world()
    with pytest.raises(units.UnitsRefused, match="drop 'matched'"):
        _build(_spec(matched=True), coverage, rows, assignment, matched_sets=sets.assign(labelling="other_trait"))


def test_the_units_and_their_hash_are_the_same_on_every_run_and_in_any_row_order():
    coverage, rows, sets, assignment = _matched_world()
    s = _spec(matched=True)
    one = _build(s, coverage, rows, assignment, matched_sets=sets)
    two = _build(s, coverage.sample(frac=1, random_state=3), rows.iloc[::-1], assignment,
                 matched_sets=sets.iloc[::-1])
    pd.testing.assert_frame_equal(one, two)
    assert units.units_hash(one, target_kind="classes") == units.units_hash(two, target_kind="classes") \
        == units.units_hash(one.iloc[::-1], target_kind="classes")
    changed = one.copy()
    changed.loc[0, "target"] = "control"
    assert units.units_hash(changed, target_kind="classes") != units.units_hash(one, target_kind="classes")


def test_class_counts_per_fold():
    coverage, rows, sets, assignment = _matched_world()
    got = _build(_spec(matched=True), coverage, rows, assignment, matched_sets=sets)
    counts = units.class_counts(got, level="participant").set_index("target")
    assert "n_sessions" not in counts.columns
    assert counts.loc["case", "n_participants"] == 2 and counts.loc["control", "n_participants"] == 2
    assert counts.loc["control", "n_units"] == 9 and counts.loc["control", "n_sets"] == 2


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda u: pd.concat([u, u.iloc[:1]], ignore_index=True), "not unique"),
        (lambda u: u.assign(target=u["target"].where(u.index != 0, pd.NA)), "nulls"),
        (lambda u: u.assign(outer_fold=pd.array([0] + [1] * (len(u) - 1), dtype="Int64")), "two outer folds|disagrees"),
        (lambda u: u.assign(window_start=u["window_start"] + pd.Timedelta(1, "h")), "midnight"),
        (lambda u: u.assign(set_id=pd.array([1] * len(u), dtype="Int64")), "carries set_id"),
    ],
)
def test_the_units_gate_refuses_a_damaged_table(damage, message):
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-03-31", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    got = _build(_spec(), coverage, rows, {"p1": 0, "p2": 0})
    with pytest.raises(schema.SchemaError, match=message):
        units.assert_units(damage(got), matched=False, level="participant", task_folds=folds({"p1": 0, "p2": 0}))


def test_nothing_to_build_gives_a_typed_empty_table():
    coverage = hourly_coverage({"p1": QUARTER})
    got = _build(_spec(), coverage, label_rows([("p9", "2026-01-01", "2026-01-31", "present")]), {"p1": 0})
    assert got.empty and list(got.columns) == units.UNITS_COLUMNS
    units.assert_units(got, matched=False, level="participant")


def test_a_control_is_compared_only_on_its_cases_case_state_days():
    """The dataset-root contract: the days between two of a case's spans belong to neither side."""
    coverage = hourly_coverage({"c1": QUARTER, "k1": QUARTER})
    rows = label_rows([("c1", "2026-02-01", "2026-02-14", "present"),
                       ("c1", "2026-03-15", "2026-03-31", "present"),
                       ("k1", "2026-01-01", "2026-03-31", "control_b")])
    sets = matched_sets([(0, "case", "present", "c1", 0, "2026-02-01", "2026-03-31"),
                         (0, "control", "present", "k1", 1, "2026-02-01", "2026-03-31")])
    got = _build(_spec(matched=True), coverage, rows, {"c1": 0, "k1": 0}, matched_sets=sets)
    assert _starts(got, "c1") == ["05 Feb", "19 Mar"]
    assert _starts(got, "k1") == ["05 Feb", "19 Mar"]


def test_every_member_of_a_matched_set_takes_its_cases_representative_flag():
    coverage, rows, sets, assignment = _matched_world()
    split = split_frame(assignment, subsample={"c1": "random", "c2": "other", "k1": "random", "k2": "other"})
    s = _spec(matched=True, representative={"column": "subsample", "values": ["random"]})
    got = _build(s, coverage, rows, assignment, matched_sets=sets, split=split)
    by_set = got.groupby("set_id")["representative"].unique().map(list).to_dict()
    assert by_set == {0: [True], 1: [False]}


def test_a_variant_file_reads_its_primary_files_sets_restricted_to_its_own_cases():
    coverage, rows, sets, assignment = _matched_world()
    clean = rows.loc[rows["participant_id"] != "c2"]          # c2 is no case in the variant
    got = _build(_spec(matched=True, labelling="depressive_trait__variant"), coverage, clean, assignment,
                 matched_sets=sets, sets_labelling="depressive_trait")
    assert set(got["set_id"]) == {0}
    with pytest.raises(units.UnitsRefused, match="depressive_trait__variant"):
        _build(_spec(matched=True, labelling="depressive_trait__variant"), coverage, clean, assignment,
               matched_sets=sets)


def test_label_days_outside_a_recording_decide_nothing_and_cost_nothing():
    """A mistyped year far from the recording is cut away: same units, no decades-long timeline."""
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    clean = label_rows([("p1", "2026-02-10", "2026-03-20", "present"),
                        ("p2", "2026-01-01", "2026-03-31", "control_b")])
    typo = label_rows([("p1", "2026-02-10", "2026-03-20", "present"),
                       ("p1", "1926-01-01", "1926-06-30", "present"),       # a mistyped century
                       ("p2", "1926-01-01", "2026-03-31", "control_b")])  # a start a century early
    assignment = {"p1": 0, "p2": 0}
    pd.testing.assert_frame_equal(_build(_spec(), coverage, typo, assignment),
                                  _build(_spec(), coverage, clean, assignment))
    cut, off = units.clip_labels_to_recordings(typo, coverage)
    assert off == 1
    assert cut["label_start"].min() == pd.Timestamp("2026-01-01")


def test_a_unit_never_spans_two_sessions():
    """Two sessions one day apart, gap budget 1: still two blocks, so no week straddles the change."""
    first = hourly_coverage({"p1": [("2026-03-01", "2026-03-11")]})
    second = hourly_coverage({"p1": [("2026-03-12", "2026-03-22")]}).assign(session_id="ses-2")
    coverage = pd.concat([first, second], ignore_index=True).astype(first.dtypes.to_dict())
    unit = spec.UnitSpec(epoch_length_s=3600, length=7, step_size=1, max_gap_days=1, anchor="calendar")
    grid = units.unit_grid(coverage, unit, deployment_regime="continuous")
    straddles = (grid["window_start"] < pd.Timestamp("2026-03-12")) & (grid["window_end"] > pd.Timestamp("2026-03-12"))
    assert len(grid) and not straddles.any()


# --- units by role and the scoring key --------------------------------------------------------------------


def test_the_target_columns_of_every_kind_are_listed_here():
    """A kind's list never grows without an identity move: every task of the kind hashes it."""
    assert units.OBSERVATION_COLUMNS == ["participant_id", "session_id", "window_start", "window_end", "outer_fold",
                                         "representative", "set_id", "role"]
    # "none": a clustering task with no labelling has no target column.
    assert units.TARGET_COLUMNS == {"classes": ["label_state", "target"], "value": ["target_value"], "none": []}
    assert units.RESERVED_TARGET_COLUMNS == {"order": ["target_rank"]}
    # One definition: the units table re-exports the scored rows' target columns.
    assert units.TARGET_COLUMNS is models_schema.TARGET_COLUMNS
    assert units.RESERVED_TARGET_COLUMNS is models_schema.RESERVED_TARGET_COLUMNS
    assert units.UNITS_COLUMNS == units.units_columns("classes") == units.OBSERVATION_COLUMNS + ["label_state",
                                                                                                 "target"]
    assert units.units_columns("value") == units.OBSERVATION_COLUMNS + ["target_value"]
    assert units.units_columns("none") == units.OBSERVATION_COLUMNS
    with pytest.raises(ValueError, match="reserved, not built"):
        units.units_columns("order")


def test_a_unit_carries_its_blocks_session_and_the_hash_reads_only_its_kinds_columns():
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-03-31", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    got = _build(_spec(), coverage, rows, {"p1": 0, "p2": 0})
    assert set(got["session_id"]) == {"ses-1"} and str(got["session_id"].dtype) == schema.ID_DTYPE
    wider = got.assign(target_value=1.0)
    assert units.units_hash(wider, target_kind="classes") == units.units_hash(got, target_kind="classes")
    moved = got.assign(session_id=pd.array([pd.NA] * len(got), dtype=schema.ID_DTYPE))
    assert units.units_hash(moved, target_kind="classes") != units.units_hash(got, target_kind="classes")
    units.assert_units(moved, matched=False, level="participant")  # a store recording no session: <NA> is allowed


def _two_sessions():
    """p1 recorded in two sessions, one per class; p2 a control throughout."""
    first = hourly_coverage({"p1": [("2026-01-01", "2026-02-01")], "p2": QUARTER})
    second = hourly_coverage({"p1": [("2026-02-15", "2026-03-15")]}).assign(session_id="ses-2")
    coverage = pd.concat([first, second], ignore_index=True).astype(first.dtypes.to_dict())
    rows = label_rows([("p1", "2026-01-01", "2026-01-31", "present"),
                       ("p1", "2026-02-15", "2026-03-14", "control_b"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    return coverage, rows, {"p1": 0, "p2": 0}


def test_one_class_per_scoring_key_refuses_a_person_at_participant_and_allows_their_sessions():
    coverage, rows, assignment = _two_sessions()
    with pytest.raises(units.UnitsRefused, match="participant"):
        _build(_spec(), coverage, rows, assignment)
    got = _build(_spec(level="session"), coverage, rows, assignment)
    units.assert_units(got, matched=False, level="session", task_folds=folds(assignment))
    with pytest.raises(schema.SchemaError, match="two classes"):
        units.assert_units(got, matched=False, level="participant")
    counts = units.class_counts(got, level="session").set_index("target")
    assert counts.loc["case", "n_sessions"] == 1 and counts.loc["control", "n_sessions"] == 2
    assert counts.loc["control", "n_participants"] == 2


def test_a_participant_level_spec_pointed_at_a_state_labelling_is_refused_by_the_data():
    """The catalogue's task key is not read; a person holding hot and cold days is refused here."""
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-02-10", "cold"),
                       ("p1", "2026-02-11", "2026-03-31", "hot_onset"),
                       ("p2", "2026-01-01", "2026-03-31", "cold")])
    state_spec = _spec(labelling="depressive_state", classes={"hot": ["hot_onset"], "cold": ["cold"]},
                       positive_class="hot")
    with pytest.raises(units.UnitsRefused, match="two classes"):
        _build(state_spec, coverage, rows, {"p1": 0, "p2": 0})


def test_the_matched_sets_task_comes_from_the_preset():
    assert units.matched_task_name("trait_supervised") == "trait"
    with pytest.raises(ValueError, match="reads no matched sets"):
        units.matched_task_name("trait_unsupervised")


# --- the two-class refusal names the classes and the remedies -------------------------------------


def test_the_two_class_refusal_names_the_colliding_classes_and_the_remedies():
    coverage = hourly_coverage({"p1": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-01-31", "present"),
                       ("p1", "2026-02-01", "2026-03-31", "control_b")])
    with pytest.raises(units.UnitsRefused) as refused:
        _build(_spec(), coverage, rows, {"p1": 0})
    message = str(refused.value)
    assert "['case', 'control']" in message and "the task spec is refused" in message
    for remedy in ("merge the colliding states into one class", "drop one side's spans", '"level": "session"'):
        assert remedy in message


# --- a report group never splits a scoring key's states --------------------------------------------


def _two_case_states():
    """p1 holds two case states over its record; p2 is a control."""
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-01-31", "present"),
                       ("p1", "2026-02-01", "2026-03-31", "prevalent"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    return coverage, rows


def test_a_report_group_splitting_a_persons_states_is_refused_naming_it_and_the_count():
    coverage, rows = _two_case_states()
    classes = {"case": ["present", "prevalent"], "control": ["control_b", "control_a"]}
    split = _spec(classes=classes, report_groups={"present_only": ["present"]})
    with pytest.raises(units.UnitsRefused, match=r"report group 'present_only' splits 1 participant"):
        _build(split, coverage, rows, {"p1": 0, "p2": 0})
    # A group naming both of the person's states, or a group of the other class, keeps them whole.
    whole = _build(_spec(classes=classes, report_groups={"cases": ["present", "prevalent"],
                                                         "group_b": ["control_b"]}),
                   coverage, rows, {"p1": 0, "p2": 0})
    assert set(whole.loc[whole["participant_id"] == "p1", "label_state"]) == {"present", "prevalent"}


# --- representative "all" --------------------------------------------------------------------------


def test_representative_all_marks_every_unit():
    coverage = hourly_coverage({"p1": QUARTER, "p2": QUARTER})
    rows = label_rows([("p1", "2026-01-01", "2026-03-31", "present"),
                       ("p2", "2026-01-01", "2026-03-31", "control_b")])
    got = _build(_spec(representative="all"), coverage, rows, {"p1": 0, "p2": 0})
    assert got["representative"].all()
    none = _build(_spec(), coverage, rows, {"p1": 0, "p2": 0})
    assert not none["representative"].any()
