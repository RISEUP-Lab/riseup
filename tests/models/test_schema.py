"""The contract between ``models`` and ``analysis``.

The load-bearing claim is that these tables are **narrow and total**: every
column populated on every row, and what a number means declared once per run
rather than implied by which of several nullable columns is non-null. Most of
what is tested here is that violations of that are refused rather than stored.
"""

import pandas as pd
import pytest

from riseup.models import schema

PRED = {
    "run_id": "fit-0123456789abcdef",
    "participant_id": "sub-001",
    "window_start": pd.Timestamp("2022-03-01"),
    "window_end": pd.Timestamp("2022-03-08"),
    "output": "surprise",
    "value": 0.5,
}


def _predictions(**overrides) -> pd.DataFrame:
    row = {**PRED, **overrides}
    return pd.DataFrame([row]).astype(schema.PREDICTION_DTYPES)


def test_a_conforming_predictions_table_passes():
    schema.assert_predictions(_predictions())


def test_an_empty_predictions_table_passes():
    """A run that produced nothing is not malformed -- it is empty."""
    empty = pd.DataFrame(columns=schema.PREDICTION_COLUMNS).astype(
        schema.PREDICTION_DTYPES
    )
    schema.assert_predictions(empty)


def test_a_null_anywhere_is_refused():
    """🛑 The whole point of the narrow shape.

    A null here cannot be told apart from a value that was never produced, which
    would be *absence looking like data*.
    """
    df = _predictions()
    df.loc[0, "value"] = None
    with pytest.raises(schema.SchemaError, match="null"):
        schema.assert_predictions(df)


def test_an_extra_column_is_refused():
    """A new output belongs in a row, not in a new column."""
    df = _predictions()
    df["probability"] = 0.5
    with pytest.raises(schema.SchemaError, match="unexpected column"):
        schema.assert_predictions(df)


def test_columns_out_of_order_are_refused():
    df = _predictions()[list(reversed(schema.PREDICTION_COLUMNS))]
    with pytest.raises(schema.SchemaError, match="out of order"):
        schema.assert_predictions(df)


def test_a_duplicate_key_is_refused():
    df = pd.concat([_predictions(), _predictions()], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="duplicate"):
        schema.assert_predictions(df)


def test_two_outputs_for_one_window_are_not_duplicates():
    """Long over ``output`` is the whole design: k outputs are k rows."""
    df = pd.concat(
        [_predictions(), _predictions(output="confidence")], ignore_index=True
    )
    schema.assert_predictions(df)


def test_a_window_that_ends_before_it_starts_is_refused():
    df = _predictions(window_end=pd.Timestamp("2022-02-01"))
    with pytest.raises(schema.SchemaError, match="end at or before"):
        schema.assert_predictions(df)


def test_a_path_unsafe_participant_id_is_refused_without_naming_it():
    """The id is not echoed: it is individual-level data."""
    df = _predictions(participant_id="sub 001/../etc")
    with pytest.raises(schema.SchemaError) as excinfo:
        schema.assert_predictions(df)
    assert "sub 001" not in str(excinfo.value)


def test_a_malformed_run_id_is_refused():
    df = _predictions(run_id="yesterdays-run")
    with pytest.raises(schema.SchemaError, match="run_id"):
        schema.assert_predictions(df)


def test_a_score_must_be_keyed_on_a_normalised_date():
    """A time-of-day component would break the calendar-date join."""
    df = pd.DataFrame(
        [
            {
                "run_id": "fit-0123456789abcdef",
                "participant_id": "sub-001",
                "date": pd.Timestamp("2022-03-01 13:00"),
                "output": "surprise",
                "value": 1.0,
            }
        ]
    ).astype(schema.SCORE_DTYPES)
    with pytest.raises(schema.SchemaError, match="normalised to midnight"):
        schema.assert_scores(df)


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("regression", {"regression"}),
        ("probability", {"discrimination", "calibration"}),
        ("score", {"discrimination"}),
    ],
)
def test_an_output_kind_declares_which_metrics_are_askable(kind, expected):
    """🛑 A calibration curve is meaningful for a probability, not for a score."""
    assert set(schema.metrics_apply_to(kind)) == expected


def test_an_undeclared_output_kind_raises_rather_than_admitting_everything():
    with pytest.raises(schema.SchemaError, match="unknown output_kind"):
        schema.metrics_apply_to("vibes")


def _result(**overrides) -> pd.DataFrame:
    row = {
        "analysis_id": "an-0123456789abcdef",
        "run_id": "fit-0123456789abcdef",
        "labelling_id": "none",
        "stratum": "all",
        "metric": "mse",
        "value": 0.9,
        "ci_low": 0.7,
        "ci_high": 1.1,
        "n_participants": 40,
        **overrides,
    }
    return pd.DataFrame([row]).astype(schema.RESULT_DTYPES)


def test_a_results_row_may_omit_its_interval():
    """A point estimate with no interval is a legitimate intermediate.

    Visibly absent, rather than silently equal to the estimate -- which is what
    a caller filling `ci_low = ci_high = value` would produce, and which reads
    as certainty.
    """
    schema.assert_results(_result(ci_low=None, ci_high=None))


def test_a_participant_count_cannot_be_null_by_dtype():
    """``n_participants`` is what an export step applies the floor to.

    It is declared ``int64`` rather than the nullable ``Int64``, so a null is
    unrepresentable rather than merely checked -- a stratum that cannot say how
    many people it covers cannot be checked against the disclosure floor at all.
    """
    assert schema.RESULT_DTYPES["n_participants"] == "int64"
    with pytest.raises((ValueError, TypeError)):
        _result(n_participants=None)


def test_a_negative_participant_count_is_refused():
    with pytest.raises(schema.SchemaError, match="cannot be negative"):
        schema.assert_results(_result(n_participants=-1))


def test_an_estimate_outside_its_own_interval_is_refused():
    with pytest.raises(schema.SchemaError, match="outside their own"):
        schema.assert_results(_result(value=5.0))


def test_an_inverted_interval_is_refused():
    with pytest.raises(schema.SchemaError, match="ci_low > ci_high"):
        schema.assert_results(_result(ci_low=1.5, ci_high=0.5))


# --- the disclosure floor: one definition, applied only where asked ---------


def test_the_disclosure_floor_is_preprocessings_and_not_a_second_definition():
    """The models' floor is ``schema.DISCLOSURE_FLOOR``; it must be the one preprocessing owns.

    ``tests/preprocessing/test_schema.py`` sweeps the package for a second
    integer literal bound to a ``*DISCLOSURE*`` name; this pins the re-export.
    """
    from riseup.preprocessing import schema as upstream

    assert schema.DISCLOSURE_FLOOR == upstream.DISCLOSURE_FLOOR
    assert "DISCLOSURE_FLOOR" in schema.__all__


def test_the_days_in_a_person_year_are_defined_once_in_the_contract():
    """``models`` and ``analysis`` both count cold days in person-years: one literal, here, read by both."""
    import ast
    from pathlib import Path

    from riseup.analysis.metrics import episodes

    package = Path(schema.__file__).resolve().parents[1]
    holders = sorted(path.relative_to(package.parent).as_posix() for sub in ("models", "analysis")
                     for path in (package / sub).rglob("*.py")
                     if any(isinstance(node, ast.Constant) and node.value == schema.PERSON_YEAR_DAYS
                            and isinstance(node.value, float) for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))))
    assert holders == ["riseup/models/schema.py"]
    assert episodes.PERSON_YEAR_DAYS is schema.PERSON_YEAR_DAYS


def test_a_small_stratum_passes_inside_the_perimeter_and_is_refused_at_a_floor():
    """🛑 The floor is an export step's, not the store's.

    Inside the governed environment every count is legitimate, so the gate
    with no floor passes a stratum of five. Given the floor -- what an export
    step passes -- the same row is refused, and the refusal counts rows rather
    than naming a stratum with its small count.
    """
    small = _result(stratum="site-b", n_participants=5)
    schema.assert_results(small)
    with pytest.raises(schema.SchemaError, match="20 participants or fewer") as excinfo:
        schema.assert_results(small, floor=schema.DISCLOSURE_FLOOR)
    assert "site-b" not in str(excinfo.value)


def test_a_stratum_exactly_at_the_floor_is_refused_and_one_more_passes():
    # The floor is the largest count withheld: 20 participants are refused, 21 pass.
    floor = schema.DISCLOSURE_FLOOR
    for n in (floor - 1, floor, 0):
        with pytest.raises(schema.SchemaError, match="1 row"):
            schema.assert_results(_result(n_participants=n), floor=floor)
    schema.assert_results(_result(n_participants=floor + 1), floor=floor)


# --- the scored rows: layer 3 -> layer 2 ------------------------------------------

SCORED = {
    "rung": "classical", "analysis": "unmatched", "fold": 0, "participant_id": "sub-001",
    "set_id": pd.NA, "role": pd.NA, "representative": False, "label_state": "present",
    "target": "case", "output": "case", "output_kind": "probability", "value": 0.7,
}


def _scored(*rows) -> pd.DataFrame:
    records = [{**SCORED, **r} for r in (rows or ({},))]
    return pd.DataFrame(records, columns=schema.SCORED_ROW_COLUMNS).astype(schema.SCORED_ROW_DTYPES)


def _gate(df: pd.DataFrame, level: str = "participant") -> None:
    schema.assert_scored_rows(df, level=level)


def test_conforming_scored_rows_of_both_readings_pass():
    _gate(_scored(
        {}, {"analysis": "matched", "set_id": 4, "role": "case"},
        {"value": float("nan"), "participant_id": "sub-002", "target": "control",
         "label_state": "control_b"}))


@pytest.mark.parametrize("row, match", [
    ({"analysis": "matched"}, "matched row"),
    ({"set_id": 3}, "unmatched row"),
    ({"analysis": "matched", "set_id": 3, "role": "member"}, "role holds"),
    ({"analysis": "joint"}, "analysis holds"),
    ({"output_kind": "regression"}, "output_kind holds"),
    ({"value": 1.5}, r"outside \[0, 1\]"),
    ({"value": float("inf"), "output_kind": "score"}, "infinite"),
    ({"target": pd.NA}, "null"),
])
def test_scored_rows_off_the_contract_are_refused(row, match):
    with pytest.raises(schema.SchemaError, match=match):
        _gate(_scored(row))


def test_a_score_may_lie_outside_zero_and_one():
    _gate(_scored({"output_kind": "score", "value": -3.2}))


def test_a_person_with_two_classes_or_two_folds_is_refused():
    with pytest.raises(schema.SchemaError, match="more than one target"):
        _gate(_scored({}, {"target": "control"}))
    with pytest.raises(schema.SchemaError, match="more than one fold"):
        _gate(_scored({}, {"fold": 1}))
    with pytest.raises(schema.SchemaError, match="mix output kinds"):
        _gate(_scored({}, {"participant_id": "sub-002", "output_kind": "score"}))


# --- the scoring key on scored rows -------------------------------------------------

_WEEK = {"window_start": pd.Timestamp("2021-03-01"), "window_end": pd.Timestamp("2021-03-08")}


def test_scored_rows_carry_the_unit_key_in_order():
    assert schema.SCORED_ROW_COLUMNS[3:8] == [
        "participant_id", "session_id", "occasion_id", "window_start", "window_end"]
    assert schema.SCORED_ROW_DTYPES["session_id"] == schema.SCORED_ROW_DTYPES["occasion_id"] == "string"
    assert schema.SCORED_ROW_DTYPES["window_start"] == schema.SCORED_ROW_DTYPES["window_end"] == "datetime64[ns]"


def test_a_unit_row_and_a_reduced_row_both_pass():
    _gate(_scored(_WEEK, {"participant_id": "sub-002", "target": "control", "label_state": "control_b"}))


def test_the_level_is_required_and_known():
    with pytest.raises(TypeError):
        schema.assert_scored_rows(_scored())  # noqa: the level has no default
    with pytest.raises(ValueError, match="unknown level"):
        _gate(_scored(), level="visit")


def test_the_scoring_key_is_total_at_its_level():
    """``session_id`` may be null at participant level only."""
    _gate(_scored())  # no session, participant level
    with pytest.raises(schema.SchemaError, match="'session_id' has 1 null"):
        _gate(_scored(), level="session")
    _gate(_scored({"session_id": "ses-01"}), level="session")


def test_the_occasion_level_is_built_and_keyed_within_the_person():
    """An occasion (a study visit) is scored once; its key is the person's and the occasion's."""
    # The state task's level, episode, follows: a start keyed within its person.
    assert schema.LEVELS == ("participant", "session", "occasion", "episode")
    assert schema.scoring_key("episode") == ["participant_id", "start_key"]
    assert schema.scoring_key("occasion") == ["participant_id", "occasion_id"] == [
        schema.CV_GROUP_KEY, schema.OCCASION_COLUMN]


def test_occasion_id_is_total_at_occasion_level_and_free_elsewhere():
    """The scoring key is non-null on every row; occasion_id may be null at the other levels."""
    _gate(_scored({"session_id": "ses-01"}), level="session")
    with pytest.raises(schema.SchemaError, match="'occasion_id' has 1 null"):
        _gate(_scored({"session_id": "ses-01"}), level="occasion")
    # A reduced row at occasion level: its occasion, no session, no dates.
    _gate(_scored({"occasion_id": "visit-1"}), level="occasion")


def test_an_occasion_unit_row_carries_its_session():
    """At occasion level, session_id is null only on a reduced row."""
    _gate(_scored({"occasion_id": "visit-1", "session_id": "ses-01", **_WEEK}), level="occasion")
    _gate(_scored({"occasion_id": "visit-1"}), level="occasion")  # reduced: no dates, no session
    with pytest.raises(schema.SchemaError, match="1 unit row.*'occasion' carry no session_id"):
        _gate(_scored({"occasion_id": "visit-1", **_WEEK}), level="occasion")
    _gate(_scored(_WEEK))  # participant level: a dated row may still have no session


def test_one_target_per_occasion_and_one_fold_per_person_at_occasion_level():
    """Two sessions of one visit are one scoring key: two targets there are refused."""
    visit = [{"session_id": "ses-01", "occasion_id": "visit-1", **_WEEK},
             {"session_id": "ses-02", "occasion_id": "visit-1", "window_start": pd.Timestamp("2021-03-08"),
              "window_end": pd.Timestamp("2021-03-15")}]
    _gate(_scored(*visit), level="occasion")
    _gate(_scored(*visit), level="session")
    torn = _scored(visit[0], {**visit[1], "target": "control", "label_state": "control_b"})
    _gate(torn, level="session")
    with pytest.raises(schema.SchemaError, match=r"\(rung, reading, participant_id, occasion_id\).*more than one"):
        _gate(torn, level="occasion")
    two_visits = _scored(visit[0], {**visit[1], "occasion_id": "visit-2", "target": "control",
                                    "label_state": "control_b"})
    _gate(two_visits, level="occasion")
    with pytest.raises(schema.SchemaError, match="more than one fold"):
        _gate(_scored(visit[0], {**visit[1], "occasion_id": "visit-2", "fold": 1}), level="occasion")


def test_unit_dates_are_both_or_neither_and_ordered():
    with pytest.raises(schema.SchemaError, match="one unit date without the other"):
        _gate(_scored({"window_start": pd.Timestamp("2021-03-01")}))
    with pytest.raises(schema.SchemaError, match="end on or before"):
        _gate(_scored({"window_start": pd.Timestamp("2021-03-08"), "window_end": pd.Timestamp("2021-03-01")}))


def test_one_target_per_scoring_key_and_one_fold_per_person_at_session_level():
    """A person may hold two classes over two sessions at session level, never two folds."""
    two = _scored({"session_id": "ses-01"},
                  {"session_id": "ses-02", "target": "control", "label_state": "control_b"})
    _gate(two, level="session")
    with pytest.raises(schema.SchemaError, match="more than one target"):
        _gate(two, level="participant")  # (and its null-free key passes the session gate above)
    with pytest.raises(schema.SchemaError, match="more than one target"):
        _gate(_scored({"session_id": "ses-01"}, {"session_id": "ses-01", "target": "control"}), level="session")
    with pytest.raises(schema.SchemaError, match="more than one fold"):
        _gate(_scored({"session_id": "ses-01"}, {"session_id": "ses-02", "fold": 1}), level="session")


def _experiment_row(**overrides) -> pd.DataFrame:
    row = {"analysis_id": "ex-0123456789abcdef", "rung": "classical", "role": "learner", "choice": "chosen",
           "fold": "all", "task_set": None,
           "stratum": "all", "analysis": "unmatched", "metric": "auroc", "value": 0.7, "ci_low": 0.6,
           "ci_high": 0.8, "n_participants": 120, "n_positive": 40, "n_negative": 80, **overrides}
    return pd.DataFrame([row])[schema.EXPERIMENT_RESULT_COLUMNS].astype(schema.EXPERIMENT_RESULT_DTYPES)


def test_a_result_is_scored_on_a_holdout_subset_or_over_folds():
    schema.assert_experiment_results(_experiment_row(task_set="task_evaluate"))
    schema.assert_experiment_results(_experiment_row())  # null: over outer folds
    with pytest.raises(schema.SchemaError, match="task_set holds"):
        schema.assert_experiment_results(_experiment_row(task_set="task_fit"))
    mixed = pd.concat([_experiment_row(task_set="task_evaluate"), _experiment_row(rung="dummy")],
                      ignore_index=True)
    with pytest.raises(schema.SchemaError, match="never both"):
        schema.assert_experiment_results(mixed)


def _trials(**overrides) -> pd.DataFrame:
    """Leaderboard (a) in its long form: three trials of one outer round, two metrics each."""
    rows = [{"analysis_id": "ex-0123456789abcdef", "rung": "classical", "outer_round": "0", "trial": t,
             "setting": f"{t:016x}", "inner_round": None, "status": "ok", "metric": metric, "value": 0.7,
             "is_target": metric == "auroc", "chosen": t == 1, "tied": False, "chosen_iteration": None,
             "seconds": 1.0} for t in range(3) for metric in ("auroc", "brier")]
    frame = pd.DataFrame(rows)
    for column, value in overrides.items():
        frame[column] = value if not isinstance(value, list) else [v for v in value for _ in range(2)]
    frame["inner_round"] = pd.array(frame["inner_round"].tolist(), dtype="Int64")
    frame["chosen_iteration"] = pd.array(frame["chosen_iteration"].tolist(), dtype="Int64")
    return frame[schema.EXPERIMENT_TRIALS_COLUMNS].astype(schema.EXPERIMENT_TRIALS_DTYPES)


def test_leaderboard_a_marks_one_chosen_trial_per_round_and_a_tie_holds_it():
    """Overrides given as a list are per trial (each trial has two rows, one per metric)."""
    schema.assert_experiment_trials(_trials())
    schema.assert_experiment_trials(_trials(tied=[False, True, True]))
    with pytest.raises(schema.SchemaError, match="2 chosen"):
        schema.assert_experiment_trials(_trials(chosen=[True, True, False]))
    with pytest.raises(schema.SchemaError, match="tie"):
        schema.assert_experiment_trials(_trials(tied=[True, False, True]))  # the chosen trial is not in it
    with pytest.raises(schema.SchemaError, match="status holds"):
        schema.assert_experiment_trials(_trials(status="maybe"))
    with pytest.raises(schema.SchemaError, match="one value over its rows"):
        frame = _trials()
        frame.loc[0, "chosen"] = False  # trial 0's first row only: still not chosen; its second row says chosen
        frame.loc[1, "chosen"] = True
        schema.assert_experiment_trials(frame)
    # A round whose every trial failed has nothing chosen; one where any succeeded has one.
    schema.assert_experiment_trials(_trials(status="failed", chosen=False, value=float("nan")))
    with pytest.raises(schema.SchemaError, match="0 chosen"):
        schema.assert_experiment_trials(_trials(chosen=False))


def test_the_experiment_floor_is_held_on_the_smallest_group_a_row_describes():
    small_cases = _experiment_row(n_positive=5)
    schema.assert_experiment_results(small_cases)
    with pytest.raises(schema.SchemaError, match="20 participants or fewer"):
        schema.assert_experiment_results(small_cases, floor=schema.DISCLOSURE_FLOOR)
    with pytest.raises(schema.SchemaError, match="20 participants or fewer"):
        schema.assert_experiment_results(_experiment_row(n_positive=20), floor=schema.DISCLOSURE_FLOOR)
    schema.assert_experiment_results(_experiment_row(n_positive=21), floor=schema.DISCLOSURE_FLOOR)


def test_an_experiment_row_needs_its_counts_and_no_inverted_interval():
    with pytest.raises(schema.SchemaError, match="ci_low > ci_high"):
        schema.assert_experiment_results(_experiment_row(ci_low=0.9, ci_high=0.6))
    with pytest.raises(schema.SchemaError, match="negative"):
        schema.assert_experiment_results(_experiment_row(n_negative=-1))


def test_task_kinds_are_defined_once():
    from riseup.models.tasks import targets

    # Novelty detection adds its task kind last, moving none of the others.
    assert (targets.BINARY, targets.MULTICLASS, schema.REGRESSION, targets.CLUSTERING, targets.NOVELTY) \
        == schema.TASK_KINDS
    assert schema.CLUSTERING == "clustering" and schema.NOVELTY == "novelty"
    assert schema.REGRESSION == "regression" and schema.REGRESSION in schema.OUTPUT_KINDS


def test_scored_rows_carry_each_kinds_target_columns_in_place():
    """The classes form is ``SCORED_ROW_COLUMNS`` itself; a value task's rows carry ``target_value`` in the class's place."""
    assert schema.scored_row_columns("classes") == schema.SCORED_ROW_COLUMNS
    value = schema.scored_row_columns("value")
    at = schema.SCORED_ROW_COLUMNS.index("label_state")
    assert value[:at] == schema.SCORED_ROW_COLUMNS[:at] and value[at] == "target_value"
    assert value[at + 1:] == schema.SCORED_ROW_COLUMNS[at + 2:]
    assert "target_value" not in schema.SCORED_ROW_DTYPES  # the classes form carries no target_value
    assert schema.scored_row_dtypes("classes") == schema.SCORED_ROW_DTYPES
    assert list(schema.scored_row_dtypes("value")) == value and schema.scored_row_dtypes("value")["target_value"] == "float64"
    assert set(schema.METRIC_FAMILIES) == set().union(*(schema.metrics_apply_to(k) for k in schema.OUTPUT_KINDS))
    assert schema.LABEL_KIND_OF_TARGET == {"classes": "state", "value": "value"}
    # Every kind with a target reads a label file; "none" (no labelling) reads none.
    assert set(schema.LABEL_KIND_OF_TARGET) == set(schema.TARGET_COLUMNS) - {"none"}
    assert schema.scored_row_columns("none") == [c for c in schema.SCORED_ROW_COLUMNS
                                                 if c not in ("label_state", "target")]
    assert schema.SCORED_OUTPUT_KINDS == ("probability", "score", "regression", "assignment")
    with pytest.raises(ValueError, match="reserved, not built"):
        schema.scored_row_columns("order")


def test_the_classes_forms_of_the_results_tables_are_the_existing_constants():
    """The classes form is unchanged -- same columns, same order, same dtypes."""
    assert schema.experiment_result_columns("classes") == schema.EXPERIMENT_RESULT_COLUMNS
    assert schema.experiment_result_dtypes("classes") == schema.EXPERIMENT_RESULT_DTYPES
    assert list(schema.experiment_result_dtypes("classes")) == schema.EXPERIMENT_RESULT_COLUMNS
    assert schema.paired_columns("classes") == schema.PAIRED_COLUMNS
    assert schema.paired_dtypes("classes") == schema.PAIRED_DTYPES
    assert list(schema.paired_dtypes("classes")) == schema.PAIRED_COLUMNS
    assert schema.result_count_columns("classes") == ("n_participants", "n_positive", "n_negative")
    # A copy, never the constant itself: a caller editing it changes no contract.
    assert schema.experiment_result_columns("classes") is not schema.EXPERIMENT_RESULT_COLUMNS
    # The balance table has one form (a value task never writes one).
    assert {"n_positive", "n_negative"} <= set(schema.BALANCE_COLUMNS)


def test_a_value_tasks_results_tables_count_the_people_only():
    """A number has no class, so a value task's tables carry no n_positive and no n_negative."""
    assert schema.result_count_columns("value") == ("n_participants",)
    for columns, dtypes, classes in (
            (schema.experiment_result_columns("value"), schema.experiment_result_dtypes("value"),
             schema.EXPERIMENT_RESULT_COLUMNS),
            (schema.paired_columns("value"), schema.paired_dtypes("value"), schema.PAIRED_COLUMNS)):
        assert columns == [c for c in classes if c not in ("n_positive", "n_negative")]
        assert list(dtypes) == columns and dtypes["n_participants"] == "int64"
    for kind in schema.TARGET_COLUMNS:  # every built kind has its counts
        assert schema.result_count_columns(kind)
    for kind in ("order", "ranks"):
        with pytest.raises(ValueError, match="unknown target kind"):
            schema.experiment_result_columns(kind)
        with pytest.raises(ValueError, match="unknown target kind"):
            schema.paired_columns(kind)
        with pytest.raises(ValueError, match="unknown target kind"):
            schema.assert_experiment_results(_experiment_row(), target_kind=kind)
    with pytest.raises(ValueError, match="reserved, not built"):
        schema.result_count_columns("order")


def _value_experiment_row(**overrides) -> pd.DataFrame:
    row = {"analysis_id": "ex-0123456789abcdef", "rung": "classical", "role": "learner", "choice": "chosen",
           "fold": "all", "task_set": None, "stratum": "all", "analysis": "unmatched", "metric": "mae",
           "value": 1.5, "ci_low": 1.0, "ci_high": 2.0, "n_participants": 120, **overrides}
    frame = pd.DataFrame([row])[schema.experiment_result_columns("value")]
    return frame.astype(schema.experiment_result_dtypes("value"))


def _value_paired_row(**overrides) -> pd.DataFrame:
    row = {"analysis_id": "ex-0123456789abcdef", "rung_a": "dummy_mean", "rung_b": "classical", "fold": "all",
           "task_set": None, "stratum": "all", "analysis": "unmatched", "metric": "mae", "value": -0.5,
           "ci_low": -0.8, "ci_high": -0.2, "n_participants": 120, **overrides}
    return pd.DataFrame([row])[schema.paired_columns("value")].astype(schema.paired_dtypes("value"))


def _classes_paired_row() -> pd.DataFrame:
    row = {"analysis_id": "ex-0123456789abcdef", "rung_a": "dummy", "rung_b": "classical", "fold": "all",
           "task_set": None, "stratum": "all", "analysis": "unmatched", "metric": "auroc", "value": 0.2,
           "ci_low": 0.1, "ci_high": 0.3, "n_participants": 120, "n_positive": 40, "n_negative": 80}
    return pd.DataFrame([row])[schema.PAIRED_COLUMNS].astype(schema.PAIRED_DTYPES)


def test_each_results_gate_refuses_the_other_kinds_table():
    """The gates check the kind's counts, with the reason, and never read one kind's table as the other's."""
    schema.assert_experiment_results(_value_experiment_row(), target_kind="value")
    schema.assert_paired(_value_paired_row(), target_kind="value")
    schema.assert_experiment_results(_experiment_row(), target_kind="classes")
    schema.assert_paired(_classes_paired_row())  # the compatibility default is classes
    # A value table carrying the class counts, and a classes table without them, are refused.
    with pytest.raises(schema.SchemaError, match=r"'value' task's table carries \['n_positive', 'n_negative'\]"):
        schema.assert_experiment_results(_experiment_row(), target_kind="value")
    with pytest.raises(schema.SchemaError, match=r"'value' task's table carries"):
        schema.assert_paired(_classes_paired_row(), target_kind="value")
    with pytest.raises(schema.SchemaError, match=r"'classes' task's table lacks \['n_positive', 'n_negative'\]"):
        schema.assert_experiment_results(_value_experiment_row())
    with pytest.raises(schema.SchemaError, match=r"'classes' task's table lacks"):
        schema.assert_paired(_value_paired_row(), target_kind="classes")
    # One class count lost is refused too, never read as a value table.
    with pytest.raises(schema.SchemaError, match=r"lacks \['n_negative'\]"):
        schema.assert_experiment_results(_experiment_row().drop(columns=["n_negative"]))
    with pytest.raises(schema.SchemaError, match=r"carries \['n_negative'\]"):
        schema.assert_experiment_results(_experiment_row().drop(columns=["n_positive"]), target_kind="value")


def test_a_value_rows_floor_and_counts_read_the_people():
    small = _value_experiment_row(n_participants=5)
    schema.assert_experiment_results(small, target_kind="value")
    with pytest.raises(schema.SchemaError, match="20 participants or fewer"):
        schema.assert_experiment_results(small, floor=schema.DISCLOSURE_FLOOR, target_kind="value")
    with pytest.raises(schema.SchemaError, match="20 participants or fewer"):
        schema.assert_experiment_results(_value_experiment_row(n_participants=20), floor=20, target_kind="value")
    schema.assert_experiment_results(_value_experiment_row(n_participants=21), floor=20, target_kind="value")
    with pytest.raises(schema.SchemaError, match="20 participants or fewer"):
        schema.assert_paired(_value_paired_row(n_participants=5), floor=20, target_kind="value")
    with pytest.raises(schema.SchemaError, match="negative"):
        schema.assert_experiment_results(_value_experiment_row(n_participants=-1), target_kind="value")


def test_b_marks_each_rung_once_from_its_two_vocabularies():
    """Leaderboard (b) marks every rung with its role and its place in the overall choice."""
    for role in schema.RESULT_ROLES:
        schema.assert_experiment_results(_experiment_row(role=role, choice="not_chosen"))
    for choice in schema.RESULT_CHOICES:
        schema.assert_experiment_results(_experiment_row(choice=choice))
    with pytest.raises(schema.SchemaError, match="role holds"):
        schema.assert_experiment_results(_experiment_row(role="winner"))
    with pytest.raises(schema.SchemaError, match="choice holds"):
        schema.assert_experiment_results(_experiment_row(choice="best"))
    with pytest.raises(schema.SchemaError, match="null"):
        schema.assert_experiment_results(_experiment_row(role=None))
    two = pd.concat([_experiment_row(), _experiment_row(fold="0", choice="not_chosen")], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="marked once"):
        schema.assert_experiment_results(two)


def test_a_participant_id_that_is_not_path_safe_or_missing_is_refused_and_counted_by_row():
    """``_assert_ids`` matches each distinct id once, and counts every row of an id that fails, and every missing
    one; it never prints an id."""
    import pandas as pd

    run_id = "fit-0123456789abcdef"
    frame = pd.DataFrame({"run_id": pd.array([run_id] * 5, dtype="string"),
                          "participant_id": pd.array(["ok", "a/b", "a/b", "ok2", "fine"], dtype="string"),
                          "date": pd.to_datetime(["2022-01-01", "2022-01-01", "2022-01-02", "2022-01-01",
                                                  "2022-01-01"]),
                          "output": pd.array(["daily.m1"] * 5, dtype="string"), "value": [0.1] * 5})
    with pytest.raises(schema.SchemaError, match=r"2 participant_id\(s\) do not match") as raised:
        schema._assert_ids(frame, "scores")
    assert "a/b" not in str(raised.value)
    missing = frame.assign(participant_id=pd.array(["ok", None, "ok", "ok2", "fine"], dtype="string"))
    with pytest.raises(schema.SchemaError, match=r"1 participant_id\(s\)"):
        schema._assert_ids(missing, "scores")
    schema._assert_ids(frame.loc[frame["participant_id"] != "a/b"], "scores")


def test_a_replicate_rungs_name_has_one_definition():
    """``<rung>@seed<k>`` is composed by the planner and read back by the scorer and a kept reference."""
    import ast
    import pathlib

    from riseup.analysis import experiment as analysis_experiment
    from riseup.models import kept

    assert schema.SEED_RUNG.fullmatch(schema.seed_rung("hgb", 3)).group("base", "seed") == ("hgb", "3")
    assert analysis_experiment.SEED_RUNG is schema.SEED_RUNG
    assert kept.parse_reference(f"ex-0123456789abcdef/{schema.seed_rung('hgb', 3)}") == ("ex-0123456789abcdef", "hgb", 3)
    source = (pathlib.Path(schema.__file__).parent / "experiment.py").read_text(encoding="utf-8")
    spelled = [n.lineno for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant)
               and isinstance(n.value, str) and n.value.startswith("@seed")]
    assert not spelled, f"models/experiment.py spells the replicate suffix at lines {spelled}"


def test_two_scores_tie_within_the_tolerance_absolutely_or_relative_to_their_size():
    """One rule for a search's tie, the overall choice and a permutation draw reaching the real score: 1e-12, absolute
    near 0 (where every bounded score lies), relative for a loss with no bound, elementwise over arrays."""
    import numpy as np

    assert schema.SCORE_TIE_TOLERANCE == 1e-12
    assert bool(schema.scores_tie(0.5833333333333333, 0.5833333333333334))
    assert bool(schema.scores_tie(0.0, 1e-13)) and not bool(schema.scores_tie(0.0, 1e-11))
    assert bool(schema.scores_tie(1e6, 1e6 + 1e-10)) and not bool(schema.scores_tie(1e6, 1e6 + 1e-4))
    assert bool(schema.scores_tie(float("inf"), float("inf"))) and not bool(schema.scores_tie(float("nan"), 0.5))
    inf = float("inf")
    assert not bool(schema.scores_tie(inf, 1.0)) and not bool(schema.scores_tie(inf, -inf))  # as math.isclose
    assert not bool(schema.scores_tie(-inf, -1e300)) and bool(schema.scores_tie(-inf, -inf))
    assert schema.scores_tie(np.array([0.5, 0.5 + 1e-13, 0.6]), 0.5).tolist() == [True, True, False]
