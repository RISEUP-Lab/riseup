"""``riseup.viz.views.cohort`` -- the participants file, described by measurement.

Specified against the synthetic stranger root (``_fixtures.py``) and small
hand-built frames.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.tables import reduce
from riseup.viz.views import cohort

from . import _fixtures as fx


def _ids(*values: str) -> pd.Series:
    return pd.Series(values, dtype=schema.ID_DTYPE)


def _stranger(n: int = 12, n_visits: int = 1) -> pd.DataFrame:
    return fx.make_participants(fx.participant_ids(n), n_visits=n_visits)


# --- one row per person -----------------------------------------------------


def test_reduction_keeps_agree_disagree_and_missing_apart():
    frame = pd.DataFrame(
        {
            "participant_id": _ids("a", "a", "b", "b", "c"),
            "session_id": pd.Series(["s1", "s2", "s1", "s2", "s1"], dtype="string"),
            "age": pd.array([34, 34, 50, 51, pd.NA], dtype="Int64"),
        }
    )
    reduced = cohort.reduce_participants(frame)

    assert reduced.status["age"].to_dict() == {
        "a": reduce.AGREED,
        "b": reduce.DISAGREED,
        "c": reduce.ABSENT,
    }
    assert reduced.values.loc["a", "age"] == 34
    assert pd.isna(reduced.values.loc["b", "age"])
    assert pd.isna(reduced.values.loc["c", "age"])


def test_reduction_keeps_each_columns_type():
    """``single_or_none_by_group`` returns strings; a number must stay a number."""
    frame = _stranger(n_visits=2)
    reduced = cohort.reduce_participants(frame)
    assert pd.api.types.is_numeric_dtype(reduced.values["alter_jahre"])
    assert pd.api.types.is_float_dtype(reduced.values["hads_gesamt"])
    assert pd.api.types.is_datetime64_any_dtype(reduced.values["letzter_kontakt"])


def test_reduction_handles_a_plain_integer_column():
    """A numpy int64 cannot hold <NA>; the reduction must not choke on it."""
    frame = pd.DataFrame(
        {"participant_id": _ids("a", "a"), "session_id": ["s1", "s2"], "code": [1, 2]}
    )
    reduced = cohort.reduce_participants(frame)
    assert reduced.status.loc["a", "code"] == reduce.DISAGREED


def test_structural_columns_are_left_out_and_reported():
    frame = _stranger(n_visits=2)
    reduced = cohort.reduce_participants(frame)
    assert schema.SESSION_COLUMN not in reduced.values.columns
    assert reduced.left_out == (schema.SESSION_COLUMN,)
    assert reduced.n_participants == 12
    assert reduced.n_rows == 24


def test_every_class_has_one_plain_label():
    assert set(cohort.CLASS_LABELS) == set(cohort.RANK_ORDER)
    assert len(set(cohort.CLASS_LABELS.values())) == len(cohort.CLASS_LABELS)
    assert f"{cohort.ProfileSettings().max_categorical_levels} or fewer" in (
        cohort.CLASS_LABELS[cohort.CATEGORICAL]
    )


def test_label_columns_are_structural():
    for column in (*schema.LABEL_SPAN_COLUMNS, schema.LABEL_STATE_COLUMN):
        assert column in cohort.STRUCTURAL_COLUMNS


def test_a_file_without_participant_id_is_refused():
    with pytest.raises(ValueError, match="participant_id"):
        cohort.reduce_participants(pd.DataFrame({"x": [1]}))


# --- classes ----------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        ([None, None], cohort.EMPTY),
        (["a b c d", "x"], cohort.FREE_TEXT),
        (["2021-05-03", "1999-12-31"], cohort.DATE),
        (["2021-05-03 10:15", "2021-05-04T08:00:00"], cohort.DATE),
        (["same", "same"], cohort.CONSTANT),
        (["NK-01", "NK-02", "NK-03"], cohort.IDENTIFIER),
        (["w", "m", "w", "m"], cohort.BINARY),
        ([True, False, True], cohort.BINARY),
        (["a", "b", "c", "a"], cohort.CATEGORICAL),
        ([0, 1, 2, 3, 0, 1], cohort.CATEGORICAL),
        ([1.5, 2.25, 3.0, 1.5], cohort.CONTINUOUS),
        (list(range(20)), cohort.CONTINUOUS),
        ([f"sn{i % 15}" for i in range(30)], cohort.MANY_LEVEL_TEXT),
    ],
)
def test_classify(values, expected):
    assert cohort.classify(pd.Series(values)) == expected


def test_free_text_wins_over_every_other_class():
    """A column of all-distinct values with one paragraph is prose, not an id."""
    series = pd.Series(["x1", "x2", "the patient reported that the medication"])
    assert cohort.classify(series) == cohort.FREE_TEXT


def test_free_text_needs_only_one_long_value():
    """The mostly-short case a rule about typical values lets through."""
    series = pd.Series(["lithium"] * 50 + ["stopped in January because of side effects"])
    assert cohort.classify(series) == cohort.FREE_TEXT


def test_three_words_is_not_free_text_at_the_default():
    assert cohort.classify(pd.Series(["A 12 B", "C 34 D", "A 12 B"])) != cohort.FREE_TEXT


def test_a_numeric_code_written_as_text_is_not_a_date():
    """A general parser reads ``"12"`` as the 12th of this month."""
    assert cohort.classify(pd.Series(["12", "3", "7", "12"])) == cohort.CATEGORICAL


def test_a_mistyped_year_does_not_turn_a_date_column_into_text():
    series = pd.Series(["1980-01-02", "1063-11-18", "1990-05-06"])
    assert cohort.classify(series) == cohort.DATE


def test_decimals_make_a_small_number_column_continuous():
    assert cohort.classify(pd.Series([1.5, 2.5, 1.5])) == cohort.BINARY  # two values
    assert cohort.classify(pd.Series([1.5, 2.5, 3.5])) == cohort.CONTINUOUS
    assert cohort.classify(pd.Series([1.0, 2.0, 3.0])) == cohort.CATEGORICAL


def test_settings_move_the_thresholds():
    series = pd.Series(list(range(15)))
    assert cohort.classify(series) == cohort.CONTINUOUS
    wide = cohort.ProfileSettings(max_categorical_levels=20)
    assert cohort.classify(series, wide) == cohort.CATEGORICAL

    three_words = pd.Series(["a b c", "d"])
    strict = cohort.ProfileSettings(free_text_min_words=3)
    assert cohort.classify(three_words, strict) == cohort.FREE_TEXT


@pytest.mark.parametrize(
    "kwargs", [{"max_categorical_levels": 2}, {"free_text_min_words": 1}]
)
def test_settings_refuse_nonsense(kwargs):
    with pytest.raises(ValueError):
        cohort.ProfileSettings(**kwargs)


# --- the profile on the stranger root ----------------------------------------


def test_the_stranger_root_is_classified_by_measurement():
    # 40 people, so whole-number ages run past the 12-level categorical limit.
    profile = cohort.profile_participants(_stranger(n=40))
    assert profile.class_of(fx.FREE_TEXT_COLUMN) == cohort.FREE_TEXT
    assert profile.class_of(fx.MOSTLY_SHORT_FREE_TEXT_COLUMN) == cohort.FREE_TEXT
    assert profile.class_of("rauchstatus") == cohort.CONSTANT
    assert profile.class_of("serum_marker") == cohort.EMPTY
    assert profile.class_of("letzter_kontakt") == cohort.DATE
    assert profile.class_of("studienarm") == cohort.BINARY
    assert profile.class_of("kohorte") == cohort.CATEGORICAL
    assert profile.class_of("alter_jahre") == cohort.CONTINUOUS


def test_free_text_is_listed_in_file_order():
    profile = cohort.profile_participants(_stranger())
    assert profile.free_text == (fx.FREE_TEXT_COLUMN, fx.MOSTLY_SHORT_FREE_TEXT_COLUMN)


def test_groupable_columns_come_first_and_withheld_or_empty_last():
    profile = cohort.profile_participants(_stranger())
    columns = profile.columns
    n_groupable = int(columns["groupable"].sum())
    assert n_groupable > 0
    assert columns["groupable"].iloc[:n_groupable].all()
    assert list(columns["column_class"].iloc[-3:]) == [
        cohort.EMPTY,
        cohort.FREE_TEXT,
        cohort.FREE_TEXT,
    ]


def test_ranking_prefers_coverage_within_a_class():
    frame = pd.DataFrame(
        {
            "participant_id": _ids("a", "b", "c", "d"),
            "sparse": ["x", "y", None, None],
            "full": ["x", "y", "x", "y"],
        }
    )
    assert cohort.profile_participants(frame).groupable == ("full",)
    ranked = list(cohort.profile_participants(frame).columns["column"])
    assert ranked.index("full") < ranked.index("sparse")


def test_a_column_with_a_value_per_person_does_not_group():
    """Three people, three ages: categorical by class, but every group is one person."""
    frame = pd.DataFrame(
        {"participant_id": _ids("a", "b", "c"), "age": pd.array([30, 40, 50], dtype="Int64")}
    )
    profile = cohort.profile_participants(frame)
    assert profile.class_of("age") == cohort.CATEGORICAL
    assert profile.groupable == ()


def test_coverage_is_counted_over_people_not_rows():
    """Filled at the first visit only: half the rows, every person."""
    frame = _stranger(n=10, n_visits=2)
    frame.loc[frame["session_id"] == "visit-02", "studienarm"] = None
    row = cohort.profile_participants(frame).columns.set_index("column").loc["studienarm"]
    assert row["coverage"] == 1.0
    assert row["n_filled"] == 10
    assert row["n_rows_filled"] == 10


def _two_identical_visits(n: int) -> pd.DataFrame:
    """Every person's second visit repeats the first, so the rows agree."""
    one = _stranger(n=n)
    return pd.concat(
        [one.assign(session_id="visit-01"), one.assign(session_id="visit-02")],
        ignore_index=True,
    )


def test_disagreement_is_counted_not_hidden():
    frame = _two_identical_visits(10)
    frame.loc[frame.index[-1], "alter_jahre"] = 999
    row = cohort.profile_participants(frame).columns.set_index("column").loc["alter_jahre"]
    assert row["n_disagree"] == 1
    assert row["n_filled"] + row["n_disagree"] + row["n_missing"] == 10


def test_prose_on_a_disagreeing_visit_still_makes_a_column_free_text():
    """Detection reads the rows, so reduction cannot launder a paragraph away."""
    frame = pd.DataFrame(
        {
            "participant_id": _ids("a", "a", "b"),
            "session_id": ["s1", "s2", "s1"],
            "note": ["ok", "long description of how the visit went", "ok"],
        }
    )
    assert cohort.profile_participants(frame).class_of("note") == cohort.FREE_TEXT


def test_a_profile_carries_its_settings_and_names_what_it_left_out():
    settings = cohort.ProfileSettings(max_categorical_levels=5)
    profile = cohort.profile_participants(_stranger(n_visits=2), settings)
    assert profile.settings is settings
    assert profile.left_out == (schema.SESSION_COLUMN,)
    with pytest.raises(KeyError, match="structural"):
        profile.class_of(schema.SESSION_COLUMN)


# --- describing one column ---------------------------------------------------


def test_describe_a_continuous_column():
    frame = pd.DataFrame(
        {"participant_id": _ids("a", "b", "c", "d"), "score": [1.5, 2.5, 3.5, None]}
    )
    d = cohort.describe_column(frame, "score")
    assert (d.n_participants, d.n_filled, d.n_missing) == (4, 3, 1)
    assert d.statistics["mean"] == pytest.approx(2.5)
    assert d.statistics["median"] == pytest.approx(2.5)
    assert d.statistics["min"] == 1.5 and d.statistics["max"] == 3.5
    assert len(d.values) == 3
    assert d.levels is None


def test_sd_of_one_value_is_not_defined_rather_than_zero():
    """The class is read from every row (three decimals: continuous), the
    statistics from people -- and only one person has an agreed value."""
    d = cohort.describe_column(
        pd.DataFrame(
            {
                "participant_id": _ids("a", "a", "b", "c"),
                "session_id": ["s1", "s2", "s1", "s1"],
                "score": [1.5, 2.25, 3.75, None],
            }
        ),
        "score",
    )
    assert d.column_class == cohort.CONTINUOUS
    assert d.n_filled == 1 and d.n_disagree == 1
    assert d.statistics["sd"] is None


def test_describe_a_categorical_column_counts_over_everyone():
    frame = pd.DataFrame(
        {"participant_id": _ids("a", "b", "c", "d"), "sex": ["F", "F", "M", None]}
    )
    d = cohort.describe_column(frame, "sex")
    assert d.levels.to_dict("list") == {
        "level": ["F", "M"],
        "count": [2, 1],
        "percent": [50.0, 25.0],
    }
    assert d.n_missing == 1  # the remaining 25 %


def _visits() -> pd.DataFrame:
    """Three people: one seen twice with two severities, one twice with one, one once."""
    return pd.DataFrame(
        {
            "participant_id": _ids("a", "a", "b", "b", "c"),
            "session_id": ["s1", "s2", "s1", "s2", "s1"],
            "severity": ["0", "2", "1", "1", None],
        }
    )


def test_counted_over_visits_each_row_counts_once():
    """Over people, a's two severities differ; over visits, each is a visit of its own."""
    people = cohort.describe_column(_visits(), "severity")
    visits = cohort.describe_column(_visits(), "severity", count=cohort.COUNT_VISITS)

    assert (people.unit, people.n_participants, people.n_filled, people.n_disagree) == (
        cohort.COUNT_PEOPLE, 3, 1, 1)
    assert (visits.unit, visits.n_participants, visits.n_filled, visits.n_disagree) == (
        cohort.COUNT_VISITS, 5, 4, 0)
    assert visits.n_missing == 1
    assert dict(zip(visits.levels["level"], visits.levels["count"])) == {"1": 2, "0": 1, "2": 1}
    assert visits.n_participants == visits.n_filled + visits.n_disagree + visits.n_missing


def test_the_class_is_the_columns_whatever_is_counted():
    people = cohort.describe_column(_visits(), "severity")
    visits = cohort.describe_column(_visits(), "severity", count=cohort.COUNT_VISITS)
    assert people.column_class == visits.column_class


def test_an_unknown_count_is_refused():
    with pytest.raises(ValueError, match="count must be one of"):
        cohort.describe_column(_visits(), "severity", count="rows")


def test_describe_a_date_written_as_text_counts_unreadable_values():
    frame = pd.DataFrame(
        {
            "participant_id": _ids("a", "b", "c"),
            "born": ["1980-01-02", "1063-11-18", "1990-05-06"],
        }
    )
    d = cohort.describe_column(frame, "born")
    assert d.column_class == cohort.DATE
    assert d.n_filled == 3 and d.n_unreadable == 1
    assert d.earliest == pd.Timestamp("1980-01-02")
    assert d.latest == pd.Timestamp("1990-05-06")


@pytest.mark.parametrize("column", [fx.FREE_TEXT_COLUMN, fx.MOSTLY_SHORT_FREE_TEXT_COLUMN])
def test_describing_free_text_returns_no_values(column):
    d = cohort.describe_column(_stranger(), column)
    assert d.values_withheld
    assert d.values is None and d.levels is None and d.statistics is None
    assert d.n_filled == 12


def test_describing_a_structural_or_unknown_column_is_refused():
    with pytest.raises(KeyError, match="structural"):
        cohort.describe_column(_stranger(n_visits=2), schema.SESSION_COLUMN)
    with pytest.raises(KeyError, match="no column"):
        cohort.describe_column(_stranger(), "nope")


def test_counts_always_add_up_to_the_cohort():
    frame = _two_identical_visits(10)
    frame.loc[frame.index[-1], "kohorte"] = "west"
    for column in frame.columns:
        if column in cohort.STRUCTURAL_COLUMNS:
            continue
        d = cohort.describe_column(frame, column)
        assert d.n_filled + d.n_disagree + d.n_missing == d.n_participants == 10


# --- the head of the file ------------------------------------------------------


def test_the_head_withholds_free_text_and_says_so():
    head = cohort.participants_head(_stranger(n_visits=2), 5)
    assert head.withheld == (fx.FREE_TEXT_COLUMN, fx.MOSTLY_SHORT_FREE_TEXT_COLUMN)
    assert not set(head.withheld) & set(head.rows.columns)
    assert len(head.rows) == 5


def test_the_head_is_the_file_as_supplied_not_reduced():
    frame = _stranger(n=3, n_visits=2)
    head = cohort.participants_head(frame, 6)
    assert list(head.rows["session_id"]) == list(frame["session_id"])


def test_opting_in_shows_free_text():
    head = cohort.participants_head(_stranger(), 3, include_free_text=True)
    assert head.withheld == ()
    assert fx.FREE_TEXT_COLUMN in head.rows.columns


def test_the_head_refuses_a_negative_count():
    with pytest.raises(ValueError):
        cohort.participants_head(_stranger(), -1)
