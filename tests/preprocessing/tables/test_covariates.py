"""Tests for ``tables/covariates.py`` -- the supplied covariates table.

The gate, each kind's read rule (absence, staleness, an event's refused limit,
counting), strictly-before, the leakage refusal and its exemption rules, the
content hash, and ``as_of`` at cohort scale.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget
from riseup.preprocessing.tables import covariates as cv
from riseup.preprocessing.tables import participants as pt

FAMILIES = ["condition_a", "condition_b", "condition_c"]

DICTIONARY = {
    "weight": {"kind": "measurement", "unit": "kg", "derived_from": [],
            "description": "Body weight"},
    "event_a": {"kind": "event", "unit": None, "derived_from": ["condition_a"],
                     "description": "First record of condition A"},
    "event_b": {"kind": "event", "unit": None, "derived_from": [],
                     "description": "First record of event B"},
    "contact_day": {"kind": "count", "unit": "days", "derived_from": [*FAMILIES, "group_x"],
                  "description": "A day with a care contact"},
}


def _table(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=schema.COVARIATES_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.astype(schema.COVARIATES_DTYPES)


def _example() -> pd.DataFrame:
    return _table([
        ("p1", "2020-01-01", "weight", 30.0),
        ("p1", "2020-06-01", "weight", 32.0),
        ("p1", "2020-03-01", "event_a", 1.0),
        ("p1", "2020-02-01", "contact_day", 1.0),
        ("p1", "2020-05-01", "contact_day", 1.0),
        ("p1", "2020-06-01", "contact_day", 1.0),
        ("p2", "2019-01-01", "weight", 25.0),
    ])


def _at(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["participant_id", "date"])
    return frame.assign(participant_id=frame["participant_id"].astype("string"),
                        date=pd.to_datetime(frame["date"]).astype("datetime64[ns]"))


def _write(root, table=None, dictionary=None, fmt="parquet"):
    table = _example() if table is None else table
    path = root / f"covariates.{fmt}"
    if fmt == "parquet":
        table.to_parquet(path, index=False)
    else:
        table.to_csv(path, sep="\t" if fmt == "tsv" else ",", index=False, lineterminator="\n")
    (root / "covariates.json").write_text(json.dumps(DICTIONARY if dictionary is None else dictionary), encoding="utf-8", newline="\n")


# --- the schema and discovery -----------------------------------------------


def test_the_schema_declares_the_columns_and_types():
    assert schema.COVARIATES_COLUMNS == ["participant_id", "date", "name", "value"]
    assert schema.COVARIATES_DTYPES == {"participant_id": "string", "date": "datetime64[ns]",
                                        "name": "string", "value": "float64"}


def test_the_stem_generalisation_keeps_the_participants_messages(tmp_path):
    with pytest.raises(FileNotFoundError, match="The participants table is supplied"):
        pt.find_participants_file(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"no covariates\.\{parquet,csv,tsv\}"):
        pt.find_participants_file(tmp_path, stem="covariates")


def test_an_absent_table_is_none_and_unpriced(tmp_path):
    assert cv.find_covariates_file(tmp_path) is None
    assert cv.covariates_bytes(tmp_path) is None
    with pytest.raises(FileNotFoundError, match="supplied by the dataset owner"):
        cv.read_covariates(tmp_path)


def test_the_dictionary_is_never_the_table_and_is_required(tmp_path):
    (tmp_path / "covariates.json").write_text("{}", encoding="utf-8", newline="\n")
    assert cv.find_covariates_file(tmp_path) is None
    _example().to_parquet(tmp_path / "covariates.parquet", index=False)
    (tmp_path / "covariates.json").unlink()
    assert cv.covariates_bytes(tmp_path) is None
    with pytest.raises(FileNotFoundError, match="covariates.json"):
        cv.read_covariates(tmp_path)


def test_several_formats_are_refused(tmp_path):
    _write(tmp_path)
    _write(tmp_path, fmt="csv")
    with pytest.raises(ValueError, match="several covariates files"):
        cv.find_covariates_file(tmp_path)


@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
def test_every_format_reads_back_conformant(tmp_path, fmt):
    _write(tmp_path, fmt=fmt)
    table, dictionary = cv.read_covariates(tmp_path)
    assert dictionary == DICTIONARY
    cv.assert_covariates(table, dictionary)
    pd.testing.assert_frame_equal(table, _example())


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_numeric_looking_id_in_a_text_covariates_file_is_read_as_written(tmp_path, fmt):
    table = _example().assign(participant_id=lambda f: f["participant_id"].map({"p1": "001", "p2": "9001234"}))
    _write(tmp_path, table=table.astype({"participant_id": "string"}), fmt=fmt)
    read, dictionary = cv.read_covariates(tmp_path)
    cv.assert_covariates(read, dictionary)
    assert sorted(read["participant_id"].unique()) == ["001", "9001234"]


def test_a_filesystem_root_reads_identically(tmp_path):
    import pyarrow.fs

    _write(tmp_path)
    local = cv.read_covariates(tmp_path)
    remote = cv.read_covariates(str(tmp_path), filesystem=pyarrow.fs.LocalFileSystem())
    pd.testing.assert_frame_equal(local[0], remote[0])
    assert local[1] == remote[1]


def test_the_read_is_priced_and_refused_over_budget(tmp_path):
    _write(tmp_path)
    n = cv.covariates_bytes(tmp_path)
    expected = (tmp_path / "covariates.parquet").stat().st_size + (tmp_path / "covariates.json").stat().st_size
    assert n == expected
    with pytest.raises(ValueError, match="byte_budget"):
        cv.read_covariates(tmp_path, byte_budget=n - 1)
    cv.read_covariates(tmp_path, byte_budget=n - 1, force_full_read=True)
    cv.read_covariates(tmp_path, byte_budget=n)


def test_a_gs_root_without_a_filesystem_refuses():
    with pytest.raises(ValueError, match="filesystem="):
        cv.find_covariates_file("gs://example-bucket-abc123")


# --- the gate ---------------------------------------------------------------


def test_a_conformant_pair_passes():
    assert cv.check_covariates(_example(), DICTIONARY) == []


@pytest.mark.parametrize("mutate, expected", [
    (lambda t: t.drop(columns=["value"]), "missing required column"),
    (lambda t: t.astype({"value": "int64"}), "wrong dtype"),
    (lambda t: t.assign(participant_id=t["participant_id"].str.replace("p1", "p 1")), "must match"),
    (lambda t: t.assign(date=t["date"] + pd.Timedelta(hours=9)), "midnight"),
    (lambda t: t.assign(value=t["value"].where(t["name"] != "weight", np.inf)), "finite"),
    (lambda t: t.assign(value=t["value"].where(t["name"] != "weight", np.nan)), "finite"),
    (lambda t: pd.concat([t, t.iloc[[0]]], ignore_index=True), "must be unique"),
    (lambda t: t.assign(name=t["name"].str.replace("weight", "height")), "not in covariates.json"),
    (lambda t: t.assign(value=t["value"].where(t["name"] != "contact_day", 2.0)), "value 1.0"),
    (lambda t: t.assign(value=t["value"].where(t["name"] != "event_a", 0.0)), "value 1.0"),
])
def test_the_gate_refuses_each_table_defect(mutate, expected):
    issues = cv.check_covariates(mutate(_example()), DICTIONARY)
    assert any(expected in issue for issue in issues), issues
    with pytest.raises(schema.SchemaError):
        cv.assert_covariates(mutate(_example()), DICTIONARY)


def test_the_gate_never_prints_an_identifier():
    table = _example().assign(participant_id=lambda t: t["participant_id"].str.replace("p1", "p/1"))
    issues = cv.check_covariates(pd.concat([table, table.iloc[[0]]]), DICTIONARY)
    assert issues and not any("p/1" in issue for issue in issues)


@pytest.mark.parametrize("entry, expected", [
    ({"kind": "level", "unit": None, "derived_from": [], "description": "x"}, "kind must be"),
    ({"kind": "event", "unit": 3, "derived_from": [], "description": "x"}, "unit must be"),
    ({"kind": "event", "unit": None, "derived_from": "condition_b", "description": "x"}, "derived_from"),
    ({"kind": "event", "unit": None, "derived_from": [1], "description": "x"}, "derived_from"),
    ({"kind": "event", "unit": None, "derived_from": [], "description": " "}, "description"),
    ({"kind": "event", "unit": None, "derived_from": []}, "keys must be exactly"),
    ({"kind": "event", "unit": None, "derived_from": [], "description": "x", "x": 1}, "keys must be"),
])
def test_the_gate_refuses_each_dictionary_defect(entry, expected):
    issues = cv.check_covariates(_example(), {**DICTIONARY, "other": entry})
    assert any(expected in issue for issue in issues), issues


def test_the_gate_names_columns_names_and_keys_in_words_not_python_lists():
    """The covariates' gate and its dictionary's: names separated by commas, a value that a file holds quoted."""
    (missing,) = cv.check_covariates(_example().drop(columns=["name", "value"]), DICTIONARY)
    assert missing == "covariates: missing required column(s) name, value. Required: participant_id, date, name, value."
    duplicated = cv.check_covariates(pd.concat([_example(), _example().iloc[[0]]], ignore_index=True), DICTIONARY)
    assert any(i.startswith("covariates: key (participant_id, date, name) must be unique") for i in duplicated)
    entries = {**DICTIONARY, "a": {"kind": "event"}, "b": 3,
               "c": {"kind": "level", "unit": None, "derived_from": [], "description": "x"}}
    issues = cv.check_covariates(_example(), entries)
    assert "covariates.json['a']: keys must be exactly kind, unit, derived_from, description, got kind" in issues
    assert "covariates.json['b']: must be a mapping with keys kind, unit, derived_from, description" in issues
    assert "covariates.json['c']: kind must be one of measurement, event, count, got 'level'" in issues
    table = _example().assign(name=lambda t: t["name"].replace({"event_a": "event_b"}))
    table.loc[table["name"] == "event_b", "value"] = 2.0
    assert cv.check_covariates(table, DICTIONARY) == [
        "covariates: an event or count row has value 1.0; 1 row(s) of event_b do not"]
    tokens = _example().astype({"value": object})
    tokens.loc[[0, 6], "value"] = ["NA", "None"]
    assert cv.check_covariates(tokens, DICTIONARY)[0].startswith(
        "covariates: 'value' holds 'NA', 'None' on 2 row(s) of 2 participant(s): ")
    with pytest.raises(cv.CovariateSetError, match="not in covariates.json: bmi, height$"):
        cv.check_set(DICTIONARY, ["weight", "bmi", "height"], FAMILIES)


def test_a_name_ending_in_the_missing_suffix_is_refused():
    entry = {"kind": "event", "unit": None, "derived_from": [], "description": "x"}
    issues = cv.check_covariates(_example(), {**DICTIONARY, "weight__missing": entry})
    assert any("__missing" in issue for issue in issues)


def test_a_dictionary_name_with_no_rows_is_legal():
    entry = {"kind": "event", "unit": None, "derived_from": [], "description": "nobody has it"}
    assert cv.check_covariates(_example(), {**DICTIONARY, "event_c": entry}) == []


# --- check_inputs -----------------------------------------------------------


@pytest.mark.parametrize("inputs, expected", [
    ({}, "names no covariate"),
    ({"height": 10}, "not in covariates.json"),
    ({"event_a": 365}, "is an event"),
    ({"contact_day": None}, "is a count"),
    ({"contact_day": 0}, "whole number"),
    ({"contact_day": 36.5}, "whole number"),
    ({"weight": True}, "whole number"),
    ({"weight": -3}, "whole number"),
])
def test_check_inputs_refuses(inputs, expected):
    with pytest.raises(cv.CovariateSetError, match=expected):
        cv.check_inputs(DICTIONARY, inputs)


def test_check_inputs_accepts_each_kind_s_legal_limits():
    cv.check_inputs(DICTIONARY, {"weight": None, "event_a": None, "contact_day": 100})
    cv.check_inputs(DICTIONARY, {"weight": np.int64(500)})


def test_check_inputs_names_every_problem_at_once():
    with pytest.raises(cv.CovariateSetError) as excinfo:
        cv.check_inputs(DICTIONARY, {"event_a": 1, "contact_day": None})
    assert "is an event" in str(excinfo.value) and "is a count" in str(excinfo.value)


# --- the leakage rule -------------------------------------------------------


def test_set_conflicts_is_the_intersection_and_never_raises_on_one():
    names = ["weight", "event_a", "contact_day"]
    assert cv.set_conflicts(DICTIONARY, names, ["condition_a"]) == {
        "event_a": ["condition_a"], "contact_day": ["condition_a"]}
    assert cv.set_conflicts(DICTIONARY, names, ["group_x", "condition_c"]) == {
        "contact_day": ["condition_c", "group_x"]}
    assert cv.set_conflicts(DICTIONARY, ["weight"], FAMILIES) == {}


def test_check_set_refuses_a_conflict_naming_the_covariate_and_family():
    with pytest.raises(cv.CovariateSetError, match=r"'event_a' is derived from condition_a, which decide"):
        cv.check_set(DICTIONARY, ["weight", "event_a"], ["condition_a"])
    # The same set is allowed where the family decides nothing.
    cv.check_set(DICTIONARY, ["weight", "event_a"], ["condition_c", "group_x"])


def test_check_set_allows_an_exempt_only_set():
    cv.check_set(DICTIONARY, ["contact_day"], ["condition_a"], exempt=["contact_day"])


def test_an_exemption_cannot_ride_inside_a_larger_set():
    with pytest.raises(cv.CovariateSetError, match="only exempt names; not exempt: weight$"):
        cv.check_set(DICTIONARY, ["weight", "contact_day"], ["condition_a"], exempt=["contact_day"])


def test_an_exempt_name_the_set_does_not_read_is_refused():
    with pytest.raises(cv.CovariateSetError, match="does not read: event_a$"):
        cv.check_set(DICTIONARY, ["contact_day"], ["condition_a"], exempt=["contact_day", "event_a"])


def test_check_set_refuses_an_unknown_name_and_a_bare_string():
    with pytest.raises(cv.CovariateSetError, match="not in covariates.json"):
        cv.check_set(DICTIONARY, ["height"], ["condition_b"])
    with pytest.raises(cv.CovariateSetError, match="list of strings"):
        cv.check_set(DICTIONARY, ["weight"], "condition_b")


# --- the read rule ----------------------------------------------------------


INPUTS = {"weight": 365, "event_a": None, "contact_day": 120}


def _read(at_rows, inputs=INPUTS):
    return cv.as_of(_example(), DICTIONARY, _at(at_rows), inputs=inputs)


def test_the_columns_follow_inputs_with_missingness_after_each_measurement():
    out = _read([("p1", "2020-07-01")], inputs={"contact_day": 10, "weight": None, "event_a": None})
    assert list(out.columns) == ["contact_day", "weight", "weight__missing", "event_a"]
    assert (out.dtypes == "float64").all()


def test_a_measurement_is_the_last_value_strictly_before():
    out = _read([("p1", "2020-06-01"), ("p1", "2020-06-02"), ("p1", "2020-01-01")])
    assert out["weight"].tolist()[:2] == [30.0, 32.0]  # the reading ON the day is not seen
    assert np.isnan(out["weight"].iloc[2]) and out["weight__missing"].tolist() == [0.0, 0.0, 1.0]


def test_a_stale_measurement_is_missing():
    # p2's one reading is 2019-01-01. Within 365 days on 2020-01-01; stale a day later.
    out = _read([("p2", "2020-01-01"), ("p2", "2020-01-02")])
    assert out["weight"].iloc[0] == 25.0 and out["weight__missing"].iloc[0] == 0.0
    assert np.isnan(out["weight"].iloc[1]) and out["weight__missing"].iloc[1] == 1.0
    # None reads any age.
    assert _read([("p2", "2030-01-01")], inputs={"weight": None})["weight"].iloc[0] == 25.0


def test_an_event_is_recorded_before_and_strictly_before():
    out = _read([("p1", "2020-03-01"), ("p1", "2020-03-02"), ("p1", "2030-01-01")])
    assert out["event_a"].tolist() == [0.0, 1.0, 1.0]


def test_a_count_counts_the_window_strictly_before():
    # contact days 2020-02-01, 05-01, 06-01; window 120 days.
    out = _read([("p1", "2020-06-01"), ("p1", "2020-06-02"), ("p1", "2020-05-30"), ("p1", "2020-01-01")])
    # 2020-06-01: [2020-02-02, 2020-06-01) holds 05-01 only (02-01 is 121 days back);
    # 2020-05-30: [2020-01-31, 2020-05-30) holds 02-01 and 05-01.
    assert out["contact_day"].tolist() == [1.0, 2.0, 2.0, 0.0]
    # The lower bound is inclusive: exactly max_age_days back counts.
    assert _read([("p1", "2020-05-31")])["contact_day"].iloc[0] == 2.0


def test_a_person_with_no_rows_reads_nan_zero_zero():
    out = _read([("p9", "2020-06-01")])
    assert np.isnan(out["weight"].iloc[0]) and out["weight__missing"].iloc[0] == 1.0
    assert out["event_a"].iloc[0] == 0.0 and out["contact_day"].iloc[0] == 0.0


def test_a_person_s_rows_never_leak_into_the_next_person():
    # p0 sorts before p1 and has no rows; a long window must not reach p1's... nor p1 into p2.
    out = _read([("p0", "2030-01-01"), ("p2", "2020-06-02")], inputs={"weight": None, "contact_day": 100_000})
    assert np.isnan(out["weight"].iloc[0]) and out["contact_day"].tolist() == [0.0, 0.0]
    assert out["weight"].iloc[1] == 25.0


def test_the_index_is_at_s_and_repeats_are_kept():
    at = _at([("p1", "2020-06-02"), ("p1", "2020-06-02"), ("p2", "2020-01-01")])
    at.index = [10, 3, 7]
    out = cv.as_of(_example(), DICTIONARY, at, inputs={"weight": 365})
    assert list(out.index) == [10, 3, 7] and out["weight"].tolist() == [32.0, 32.0, 25.0]


def test_as_of_checks_inputs_first_and_refuses_a_bad_at():
    with pytest.raises(cv.CovariateSetError, match="is an event"):
        cv.as_of(_example(), DICTIONARY, _at([("p1", "2020-01-01")]), inputs={"event_a": 3})
    with pytest.raises(ValueError, match="midnight"):
        cv.as_of(_example(), DICTIONARY,
                 _at([("p1", "2020-01-01 10:00")]), inputs={"weight": None})
    with pytest.raises(ValueError, match="columns"):
        cv.as_of(_example(), DICTIONARY, pd.DataFrame({"participant_id": ["p1"]}), inputs={"weight": None})


def test_as_of_agrees_with_a_loop_on_random_data():
    rng = np.random.default_rng(0)
    people = [f"p{i}" for i in range(40)]
    rows = []
    for name in ("weight", "event_a", "contact_day"):
        for person in people:
            days = rng.choice(np.arange(800), size=rng.integers(0, 6), replace=False)
            if DICTIONARY[name]["kind"] == "event":
                days = days[:1]
            for d in days:
                value = float(rng.normal(28, 4)) if name == "weight" else 1.0
                rows.append((person, pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(d)), name, value))
    table = _table(rows)
    at = _at([(people[rng.integers(0, 40)], pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(d)))
              for d in rng.integers(0, 900, size=300)])
    inputs = {"weight": 200, "event_a": None, "contact_day": 90}
    out = cv.as_of(table, DICTIONARY, at, inputs=inputs)
    for i, (person, date) in enumerate(zip(at["participant_id"], at["date"])):
        mine = table[(table["participant_id"] == person) & (table["date"] < date)]
        weight = mine[(mine["name"] == "weight") & (mine["date"] >= date - pd.Timedelta(days=200))]
        expect_weight = weight.sort_values("date")["value"].iloc[-1] if len(weight) else np.nan
        assert (np.isnan(expect_weight) and np.isnan(out["weight"].iloc[i])) or out["weight"].iloc[i] == expect_weight
        assert out["event_a"].iloc[i] == float((mine["name"] == "event_a").any())
        contacts = mine[(mine["name"] == "contact_day") & (mine["date"] >= date - pd.Timedelta(days=90))]
        assert out["contact_day"].iloc[i] == len(contacts)


def test_as_of_is_fast_on_a_task_s_scale():
    rng = np.random.default_rng(1)
    n_people, n_at = 5_000, 100_000
    people = np.array([f"{1_000_000 + i}" for i in range(n_people)])
    base = np.datetime64("2016-01-01")
    n_rows = 100_000
    names = rng.choice(["weight", "event_b", "contact_day"], size=n_rows)
    table = pd.DataFrame({
        "participant_id": people[rng.integers(0, n_people, size=n_rows)],
        "date": base + rng.integers(0, 3000, size=n_rows).astype("timedelta64[D]"),
        "name": names,
        "value": np.where(names == "weight", rng.normal(28, 4, size=n_rows), 1.0),
    }).drop_duplicates(["participant_id", "date", "name"])
    table = table[~((table["name"] == "event_b")
                    & table.duplicated(["participant_id", "name"]))]
    table = table.astype(schema.COVARIATES_DTYPES)
    at = pd.DataFrame({
        "participant_id": pd.array(people[rng.integers(0, n_people, size=n_at)], dtype="string"),
        "date": (base + rng.integers(0, 3500, size=n_at).astype("timedelta64[D]")).astype("datetime64[ns]"),
    })
    start = time.perf_counter()
    out = cv.as_of(table, DICTIONARY, at, inputs={"weight": 500, "event_b": None, "contact_day": 100})
    assert time.perf_counter() - start < 5.0
    assert len(out) == n_at


# --- source_version ---------------------------------------------------------


def test_source_version_is_sixteen_hex_and_order_independent():
    table = _example()
    version = cv.source_version(table, DICTIONARY, ["weight", "contact_day"])
    assert len(version) == 16 and int(version, 16) >= 0
    shuffled = table.sample(frac=1, random_state=3).reset_index(drop=True)
    assert cv.source_version(shuffled, DICTIONARY, ["contact_day", "weight"]) == version


def test_source_version_moves_with_the_named_rows_and_entries_only():
    table = _example()
    version = cv.source_version(table, DICTIONARY, ["weight"])
    edited = table.assign(value=table["value"].where(~((table["name"] == "weight") & (table["value"] == 25.0)), 25.5))
    assert cv.source_version(edited, DICTIONARY, ["weight"]) != version
    other = table[table["name"] != "contact_day"]
    assert cv.source_version(other, DICTIONARY, ["weight"]) == version
    relabelled = {**DICTIONARY, "weight": {**DICTIONARY["weight"], "description": "changed"}}
    assert cv.source_version(table, relabelled, ["weight"]) != version
    with pytest.raises(cv.CovariateSetError):
        cv.source_version(table, DICTIONARY, ["height"])


def test_the_budget_constant_is_read_at_call_time(tmp_path, monkeypatch):
    _write(tmp_path)
    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    with pytest.raises(ValueError):
        cv.read_covariates(tmp_path)


@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
def test_read_covariates_can_read_only_some_names(tmp_path, fmt):
    _write(tmp_path, fmt=fmt)
    table, dictionary = cv.read_covariates(tmp_path, names=["weight", "contact_day"])
    assert dictionary == DICTIONARY
    expected = _example()
    expected = expected[expected["name"].isin(["weight", "contact_day"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(table.reset_index(drop=True), expected)
    cv.assert_covariates(table, dictionary)
    assert cv.read_covariates(tmp_path, names=[])[0].empty
    with pytest.raises(cv.CovariateSetError, match="list of strings"):
        cv.read_covariates(tmp_path, names="weight")


def _write_text(root, rows, fmt):
    sep = "\t" if fmt == "tsv" else ","
    (root / f"covariates.{fmt}").write_text(
        sep.join(schema.COVARIATES_COLUMNS) + "\n" + "".join(sep.join(row) + "\n" for row in rows),
        encoding="utf-8", newline="\n")
    (root / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_files_date_in_iso_basic_form_is_read_as_that_day(tmp_path, fmt):
    """``20250218`` is the 18th of February 2025, not a number read as nanoseconds after 1970."""
    _write_text(tmp_path, [["p1", "2020-01-01", "weight", "30.0"], ["p2", "20250218", "weight", "32.0"]], fmt)
    table, dictionary = cv.read_covariates(tmp_path)
    assert str(table["date"].dtype) == "datetime64[ns]"
    assert table["date"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2025-02-18")]
    cv.assert_covariates(table, dictionary)


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
@pytest.mark.parametrize("written", ["03/04/2025", "2025", "2025-04-03T00:00:00Z"])
def test_a_text_files_date_in_another_form_is_left_as_written_and_named_by_its_row(tmp_path, fmt, written):
    """Never read as a day it might not be (``03/04/2025`` was read month first, as the 4th of March, and
    passed): the reader leaves the column as written, and the check names the row instead of the type."""
    _write_text(tmp_path, [["p1", "2020-01-01", "weight", "30.0"], ["p1", written, "weight", "31.0"],
                           ["p2", "05/04/2025" if written == "03/04/2025" else "2020-06-01", "weight", "32.0"]], fmt)
    table, dictionary = cv.read_covariates(tmp_path)
    assert table["date"].tolist()[:2] == ["2020-01-01", written]
    problems = cv.check_covariates(table, dictionary)
    [dates] = [p for p in problems if "'date'" in p]
    assert dates.startswith("covariates: 'date' holds a value that is not a calendar date in ISO 8601 without a "
                            "time zone on ")
    assert f"row 2 ({written!r})" in dates
    assert "counting the table's first row as row 1 (the file's first row of values, when every name was read)" in dates
    if written == "03/04/2025":
        assert "on 2 row(s): row 2 ('03/04/2025'), row 3 ('05/04/2025')," in dates
    assert not any("wrong dtype" in p for p in problems), problems
    with pytest.raises(schema.SchemaError, match="'date' holds a value that is not a calendar date"):
        cv.assert_covariates(table, dictionary)


def test_a_date_named_by_its_row_still_lets_the_other_columns_types_be_checked(tmp_path):
    table = _example().astype({"date": object, "value": object})
    table.loc[0, "date"] = "03/04/2025"
    problems = cv.check_covariates(table, DICTIONARY)
    assert len(problems) == 2 and "row 1 ('03/04/2025')" in problems[0]
    assert "wrong dtype(s) -- value: expected 'float64'" in problems[1] and "date:" not in problems[1]
    # With the other types right, the checks that do not read a date still run.
    table = table.astype({"value": "float64"}).assign(name=lambda f: f["name"].replace({"weight": "height"}))
    problems = cv.check_covariates(table, DICTIONARY)
    assert len(problems) == 2 and "row 1 ('03/04/2025')" in problems[0]
    assert problems[1] == "covariates: 1 name(s) not in covariates.json: height"


def test_after_a_read_of_some_names_the_rows_are_the_tables_and_the_words_say_so(tmp_path):
    """``read_covariates(names=)`` keeps some rows, so the table's row 1 need not be the file's first row of values:
    the words count the table's rows and say when they are the file's."""
    _write_text(tmp_path, [["p1", "2020-01-01", "event_a", "1.0"], ["p1", "03/04/2025", "weight", "31.0"]], "csv")
    table, dictionary = cv.read_covariates(tmp_path, names=["weight"])
    [problem] = cv.check_covariates(table, dictionary)
    assert "row 1 ('03/04/2025'), counting the table's first row as row 1 (the file's first row of values, when " \
           "every name was read)" in problem


def test_the_advice_for_a_date_in_another_form_holds_for_a_parquet_file(tmp_path):
    """A parquet file's dates are read by the text files' rule, so the advice is the same, and names its own types."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"participant_id": ["p1"], "date": ["03/04/2025"], "name": ["weight"], "value": [1.0]}),
                   tmp_path / "covariates.parquet")
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    table, dictionary = cv.read_covariates(tmp_path)
    [problem] = cv.check_covariates(table, dictionary)
    assert "row 1 ('03/04/2025')" in problem
    assert ("Write each date in full, as 2025-02-18 or 20250218 with no time of day; a parquet file may store it as a "
            "date or a timestamp instead.") in problem


def test_a_date_column_the_check_cannot_key_is_reported_not_raised(tmp_path):
    """A parquet ``date`` of lists: the check names the rows, and makes no check that would need the value as a key
    (the table's key holds the date)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"participant_id": ["p1", "p1"], "date": pa.array([["2025-02-18"], ["2025-02-18"]]),
                             "name": ["weight", "weight"], "value": [1.0, 2.0]}), tmp_path / "covariates.parquet")
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    table, dictionary = cv.read_covariates(tmp_path)
    [problem] = cv.check_covariates(table, dictionary)
    assert problem.startswith("covariates: 'date' holds a value that is not a calendar date in ISO 8601 without a "
                              "time zone on 2 row(s): row 1 (")


def test_pyarrow_dates_in_a_parquet_file_are_read_as_dates(tmp_path):
    """A frame holding pyarrow's own dates, saved by pandas, reads back in that type: restored, as a label file's."""
    import pyarrow as pa

    table = _example().assign(date=lambda f: pd.array(list(f["date"].dt.date), dtype=pd.ArrowDtype(pa.date32())))
    table.to_parquet(tmp_path / "covariates.parquet", index=False)
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    read, dictionary = cv.read_covariates(tmp_path)
    pd.testing.assert_frame_equal(read, _example())
    assert cv.check_covariates(read, dictionary) == []


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_missing_looking_value_in_a_text_file_is_named_with_the_rule(tmp_path, fmt):
    """A csv covariates table with NA in value reads as text, and the refusal says why."""
    path = tmp_path / f"covariates.{fmt}"
    sep = "\t" if fmt == "tsv" else ","
    path.write_text(sep.join(schema.COVARIATES_COLUMNS) + "\n" + "\n".join(
        sep.join(row) for row in [["p1", "2020-01-01", "weight", "30.0"], ["p1", "2020-06-01", "weight", "NA"],
                                  ["p2", "2019-01-01", "weight", "NA"]]) + "\n", encoding="utf-8", newline="\n")
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    table, dictionary = cv.read_covariates(tmp_path)
    problems = cv.check_covariates(table, dictionary)
    token = [p for p in problems if "'value' holds 'NA' on" in p]
    assert len(token) == 1 and "'value'" in token[0] and "2 row(s) of 2 participant(s)" in token[0]
    assert pt.MISSING_RULE in token[0] and "p1" not in token[0]


# --- types a file did not keep are restored as a label file's are ----------------------------------------------------


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_files_whole_numbers_are_read_as_numbers(tmp_path, fmt):
    """A table of events alone, its ``1`` written without a point: read as integers before, and refused."""
    _write_text(tmp_path, [["p1", "2020-01-01", "event_a", "1"], ["p2", "2020-06-01", "event_b", "1"]], fmt)
    table, dictionary = cv.read_covariates(tmp_path)
    assert str(table["value"].dtype) == "float64" and table["value"].tolist() == [1.0, 1.0]
    assert cv.check_covariates(table, dictionary) == []


def _parquet_dates(form, days):
    import pyarrow as pa

    stamps = pd.to_datetime(pd.Series(days))
    return {"date32": lambda: pa.array(stamps.dt.date.tolist(), pa.date32()),
            "timestamp_us": lambda: pa.array(stamps, pa.timestamp("us")),
            "timestamp_ns": lambda: pa.array(stamps, pa.timestamp("ns")),
            "text": lambda: pa.array(days, pa.string())}[form]()


@pytest.mark.parametrize("names", [None, ["weight"]])
@pytest.mark.parametrize("value_type", ["int64", "int32", "float32", "float64"])
@pytest.mark.parametrize("form", ["date32", "timestamp_us", "timestamp_ns", "text"])
def test_every_form_a_parquet_file_stores_a_date_and_a_number_in_is_read(tmp_path, form, value_type, names):
    import pyarrow as pa
    import pyarrow.parquet as pq

    days = ["2020-01-01", "2020-06-01"]
    pq.write_table(pa.table({"participant_id": ["p1", "p2"], "date": _parquet_dates(form, days),
                             "name": ["weight", "weight"], "value": pa.array([30, 32], getattr(pa, value_type)())}),
                   tmp_path / "covariates.parquet")
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    table, dictionary = cv.read_covariates(tmp_path, names=names)
    pd.testing.assert_frame_equal(table, _table([("p1", days[0], "weight", 30.0), ("p2", days[1], "weight", 32.0)]))
    assert cv.check_covariates(table, dictionary) == []
    # The identity of what was read is the same whatever the file stored: a restored type moves none.
    assert cv.source_version(table, dictionary, ["weight"]) == cv.source_version(
        _table([("p1", days[0], "weight", 30.0), ("p2", days[1], "weight", 32.0)]), DICTIONARY, ["weight"])


@pytest.mark.parametrize("column, stored, problem", [
    ("date", "tz", "'date' holds a value that is not a calendar date"),
    ("date", "number", "'date' holds a value that is not a calendar date"),
    ("value", "text", "value: expected 'float64'"),
    ("value", "truth", "value: expected 'float64'"),
])
def test_a_type_that_is_not_a_date_or_a_number_is_still_refused(tmp_path, column, stored, problem):
    import pyarrow as pa
    import pyarrow.parquet as pq

    arrays = {"date": _parquet_dates("date32", ["2020-01-01"]), "value": pa.array([30.0])}
    arrays[column] = {"tz": lambda: pa.array(pd.to_datetime(["2020-01-01"]), pa.timestamp("ns", tz="UTC")),
                      "number": lambda: pa.array([20200101]), "text": lambda: pa.array(["30"]),
                      "truth": lambda: pa.array([True])}[stored]()
    pq.write_table(pa.table({"participant_id": ["p1"], "name": ["weight"], **arrays}), tmp_path / "covariates.parquet")
    (tmp_path / "covariates.json").write_text(json.dumps(DICTIONARY), encoding="utf-8", newline="\n")
    problems = cv.check_covariates(*cv.read_covariates(tmp_path))
    assert any(problem in p for p in problems), problems
