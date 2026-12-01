"""Value label files, session mode.

A **value** file asserts a number per recording session (``label_value``), where a
state file asserts a state (``label_state``). Its kind is read from its columns
(``labeling.label_file_kind``), as its mode is; it passes the same participants
gate, and its own checks (a finite ``float64``, one value per occasion). It is
written by the one writer, sealed in the catalogue, read by ``read_labelling``
with ``kind == "value"`` and no states, and built from a numeric participants
column by ``label_rows_from_columns(kind="value")``. Span-mode values are refused.
Nothing here moves a state file's version, id or entry.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import labeling, schema
from riseup.preprocessing.outcomes import labels


def _values(rows, *, occasions=False):
    """rows: (participant, session[, occasion], value)."""
    frame = pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype="string"),
        "session_id": pd.array([r[1] for r in rows], dtype="string"),
        **({"occasion_id": pd.array([r[2] for r in rows], dtype="string")} if occasions else {}),
        "label_value": np.array([r[-1] for r in rows], dtype="float64"),
    })
    return frame


VALUES = _values([("p1", "s1", 12.0), ("p1", "s2", 4.0), ("p2", "s1", 20.0)])
OCCASIONS = _values([("p1", "dep-a", "visit-1", 12.0), ("p1", "dep-b", "visit-1", 12.0),
                     ("p1", "dep-c", "visit-2", 4.0), ("p2", "dep-d", "visit-1", 20.0)], occasions=True)


# --- the forms and the kind ------------------------------------------------------------------


def test_the_kinds_and_the_value_forms_are_one_definition():
    assert labeling.LABEL_KINDS == ("state", "value")
    assert schema.LABEL_VALUE_COLUMN == "label_value" == labeling.LABEL_VERSION_COLUMNS[5]
    assert labeling.LABEL_FILE_VALUE_SESSION_COLUMNS == ("participant_id", "session_id", "label_value")
    assert labeling.LABEL_FILE_VALUE_OCCASION_COLUMNS == ("participant_id", "session_id", "occasion_id",
                                                          "label_value")
    assert labeling.label_file_columns("session", kind="value") == labeling.LABEL_FILE_VALUE_SESSION_COLUMNS
    assert labeling.label_file_columns("session", occasions=True, kind="value") == \
        labeling.LABEL_FILE_VALUE_OCCASION_COLUMNS
    # The default kind keeps every earlier call's meaning.
    assert labeling.label_file_columns("session") == labeling.LABEL_FILE_SESSION_COLUMNS
    assert labeling.label_file_columns("span") == labeling.LABEL_FILE_COLUMNS
    with pytest.raises(ValueError, match="unknown label kind"):
        labeling.label_file_columns("session", kind="number")


def test_a_span_mode_value_file_is_refused():
    with pytest.raises(ValueError, match="not built"):
        labeling.label_file_columns("span", kind="value")
    spans = pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string"),
                          "label_start": pd.to_datetime(["2022-01-01"]), "label_end": pd.to_datetime(["2022-01-07"]),
                          "label_value": [3.0]})
    with pytest.raises(ValueError, match="span mode.*not built.*session mode only"):
        labeling.label_file_mode(spans)
    with pytest.raises(ValueError, match="label file 'hdrs'.*session mode only"):
        labeling.assert_label_file(spans, name="hdrs")
    with pytest.raises(ValueError, match="not built"):
        labeling.assert_label_file(VALUES, mode="span")


def test_the_kind_is_read_from_the_columns():
    assert labeling.label_file_kind(VALUES) == "value"
    assert labeling.label_file_kind(VALUES.rename(columns={"label_value": "label_state"})) == "state"
    with pytest.raises(ValueError, match="not both"):
        labeling.label_file_kind(VALUES.assign(label_state="x"))
    with pytest.raises(ValueError, match="holds neither"):
        labeling.label_file_kind(VALUES.drop(columns="label_value"))


def test_both_value_forms_read_as_session_mode_in_any_order():
    assert labeling.label_file_mode(VALUES) == "session"
    assert labeling.label_file_mode(VALUES[["label_value", "session_id", "participant_id"]]) == "session"
    assert labeling.label_file_mode(OCCASIONS) == "session"


def test_a_column_set_of_no_form_names_the_value_forms_too():
    with pytest.raises(ValueError, match=r"label_start.*session_id.*label_value"):
        labeling.label_file_mode(VALUES.assign(extra=1))


# --- the gate --------------------------------------------------------------------------------


def test_a_value_file_passes_the_gate_read_or_named():
    labeling.assert_label_file(VALUES)
    labeling.assert_label_file(VALUES, mode="session", name="hdrs_total")
    labeling.assert_label_file(OCCASIONS, name="hdrs_total")


def test_a_value_file_in_another_column_order_is_refused():
    with pytest.raises(ValueError, match="session-mode value label file has exactly the columns.*in that order"):
        labeling.assert_label_file(VALUES[["session_id", "participant_id", "label_value"]], name="hdrs")


@pytest.mark.parametrize("change, message", [
    (lambda f: f.assign(label_value=[12, 4, 20]), r"must be float64 \(a number\), got int64"),
    (lambda f: f.assign(label_value=["12", "4", "20"]), r"must be float64"),
    (lambda f: f.assign(label_value=[True, False, True]), r"must be float64"),
    (lambda f: f.assign(label_value=[12.0, np.nan, 20.0]), r"1 row\(s\) have no 'label_value'.*a missing label is no row"),
    (lambda f: f.assign(label_value=[12.0, np.inf, -np.inf]), r"2 row\(s\) have a 'label_value' that is not finite"),
    (lambda f: f.assign(session_id=pd.array(["s1", None, "s1"], dtype="string")),
     r"1 row\(s\) have no 'session_id'.*never a visit code"),
], ids=["int", "text", "bool", "null", "inf", "no-session"])
def test_what_a_value_file_may_not_hold_is_refused(change, message):
    with pytest.raises(schema.SchemaError, match=message):
        labeling.assert_label_file(change(VALUES.copy()), name="hdrs")


def test_the_participants_gate_holds_a_value_file_to_one_row_per_session_and_its_identifiers():
    twice = pd.concat([VALUES, VALUES.iloc[:1]], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="hdrs"):
        labeling.assert_label_file(twice, name="hdrs")
    with pytest.raises(schema.SchemaError):
        labeling.assert_label_file(VALUES.assign(participant_id=pd.array(["p 1", "p1", "p2"], dtype="string")))


def test_an_occasion_carries_one_value():
    torn = OCCASIONS.copy()
    torn.loc[1, "label_value"] = 13.0
    with pytest.raises(schema.SchemaError, match=r"occasion\(s\) carry two values or more.*one value"):
        labeling.assert_label_file(torn, name="hdrs")
    bad = OCCASIONS.assign(occasion_id=pd.array(["visit 1", "visit-1", "visit-2", "visit-1"], dtype="string"))
    with pytest.raises(schema.SchemaError, match="not an identifier"):
        labeling.assert_label_file(bad, name="hdrs")


def test_the_value_enters_the_version_and_a_state_file_keeps_its_own():
    assert labeling.label_source_version(VALUES) != labeling.label_source_version(
        VALUES.assign(label_value=[12.0, 4.0, 21.0]))
    assert labeling.label_source_version(VALUES) == labeling.label_source_version(VALUES.iloc[::-1])
    as_states = VALUES.drop(columns="label_value").assign(label_state=pd.array(["12", "4", "20"], dtype="string"))
    assert labeling.label_source_version(VALUES) != labeling.label_source_version(as_states)


def test_a_value_file_is_not_converted_to_spans():
    coverage = pd.DataFrame({"participant_id": ["p1"], "session_id": ["s1"], "date": pd.to_datetime(["2022-01-01"])})
    with pytest.raises(ValueError, match="not built"):
        labeling.session_labels_to_spans(VALUES, coverage)


def test_the_range_is_exact_and_takes_no_floor():
    """No new floor in riseup/ (data governance): the range has no floor parameter at all."""
    import inspect

    assert labeling.value_range(pd.Series([3.0, 36.0, 12.5, np.nan])) == "3 to 36"
    assert labeling.value_range(pd.Series([], dtype="float64")) == "no values"
    assert list(inspect.signature(labeling.value_range).parameters) == ["values"]


# --- written, sealed, read ---------------------------------------------------------------------


def test_a_value_file_is_written_sealed_and_read_back_as_a_value_labelling(tmp_path):
    version = labels.write_label_file(tmp_path, "hdrs_total", VALUES[["label_value", "participant_id", "session_id"]],
                                      mode="session", entry={"description": "HDRS-17 total"})
    assert version == labeling.label_source_version(VALUES)
    catalogue = json.loads((tmp_path / "labels" / "_CATALOGUE.json").read_text(encoding="utf-8"))
    assert catalogue == {"files": {"hdrs_total.parquet": {"description": "HDRS-17 total",
                                                          "label_source_version": version}}}
    got = labels.read_labelling(tmp_path, "hdrs_total")
    assert (got.kind, got.mode, got.kept_states, got.selection) == ("value", "session", (), None)
    assert got.category_order == ()  # a number per key: no categories to order
    assert got.labelling_id == labels.labelling_id(version, ())
    assert got.label_source_version == version and got.entry["description"] == "HDRS-17 total"
    pd.testing.assert_frame_equal(got.rows, VALUES)
    listed = labels.list_labellings(tmp_path).set_index("name").loc["hdrs_total"]
    assert listed["label_source_version"] == version and listed["selections"] == []


def test_a_state_file_reads_with_kind_state(tmp_path):
    states = VALUES.drop(columns="label_value").assign(label_state=pd.array(["a", "b", "a"], dtype="string"))
    labels.write_label_file(tmp_path, "mood", states, mode="session")
    assert labels.read_labelling(tmp_path, "mood").kind == "state"


def test_an_occasion_value_file_round_trips(tmp_path):
    version = labels.write_label_file(tmp_path, "hdrs_total", OCCASIONS, mode="session")
    got = labels.read_labelling(tmp_path, "hdrs_total")
    assert got.kind == "value" and got.label_source_version == version
    pd.testing.assert_frame_equal(got.rows, OCCASIONS)


def test_a_value_file_has_no_states_to_select(tmp_path):
    labels.write_label_file(tmp_path, "hdrs_total", VALUES, mode="session")
    for kwargs, given in (({"selection": "primary"}, "selection="), ({"states": ["12"]}, "states=")):
        with pytest.raises(ValueError, match=f"value label file.*holds no states to keep: read it without {given}"):
            labels.read_labelling(tmp_path, "hdrs_total", **kwargs)


@pytest.mark.parametrize("key, value", [("states", ["12"]), ("selections", {"high": {"states": ["20"]}}),
                                        ("control_states", ["4"]), ("primary_control_states", ["4"]),
                                        ("state_descriptions", {"12": "twelve"})])
def test_a_value_files_entry_names_no_state_key(tmp_path, key, value):
    version = labels.write_label_file(tmp_path, "hdrs_total", VALUES, mode="session")
    with pytest.raises(ValueError, match=f"names \\['{key}'\\].*a value file holds none"):
        labels.write_catalogue(tmp_path, {"hdrs_total": {"label_source_version": version, key: value}})
    with pytest.raises(ValueError, match="a value file holds none"):
        labels.write_label_file(tmp_path, "other", VALUES, mode="session", entry={key: value})
    assert not (tmp_path / "labels" / "other.parquet").exists()  # refused before a byte is written
    # A catalogue edited by hand is refused on reading, as the writer refuses it.
    path = tmp_path / "labels" / "_CATALOGUE.json"
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    catalogue["files"]["hdrs_total.parquet"][key] = value
    path.write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="a value file holds none"):
        labels.read_labelling(tmp_path, "hdrs_total")


def test_a_refused_value_write_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="not built"):
        labels.write_label_file(tmp_path, "hdrs", VALUES, mode="span")
    with pytest.raises(ValueError, match="not both"):
        labels.write_label_file(tmp_path, "hdrs", VALUES.assign(label_state="x"), mode="session")
    with pytest.raises(schema.SchemaError, match="not finite"):
        labels.write_label_file(tmp_path, "hdrs", VALUES.assign(label_value=[1.0, np.inf, 2.0]), mode="session")
    assert not (tmp_path / "labels").exists()


@pytest.mark.parametrize("stored", [np.array([12, 4, 20], dtype="int64"), pd.array([12, 4, 20], dtype="Int64"),
                                    np.array([12, 4, 20], dtype="float32")], ids=["int64", "Int64", "float32"])
def test_an_integer_value_column_reads_back_as_float64(tmp_path, stored):
    """An integer or narrower float column is restored to float64 on reading and in the writer."""
    (tmp_path / "labels").mkdir()
    VALUES.assign(label_value=stored).to_parquet(tmp_path / "labels" / "hdrs.parquet")
    got = labels.read_labelling(tmp_path, "hdrs")
    assert str(got.rows["label_value"].dtype) == "float64"
    assert got.label_source_version == labeling.label_source_version(VALUES)
    assert labels.write_label_file(tmp_path, "hdrs2", VALUES.assign(label_value=stored),
                                   mode="session") == labeling.label_source_version(VALUES)


@pytest.mark.parametrize("stored", [["12", "4", "20"], [True, False, True]], ids=["text", "bool"])
def test_a_value_column_that_is_not_a_number_is_refused_never_coerced(tmp_path, stored):
    (tmp_path / "labels").mkdir()
    VALUES.assign(label_value=stored).to_parquet(tmp_path / "labels" / "hdrs.parquet")
    with pytest.raises(schema.SchemaError, match="must be float64"):
        labels.read_labelling(tmp_path, "hdrs")


def test_a_nullable_integer_with_a_missing_value_is_a_row_with_no_value(tmp_path):
    (tmp_path / "labels").mkdir()
    VALUES.assign(label_value=pd.array([12, None, 20], dtype="Int64")).to_parquet(tmp_path / "labels" / "hdrs.parquet")
    with pytest.raises(schema.SchemaError, match=r"1 row\(s\) have no 'label_value'"):
        labels.read_labelling(tmp_path, "hdrs")


# --- built from a numeric participants column ---------------------------------------------------


def _visits(totals, *, sessions=("s1", "s2", "s3", "s4")):
    return pd.DataFrame({
        "participant_id": pd.array(["p1", "p1", "p2", "p3"], dtype="string"),
        "session_id": pd.array(list(sessions), dtype="string"),
        "hdrs_total": pd.array(totals, dtype="Int64"),
        "status": pd.array(["dep", "dep", "ctl", None], dtype="string"),
    })


VISITS = _visits([18, 9, 2, None])
INTEGER = {"hdrs_total": {"Description": "HDRS-17 total at the visit", "Format": "integer"}}


def test_a_numeric_column_builds_a_value_file():
    built = labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=INTEGER, kind="value")
    assert built.kind == "value" and built.mode == "session" and not built.occasions
    assert list(built.rows.columns) == list(labeling.LABEL_FILE_VALUE_SESSION_COLUMNS)
    assert built.rows["label_value"].tolist() == [18.0, 9.0, 2.0] and str(built.rows["label_value"].dtype) == "float64"
    assert built.counts == {"no_value": (1, 1)} and built.unchecked == ()
    assert built.states.empty and built.descriptions == {}
    assert built.entry == {"built_from": {
        "column": "hdrs_total", "kind": "value", "mode": "session",
        "participants_fingerprint": labels.participants_fingerprint(VISITS, column="hdrs_total", qualifiers=[],
                                                                    dictionary=INTEGER, kind="value"),
        "placed_by": labels.PLACED_BY_SESSION_ID}}
    labeling.assert_label_file(built.rows)


def test_units_are_recorded_only_where_the_dictionary_declares_them():
    with_units = {"hdrs_total": {**INTEGER["hdrs_total"], "Units": "points"}}
    built = labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=with_units, kind="value", description="HDRS")
    assert built.entry["units"] == "points" and built.entry["description"] == "HDRS"
    assert "units" not in labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session",
                                                         dictionary=INTEGER, kind="value").entry
    bare = labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=None,
                                          kind="value")
    assert "units" not in bare.entry and bare.unchecked == ("hdrs_total",)


def test_a_numeric_column_without_kind_value_is_refused_naming_the_flag():
    with pytest.raises(ValueError, match=r"read as numeric.*--kind value.*kind=\"value\""):
        labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=INTEGER)


@pytest.mark.parametrize("people, dictionary, message", [
    (VISITS, {"status": {"Levels": {"dep": "Depression", "ctl": "Control"}}}, "read as categorical.*Levels"),
    (VISITS, None, "read as text"),
    (VISITS.assign(status=pd.to_datetime(["2024-01-01"] * 3 + [None])), None, "read as datetime"),
    (VISITS.assign(status=pd.array([True, False, True, None], dtype="boolean")), None, "read as boolean"),
], ids=["categorical", "text", "date", "truth"])
def test_kind_value_on_a_column_that_is_not_a_number_is_refused(people, dictionary, message):
    with pytest.raises(ValueError, match=message):
        labels.label_rows_from_columns(people, column="status", mode="session", dictionary=dictionary,
                                       kind="value")


def test_what_cannot_make_a_value_file_is_refused():
    def build(people=VISITS, **kwargs):
        return labels.label_rows_from_columns(people, column=kwargs.pop("column", "hdrs_total"),
                                              mode=kwargs.pop("mode", "session"), dictionary=None,
                                              kind="value", **kwargs)

    with pytest.raises(ValueError, match="qualifiers.*refused with a value"):
        build(qualifiers=["status"])
    with pytest.raises(ValueError, match="not built"):
        build(mode="span")
    with pytest.raises(ValueError, match="unknown label kind"):
        labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=None,
                                       kind="number")
    with pytest.raises(ValueError, match="names a participant or a session"):
        build(column="session_id")
    with pytest.raises(ValueError, match="nothing to write"):
        build(people=_visits([None] * 4))
    with pytest.raises(ValueError, match=r"1 session\(s\) of 1 participant\(s\) .* a session holds one value"):
        build(people=_visits([18, 9, 2, 5], sessions=("s1", "s1", "s3", "s4")))
    with pytest.raises(schema.SchemaError, match="not finite"):
        build(people=VISITS.assign(hdrs_total=[18.0, np.inf, 2.0, np.nan]))
    with pytest.raises(ValueError, match="beyond its Maximum 52"):
        labels.label_rows_from_columns(_visits([18, 60, 2, None]), column="hdrs_total", mode="session",
                                       dictionary={"hdrs_total": {"Format": "integer", "Maximum": 52}},
                                       kind="value")


def test_store_sessions_count_the_unmatched_values_as_for_states():
    store = pd.DataFrame({"participant_id": ["p1", "p1"], "session_id": ["s1", "s2"]}).astype("string")
    built = labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=None,
                                           kind="value", store_sessions=store)
    assert built.counts["not_in_store"] == (1, 1) and len(built.rows) == 3


def test_the_sessions_table_places_values_and_gives_each_its_occasion():
    from riseup.preprocessing.tables import sessions as sessions_table

    people = pd.DataFrame({
        "participant_id": pd.array(["p1", "p1", "p2"], dtype="string"),
        "session_id": pd.array(["V1", "V2", "V1"], dtype="string"),
        "timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-03-01 10:00", "2024-02-01 09:00"]),
        "hdrs_total": pd.array([18, 9, 2], dtype="Int64"),
    })
    mapped = pd.DataFrame({
        "participant_id": ["p1", "p1", "p1", "p2"], "session_id": ["dep-a", "dep-b", "dep-c", "dep-d"],
        "participants_session_id": ["V1", "V1", "V2", "V1"],
        "participants_timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 10:00", "2024-03-01 10:00",
                                                  "2024-02-01 09:00"])}).astype(schema.SESSIONS_DTYPES)
    built = labels.label_rows_from_columns(people, column="hdrs_total", mode="session", sessions=mapped,
                                           dictionary=INTEGER, kind="value")
    assert built.occasions and built.placed_by == labels.PLACED_BY_SESSIONS_TABLE
    assert list(built.rows.columns) == list(labeling.LABEL_FILE_VALUE_OCCASION_COLUMNS)
    got = built.rows.set_index("session_id")[["occasion_id", "label_value"]].to_dict("index")
    assert got == {"dep-a": {"occasion_id": "occasion-01", "label_value": 18.0},
                   "dep-b": {"occasion_id": "occasion-01", "label_value": 18.0},
                   "dep-c": {"occasion_id": "occasion-02", "label_value": 9.0},
                   "dep-d": {"occasion_id": "occasion-01", "label_value": 2.0}}
    assert built.entry["built_from"]["sessions_fingerprint"] == sessions_table.fingerprint(mapped)
    assert built.counts == {"no_value": (0, 0), "not_placed": (0, 0)}


def test_the_value_fingerprint_follows_the_column_and_its_units():
    def fingerprint(frame=VISITS, dictionary=INTEGER):
        return labels.participants_fingerprint(frame, column="hdrs_total", qualifiers=[], dictionary=dictionary,
                                               kind="value")

    base = fingerprint()
    assert base.startswith("sha256:") and fingerprint(VISITS.iloc[::-1]) == base
    assert fingerprint(VISITS.assign(status="x")) == base  # a column it is not built from
    assert fingerprint(_visits([18, 9, 3, None])) != base
    assert fingerprint(dictionary={"hdrs_total": {**INTEGER["hdrs_total"], "Units": "points"}}) != base
    assert fingerprint(dictionary={"hdrs_total": {"Description": "reworded", "Format": "integer"}}) == base
    # The kind is part of it: the same column read as a state is another file.
    assert labels.participants_fingerprint(VISITS, column="hdrs_total", qualifiers=[], dictionary=INTEGER) != base
    with pytest.raises(ValueError, match="no qualifiers"):
        labels.participants_fingerprint(VISITS, column="hdrs_total", qualifiers=["status"], dictionary=None,
                                        kind="value")


def test_the_value_fingerprint_is_pinned_across_its_refactor():
    """A value label file's catalogue records the fingerprint, so its value never moves.
    The literal was computed before
    ``participants.columns_fingerprint`` took over the hash, on the commit the build started from,
    with::

        uv run python -c "from tests.preprocessing.outcomes import test_value_labels as b; \
            from riseup.preprocessing.outcomes import labels; \
            print(labels.participants_fingerprint(b.VISITS, column='hdrs_total', qualifiers=[], \
                                                  dictionary=b.INTEGER, kind='value'))"
    """
    assert labels.participants_fingerprint(VISITS, column="hdrs_total", qualifiers=[], dictionary=INTEGER,
                                           kind="value") == "sha256:33704c7810e4b89b"


def test_the_state_path_is_unchanged_by_the_kind_argument():
    """A state build with ``kind="state"`` given is the build with the default: one meaning, one entry."""
    people = VISITS.drop(columns="hdrs_total")
    default = labels.label_rows_from_columns(people, column="status", mode="session", dictionary=None)
    given = labels.label_rows_from_columns(people, column="status", mode="session", dictionary=None,
                                           kind="state")
    assert default.kind == given.kind == "state"
    assert json.dumps(default.entry) == json.dumps(given.entry)  # byte for byte, key order included
    assert list(default.entry["built_from"]) == ["column", "qualifiers", "separator", "mode",
                                                 "participants_fingerprint", "placed_by"]
    pd.testing.assert_frame_equal(default.rows, given.rows)
    assert labels.participants_fingerprint(people, column="status", qualifiers=[], dictionary=None) == \
        labels.participants_fingerprint(people, column="status", qualifiers=[], dictionary=None, kind="state")


def test_a_built_value_file_is_written_and_read_as_a_task_reads_it(tmp_path):
    built = labels.label_rows_from_columns(VISITS, column="hdrs_total", mode="session", dictionary=INTEGER, kind="value")
    version = labels.write_label_file(tmp_path, "hdrs_total", built.rows, mode=built.mode, entry=built.entry)
    got = labels.read_labelling(tmp_path, "hdrs_total")
    assert got.kind == "value" and got.label_source_version == version
    assert got.entry == {**built.entry, "label_source_version": version}
