"""Tests for ``tables/participants.py`` -- the supplied participants file.

The table is validated, not built: these tests are about what a dataset owner
must hand over, and about the checks having teeth against a file that does not
yet conform.
"""

import json

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.tables import participants as pt


def _frame(n=2, participant_ids=None, timestamp=True, **overrides):
    """A conformant participants frame.

    ``timestamp=False`` drops the column: it is optional, and a file with one
    row per recording is exactly that shape.
    """
    ids = participant_ids if participant_ids is not None else ["sub-001"] * n
    data = {"participant_id": ids}
    if timestamp:
        data["timestamp"] = pd.date_range("2026-01-01", periods=len(ids), freq="30D")
    df = pd.DataFrame(data)
    df = df.astype({c: t for c, t in schema.PARTICIPANT_DTYPES.items() if c in df.columns})
    for key, value in overrides.items():
        df[key] = value
    return df


def _write(root, frame, fmt="parquet"):
    path = root / f"participants.{fmt}"
    if fmt == "parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, sep={"csv": ",", "tsv": "\t"}[fmt], index=False, lineterminator="\n")
    return path


# --- discovery ---------------------------------------------------------------


@pytest.mark.parametrize("fmt", pt.SUPPORTED_FORMATS)
def test_each_supported_format_is_found_and_conformant(tmp_path, fmt):
    _write(tmp_path, _frame(), fmt)
    assert pt.find_participants_file(tmp_path).name == f"participants.{fmt}"
    assert pt.validate_participants_file(tmp_path) == []


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_numeric_looking_id_in_a_text_file_is_read_as_written(tmp_path, fmt):
    # A text file cannot say an id is text, so the reader reads the identifiers as text:
    # 9001234 stays an id, quoted or not, and a zero-padded 001 or 02 keeps its zeros.
    sep = "\t" if fmt == "tsv" else ","
    rows = ["participant_id,session_id,age", '9001234,1,42', '"9001235",1,43', "001,02,44"]
    (tmp_path / f"participants.{fmt}").write_text("\n".join(r.replace(",", sep) for r in rows) + "\n", encoding="utf-8", newline="\n")
    frame = pt.read_participants(tmp_path)
    assert str(frame["participant_id"].dtype) == schema.ID_DTYPE
    assert frame["participant_id"].tolist() == ["9001234", "9001235", "001"]
    assert frame["session_id"].tolist() == ["1", "1", "02"]
    assert pt.check_participants(frame) == []


def test_a_root_without_a_participants_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="supplied by the dataset owner"):
        pt.find_participants_file(tmp_path)


def test_several_participants_files_are_refused_rather_than_chosen_between(tmp_path):
    # Picking one silently would make an arbitrary choice look like the
    # study's.
    _write(tmp_path, _frame(), "csv")
    _write(tmp_path, _frame(), "parquet")
    with pytest.raises(ValueError, match="several participants files"):
        pt.find_participants_file(tmp_path)


def test_an_unsupported_extension_is_named_as_the_reason(tmp_path):
    (tmp_path / "participants.xlsx").write_bytes(b"not a spreadsheet")
    with pytest.raises(FileNotFoundError, match=r"participants\.xlsx"):
        pt.find_participants_file(tmp_path)


def test_the_json_dictionary_is_never_read_as_the_table(tmp_path):
    # participants.json documents the columns; reading it as the table would
    # substitute metadata for content.
    (tmp_path / "participants.json").write_text(json.dumps({"age": {"Units": "years"}}), encoding="utf-8", newline="\n")
    with pytest.raises(FileNotFoundError):
        pt.find_participants_file(tmp_path)


def test_discovery_failures_are_reported_as_issues_not_raised(tmp_path):
    issues = pt.validate_participants_file(tmp_path)
    assert len(issues) == 1
    assert "participants" in issues[0]


def test_a_folder_that_does_not_exist_is_told_so_in_words(tmp_path):
    """Not Python's "[Errno 2] No such file or directory", from the listing that looks for a file of another
    extension."""
    missing = tmp_path / "no-such-folder"
    assert pt.validate_participants_file(missing) == [f"no such dataset folder: {missing}"]
    with pytest.raises(FileNotFoundError, match="^no such dataset folder: "):
        pt.read_participants(missing)


# --- reading -----------------------------------------------------------------


def test_text_formats_get_their_timestamp_type_restored(tmp_path):
    # csv/tsv carry no type information; the datetime is restored, exactly as
    # io/canonical.py does on read.
    _write(tmp_path, _frame(), "csv")
    frame = pt.read_participants(tmp_path)
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])


def _dated(root, values, fmt="csv", column="timestamp"):
    """A participants file of one participant whose ``column`` holds ``values`` as written."""
    sep = {"csv": ",", "tsv": "\t"}[fmt]
    (root / f"participants.{fmt}").write_text(
        f"participant_id{sep}{column}\n" + "".join(f"sub-001{sep}{v}\n" for v in values), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_file_reads_its_dates_as_iso_8601(tmp_path, fmt):
    """ISO 8601's basic form is a date, not a number of nanoseconds after 1970; dates and dates with a time of
    day may share a column."""
    _dated(tmp_path, ["20250218", "2025-02-19", "2025-02-20 09:30:00", "2025-02-21T09:30:00"], fmt)
    frame = pt.read_participants(tmp_path)
    assert str(frame["timestamp"].dtype) == "datetime64[ns]"
    assert frame["timestamp"].tolist() == [pd.Timestamp(day) for day in (
        "2025-02-18", "2025-02-19", "2025-02-20 09:30", "2025-02-21 09:30")]
    assert pt.validate_participants_file(tmp_path) == []


def test_a_date_in_another_form_is_left_as_text_and_named_by_its_row(tmp_path):
    _dated(tmp_path, ["2025-02-18", "03/04/2025", "13/02/2025"])
    frame = pt.read_participants(tmp_path)
    assert frame["timestamp"].tolist() == ["2025-02-18", "03/04/2025", "13/02/2025"]
    [issue] = pt.validate_participants_file(tmp_path)
    assert ("'timestamp' holds a value that is not a calendar date in ISO 8601 without a time zone on 2 row(s): "
            "row 2 ('03/04/2025'), row 3 ('13/02/2025'), counting the first row of values as row 1.") in issue
    assert issue.endswith("Write each date in full, as 2025-02-18 or 20250218, or with a time of day as "
                          "2025-02-18 09:30 or 2025-02-18T09:30:00, with no time zone.")


def test_a_time_zone_is_left_as_text_as_before_and_named_by_its_row(tmp_path):
    """No time zone was read before (the column was left as text); none is now, and its rows are named."""
    _dated(tmp_path, ["2025-02-18T09:30:00", "2025-02-19T09:30:00+01:00", "2025-02-20T09:30:00Z"])
    assert pt.read_participants(tmp_path)["timestamp"].dtype == object
    [issue] = pt.validate_participants_file(tmp_path)
    assert "on 2 row(s): row 2 ('2025-02-19T09:30:00+01:00'), row 3 ('2025-02-20T09:30:00Z')," in issue


def test_rows_beyond_the_first_few_are_counted_in_every_date_column(tmp_path):
    rows = pd.DataFrame({"participant_id": ["sub-001"] * 7, "label_start": [f"0{d}/03/2025" for d in range(1, 8)],
                         "label_end": [f"2025-03-0{d}" for d in range(1, 8)], "label_state": ["episode"] * 7})
    rows.to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    [issue] = pt.validate_participants_file(tmp_path)
    assert "'label_start' holds a value that is not a calendar date in ISO 8601 without a time zone on 7 row(s)" in issue
    assert "row 5 ('05/03/2025'), and 2 more," in issue and "'label_end'" not in issue


#: Every form a date column of a tsv or csv is read from, with the date it is read as.
_READ_FORMS = [
    ("2025-02-18", "2025-02-18"),
    ("20250218", "2025-02-18"),
    ("2025-02-18 09:30", "2025-02-18 09:30"),
    ("2025-02-18T09:30", "2025-02-18 09:30"),
    ("2025-02-18 09:30:15", "2025-02-18 09:30:15"),
    ("2025-02-18T09:30:15.250", "2025-02-18 09:30:15.250"),
]

#: Forms pandas' own ISO 8601 reader would take, or misread, and the participants file does not.
_UNREAD_FORMS = [
    "2025",  # a year alone: pandas reads 1 January
    "2025-02",  # a year and month: pandas reads the 1st
    "2025/02/18",  # not ISO 8601's separator
    "2025.02.18",
    "2025-2-18",  # unpadded
    "2025-02-18T09",  # an hour alone
    "2025-02-18T0930",  # a basic time after an extended date
    "20250218T09:30",  # a time after a basic date: ISO 8601 does not mix the two forms
    "20250218T093000",
    "2025-02-18T09:30:00Z",  # a time zone
    "2025-02-18T09:30:00+01:00",
    "2025-W08-2",  # a week date
    "2025-049",  # an ordinal date
    " 2025-02-18",  # a space pandas would read past
    "03/04/2025",
]


@pytest.mark.parametrize("column", ["timestamp", "label_start", "label_end"])
@pytest.mark.parametrize(("written", "read"), _READ_FORMS)
def test_each_form_of_a_full_iso_date_is_read_in_every_date_column(tmp_path, written, read, column):
    _dated(tmp_path, [written], column=column)
    frame = pt.read_participants(tmp_path)
    assert str(frame[column].dtype) == "datetime64[ns]"
    assert frame[column].tolist() == [pd.Timestamp(read)]
    assert not pt._unread_dates(frame)


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
@pytest.mark.parametrize("column", ["timestamp", "label_start", "label_end"])
@pytest.mark.parametrize("written", _UNREAD_FORMS)
def test_a_date_not_written_in_full_in_iso_8601_is_left_as_text_and_named(tmp_path, written, column, fmt):
    """Beside a date that reads, so the column is left as text because of this value alone."""
    _dated(tmp_path, ["2025-02-17", written], fmt, column=column)
    frame = pt.read_participants(tmp_path)
    assert frame[column].tolist() == ["2025-02-17", written]
    [issue] = pt.validate_participants_file(tmp_path)
    assert (f"{column!r} holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): "
            f"row 2 ({written!r}), counting the first row of values as row 1.") in issue


def test_a_label_date_is_not_offered_a_time_of_day_the_gate_refuses(tmp_path):
    """A label date is a whole day: the advice offers a time of day only where ``timestamp`` is at fault."""
    rows = pd.DataFrame({"participant_id": ["sub-001", "sub-001"], "label_state": ["episode", "episode"],
                         "label_start": ["2025/02/18", "2025-03-01"], "label_end": ["2025-02-20", "2025-03-05"]})
    rows.to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    [issue] = pt.validate_participants_file(tmp_path)
    assert issue.endswith("counting the first row of values as row 1. Write each date in full, as 2025-02-18 or "
                          "20250218, with no time of day.")
    rows["timestamp"] = ["2025-02-18", "18/02/2025"]
    rows.to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    [issue] = pt.validate_participants_file(tmp_path)
    assert issue.endswith("Write each date in full, as 2025-02-18 or 20250218, or, in 'timestamp' only, with a time "
                          "of day as 2025-02-18 09:30 or 2025-02-18T09:30:00, with no time zone.")


@pytest.mark.parametrize(("values", "read"), [
    (pd.Series(["2025-02-18", "20250219", None], dtype=object), ["2025-02-18", "2025-02-19", None]),
    (pd.Series(["2025-02-18", pd.NA], dtype="string"), ["2025-02-18", None]),
    (pd.Series(pd.to_datetime(["2025-02-18"]).date, dtype=object), ["2025-02-18"]),  # date32, as pandas reads it
    (pd.Series(pd.to_datetime(["2025-02-18"]).astype("datetime64[us]")), ["2025-02-18"]),
    (pd.Series([None, None], dtype=object), [None, None]),
    (pd.Series([float("nan")]), [None]),
    (pd.Series(pd.to_datetime(["2025-02-18", None]).date, dtype="date32[pyarrow]"), ["2025-02-18", None]),
    (pd.Series(pd.to_datetime(["2025-02-18"])).astype("timestamp[us][pyarrow]"), ["2025-02-18"]),
])
def test_the_one_date_rule_reads_iso_text_and_date_types(values, read):
    dates = pt.dates_as_written(values)
    assert pd.api.types.is_datetime64_dtype(dates.dtype)
    assert dates.tolist() == [pd.NaT if r is None else pd.Timestamp(r) for r in read]


@pytest.mark.parametrize("values", [
    pd.Series([20250218, 20250219]),  # an integer: never a date, as pandas would read nanoseconds
    pd.Series([20250218.0, None]),
    pd.Series(["2025-02-18", 20250219], dtype=object),
    pd.Series([True]),
    pd.Series(["2025-02-18", "03/04/2025"]),
    pd.Series(pd.to_datetime(["2025-02-18"]).tz_localize("UTC")),
    pd.Series(pd.to_datetime(["2025-02-18"])).astype("timestamp[us, tz=UTC][pyarrow]"),
    pd.Series([" 2025-02-18"]),  # a space, which pandas would read past
    pd.Series([["2025-02-18"], None], dtype=object),  # a value that cannot be a key, named rather than raised
])
def test_the_one_date_rule_reads_no_number_text_in_another_form_or_time_zone(values):
    assert pt.dates_as_written(values) is None
    words = pt.unread_dates_named(values, "date")
    assert words is not None and words.startswith("'date' holds a value that is not a calendar date in ISO 8601")
    assert "row 1 ('2025-02-18')" not in words


def test_the_dates_of_a_parquet_file_are_its_own(tmp_path):
    """A parquet file stores dates as dates: none is read from text, so the form of text has nothing to say."""
    frame = pd.DataFrame({"participant_id": ["sub-001", "sub-001"],
                          "timestamp": pd.to_datetime(["2025-01-01", "2025-02-01"])})
    frame.to_parquet(tmp_path / "participants.parquet", index=False)
    read = pt.read_participants(tmp_path)
    assert read["timestamp"].tolist() == frame["timestamp"].tolist()
    assert pt.validate_participants_file(tmp_path) == []


@pytest.mark.parametrize("given", ["the file itself", "a path through it"])
def test_a_file_given_as_the_dataset_folder_is_answered_not_raised(tmp_path, given):
    """Every problem the validator knows is returned; the reader still raises, since it has no list to return."""
    (tmp_path / "participants.csv").write_text("participant_id\nsub-001\n", encoding="utf-8", newline="\n")
    root = tmp_path / "participants.csv"
    if given == "a path through it":
        root = root / "inside"
    [issue] = pt.validate_participants_file(root)
    assert issue == (f"{root} is not a folder: give the dataset folder that holds the participants file, "
                     "not a file")
    with pytest.raises(NotADirectoryError):
        pt.read_participants(root)


def test_a_missing_participant_id_is_reported_before_a_date(tmp_path):
    (tmp_path / "participants.csv").write_text("person,timestamp\nsub-001,03/04/2025\n", encoding="utf-8", newline="\n")
    [issue] = pt.validate_participants_file(tmp_path)
    assert "missing required column" in issue


def test_an_empty_timestamp_leaves_the_column_one_of_dates(tmp_path):
    """The reader's part: an empty cell is a missing date, not text. What the gate says of it is the gate's."""
    _dated(tmp_path, ["2025-02-18", ""])
    frame = pt.read_participants(tmp_path)
    assert str(frame["timestamp"].dtype) == "datetime64[ns]" and frame["timestamp"].isna().tolist() == [False, True]


def test_a_parquet_file_keeps_its_own_types_and_the_type_check(tmp_path):
    pd.DataFrame({"participant_id": ["sub-001"], "timestamp": ["03/04/2025"]}).to_parquet(
        tmp_path / "participants.parquet", index=False)
    assert pt.read_participants(tmp_path)["timestamp"].tolist() == ["03/04/2025"]
    [issue] = pt.validate_participants_file(tmp_path)
    assert "timestamp: expected 'datetime64[ns]'" in issue


def test_study_columns_are_read_through_untouched(tmp_path):
    _write(tmp_path, _frame(participant_id=["sub-001", "sub-002"], age=[36, 29]))
    frame = pt.read_participants(tmp_path)
    assert frame["participant_id"].tolist() == ["sub-001", "sub-002"]
    assert frame["age"].tolist() == [36, 29]
    assert pt.check_participants(frame) == []


# --- the structural checks ---------------------------------------------------


def test_a_conformant_frame_has_no_issues():
    assert pt.check_participants(_frame()) == []


def test_an_empty_frame_conforms():
    # "No rows" is a legitimate state, consistent with every other gate.
    assert pt.check_participants(_frame().iloc[0:0]) == []


def test_the_missing_core_column_is_the_only_issue_reported():
    # `participant_id` is now the ONLY required column, so it is the only one
    # this check can be parametrized over -- see the timestamp tests below.
    issues = pt.check_participants(_frame().drop(columns=["participant_id"]))
    assert len(issues) == 1
    assert "participant_id" in issues[0]


def test_a_legacy_person_id_column_does_not_satisfy_the_key():
    # The key was once `person_id`, with a study's own `participant_id` an
    # extra column alongside it; the two swapped roles, and a file still written
    # the old way must be told so rather than silently accepted with no key at
    # all.
    frame = _frame().drop(columns=["participant_id"])
    frame["person_id"] = [1, 2]
    issues = pt.check_participants(frame)
    assert len(issues) == 1 and "participant_id" in issues[0]


def test_a_duplicate_key_is_reported():
    frame = _frame(n=2)
    frame.loc[frame.index[1], "timestamp"] = frame.loc[frame.index[0], "timestamp"]
    assert any("must be unique" in i for i in pt.check_participants(frame))


def test_timestamps_unsorted_within_a_person_are_reported():
    frame = _frame(n=3)
    frame.loc[frame.index[2], "timestamp"] = pd.Timestamp("2025-01-01")
    assert any("monotonic" in i for i in pt.check_participants(frame))


def test_assert_participants_raises_with_every_issue():
    with pytest.raises(schema.SchemaError, match="does not conform"):
        pt.assert_participants(_frame().drop(columns=["participant_id"]))


def test_assert_participants_is_silent_when_conformant():
    pt.assert_participants(_frame())


# --- the long shape, and what session_id is for ------------------------------


def test_several_rows_per_person_is_the_point_of_the_table():
    # A participant whose clinical status changes gets one row per change --
    # which is what the long shape exists for.
    frame = _frame(n=4, status=["well", "prodrome", "episode", "recovered"])
    assert pt.check_participants(frame) == []


def test_one_row_per_person_is_the_degenerate_long_case():
    assert pt.check_participants(
        _frame(participant_ids=["sub-001", "sub-002", "sub-003"])
    ) == []


def test_a_multi_session_subject_conforms(tmp_path):
    # The case flagged while the package still *built* this table: one subject listed once per session collided on the key,
    # because adapt_participants stamped every row at one recording start.
    # A supplied file carries its own timestamps, so it simply conforms.
    frame = _frame(
        participant_ids=["sub-001", "sub-001"],
        session_id=pd.array(["ses-001", "ses-002"], dtype="string"),
    )
    assert pt.check_participants(frame) == []


def test_session_id_extends_the_key_rather_than_replacing_part_of_it():
    # Two time-stamped rows inside ONE session is legitimate -- a status
    # change mid-session. Checking (participant_id, session_id) as its own key
    # would reject it.
    frame = _frame(n=2, session_id=pd.array(["ses-001", "ses-001"], dtype="string"))
    assert pt.check_participants(frame) == []


def test_a_duplicate_survives_into_the_session_key():
    frame = _frame(n=2, session_id=pd.array(["ses-001", "ses-001"], dtype="string"))
    frame.loc[frame.index[1], "timestamp"] = frame.loc[frame.index[0], "timestamp"]
    assert any("duplicate row" in i or "must be unique" in i for i in pt.check_participants(frame))


# --- against real data -------------------------------------------------------


def test_the_real_icl_participants_file_conforms(icl_data_root):
    # This file is keyed on the study's own `participant_id` and has no
    # `timestamp`. The `participant_id` key and the optional `timestamp`
    # between them make it valid AS SUPPLIED, which is the whole point -- a
    # dataset owner should not have to invent a column to satisfy a gate.
    assert pt.validate_participants_file(icl_data_root) == []


def test_the_real_icl_participants_file_is_found_and_readable(icl_data_root):
    assert pt.find_participants_file(icl_data_root).suffix in {".tsv", ".csv", ".parquet"}
    frame = pt.read_participants(icl_data_root)
    assert "participant_id" in frame.columns
    assert len(frame) > 0


def test_the_real_icl_identifiers_come_back_as_strings(icl_data_root):
    # participants.tsv is TEXT, so pd.read_csv hands back `object`. Without the
    # restore in read_participants the gate would reject ICL's own file on a
    # dtype the format cannot carry.
    frame = pt.read_participants(icl_data_root)
    assert str(frame["participant_id"].dtype) == "string"
    assert frame["participant_id"].iloc[0] == "sub-001"


def test_the_real_icl_session_ids_match_its_sourcedata_layout(icl_data_root):
    # The join `session_id` in the participants file enables: participants
    # declares `ses-XXX` and
    # sourcedata/sub-XX/ses-XXX/ is where the recording actually lives, so the
    # canonical rows carry the same value. Compared against the folders on disk
    # rather than a literal, because the root gains sessions.
    frame = pt.read_participants(icl_data_root)
    on_disk = {
        (sub.name, ses.name)
        for sub in (icl_data_root / "sourcedata").glob("sub-*")
        for ses in sub.glob("ses-*")
        if ses.is_dir()
    }
    assert set(zip(frame["participant_id"], frame["session_id"])) == on_disk


# --- identifier typing and path safety --------------------------------------


def test_a_numeric_identifier_in_a_parquet_file_is_reported_not_repaired(tmp_path):
    # A parquet file carries its own types. The reader restores `object` -> `string`,
    # which is lossless, and must NOT cast a number: turning a float64 1.0 into "1.0"
    # would not restore an identifier, it would invent one. So a parquet file storing
    # numeric ids is reported, and the dataset owner fixes their file. (A tsv or csv
    # carries no types: its identifiers are the text written,
    # test_a_numeric_looking_id_in_a_text_file_is_read_as_written.)
    frame = _frame()
    frame["participant_id"] = [1.0, 2.0]
    _write(tmp_path, frame, "parquet")
    issues = pt.validate_participants_file(tmp_path)
    assert any("wrong dtype" in i for i in issues)


@pytest.mark.parametrize("fmt", ["tsv", "csv", "parquet"])
def test_string_identifiers_are_restored_in_every_format(tmp_path, fmt):
    _write(tmp_path, _frame(participant_ids=["sub-001", "sub-002"]), fmt)
    frame = pt.read_participants(tmp_path)
    assert str(frame["participant_id"].dtype) == "string"
    assert pt.check_participants(frame) == []


def test_a_path_unsafe_identifier_is_refused(tmp_path):
    # It would become a filename in wearables/qc/.
    _write(tmp_path, _frame(participant_ids=["sub-001", "a/b"]))
    assert any("must match" in i for i in pt.validate_participants_file(tmp_path))


# --- timestamp is optional --------------------------------------------------


def test_a_file_with_no_timestamp_conforms(tmp_path):
    _write(tmp_path, _frame(participant_ids=["sub-001", "sub-002"], timestamp=False))
    assert pt.validate_participants_file(tmp_path) == []


def test_without_a_timestamp_session_id_is_what_separates_two_rows(tmp_path):
    frame = _frame(
        participant_ids=["sub-001", "sub-001"],
        timestamp=False,
        session_id=pd.array(["ses-001", "ses-002"], dtype="string"),
    )
    _write(tmp_path, frame)
    assert pt.validate_participants_file(tmp_path) == []


def test_without_a_timestamp_a_repeated_participant_is_still_a_duplicate(tmp_path):
    _write(tmp_path, _frame(participant_ids=["sub-001", "sub-001"], timestamp=False))
    assert any("must be unique" in i for i in pt.validate_participants_file(tmp_path))


# --- label spans (labeling.py's inbound contract) ----------------------------
#
# Every failure mode here is SILENT downstream: a half-declared span, a stray
# time component or an overlap does not raise anywhere later, it produces wrong
# labels. That is why the gate carries them rather than `labeling.py`.


def _label_frame(spans, participant_ids=None, **overrides):
    """A participants frame carrying label spans.

    ``spans`` is a list of ``(start, end, state)`` triples, one per row.
    """
    ids = participant_ids if participant_ids is not None else ["sub-001"] * len(spans)
    df = pd.DataFrame(
        {
            "participant_id": ids,
            "label_start": [pd.Timestamp(s) for s, _, _ in spans],
            "label_end": [pd.Timestamp(e) for _, e, _ in spans],
            "label_state": [state for _, _, state in spans],
        }
    ).astype({c: t for c, t in schema.PARTICIPANT_DTYPES.items() if c in ("participant_id",
              "label_start", "label_end", "label_state")})
    for key, value in overrides.items():
        df[key] = value
    return df


def test_a_frame_with_label_spans_conforms():
    frame = _label_frame(
        [
            ("2022-07-25", "2022-07-31", "euthymic"),
            ("2022-08-01", "2022-08-10", "episode"),
            ("2022-08-11", "2022-08-31", "euthymic"),
        ]
    )
    assert pt.check_participants(frame) == []


def test_three_spans_per_participant_need_the_span_in_the_key():
    # Without label_start/label_end extending participants_key, the
    # three-state span design fails the uniqueness gate outright.
    frame = _label_frame(
        [
            ("2022-07-25", "2022-07-31", "euthymic"),
            ("2022-08-01", "2022-08-10", "episode"),
        ]
    )
    assert "label_start" in schema.participants_key(frame)
    assert "label_end" in schema.participants_key(frame)
    assert pt.check_participants(frame) == []


def test_a_half_declared_span_is_refused():
    frame = _label_frame([("2022-08-01", "2022-08-10", "episode")]).drop(columns=["label_end"])
    assert any("half-declared" in i for i in pt.check_participants(frame))


def test_a_span_with_no_state_is_refused():
    frame = _label_frame([("2022-08-01", "2022-08-10", "episode")]).drop(
        columns=["label_state"]
    )
    issues = pt.check_participants(frame)
    assert any("without 'label_state'" in i for i in issues)


def test_a_state_with_no_way_to_place_it_is_refused_not_treated_as_unlabelled():
    # The important half: mode `none` is legitimate, so a file that plainly
    # intends labels must not collapse into it -- the run would look healthy
    # having discarded them.
    frame = pd.DataFrame(
        {"participant_id": ["sub-001"], "label_state": ["episode"]}
    ).astype({"participant_id": schema.ID_DTYPE, "label_state": schema.ID_DTYPE})
    assert any("no way to place the label" in i for i in pt.check_participants(frame))


def test_a_state_placed_by_session_id_is_session_mode_and_conforms():
    frame = pd.DataFrame(
        {
            "participant_id": ["ZZZ_036", "ZZZ_036"],
            "session_id": ["1000001", "1000002"],
            "label_state": ["euthymic", "episode"],
        }
    ).astype(
        {
            "participant_id": schema.ID_DTYPE,
            "session_id": schema.ID_DTYPE,
            "label_state": schema.ID_DTYPE,
        }
    )
    assert pt.check_participants(frame) == []


def test_a_cohort_with_no_labels_at_all_still_conforms():
    # Mode `none`. This is what lets a self-supervised run consume an
    # unlabelled root, and it must never become a refusal.
    assert pt.check_participants(_frame()) == []


def test_a_time_component_on_a_span_is_refused_not_rounded():
    frame = _label_frame([("2022-08-01 09:14:23", "2022-08-10", "episode")])
    issues = pt.check_participants(frame)
    assert any("normalised to midnight" in i for i in issues)
    # The convention rides on the message, because this is where a reader
    # discovers it.
    assert any("both ends count" in i for i in issues)


def test_a_reversed_span_is_refused():
    frame = _label_frame([("2022-08-10", "2022-08-01", "episode")])
    assert any("precedes" in i for i in pt.check_participants(frame))


def test_a_single_day_span_is_written_with_equal_bounds():
    frame = _label_frame([("2022-08-01", "2022-08-01", "episode")])
    assert pt.check_participants(frame) == []


def test_overlapping_spans_within_a_participant_are_refused():
    frame = _label_frame(
        [
            ("2022-08-01", "2022-08-10", "episode"),
            ("2022-08-05", "2022-08-20", "euthymic"),
        ]
    )
    assert any("overlap" in i for i in pt.check_participants(frame))


def test_abutting_spans_are_not_an_overlap():
    # The exact boundary the closed-interval convention decides: 07-31 and
    # 08-01 abut, they do not overlap. Checked on the half-open form, where
    # this is end_exclusive[i] <= start[i+1] with no off-by-one.
    frame = _label_frame(
        [
            ("2022-07-25", "2022-07-31", "euthymic"),
            ("2022-08-01", "2022-08-10", "episode"),
        ]
    )
    assert pt.check_participants(frame) == []


def test_spans_overlapping_across_participants_are_fine():
    frame = _label_frame(
        [
            ("2022-08-01", "2022-08-10", "episode"),
            ("2022-08-05", "2022-08-20", "euthymic"),
        ],
        participant_ids=["sub-001", "sub-002"],
    )
    assert pt.check_participants(frame) == []


def test_an_unsorted_file_is_accepted_rather_than_failed_on_ordering():
    # A supplied file need not arrive sorted; the overlap check sorts first.
    frame = _label_frame(
        [
            ("2022-08-11", "2022-08-31", "euthymic"),
            ("2022-07-25", "2022-07-31", "euthymic"),
            ("2022-08-01", "2022-08-10", "episode"),
        ]
    )
    assert pt.check_participants(frame) == []


def test_a_demographics_row_carries_a_null_state_and_no_span():
    # One long table holding demographics AND label spans. The
    # demographics row contributes no day and no vocabulary entry.
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(["sub-001"] * 3, dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime(["2022-07-25", "2022-08-01", None]),
            "label_end": pd.to_datetime(["2022-07-31", "2022-08-10", None]),
            "label_state": pd.array(
                ["euthymic", "episode", None], dtype=schema.ID_DTYPE
            ),
        }
    )
    assert pt.check_participants(frame) == []


def _rows(starts, ends, states):
    return pd.DataFrame(
        {
            "participant_id": pd.array(["sub-001"] * len(states), dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime(starts),
            "label_end": pd.to_datetime(ends),
            "label_state": pd.array(states, dtype=schema.ID_DTYPE),
        }
    )


@pytest.mark.parametrize(
    "starts, ends, states, expect",
    [
        # a state whose end date was left blank
        (["2022-07-25", "2022-08-01"], ["2022-07-31", None], ["euthymic", "episode"], "1 row(s) with a label but an incomplete date range"),
        # a state with neither date
        (["2022-07-25", None], ["2022-07-31", None], ["euthymic", "episode"], "1 row(s) with a label but an incomplete date range"),
        # dates with no state: not a demographics row, a blank cell
        (["2022-07-25", "2022-08-01"], ["2022-07-31", "2022-08-10"], ["euthymic", None], "1 row(s) with a start or end date but no label"),
        # one bound and nothing else
        (["2022-07-25", "2022-08-01"], ["2022-07-31", None], ["euthymic", None], "1 row(s) with a start or end date but no label"),
    ],
)
def test_a_half_filled_label_row_is_refused_with_a_count_and_no_row(starts, ends, states, expect):
    # The failure this guards: a clinician leaves 12 of 400 label_start cells
    # blank, and a timeline built from 388 spans reports nothing.
    issues = pt.check_participants(_rows(starts, ends, states))
    assert any(expect in i for i in issues), issues
    # Only the clauses that apply are printed, and the file has no session_id,
    # so the session-mode hint is absent.
    hit = next(i for i in issues if expect in i)
    assert "0 row(s)" not in hit and "whole sessions" not in hit
    # No cell value leaks into the message (the convention's own example date may).
    assert not any(d in i for i in issues for d in ("2022-07-25", "2022-07-31", "2022-08-01", "2022-08-10"))


def test_the_label_row_message_offers_session_mode_only_when_the_file_has_sessions():
    frame = _rows(["2022-07-25", "2022-08-01"], ["2022-07-31", None], ["euthymic", "episode"])
    frame["session_id"] = pd.array(["ses-001", "ses-002"], dtype=schema.ID_DTYPE)
    (issue,) = [i for i in pt.check_participants(frame) if "incomplete date range" in i]
    assert "label whole sessions" in issue and "'session_id'" in issue


@pytest.mark.parametrize("fmt", pt.SUPPORTED_FORMATS)
def test_label_spans_survive_a_round_trip(tmp_path, fmt):
    # Every supported format, not just parquet. Parquet alone passes for a
    # reason that would hide the defect: `_label_frame` sets the extension
    # dtypes by hand, which parquet preserves. A supplied csv carries no types
    # at all, so `read_participants` must restore the three label columns, or a
    # real owner-supplied labelled file could not pass the gate in any text
    # format.
    frame = _label_frame(
        [
            ("2022-07-25", "2022-07-31", "euthymic"),
            ("2022-08-01", "2022-08-10", "episode"),
        ]
    )
    _write(tmp_path, frame, fmt)
    assert pt.validate_participants_file(tmp_path) == []


@pytest.mark.parametrize("fmt", pt.SUPPORTED_FORMATS)
def test_a_labelled_file_written_without_extension_dtypes_is_accepted(tmp_path, fmt):
    # The shape a data owner actually produces: a plain DataFrame, no
    # `.astype(schema.PARTICIPANT_DTYPES)` anywhere. Parquet preserves a pandas
    # `string` column and hands back `object` for an ordinary one, so this fails
    # on `label_state` for parquet too -- not only for the text formats.
    frame = pd.DataFrame(
        {
            "participant_id": ["sub-001", "sub-001"],
            "label_start": pd.to_datetime(["2022-07-25", "2022-08-01"]),
            "label_end": pd.to_datetime(["2022-07-31", "2022-08-10"]),
            "label_state": ["euthymic", "episode"],
        }
    )
    _write(tmp_path, frame, fmt)
    assert pt.validate_participants_file(tmp_path) == []


def test_a_label_date_carrying_a_time_component_is_still_refused(tmp_path):
    # Restoring the dtype must let the REAL check fire, never mask it. Before the
    # columns were parsed at all this surfaced as a dtype error, which reads as
    # "your file is the wrong shape" rather than "this date is not a date".
    frame = _label_frame([("2022-07-25", "2022-07-31", "euthymic")])
    frame["label_start"] = pd.to_datetime(["2022-07-25 09:14:23"])
    _write(tmp_path, frame, "csv")
    issues = pt.validate_participants_file(tmp_path)
    assert any("normalised to midnight" in i for i in issues)


def test_an_integer_coded_label_state_is_reported_not_stringified(tmp_path):
    # The reader restores a type the format could not carry; it does not repair a
    # malformed file into passing. Casting `2` to `"2"` would manufacture a state
    # vocabulary the owner never wrote -- the same rule that leaves a numeric
    # participant_id alone.
    frame = _label_frame([("2022-07-25", "2022-07-31", "euthymic")])
    frame["label_state"] = [2]
    _write(tmp_path, frame, "csv")
    issues = pt.validate_participants_file(tmp_path)
    assert any("label_state" in i and "expected 'string'" in i for i in issues)


def test_an_unparseable_label_date_is_reported_rather_than_raised(tmp_path):
    # A validation call must return issues, never raise out of the reader.
    frame = _label_frame([("2022-07-25", "2022-07-31", "euthymic")])
    frame["label_start"] = ["not-a-date"]
    _write(tmp_path, frame, "csv")
    issues = pt.validate_participants_file(tmp_path)
    assert any("'label_start'" in i and "row 1 ('not-a-date')" in i for i in issues)


def test_the_restored_columns_are_derived_from_the_schema(tmp_path):
    # The defect was a hand-maintained list falling out of sync with
    # PARTICIPANT_DTYPES. Pin the derivation, not the three names: a column added
    # to the schema must be restored without an edit to participants.py.
    assert set(pt._DATETIME_COLUMNS) == {
        c for c, t in schema.PARTICIPANT_DTYPES.items() if t.startswith("datetime64")
    }
    assert set(pt._STRING_COLUMNS) == {
        c for c, t in schema.PARTICIPANT_DTYPES.items() if t == schema.ID_DTYPE
    }
    # And the label triple is in fact covered, which is what the defect was.
    assert set(schema.LABEL_SPAN_COLUMNS) <= set(pt._DATETIME_COLUMNS)
    assert schema.LABEL_STATE_COLUMN in pt._STRING_COLUMNS


# =============================================================================
# Addressing a bucket. As the store's tables can, a cohort's participants file
# can live in a bucket. A `pyarrow.fs.LocalFileSystem` exercises the remote
# branch faithfully -- it is a real pyarrow filesystem, so `fs_path`,
# `open_input_stream` and `pq.read_table(filesystem=)` all take the paths they
# would on GCS -- with no network and no credentials.
# =============================================================================


@pytest.fixture
def local_fs():
    import pyarrow.fs

    return pyarrow.fs.LocalFileSystem()


@pytest.mark.parametrize("fmt", pt.SUPPORTED_FORMATS)
def test_a_filesystem_root_reads_identically_to_a_local_one(tmp_path, local_fs, fmt):
    """All three formats, not just parquet. The supplied participants file is
    explicitly exempt from the root's declared TabularFileFormat -- its owner
    picks it -- so refusing csv here because the canonical store refuses csv on
    a bucket would be this package overruling the data owner."""
    _write(tmp_path, _frame(), fmt)
    direct = pt.read_participants(tmp_path)
    remote = pt.read_participants(str(tmp_path), filesystem=local_fs)
    pd.testing.assert_frame_equal(direct, remote)
    assert pt.validate_participants_file(str(tmp_path), filesystem=local_fs) == []


def test_a_uri_root_without_a_filesystem_refuses_instead_of_mangling():
    """🛑 The defect. `pathlib` collapses `gs://` to `gs:/`, so this used to
    report a MISSING FILE for a root that was perfectly fine -- sending a reader
    hunting for something sitting exactly where they put it. It must refuse, and
    name the fix, the way `io/canonical` already does."""
    with pytest.raises(ValueError, match="filesystem="):
        pt.find_participants_file("gs://example-bucket-abc123")
    with pytest.raises(ValueError, match="filesystem="):
        pt.read_participants("gs://example-bucket-abc123")
    # And the old symptom is gone: no FileNotFoundError naming a mangled path.
    try:
        pt.read_participants("gs://example-bucket-abc123")
    except ValueError as exc:
        assert "gs:/riseup" not in str(exc).replace("gs://riseup", "")


def test_the_diagnostics_survive_the_filesystem_branch(tmp_path, local_fs):
    """The two discovery errors are the reason this function exists rather than
    a bare `exists()`, so they must still fire through a filesystem."""
    root = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="supplied by the dataset"):
        pt.find_participants_file(root, filesystem=local_fs)

    (tmp_path / "participants.xlsx").write_bytes(b"not a spreadsheet")
    with pytest.raises(FileNotFoundError, match="xlsx"):
        pt.find_participants_file(root, filesystem=local_fs)
    (tmp_path / "participants.xlsx").unlink()

    # participants.json is the column dictionary and is never the table.
    (tmp_path / "participants.json").write_text("{}", encoding="utf-8", newline="\n")
    with pytest.raises(FileNotFoundError) as excinfo:
        pt.find_participants_file(root, filesystem=local_fs)
    assert "json" not in str(excinfo.value).split("participants.{")[-1]
    (tmp_path / "participants.json").unlink()

    _write(tmp_path, _frame(), "csv")
    _write(tmp_path, _frame(), "parquet")
    with pytest.raises(ValueError, match="several participants files"):
        pt.find_participants_file(root, filesystem=local_fs)


# --- the column dictionary, participants.json ---------------------------------


def _people(**columns):
    """Three rows of two participants, ``a`` twice, with the given columns."""
    frame = pd.DataFrame({"participant_id": pd.array(["a", "a", "b"], dtype="string"), **columns})
    return frame


def test_no_dictionary_reads_every_column_by_its_file_type(tmp_path):
    assert pt.read_dictionary(tmp_path) is None
    frame = _people(age=[30.5, 31.0, 40.0], sex=pd.array(["F", "F", "M"], dtype="string"),
                    flag=[True, True, False], born=pd.to_datetime(["1990-01-01"] * 3))
    assert [pt.column_kind(frame, c, None) for c in ("age", "sex", "flag", "born")] == [
        pt.NUMERIC, pt.TEXT, pt.BOOLEAN, pt.DATETIME]
    assert pt.check_dictionary(frame, None) == []
    _write(tmp_path, frame.drop(columns="flag"))
    assert pt.validate_participants_dictionary(tmp_path) is None


def test_the_kind_follows_bids_levels_then_format_then_units():
    frame = _people(code=[1, 1, 2], text=pd.array(["1", "1", "2"], dtype="string"))
    assert pt.column_kind(frame, "code", {"Levels": {"1": "x", "2": "y"}}) == pt.CATEGORICAL
    assert pt.column_kind(frame, "text", {"Format": "integer"}) == pt.NUMERIC
    assert pt.column_kind(frame, "text", {"Units": "years"}) == pt.NUMERIC
    assert pt.column_kind(frame, "code", {"Format": "string"}) == pt.TEXT
    # Levels decide over a Format, as BIDS reads them
    assert pt.column_kind(frame, "code", {"Levels": {"1": "x"}, "Format": "integer"}) == pt.CATEGORICAL


def test_a_whole_number_float_reads_as_its_integer_key_and_a_fraction_is_refused():
    # A missing value turns a study's integer codes into floats: 2.0 is the code "2".
    frame = _people(status=[2.0, None, 1.0])
    dictionary = {"status": {"Levels": {"1": "Group A", "2": "Group B"}}}
    assert pt.check_dictionary(frame, dictionary) == []
    column = pt.participant_column(frame, "status", dictionary=dictionary)
    assert column.kind == pt.CATEGORICAL and column.values.tolist() == ["2", pd.NA, "1"]
    assert column.describe("2") == "Group B" and column.describe("9") is None
    frame = _people(status=[2.5, None, 1.0])
    problems = pt.column_problems(frame, "status", dictionary=dictionary)
    assert len(problems) == 1 and "fractional" in problems[0] and "'2.5'" in problems[0]


def test_a_value_outside_levels_is_named_with_its_rows_and_people():
    frame = _people(sex=pd.array(["male", "female", "other"], dtype="string"))
    dictionary = {"sex": {"Levels": {"male": "Male", "female": "Female"}}}
    (problem,) = pt.column_problems(frame, "sex", dictionary=dictionary)
    assert "'other'" in problem and "1 row(s) of 1 participant(s)" in problem
    with pytest.raises(pt.ParticipantColumnError, match="that its Levels do not list"):
        pt.participant_column(frame, "sex", dictionary=dictionary)


def test_numeric_columns_are_held_to_their_format_and_range():
    frame = _people(year=[1990.0, 1990.5, 1890.0], score=pd.array(["3", "x", "4"], dtype="string"))
    dictionary = {"year": {"Format": "integer", "Minimum": 1900, "Maximum": 2025}, "score": {"Units": "points"}}
    problems = pt.check_dictionary(frame, dictionary)
    assert any("Format 'integer'" in p and "fractional" in p for p in problems)
    assert any("beyond its Minimum 1900" in p for p in problems)
    assert any("'score' is numeric and holds value(s) that are not numbers" in p and "'x'" in p for p in problems)
    # A bound on a column read as text is a problem of the entry, not ignored.
    frame = _people(word=pd.array(["a", "b", "c"], dtype="string"))
    (problem,) = pt.column_problems(frame, "word", dictionary={"word": {"Maximum": 3}})
    assert "read as text, not numeric" in problem


def test_boolean_and_date_formats_are_checked():
    frame = _people(flag=pd.array(["true", "0", "maybe"], dtype="string"),
                    seen=pd.array(["2024-01-02", "not a day", None], dtype="string"))
    dictionary = {"flag": {"Format": "boolean"}, "seen": {"Format": "date"}}
    problems = pt.check_dictionary(frame, dictionary)
    assert any("'maybe'" in p and "true/false/1/0" in p for p in problems)
    assert any("'seen' has Format 'date'" in p and "not a calendar date in ISO 8601" in p and "row 2 ('not a day')" in p
               for p in problems)
    column = pt.participant_column(_people(flag=pd.array(["true", "0", None], dtype="string")), "flag",
                                   dictionary={"flag": {"Format": "boolean"}})
    assert column.values.tolist() == [True, False, pd.NA]


def test_a_datetime_format_column_refuses_a_date_that_names_no_day_with_its_rows_named():
    """``2024`` is not 1 January, nor ``2024-02`` the 1st of February, under ``Format`` ``datetime`` either: refused
    as a ``date`` column refuses them, each row named, and a consumer (``participant_column``) refuses the column."""
    frame = _people(seen=pd.array(["2024-01-31", "2024", "2024-02"], dtype="string"))
    dictionary = {"seen": {"Format": "datetime"}}
    assert pt.column_problems(frame, "seen", dictionary=dictionary) == [
        "participants column 'seen' has Format 'datetime' and holds a value that is not a full calendar date, with "
        "or without a time of day on 2 row(s): row 2 ('2024'), row 3 ('2024-02'), counting the first row of values "
        "as row 1. Write each date in full, as 2025-02-18, with its time of day where it has one, as "
        "2025-02-18T09:30: a year alone, or a year and a month, is not read as its first day (a column of years is a "
        "number: give it Format 'integer')"]
    with pytest.raises(pt.ParticipantColumnError, match=r"row 2 \('2024'\), row 3 \('2024-02'\)"):
        pt.participant_column(frame, "seen", dictionary=dictionary)


#: Every form of a date that names no day pandas' ISO 8601 reader takes as its first day (checked by reading each).
PARTIAL_DATES = ["2025", "2025-02", "2025-2", "2025/02", "2025/2", "2025.02", "2025.2", " 2025", " 2025-02",
                 "2025 02", "2025 2", "2025 12", "2025\\02"]

#: Forms of a full date a ``datetime`` column read before the rule and still reads, with the day each names.
FULL_DATES = {
    "2025-01-31": "2025-01-31", "2025-01-31T09:30": "2025-01-31 09:30", "2025-01-31 09:30:00": "2025-01-31 09:30",
    "20240201T09:30": "2024-02-01 09:30", "20250218": "2025-02-18", "20250218T093000": "2025-02-18 09:30",
    "2025-02-18T09": "2025-02-18 09:00", "2025-02-18T09:30:15.250": "2025-02-18 09:30:15.250",
    "2025/02/18": "2025-02-18", "2025.02.18": "2025-02-18", "2025-2-8": "2025-02-08", "2025-02-18 9:30": "2025-02-18 09:30",
}


@pytest.mark.parametrize("written", PARTIAL_DATES)
def test_every_date_naming_no_day_that_pandas_reads_is_refused_under_datetime_and_date(written):
    assert not pd.isna(pt._as_dates(pd.Series([written], dtype="string")).iloc[0])  # pandas reads it as a first day
    frame = _people(seen=pd.array(["2024-01-31", written, None], dtype="string"))
    for fmt in ("datetime", "date"):
        (problem,) = pt.column_problems(frame, "seen", dictionary={"seen": {"Format": fmt}})
        assert f"on 1 row(s): row 2 ({written!r})" in problem, fmt
    assert pt._ISO_DATE_TEXT.fullmatch(written) is None and pt._PARTIAL_DATE_TEXT.fullmatch(written)


def test_a_datetime_format_column_reads_every_full_date_it_read_before():
    """The time of day stays optional, and every form of a full date pandas' ISO 8601 reader takes is read."""
    frame = pd.DataFrame({"participant_id": pd.array([f"p{i}" for i in range(len(FULL_DATES))], dtype="string"),
                          "seen": pd.array(list(FULL_DATES), dtype="string")})
    dictionary = {"seen": {"Format": "datetime"}}
    assert pt.column_problems(frame, "seen", dictionary=dictionary) == []
    assert pt.participant_column(frame, "seen", dictionary=dictionary).values.tolist() == [
        pd.Timestamp(day) for day in FULL_DATES.values()]
    zoned = _people(seen=pd.array(["2025-02-18T09:30:00+01:00"] * 3, dtype="string"))
    assert pt.column_problems(zoned, "seen", dictionary=dictionary) == []
    typed = _people(seen=pd.to_datetime(["2025-01-01 00:00", "2025-02-01 09:30", None]))  # a date type: no text to judge
    assert pt.column_problems(typed, "seen", dictionary=dictionary) == []


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_datetime_format_column_of_a_text_file_names_the_rows_of_a_partial_date(tmp_path, fmt):
    written = ["2025-02-17 09:30", "2025", "2025-02-18", "2025-02"]
    _text_root(tmp_path, fmt, ["participant_id", "seen"], [[f"sub-00{i}", v] for i, v in enumerate(written)],
               {"seen": {"Description": "when", "Format": "datetime"}})
    problems = pt.validate_participants_dictionary(tmp_path)
    assert len(problems) == 1 and "row 2 ('2025'), row 4 ('2025-02')" in problems[0] and "Format 'datetime'" in problems[0]


def test_the_dictionary_check_names_formats_and_levels_in_words_not_python_lists():
    """``known:`` names the formats, and ``Levels list`` the keys, separated by commas; a value is quoted."""
    (problem,) = pt.entry_problems("seen", {"Format": "year"})
    assert problem.startswith("participants.json['seen'].Format 'year' is not a BIDS format; known: bids_uri, boolean, "
                              "dataset_relative, date, datetime, ")
    frame = _people(sex=pd.array(["m", "x", "y"], dtype="string"))
    (problem,) = pt.column_problems(frame, "sex", dictionary={"sex": {"Levels": {"m": "male", "f": "female"}}})
    assert problem == ("participants column 'sex' holds value(s) 'x', 'y' that its Levels do not list, on 2 row(s) "
                       "of 2 participant(s); Levels list 'f', 'm'")
    assert "[" not in problem
    (problem,) = pt.entry_problems("sex", {"Levels": {"m": "male", "f": {"TermURL": "u"}, "x": 3}})
    assert problem == ("participants.json['sex'].Levels gives no description (a text, or an object with a "
                       "Description) for 'f', 'x'")


def test_a_malformed_entry_and_an_entry_naming_no_column_are_reported():
    frame = _people(sex=pd.array(["m", "m", "f"], dtype="string"))
    dictionary = {"sex": {"Levels": ["m", "f"]}, "gone": {"Description": "dropped"}, "x": "text"}
    problems = pt.check_dictionary(frame, dictionary)
    assert "participants.json describes 2 column(s) the participants file does not have: gone, x" in problems
    assert any("Levels must map each value" in p for p in problems)
    assert pt.entry_problems("x", "text") == [
        "participants.json['x'] must be an object (Description, Levels, Units, ...), got str"]
    assert any("Format 'year'" in p for p in pt.entry_problems("y", {"Format": "year"}))
    assert any("above Maximum" in p for p in pt.entry_problems("y", {"Minimum": 3, "Maximum": 1}))
    # BIDS allows a Levels value to be an object with a Description, and keys it carries are not read
    assert pt.entry_problems("y", {"Levels": {"1": {"Description": "one", "TermURL": "u"}}, "HED": {"1": "x"}}) == []


def test_per_person_is_measured_and_a_missing_value_counts_as_one():
    frame = _people(year=[1990, 1990, 1980], sex=pd.array(["F", None, "M"], dtype="string"),
                    age=[30.0, 31.0, 50.0])
    column = pt.participant_column(frame, "year", dictionary=None, per_person=True)
    assert column.per_person and column.values.to_dict() == {"a": 1990.0, "b": 1980.0}
    with pytest.raises(pt.ParticipantColumnError, match=r"not per-person: 1 participant\(s\).*for 1 of them, a missing"):
        pt.participant_column(frame, "sex", dictionary=None, per_person=True)
    with pytest.raises(pt.ParticipantColumnError, match="year of birth, not an age at the visit"):
        pt.participant_column(frame, "age", dictionary=None, per_person=True)
    # A person whose every row is missing has one value: missing
    frame = _people(sex=pd.array([None, None, "M"], dtype="string"))
    column = pt.participant_column(frame, "sex", dictionary=None, per_person=True)
    assert pd.isna(column.values["a"]) and column.values["b"] == "M"


def test_a_column_the_file_lacks_is_refused():
    with pytest.raises(pt.ParticipantColumnError, match="no column 'sex'"):
        pt.participant_column(_people(), "sex", dictionary=None)


def test_the_dictionary_is_read_from_the_root_and_checked_against_the_file(tmp_path):
    _write(tmp_path, _frame(n=2, timestamp=False, sex=pd.array(["1", "3"], dtype="string")))
    (tmp_path / "participants.json").write_text(json.dumps({"sex": {"Levels": {"0": "Male", "1": "Female"}}}), encoding="utf-8", newline="\n")
    (problem,) = pt.validate_participants_dictionary(tmp_path)
    assert "'3'" in problem
    (tmp_path / "participants.json").write_text("{not json", encoding="utf-8", newline="\n")
    (problem,) = pt.validate_participants_dictionary(tmp_path)
    assert "not valid JSON" in problem
    (tmp_path / "participants.json").write_text("[1, 2]", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="must be a JSON object"):
        pt.read_dictionary(tmp_path)


def test_a_value_is_named_however_few_people_hold_it():
    # No floor in riseup/: a value one person holds is named like any other, with exact counts.
    people = [f"p{i:02d}" for i in range(25)]
    frame = pd.DataFrame({"participant_id": pd.array(people, dtype="string"),
                          "sex": pd.array(["other"] * 21 + ["Other: mine", "m", "f", "f"], dtype="string")})
    dictionary = {"sex": {"Levels": {"m": "Male", "f": "Female"}}}
    (problem,) = pt.column_problems(frame, "sex", dictionary=dictionary)
    assert "'Other: mine'" in problem and "'other'" in problem
    assert "22 row(s) of 22 participant(s)" in problem


def test_a_bound_on_a_categorical_column_is_reported():
    frame = _people(code=[1, 2, 2])
    (problem,) = pt.column_problems(frame, "code", dictionary={"code": {"Levels": {"1": "a", "2": "b"}, "Minimum": 1}})
    assert "has Minimum, and is read as categorical" in problem


def test_a_null_bound_is_absent_in_the_entry_and_in_the_column_check():
    # entry_problems and column_problems are one check: a bound set to null is no bound in either.
    assert pt.entry_problems("age", {"Units": "years", "Minimum": None}) == []
    frame = _people(age=[30.0, 31.0, 40.0], code=pd.array(["1", "2", "2"], dtype="string"))
    dictionary = {"age": {"Units": "years", "Minimum": None, "Maximum": 35},
                  "code": {"Levels": {"1": "a", "2": "b"}, "Maximum": None}}
    (problem,) = pt.column_problems(frame, "age", dictionary=dictionary)
    assert "beyond its Maximum 35" in problem
    assert pt.column_problems(frame, "code", dictionary=dictionary) == []
    column = pt.participant_column(frame, "age", dictionary={"age": {"Units": "years", "Minimum": None}})
    assert column.kind == pt.NUMERIC


def test_a_boolean_column_with_levels_reads_as_json_writes_it():
    frame = _people(flag=[True, False, True])
    dictionary = {"flag": {"Levels": {"true": "Yes", "false": "No"}}}
    assert pt.check_dictionary(frame, dictionary) == []
    column = pt.participant_column(frame, "flag", dictionary=dictionary)
    assert column.values.tolist() == ["true", "false", "true"] and column.describe("true") == "Yes"


def test_dates_read_as_numeric_are_refused():
    frame = _people(seen=pd.to_datetime(["2024-01-01"] * 3))
    (problem,) = pt.column_problems(frame, "seen", dictionary={"seen": {"Units": "days"}})
    assert "holds dates" in problem


def test_missing_values_in_a_text_file_and_a_nullable_code_column_pass_their_levels(tmp_path):
    # In tsv, n/a and an empty cell are null; a nullable integer column with NA is a missing code.
    (tmp_path / "participants.tsv").write_text("participant_id\tstatus\na\t2\na\tn/a\nb\t\n", encoding="utf-8", newline="\n")
    (tmp_path / "participants.json").write_text(json.dumps({"status": {"Levels": {"1": "one", "2": "two"}}}), encoding="utf-8", newline="\n")
    assert pt.validate_participants_dictionary(tmp_path) == []
    frame = _people(status=pd.array([2, None, 1], dtype="Int64"))
    column = pt.participant_column(frame, "status", dictionary={"status": {"Levels": {"1": "x", "2": "y"}}})
    assert column.values.tolist() == ["2", pd.NA, "1"]


def test_a_categorical_column_read_per_person_gives_its_codes():
    frame = _people(group=[2.0, 2.0, 1.0])
    column = pt.participant_column(frame, "group", dictionary={"group": {"Levels": {"1": "a", "2": "b"}}}, per_person=True)
    assert column.values.to_dict() == {"a": "2", "b": "1"} and column.kind == pt.CATEGORICAL


def test_the_read_keys_are_the_ones_checked():
    assert set(pt._TEXT_KEYS) | {"Levels", "Format", "Minimum", "Maximum"} == set(pt.READ_KEYS)
    assert not set(pt.READ_KEYS) & set(pt.CARRIED_KEYS)


# --- which csv/tsv tokens mean missing, and a Levels column read as its text ---------------------------


def _text_root(root, fmt, header, rows, dictionary=None):
    """A participants file of ``fmt`` written as text, cell by cell, with an optional dictionary."""
    sep = {"csv": ",", "tsv": "\t"}[fmt]
    (root / f"participants.{fmt}").write_text("\n".join(sep.join(r) for r in [header, *rows]) + "\n", encoding="utf-8", newline="\n")
    if dictionary is not None:
        (root / "participants.json").write_text(json.dumps(dictionary), encoding="utf-8", newline="\n")
    return root


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_file_not_saved_as_utf8_is_refused_in_words_a_reader_can_act_on(tmp_path, fmt):
    """Excel's plain "CSV (Comma delimited)" writes an accented letter in cp1252 on Windows: refused, never
    re-read in a guessed encoding, and with how to save it as UTF-8 rather than the codec's message."""
    sep = {"csv": ",", "tsv": "\t"}[fmt]
    text = "\r\n".join(sep.join(r) for r in [["participant_id", "site"], ["a", "Zürich"], ["b", "Genève"]]) + "\r\n"
    (tmp_path / f"participants.{fmt}").write_bytes(text.encode("cp1252"))
    with pytest.raises(ValueError, match="CSV UTF-8") as refused:
        pt.read_participants(tmp_path)
    assert str(refused.value) == f"participants.{fmt} {pt.NOT_UTF8_WORDS}"
    assert "codec" not in str(refused.value)
    assert pt.validate_participants_file(tmp_path) == [str(refused.value)]  # what the Dataset tab reports
    # What Excel's "CSV UTF-8 (Comma delimited)" writes, a byte-order mark first, is read, the mark not in a name.
    (tmp_path / f"participants.{fmt}").write_bytes(text.encode("utf-8-sig"))
    frame = pt.read_participants(tmp_path)
    assert list(frame.columns) == ["participant_id", "site"] and frame["site"].tolist() == ["Zürich", "Genève"]


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_in_a_text_file_only_n_a_and_an_empty_cell_are_missing(tmp_path, fmt):
    levels = {"None": "No diagnosis", "NA": "Not assessed", "null": "Null visit", "x": "Something"}
    _text_root(tmp_path, fmt, ["participant_id", "status"],
               [["NA", "None"], ["null", "NA"], ["None", "null"], ["a", "n/a"], ["b", ""]],
               {"status": {"Levels": levels}})
    frame = pt.read_participants(tmp_path)
    # Identifiers spelled like pandas' missing tokens are identifiers, as written.
    assert frame["participant_id"].tolist() == ["NA", "null", "None", "a", "b"]
    assert pt.check_participants(frame) == []
    assert pt.validate_participants_dictionary(tmp_path) == []
    column = pt.participant_column(frame, "status", dictionary=pt.read_dictionary(tmp_path))
    assert column.values.tolist() == ["None", "NA", "null", pd.NA, pd.NA]


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_token_other_readers_take_for_missing_is_reported_with_the_rule(tmp_path, fmt):
    dictionary = {"status": {"Levels": {"1": "one", "2": "two"}}, "score": {"Units": "points"}}
    _text_root(tmp_path, fmt, ["participant_id", "status", "score"],
               [["a", "1", "3"], ["a", "NA", "None"], ["b", "2", "NA"]], dictionary)
    problems = pt.validate_participants_dictionary(tmp_path)
    status = [p for p in problems if "'status'" in p]
    score = [p for p in problems if "'score'" in p]
    assert len(status) == 1 and "'NA'" in status[0] and "1 row(s) of 1 participant(s)" in status[0]
    assert pt.MISSING_RULE in status[0]
    assert len(score) == 1 and "'NA', 'None'" in score[0] and "2 row(s) of 2 participant(s)" in score[0]
    assert pt.MISSING_RULE in score[0]


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_levels_column_of_a_text_file_is_matched_as_written(tmp_path, fmt):
    dictionary = {"code": {"Levels": {"01": "first", "02": "second"}},
                  "flag": {"Levels": {"True": "yes", "False": "no"}},
                  "group": {"Levels": {"2": "two", "other": "a word"}}}
    _text_root(tmp_path, fmt, ["participant_id", "code", "flag", "group"],
               [["a", "01", "True", "2.0"], ["b", "02", "False", "other"], ["c", "", "", ""]], dictionary)
    assert pt.validate_participants_dictionary(tmp_path) == []
    frame, read = pt.read_participants(tmp_path), pt.read_dictionary(tmp_path)
    assert pt.participant_column(frame, "code", dictionary=read).values.tolist() == ["01", "02", pd.NA]
    assert pt.participant_column(frame, "flag", dictionary=read).values.tolist() == ["True", "False", pd.NA]
    # A whole-number decimal is its integer, beside a word state as in an all-number column.
    assert pt.participant_column(frame, "group", dictionary=read).values.tolist() == ["2", "other", pd.NA]


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_file_code_is_never_silently_respelled(tmp_path, fmt):
    _text_root(tmp_path, fmt, ["participant_id", "code"], [["a", "01"], ["b", "2.5"], ["c", "1"]],
               {"code": {"Levels": {"1": "one", "2": "two"}}})
    problems = pt.validate_participants_dictionary(tmp_path)
    assert any("'01'" in p and "Levels do not list" in p for p in problems)
    assert any("fractional" in p and "'2.5'" in p for p in problems)


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_the_words_true_and_false_match_a_levels_key_whatever_their_case(tmp_path, fmt):
    """The value takes the key's spelling; one dictionary serves a text file and a parquet boolean alike."""
    _text_root(tmp_path, fmt, ["participant_id", "flag", "answer"],
               [["a", "True", "yes"], ["b", "FALSE", "Yes"], ["c", "true", "no"]],
               {"flag": {"Levels": {"true": "yes", "false": "no"}},
                "answer": {"Levels": {"yes": "Yes", "no": "No"}}})
    problems = pt.validate_participants_dictionary(tmp_path)
    # Nothing else is matched loosely: "Yes" is not the key "yes".
    assert problems and all("'answer'" in p for p in problems) and "'Yes'" in problems[0]
    frame, read = pt.read_participants(tmp_path), pt.read_dictionary(tmp_path)
    assert pt.participant_column(frame, "flag", dictionary=read).values.tolist() == [
        "true", "false", "true"]
    boolean = _people(flag=[True, False, True])
    capital = {"flag": {"Levels": {"True": "yes", "False": "no"}}}
    assert pt.column_problems(boolean, "flag", dictionary=capital) == []
    assert pt.participant_column(boolean, "flag", dictionary=capital).values.tolist() == [
        "True", "False", "True"]


def test_a_true_or_false_two_keys_could_take_is_matched_to_neither():
    """Keys "true" and "True" both listed: "TRUE" names neither, so it is reported, never guessed."""
    frame = _people(flag=pd.array(["true", "True", "TRUE"], dtype="string"))
    (problem,) = pt.column_problems(frame, "flag", dictionary={"flag": {"Levels": {"true": "a", "True": "b"}}})
    assert "'TRUE'" in problem and "Levels do not list" in problem


def test_the_tokens_reported_with_the_rule_are_pandas_own_less_the_two_that_mean_missing():
    parsers = pytest.importorskip("pandas._libs.parsers")
    assert set(pt.MISSING_TOKENS) == {"", "n/a"}
    assert set(pt.MISSING_LOOKALIKES) == set(parsers.STR_NA_VALUES) - set(pt.MISSING_TOKENS)


# --- a date Format and numbers that are not finite -------------------------------------------------------


def test_a_date_format_on_a_column_of_numbers_is_refused_not_read_as_nanoseconds():
    frame = _people(seen=[20240131, 20240201, 20240202])
    (problem,) = pt.column_problems(frame, "seen", dictionary={"seen": {"Format": "date"}})
    assert "holds numbers, not dates" in problem and "ISO 8601" in problem


def test_a_datetime_format_reads_a_date_beside_a_date_with_a_time_of_day():
    frame = _people(seen=pd.array(["2024-01-01", "2024-01-01T10:00:00", None], dtype="string"))
    dictionary = {"seen": {"Format": "datetime"}}
    assert pt.column_problems(frame, "seen", dictionary=dictionary) == []
    column = pt.participant_column(frame, "seen", dictionary=dictionary)
    assert column.values.tolist()[:2] == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01 10:00")]


@pytest.mark.parametrize("values", [
    pd.array(["2024-01-01", "2024-01-02T09:30:00", None], dtype="string"),
    pd.to_datetime(["2024-01-01 00:00", "2024-01-02 09:30", None]),
])
def test_a_date_format_holding_a_time_of_day_is_refused(values):
    """The dictionary and the data disagree: the column is datetimes, or the times are a mistake."""
    frame = _people(seen=values)
    (problem,) = pt.column_problems(frame, "seen", dictionary={"seen": {"Format": "date"}})
    assert "time of day" in problem and "Format 'datetime'" in problem and "1 row(s) of 1 participant(s)" in problem
    with pytest.raises(pt.ParticipantColumnError, match="time of day"):
        pt.participant_column(frame, "seen", dictionary={"seen": {"Format": "date"}})
    assert pt.column_problems(frame, "seen", dictionary={"seen": {"Format": "datetime"}}) == []


def test_a_date_format_holding_dates_or_midnight_passes():
    for values in (pd.array(["2024-01-01", "2024-01-02T00:00:00", None], dtype="string"),
                   pd.to_datetime(["2024-01-01", "2024-01-02", None])):
        assert pt.column_problems(_people(seen=values), "seen", dictionary={"seen": {"Format": "date"}}) == []


def test_a_number_that_is_not_finite_is_reported_never_raised():
    frame = _people(status=[1.0, float("inf"), 2.0], score=[1.0, float("-inf"), 3.0])
    dictionary = {"status": {"Levels": {"1": "one", "2": "two"}}, "score": {"Units": "points"}}
    problems = pt.check_dictionary(frame, dictionary)
    assert any("'status'" in p and "not finite" in p and "'inf'" in p for p in problems)
    assert any("'score'" in p and "not finite" in p and "'-inf'" in p for p in problems)
    with pytest.raises(pt.ParticipantColumnError, match="not finite"):
        pt.participant_column(frame, "status", dictionary=dictionary)


def test_a_dictionary_beside_a_file_with_no_participant_id_is_reported_not_raised(tmp_path):
    pd.DataFrame({"pid": ["a"], "sex": ["x"]}).to_parquet(tmp_path / "participants.parquet", index=False)
    (tmp_path / "participants.json").write_text(json.dumps({"sex": {"Levels": {"m": "Male"}}}), encoding="utf-8", newline="\n")
    (problem,) = pt.validate_participants_dictionary(tmp_path)
    assert "cannot be checked" in problem and "'participant_id'" in problem


# --- a token in a column the dictionary does not describe -----------------------------------------------


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
@pytest.mark.parametrize("dictionary", [None, {"other": {"Description": "described"}}])
def test_a_token_in_an_undescribed_numbers_column_of_a_text_file_is_reported(tmp_path, fmt, dictionary):
    """Every other value a number: the column would have been numeric but for the token, so it is reported."""
    _text_root(tmp_path, fmt, ["participant_id", "age", "other", "note"],
               [["a", "31", "x", "lives alone"], ["a", "NA", "y", "NA"], ["b", "40.5", "x", "with family"]],
               dictionary)
    (problem,) = pt.validate_text_file_tokens(tmp_path)
    assert "'age'" in problem and "'NA'" in problem and "1 row(s) of 1 participant(s)" in problem
    assert pt.MISSING_RULE in problem and "Units" in problem
    # the undescribed text column holding NA beside words is text, and not reported
    assert "'note'" not in problem


def test_a_parquet_file_and_a_described_column_are_left_to_their_own_checks(tmp_path):
    frame = pd.DataFrame({"participant_id": ["a", "b"], "age": ["31", "NA"]})
    frame.to_parquet(tmp_path / "participants.parquet", index=False)
    assert pt.validate_text_file_tokens(tmp_path) == []
    (tmp_path / "participants.parquet").unlink()
    _text_root(tmp_path, "tsv", ["participant_id", "age"], [["a", "31"], ["b", "NA"]], {"age": {"Units": "years"}})
    assert pt.validate_text_file_tokens(tmp_path) == []  # column_problems reports it
    assert any("'age'" in p and "'NA'" in p for p in pt.validate_participants_dictionary(tmp_path))


# --- a column participants.json gives Format date, read by the rule of the three date columns ---------------


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_date_format_column_of_a_text_file_is_read_by_the_rule_of_the_date_columns(tmp_path, fmt):
    """``2025`` is not 1 January, nor ``2025-2-8`` the 8th of February: each is refused with its row named, in the
    words of ``timestamp``'s refusal, and the frame keeps them as written."""
    written = ["2025-02-17", "2025", "2025-02", "2025/02/18", "2025.02.18", "2025-2-8"]
    _text_root(tmp_path, fmt, ["participant_id", "visit_date"], [[f"sub-00{i}", v] for i, v in enumerate(written)],
               {"visit_date": {"Description": "the visit", "Format": "date"}})
    frame = pt.read_participants(tmp_path)
    assert frame["visit_date"].tolist() == written
    [problem] = pt.check_dictionary(frame, pt.read_dictionary(tmp_path))
    assert problem == (
        "participants column 'visit_date' has Format 'date' and holds a value that is not a calendar date in ISO 8601 "
        "without a time zone on 5 row(s): row 2 ('2025'), row 3 ('2025-02'), row 4 ('2025/02/18'), "
        "row 5 ('2025.02.18'), row 6 ('2025-2-8'), counting the first row of values as row 1. Write each date in "
        "full, as 2025-02-18 or 20250218")
    with pytest.raises(pt.ParticipantColumnError, match=r"row 2 \('2025'\)"):
        pt.participant_column(frame, "visit_date", dictionary=pt.read_dictionary(tmp_path))


def test_a_date_format_column_of_years_alone_is_read_as_text_and_refused_not_as_numbers(tmp_path):
    _text_root(tmp_path, "csv", ["participant_id", "wave"], [["sub-001", "2025"], ["sub-002", "2026"]],
               {"wave": {"Format": "date"}})
    frame = pt.read_participants(tmp_path)
    assert frame["wave"].tolist() == ["2025", "2026"]
    [problem] = pt.check_dictionary(frame, pt.read_dictionary(tmp_path))
    assert "on 2 row(s): row 1 ('2025'), row 2 ('2026'), counting the first row of values as row 1" in problem


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_conforming_date_format_column_of_a_text_file_reads_as_before(tmp_path, fmt):
    _text_root(tmp_path, fmt, ["participant_id", "visit_date"],
               [["sub-001", "2025-02-17"], ["sub-002", "20250218"], ["sub-003", "n/a"]],
               {"visit_date": {"Format": "date"}})
    frame = pt.read_participants(tmp_path)
    dictionary = pt.read_dictionary(tmp_path)
    assert pt.check_dictionary(frame, dictionary) == []
    read = pt.participant_column(frame, "visit_date", dictionary=dictionary)
    assert read.kind == pt.DATETIME
    assert read.values.tolist()[:2] == [pd.Timestamp("2025-02-17"), pd.Timestamp("2025-02-18")]
    assert pd.isna(read.values.iloc[2])


def test_a_date_format_column_a_parquet_file_stores_as_text_is_held_to_the_same_rule(tmp_path):
    """Its dates are not typed, so they are read from what is written, as a tsv or csv's are; a parquet file has no
    header line, and the rows are counted from the first row of values."""
    written = ["2025-02-17", "2025", "2025/02/18", "2025-02-18T09:30:00Z"]
    pd.DataFrame({"participant_id": [f"sub-00{i}" for i in range(len(written))], "visit_date": written}).to_parquet(
        tmp_path / "participants.parquet", index=False)
    (tmp_path / "participants.json").write_text(json.dumps({"visit_date": {"Format": "date"}}), encoding="utf-8",
                                                newline="\n")
    frame = pt.read_participants(tmp_path)
    assert frame["visit_date"].tolist() == written
    [problem] = pt.check_dictionary(frame, pt.read_dictionary(tmp_path))
    assert ("on 3 row(s): row 2 ('2025'), row 3 ('2025/02/18'), row 4 ('2025-02-18T09:30:00Z'), counting the first "
            "row of values as row 1.") in problem
    assert "header" not in problem
    with pytest.raises(pt.ParticipantColumnError, match="not a calendar date in ISO 8601"):
        pt.participant_column(frame, "visit_date", dictionary=pt.read_dictionary(tmp_path))


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_row_of_a_text_file_has_one_number_in_every_message_about_its_dates(tmp_path, fmt):
    """The second row of values is row 2 whether ``timestamp`` or a column given ``Format`` ``date`` is at fault, and
    each message says how the rows are counted."""
    _text_root(tmp_path, fmt, ["participant_id", "timestamp", "visit_date"],
               [["sub-001", "2025-02-18", "2025-02-18"], ["sub-002", "03/04/2025", "2025/02/18"]],
               {"visit_date": {"Format": "date"}})
    [timestamp] = pt.validate_participants_file(tmp_path)
    assert "on 1 row(s): row 2 ('03/04/2025'), counting the first row of values as row 1." in timestamp
    _text_root(tmp_path, fmt, ["participant_id", "timestamp", "visit_date"],
               [["sub-001", "2025-02-18", "2025-02-18"], ["sub-002", "2025-03-04", "2025/02/18"]])
    [visit] = pt.check_dictionary(pt.read_participants(tmp_path), pt.read_dictionary(tmp_path))
    assert "on 1 row(s): row 2 ('2025/02/18'), counting the first row of values as row 1." in visit


@pytest.mark.parametrize("stored", ["datetime64", "date32"])
def test_a_date_format_column_a_parquet_file_types_is_unchanged(tmp_path, stored):
    days = pd.to_datetime(["2025-02-17", "2025-02-18", None])
    values = days if stored == "datetime64" else pd.Series(days).dt.date.astype(object).where(days.notna(), None)
    pd.DataFrame({"participant_id": ["sub-001", "sub-002", "sub-003"], "visit_date": values}).to_parquet(
        tmp_path / "participants.parquet", index=False)
    (tmp_path / "participants.json").write_text(json.dumps({"visit_date": {"Format": "date"}}), encoding="utf-8",
                                                newline="\n")
    frame = pt.read_participants(tmp_path)
    dictionary = pt.read_dictionary(tmp_path)
    assert pt.check_dictionary(frame, dictionary) == []
    read = pt.participant_column(frame, "visit_date", dictionary=dictionary)
    assert read.values.tolist()[:2] == [pd.Timestamp("2025-02-17"), pd.Timestamp("2025-02-18")]
