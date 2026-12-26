"""Explore ▸ Cohort's tables as one zip: the rows behind the page, and a dictionary of every column.

Held on the stranger roots: a free-text clinical column no list names, a
recording with two sessions, a store without sessions, and a session-mode
label file written by the package's own writer.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import participants as participants_table
from riseup.viz import figures
from riseup.viz.views import cohort
from riseup.viz.views import cohort_export as export
from riseup.viz.views import cohort_labels as labels
from riseup.viz.views import cohort_summary as summary
from riseup.viz.views import model
from riseup.viz.views import recording

from . import _fixtures as fx


@pytest.fixture(scope="module")
def recording_root(tmp_path_factory):
    return fx.write_recording_root(tmp_path_factory.mktemp("rec") / "root")


@pytest.fixture(scope="module")
def measured(recording_root):
    people = recording.list_participants(recording_root, epoch_length_s=3600)
    plan = summary.plan_summary(recording_root, tuple(people), read_all=False)
    per_person = summary.with_stretch(summary.summarise(recording_root, plan),
                                      summary.longest_stretches(recording_root, plan, max_gap_days=1))
    per_session = summary.with_stretch(
        summary.summarise(recording_root, plan, by_session=True),
        summary.longest_stretches(recording_root, plan, max_gap_days=1, by_session=True))
    return plan, per_person, per_session


@pytest.fixture(scope="module")
def outcome_root(tmp_path_factory):
    return fx.write_outcome_root(tmp_path_factory.mktemp("outcome") / "root", n_participants=12)


def _read(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {i.filename: archive.read(i) for i in archive.infolist()}


def test_the_participants_rows_are_the_people_listed_with_free_text_left_out(recording_root):
    participants = participants_table.read_participants(recording_root)
    people = sorted(participants[schema.PARTICIPANT_ID_COLUMN].astype(str).unique())[:3]
    tables = export.cohort_tables(participants=participants, people=people)
    rows = tables.files[export.PARTICIPANTS_FILE]
    assert set(rows[schema.PARTICIPANT_ID_COLUMN]) == set(people)
    assert len(rows) == participants[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(people).sum()
    # The preview's rule, measured over the whole file: the clinical notes stay out.
    assert fx.FREE_TEXT_COLUMN in tables.withheld
    assert tables.withheld == cohort.free_text_columns(participants)
    assert fx.FREE_TEXT_COLUMN not in rows.columns
    asked = export.cohort_tables(participants=participants, people=people, include_free_text=True)
    assert fx.FREE_TEXT_COLUMN in asked.files[export.PARTICIPANTS_FILE].columns and asked.withheld == ()


def test_the_dictionary_describes_every_column_of_every_file(recording_root, measured):
    plan, per_person, per_session = measured
    participants = participants_table.read_participants(recording_root)
    tables = export.cohort_tables(participants=participants, people=plan.people, per_person=per_person,
                                  per_session=per_session, max_gap_days=1)
    assert list(tables.files) == [export.PARTICIPANTS_FILE, export.PER_PERSON_FILE, export.PER_SESSION_FILE]
    columns = tables.columns
    assert tuple(columns.columns) == export.DICTIONARY_COLUMNS
    for path, frame in tables.files.items():
        assert list(columns.loc[columns["file"] == path, "column"]) == list(frame.columns)
    measures = columns[columns["file"] != export.PARTICIPANTS_FILE]
    assert (measures["description"] != "").all()
    stretch = measures[measures["column"] == summary.STRETCH_COLUMN].iloc[0]
    assert stretch["title"] == summary.stretch_words(1) and "up to 1 day" in stretch["description"]
    # A stretch is counted under a gap, so a table carrying one without it is refused.
    with pytest.raises(ValueError, match="max_gap_days"):
        export.cohort_tables(participants=None, people=plan.people, per_person=per_person)


def test_a_session_table_is_written_only_where_the_store_has_sessions(measured):
    plan, per_person, per_session = measured
    assert export.has_sessions(per_person)
    assert (per_session[schema.SESSION_COLUMN].notna()).all()
    without = per_person.assign(n_sessions=0)
    tables = export.cohort_tables(participants=None, people=plan.people, per_person=without,
                                  per_session=per_session, max_gap_days=1)
    assert export.PER_SESSION_FILE not in tables.files
    assert "n_sessions" not in tables.files[export.PER_PERSON_FILE].columns


def test_a_label_file_keeps_its_rows_for_the_people_listed_and_names_its_states(outcome_root):
    [f] = labels.offered(model.label_files(outcome_root)).files
    rows = labels.read_rows(outcome_root, f.name)
    assert schema.SESSION_COLUMN in rows.columns
    people = sorted(rows[schema.PARTICIPANT_ID_COLUMN].unique())[:4]
    tables = export.cohort_tables(participants=None, people=people, labels=[(f, rows)])
    path = f"{export.LABELS_FOLDER}/{f.name}.csv"
    assert set(tables.files[path][schema.PARTICIPANT_ID_COLUMN]) <= set(people)
    assert list(tables.files[path].columns) == list(rows.columns)
    state = tables.columns[(tables.columns["file"] == path)
                           & (tables.columns["column"] == schema.LABEL_STATE_COLUMN)].iloc[0]
    assert set(json.loads(state["levels"])) == {s.state for s in f.states}


def test_the_zip_holds_every_table_and_reads_back(recording_root, measured):
    plan, per_person, per_session = measured
    participants = participants_table.read_participants(recording_root)
    tables = export.cohort_tables(participants=participants, people=plan.people, per_person=per_person,
                                  per_session=per_session, max_gap_days=1)
    about = export.about_record(tables, filter=[], n_listed=len(plan.people), n_recorded=len(plan.people),
                                measured=plan, max_gap_days=1,
                                sources=export.sources_record(recording_root))
    data = export.zip_bytes(tables, about)
    files = _read(data)
    assert list(files) == [*tables.files, export.COLUMNS_FILE, export.ABOUT_FILE]
    back = pd.read_csv(io.BytesIO(files[export.PER_PERSON_FILE]), dtype={schema.PARTICIPANT_ID_COLUMN: str})
    assert list(back[schema.PARTICIPANT_ID_COLUMN]) == list(per_person[schema.PARTICIPANT_ID_COLUMN])
    assert list(back["recorded_days"]) == list(per_person["recorded_days"])
    assert back["first_day"].iloc[0] == per_person["first_day"].iloc[0].date().isoformat()
    record = json.loads(files[export.ABOUT_FILE])
    assert record["recordings"]["epoch_length_s"] == plan.epoch_length_s
    assert record["longest_stretch_max_gap_days"] == 1
    assert set(record["files"]) == {*tables.files, export.COLUMNS_FILE}
    # Only about.json's own time tells two zips of the same tables apart.
    assert export.zip_bytes(tables, about) == data


def test_the_sources_name_each_file_by_its_version_relative_to_the_root(outcome_root):
    [f] = labels.offered(model.label_files(outcome_root)).files
    sources = export.sources_record(outcome_root, [f.name])
    source = participants_table.find_participants_file(outcome_root)
    assert sources["participants"] == {"file": source.name, "fingerprint": figures.fingerprint(source)}
    assert str(outcome_root) not in json.dumps(sources)
    assert sources["label_files"][f.name]["label_source_version"].startswith("sha256:")
    assert "store_build_id" in sources


def test_the_tables_are_named_by_their_complete_build_and_an_unfinished_one_is_unknown(tmp_path):
    """While a build is unfinished the tables on disk are no finished build's, so the export names none
    (``canonical.complete_build_id``), as a model reading the tables would."""
    root = fx.write_root(tmp_path / "root")
    build = canonical.start_build(root, command="test", overwrite=True)
    assert export.sources_record(root)["store_build_id"] is None
    canonical.finish_build(root, build)
    assert export.sources_record(root)["store_build_id"] == build


def test_the_filter_is_recorded_as_plain_json():
    record = export.filter_record(
        [cohort.Condition("kohorte", values=(np.int64(2), "Nord")),
         cohort.Condition("groesse_m", low=np.float64(1.6), high=1.9, conflicts=cohort.CONFLICTS_INCLUDE),
         cohort.Condition("aufnahme", low=dt.date(2026, 3, 2), high=pd.Timestamp("2026-04-01"))],
        label_state="episode", label_files={"befund": ["2", "1"]})
    assert json.loads(json.dumps(record)) == [
        {"column": "kohorte", "values": [2, "Nord"], "visits_that_differ": cohort.CONFLICTS_EXCLUDE},
        {"column": "groesse_m", "between": [1.6, 1.9], "visits_that_differ": cohort.CONFLICTS_INCLUDE},
        {"column": "aufnahme", "between": ["2026-03-02", "2026-04-01"],
         "visits_that_differ": cohort.CONFLICTS_EXCLUDE},
        {"label_file": "befund", "states": ["1", "2"]},
        {"column": schema.LABEL_STATE_COLUMN, "has_a_period_labelled": "episode"},
    ]


def test_the_page_says_what_the_zip_holds():
    words = export.extract_words(n_people=1, has_participants=True, measured=False, per_session=False,
                                 label_files=())
    assert words == ("A zip of CSV tables that join on participant_id: the participants file's rows for the "
                     "1 person listed, and what every column means. Measure the recordings above to add "
                     "their summaries.")
    words = export.extract_words(n_people=12, has_participants=False, measured=True, per_session=True,
                                 label_files=("befund",))
    assert words == ("A zip of CSV tables that join on participant_id: their recordings in numbers, per "
                     "person and per session, the rows of 1 label file used here (befund), and what every "
                     "column means.")
