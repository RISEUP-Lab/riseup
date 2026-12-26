"""``outcomes.other_events``: the other-events table's gate, writer and reader, on windows passed in.

The windows here are passed in, as a study's config would give them; the gate holds none of its own.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import labels
from riseup.preprocessing.outcomes import other_events as oe

WINDOWS = {
    "clinic_visit": oe.EventWindow(21, (35,)),
    "short_illness": oe.EventWindow(10, (20,)),
    "injection": oe.EventWindow(0, (4,)),
    "surgery": oe.EventWindow(0, (60,)),
    "long_event": oe.EventWindow(0, (30, 300, 500)),
    "infection": oe.EventWindow(7, (45,)),
}


def _table(rows):
    """rows: (participant, kind, event start, event end, window start, window end)."""
    return pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype="string"),
        "kind": pd.array([r[1] for r in rows], dtype="string"),
        **{c: pd.to_datetime([r[k] for r in rows]) for k, c in enumerate(oe.OTHER_EVENTS_COLUMNS[2:], start=2)},
    })


#: Examples: each window counted by hand from its event's dates and its kind's window.
TABLE = _table([
    ("1", "injection", "2022-06-01", "2022-06-01", "2022-06-01", "2022-06-05"),          # +4
    ("1", "clinic_visit", "2023-03-10", "2023-03-12", "2023-02-17", "2023-04-16"),       # -21, +35
    ("2", "short_illness", "2023-04-20", "2023-04-20", "2023-04-10", "2023-05-10"),      # -10, +20
    ("2", "infection", "2022-10-05", "2022-10-05", "2022-09-28", "2022-11-19"),          # -7, +45
    ("3", "surgery", "2023-05-01", "2023-05-01", "2023-05-01", "2023-06-30"),            # +60
    ("3", "long_event", "2021-01-10", "2021-01-10", "2021-01-10", "2022-05-25"),         # no recorded end: +500
    ("4", "long_event", "2021-01-10", "2021-10-01", "2021-01-10", "2022-07-28"),         # a recorded end: +300
])


def test_windows_that_follow_from_their_events_dates_pass_the_gate():
    oe.assert_other_events(TABLE, windows=WINDOWS)


@pytest.mark.parametrize("change, why", [
    (lambda f: f.assign(kind=f["kind"].replace({"injection": "holiday"})), "not among the event windows"),
    (lambda f: f.assign(window_end=f["window_end"].where(f.index != 0, pd.Timestamp("2022-06-06"))), "do not follow"),
    (lambda f: f.assign(window_start=f["window_start"].where(f.index != 1, pd.Timestamp("2023-02-18"))),
     "do not follow"),
    (lambda f: f.assign(event_end=f["event_end"].where(f.index != 1, pd.Timestamp("2023-03-01"))), "end before"),
    (lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True), "twice"),
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 0, "a b")), "identifiers"),
    (lambda f: f.assign(event_start=f["event_start"] + pd.Timedelta(hours=3)), "time of day"),
    (lambda f: f[list(reversed(oe.OTHER_EVENTS_COLUMNS))], "exactly"),
    (lambda f: f.assign(kind=f["kind"].where(f.index != 0, None)), "missing values"),
])
def test_the_gate_refuses_with_the_reason(change, why):
    with pytest.raises(ValueError, match=why):
        oe.assert_other_events(change(TABLE).reset_index(drop=True), windows=WINDOWS)


def test_a_kind_the_windows_do_not_name_is_unknown():
    without = {k: v for k, v in WINDOWS.items() if k != "infection"}
    with pytest.raises(ValueError, match="infection"):
        oe.assert_other_events(TABLE, windows=without)


def test_written_and_read_back_with_its_windows(tmp_path):
    version = oe.write_other_events(tmp_path, "study_a__other_events", TABLE, windows=WINDOWS)
    read = oe.read_other_events(tmp_path, "study_a__other_events", windows=None)
    assert read.windows == WINDOWS and read.version == version == oe.other_events_version(TABLE.iloc[::-1])
    pd.testing.assert_frame_equal(read.rows.sort_values(list(oe.OTHER_EVENTS_COLUMNS)).reset_index(drop=True),
                                  TABLE.sort_values(list(oe.OTHER_EVENTS_COLUMNS)).reset_index(drop=True),
                                  check_dtype=False)
    assert oe.read_other_events(tmp_path, "study_a__other_events", windows=WINDOWS).version == version
    # Not a labelling: never listed.
    assert "study_a__other_events" not in labels.list_labellings(tmp_path)["name"].tolist()


def test_the_reader_refuses_other_windows_and_unrecorded_files(tmp_path):
    oe.write_other_events(tmp_path, "study_b__other_events",
                          TABLE.loc[TABLE["kind"] != "infection"].reset_index(drop=True),
                          windows={k: v for k, v in WINDOWS.items() if k != "infection"})
    with pytest.raises(ValueError, match="written with the windows"):
        oe.read_other_events(tmp_path, "study_b__other_events", windows=WINDOWS)
    TABLE.to_parquet(tmp_path / labels.LABELS_DIRNAME / "loose__other_events.parquet", index=False)
    with pytest.raises(ValueError, match="records no event windows"):
        oe.read_other_events(tmp_path, "loose__other_events", windows=None)
    with pytest.raises(FileNotFoundError, match="not yet written"):
        oe.read_other_events(tmp_path, "study_a__other_events", windows=None)


def test_the_writer_refuses_a_bad_name_bad_rows_and_an_existing_file(tmp_path):
    with pytest.raises(ValueError, match="other-events table's name"):
        oe.write_other_events(tmp_path, "study_a", TABLE, windows=WINDOWS)
    with pytest.raises(ValueError, match="not among"):
        oe.write_other_events(tmp_path, "x__other_events", TABLE, windows={"injection": WINDOWS["injection"]})
    assert not (tmp_path / labels.LABELS_DIRNAME / "x__other_events.parquet").exists()
    oe.write_other_events(tmp_path, "x__other_events", TABLE, windows=WINDOWS)
    with pytest.raises(FileExistsError):
        oe.write_other_events(tmp_path, "x__other_events", TABLE, windows=WINDOWS)
    assert oe.write_other_events(tmp_path, "x__other_events", TABLE, windows=WINDOWS, dry_run=True, overwrite=True)


def test_an_event_window_is_whole_days():
    with pytest.raises(ValueError, match="whole numbers"):
        oe.EventWindow(-1, (6,))
    with pytest.raises(ValueError, match="at least one"):
        oe.EventWindow(0, ())


def test_the_table_is_catalogued_like_every_file_of_labels(tmp_path):
    """``labels/`` has one catalogue: the writer seals the table there, marked as an other-events table, with its
    windows, its version and the study's description; it is never listed, nor read, as a labelling."""
    name = "study_a__other_events"
    version = oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, entry={"family": "depression"})
    entry = labels.read_catalogue(tmp_path)["files"][f"{name}.parquet"]
    assert entry[labels.OTHER_EVENTS_KEY] == "study_a" and entry["family"] == "depression"
    assert entry["label_source_version"] == version and set(entry["windows"]) == set(WINDOWS)
    assert name not in labels.list_labellings(tmp_path)["name"].tolist()
    with pytest.raises(ValueError, match="not a labelling name"):
        labels.read_labelling(tmp_path, name)
    with pytest.raises(ValueError, match="the writer sets them"):
        oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, overwrite=True,
                              entry={labels.OTHER_EVENTS_KEY: "something_else"})


def test_the_reader_refuses_a_table_its_catalogue_does_not_seal(tmp_path):
    import json

    name = "study_b__other_events"
    oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS)
    catalogue_file = tmp_path / labels.LABELS_DIRNAME / labels.CATALOGUE_FILENAME
    sealed = json.loads(catalogue_file.read_text(encoding="utf-8"))

    def catalogue(change):
        doc = json.loads(json.dumps(sealed))
        change(doc["files"])
        catalogue_file.write_text(json.dumps(doc), encoding="utf-8", newline="\n")

    catalogue(lambda files: files.pop(f"{name}.parquet"))
    with pytest.raises(ValueError, match="has no entry"):
        oe.read_other_events(tmp_path, name, windows=None)
    catalogue(lambda files: files[f"{name}.parquet"].pop(labels.OTHER_EVENTS_KEY))
    with pytest.raises(ValueError, match="does not mark it"):
        oe.read_other_events(tmp_path, name, windows=None)
    catalogue(lambda files: files[f"{name}.parquet"].update(label_source_version="sha256:0000000000000000"))
    with pytest.raises(ValueError, match="changed after it was written"):
        oe.read_other_events(tmp_path, name, windows=None)
    catalogue(lambda files: None)
    assert oe.read_other_events(tmp_path, name, windows=None).version == sealed["files"][f"{name}.parquet"][
        "label_source_version"]


def test_the_catalogue_writer_keeps_the_two_kinds_of_entry_apart(tmp_path):
    name = "x__other_events"
    version = oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS)
    with pytest.raises(ValueError, match="must carry"):
        labels.write_catalogue(tmp_path, {name: {"label_source_version": version}})
    with pytest.raises(ValueError, match="seals the file as it is"):
        labels.write_catalogue(tmp_path, {name: {labels.OTHER_EVENTS_KEY: "x", "label_source_version": "sha256:0"}})
    rows = pd.DataFrame({"participant_id": ["1"], "label_start": pd.to_datetime(["2022-01-01"]),
                         "label_end": pd.to_datetime(["2022-01-31"]), "label_state": ["cold"]})
    labels.write_label_file(tmp_path, "x", rows, mode="span", entry={"family": "x"})
    entry = dict(labels.read_catalogue(tmp_path)["files"]["x.parquet"])
    with pytest.raises(ValueError, match="only an other-events table's entry"):
        labels.write_catalogue(tmp_path, {"x": {**entry, labels.OTHER_EVENTS_KEY: "x"}})


def test_the_settings_fingerprint_is_carried_by_the_writer_and_returned_by_the_reader(tmp_path):
    """``SETTINGS_KEY``: a supplier's fingerprint of the settings the table was built with, sealed in its catalogue
    entry by the writer and returned by the reader, never interpreted; ``None`` where the entry records none."""
    import json

    name = "study_a__other_events"
    oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, entry={"family": "depression"})
    assert oe.read_other_events(tmp_path, name, windows=None).settings is None
    oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, overwrite=True,
                          entry={"family": "depression", oe.SETTINGS_KEY: "0123456789abcdef"})
    assert labels.read_catalogue(tmp_path)["files"][f"{name}.parquet"][oe.SETTINGS_KEY] == "0123456789abcdef"
    assert oe.read_other_events(tmp_path, name, windows=None).settings == "0123456789abcdef"
    # Another value is carried as it is: the package compares it with nothing.
    oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, overwrite=True, entry={oe.SETTINGS_KEY: "other"})
    assert oe.read_other_events(tmp_path, name, windows=WINDOWS).settings == "other"
    for bad in ("", 5, None, ["0123456789abcdef"]):
        with pytest.raises(ValueError, match="a non-empty string"):
            oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS, overwrite=True,
                                  entry={oe.SETTINGS_KEY: bad})
    catalogue_file = tmp_path / labels.LABELS_DIRNAME / labels.CATALOGUE_FILENAME
    doc = json.loads(catalogue_file.read_text(encoding="utf-8"))
    doc["files"][f"{name}.parquet"][oe.SETTINGS_KEY] = 5
    catalogue_file.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="a non-empty string"):
        oe.read_other_events(tmp_path, name, windows=None)


def test_a_table_whose_catalogue_entry_cannot_be_written_is_not_left_on_the_root(tmp_path, monkeypatch):
    """The file and its entry go together: a first write leaves no file, a replacement leaves the file it replaced."""
    name = "study_a__other_events"
    path = tmp_path / labels.LABELS_DIRNAME / f"{name}.parquet"

    def refuses(*args, **kwargs):
        raise OSError("the catalogue cannot be written")

    with monkeypatch.context() as patched:
        patched.setattr(labels, "write_catalogue", refuses)
        with pytest.raises(OSError, match="cannot be written"):
            oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS)
    assert not path.exists()
    version = oe.write_other_events(tmp_path, name, TABLE, windows=WINDOWS)
    held = path.read_bytes()
    with monkeypatch.context() as patched:
        patched.setattr(labels, "write_catalogue", refuses)
        with pytest.raises(OSError, match="cannot be written"):
            oe.write_other_events(tmp_path, name, TABLE.iloc[:3], windows=WINDOWS, overwrite=True)
    assert path.read_bytes() == held
    assert oe.read_other_events(tmp_path, name, windows=WINDOWS).version == version  # still the sealed table


@pytest.mark.parametrize("call", [
    pytest.param(lambda root: oe.write_other_events(root, "x__other_events", TABLE, windows=WINDOWS), id="write"),
    pytest.param(lambda root: oe.write_other_events(root, "x__other_events", TABLE, windows=WINDOWS, dry_run=True),
                 id="dry_run"),
    pytest.param(lambda root: oe.read_other_events(root, "x__other_events", windows=None), id="read"),
    pytest.param(lambda root: oe.table_version(root, "x__other_events"), id="table_version"),
])
def test_a_cloud_location_without_its_filesystem_is_refused(tmp_path, monkeypatch, call):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="is a URI but no filesystem= was given"):
        call("gs://bucket/study")
    assert list(tmp_path.iterdir()) == []
