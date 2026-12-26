"""``preprocessing/outcomes/labels.py``: one labelling read, checked against its catalogue, and selected."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing import labeling
from riseup.preprocessing.outcomes import labels


def _rows(spans):
    """spans: (participant, first day, last day, state), both days in."""
    return pd.DataFrame({
        "participant_id": pd.array([s[0] for s in spans], dtype="string"),
        "label_start": pd.to_datetime([s[1] for s in spans]),
        "label_end": pd.to_datetime([s[2] for s in spans]),
        "label_state": pd.array([s[3] for s in spans], dtype="string"),
    })


STATE = _rows([
    ("p1", "2022-01-01", "2022-01-20", "cold"),
    ("p1", "2022-01-21", "2022-01-31", "hot_a"),
    ("p2", "2022-02-01", "2022-02-10", "hot_b"),
    ("p3", "2022-01-01", "2022-03-01", "cold"),
])
TRAIT = _rows([
    ("p1", "2022-01-01", "2022-03-01", "prevalent"),
    ("p2", "2022-01-01", "2022-03-01", "control_strict"),
    ("p3", "2022-01-01", "2022-03-01", "control_broad"),
    ("p4", "2022-01-01", "2022-03-01", "control"),
])


def _entries():
    return {
        "fever_state.parquet": {
            "family": "infection", "task": "state", "role": "primary",
            "label_source_version": labeling.label_source_version(STATE),
            "selections": {"main": {"states": ["hot_a"], "role": "primary"},
                           "all": {"states": ["hot_a", "hot_b"], "role": "secondary"}},
        },
        "anxiety_trait.parquet": {
            "family": "anxiety", "task": "trait", "role": "primary",
            "label_source_version": labeling.label_source_version(TRAIT),
            "control_states": ["control_strict", "control_broad", "control"],
            "main_control_states": ["control_strict", "control_broad"],
            "strict_control_states": ["control_strict"],
        },
    }


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / labels.LABELS_DIRNAME
    folder.mkdir()
    STATE.to_parquet(folder / "fever_state.parquet")
    TRAIT.to_parquet(folder / "anxiety_trait.parquet")
    (folder / labels.CATALOGUE_FILENAME).write_text(json.dumps({"files": _entries()}), encoding="utf-8", newline="\n")
    return tmp_path


def _catalogue(root, files):
    (root / labels.LABELS_DIRNAME / labels.CATALOGUE_FILENAME).write_text(json.dumps({"files": files}), encoding="utf-8", newline="\n")


def test_a_file_reads_whole_with_the_version_labeling_reports(root):
    got = labels.read_labelling(root, "fever_state")
    assert got.kept_states == ("cold", "hot_a", "hot_b")
    assert len(got.rows) == len(STATE) and tuple(got.rows.columns) == labeling.LABEL_FILE_COLUMNS
    assert str(got.rows["participant_id"].dtype) == "string"
    timeline = labeling.build_label_timeline(got.rows, max_timeline_days=1000)
    assert got.label_source_version == timeline.label_source_version


def test_an_unselected_hot_state_is_dropped_and_cold_is_kept(root):
    got = labels.read_labelling(root, "fever_state", selection="main")
    assert got.kept_states == ("cold", "hot_a")
    assert "p2" not in set(got.rows["participant_id"])           # unscorable, not relabelled cold
    assert set(got.rows["label_state"]) == {"cold", "hot_a"}


def test_a_control_selection_drops_unchosen_tiers_and_keeps_every_case(root):
    got = labels.read_labelling(root, "anxiety_trait", selection="main")
    assert got.kept_states == ("control_broad", "control_strict", "prevalent")
    assert labels.read_labelling(root, "anxiety_trait", selection="strict").kept_states == (
        "control_strict", "prevalent")


def test_a_files_own_order_is_the_order_its_rows_first_hold_its_categories(root):
    """``Labelling.category_order``, the one definition of a label file's own order, which ``kept_states`` and the
    catalogue's ``states`` (both sorted) do not keep: a case-control comparison's default reference
    (``experiments.pipeline.grouping_frame``) and the Results page's picker of it both read it."""
    got = labels.read_labelling(root, "anxiety_trait")
    assert got.category_order == ("prevalent", "control_strict", "control_broad", "control")
    assert got.kept_states == tuple(sorted(got.category_order))
    assert labels.read_labelling(root, "anxiety_trait", selection="strict").category_order == (
        "prevalent", "control_strict")


def test_the_id_tells_selections_apart_and_ignores_the_route(root):
    whole = labels.read_labelling(root, "fever_state")
    primary = labels.read_labelling(root, "fever_state", selection="main")
    explicit = labels.read_labelling(root, "fever_state", states=["hot_a", "cold"])
    assert whole.labelling_id != primary.labelling_id
    assert primary.labelling_id == explicit.labelling_id
    assert primary.label_source_version == whole.label_source_version


def test_a_file_edited_after_cataloguing_is_refused(root):
    STATE.iloc[:-1].to_parquet(root / "labels" / "fever_state.parquet")
    with pytest.raises(ValueError, match="changed after it was catalogued"):
        labels.read_labelling(root, "fever_state")


def test_a_file_missing_from_an_existing_catalogue_is_refused(root):
    _catalogue(root, {"fever_state.parquet": _entries()["fever_state.parquet"]})
    with pytest.raises(ValueError, match="not in _CATALOGUE.json"):
        labels.read_labelling(root, "anxiety_trait")


def test_without_a_catalogue_a_file_loads_but_has_no_named_selection(root):
    (root / "labels" / labels.CATALOGUE_FILENAME).unlink()
    got = labels.read_labelling(root, "fever_state", states=["cold"])
    assert got.entry is None and set(got.rows["label_state"]) == {"cold"}
    with pytest.raises(ValueError, match="no catalogue entry"):
        labels.read_labelling(root, "fever_state", selection="main")


def test_a_trait_entry_without_control_states_refuses_a_named_selection(root):
    entries = _entries()
    del entries["anxiety_trait.parquet"]["control_states"]
    _catalogue(root, entries)
    with pytest.raises(ValueError, match="control_states"):
        labels.read_labelling(root, "anxiety_trait", selection="main")
    got = labels.read_labelling(root, "anxiety_trait", states=["prevalent", "control_strict"])
    assert got.kept_states == ("control_strict", "prevalent")


def test_bad_requests_are_refused(root):
    with pytest.raises(ValueError, match="not both"):
        labels.read_labelling(root, "fever_state", selection="main", states=["cold"])
    with pytest.raises(ValueError, match="not in this labelling"):
        labels.read_labelling(root, "fever_state", states=["hot_c"])
    with pytest.raises(ValueError, match="declares"):
        labels.read_labelling(root, "fever_state", selection="nonsense")
    with pytest.raises(FileNotFoundError):
        labels.read_labelling(root, "influenza_state")
    with pytest.raises(ValueError, match="not a labelling name"):
        labels.read_labelling(root, "../fever_state")


def test_a_file_that_is_not_a_label_file_is_refused(root):
    STATE.assign(extra=1).to_parquet(root / "labels" / "fever_state.parquet")
    with pytest.raises(ValueError, match="exactly the columns"):
        labels.read_labelling(root, "fever_state")


def test_a_read_over_the_byte_budget_is_refused(root):
    with pytest.raises(ValueError, match="budget"):
        labels.read_labelling(root, "fever_state", byte_budget=10)
    assert labels.read_labelling(root, "fever_state", byte_budget=10, force_full_read=True).rows is not None


def test_the_participants_files_own_labels_are_one_more_source(tmp_path):
    demographics = pd.DataFrame({"participant_id": pd.array(["p9"], dtype="string")})
    frame = pd.concat([STATE, demographics], ignore_index=True)
    frame.to_parquet(tmp_path / "participants.parquet")
    got = labels.read_labelling(tmp_path)
    assert got.name is None and len(got.rows) == len(STATE)          # the demographics row is no label
    assert got.label_source_version == labeling.build_label_timeline(
        frame, max_timeline_days=1000).label_source_version


def test_a_participants_file_without_labels_says_where_to_look(tmp_path):
    pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string")}).to_parquet(tmp_path / "participants.parquet")
    with pytest.raises(ValueError, match="labels/"):
        labels.read_labelling(tmp_path)


def test_list_labellings_reads_the_catalogue_and_no_label_file(root):
    listed = labels.list_labellings(root).set_index("name")
    assert list(listed.index) == ["anxiety_trait", "fever_state"]
    assert listed.loc["fever_state", "selections"] == ["all", "main"]
    assert listed.loc["anxiety_trait", "selections"] == ["main", "strict"]
    assert bool(listed.loc["fever_state", "in_catalogue"])


@pytest.mark.parametrize("suffix", labels.RESERVED_SUFFIXES)
def test_list_labellings_skips_the_reserved_files_beside_a_label_file(root, suffix):
    """``<stem>.reasons.parquet`` and ``<stem>.pairs.parquet`` are not labellings, nor is a labelling
    family's other-events table, ``<stem>__other_events.parquet`` (``outcomes.other_events``)."""
    assert set(labels.RESERVED_SUFFIXES) == {".reasons", ".pairs", "__other_events"}
    pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string")}).to_parquet(
        root / labels.LABELS_DIRNAME / f"fever_state{suffix}.parquet")
    assert list(labels.list_labellings(root)["name"]) == ["anxiety_trait", "fever_state"]


def test_kept_states_is_selection_plus_everything_not_selectable():
    assert labels.kept_states({"cold", "hot_a", "hot_b"}, {"hot_a", "hot_b"}, {"hot_a"}) == ("cold", "hot_a")


def test_declared_controls_make_every_other_state_selectable():
    """With ``control_states`` on a state entry, a hot state no selection names is selectable, so
    every selection drops it (unscorable, never cold); without, it is kept (catalogues written
    before the key)."""
    entry = {"selections": {"main": {"states": ["hot_a"]}}, "states": ["cold", "hot_a", "hot_b"]}
    selectable, chosen = labels.selections_of(entry)["main"]
    assert labels.kept_states(entry["states"], selectable, chosen) == ("cold", "hot_a", "hot_b")
    entry["control_states"] = ["cold"]
    selectable, chosen = labels.selections_of(entry)["main"]
    assert labels.kept_states(entry["states"], selectable, chosen) == ("cold", "hot_a")
    # the states the file holds, when given, are what count
    selectable, _ = labels.selections_of(entry, ["cold", "hot_a", "hot_c"])["main"]
    assert selectable == {"hot_a", "hot_c"}
    with pytest.raises(ValueError, match="control states"):
        labels.selections_of({**entry, "selections": {"bad": {"states": ["cold"]}}})


def test_a_state_selection_with_declared_controls_reads_only_its_hot_states(tmp_path):
    folder = tmp_path / labels.LABELS_DIRNAME
    folder.mkdir()
    STATE.to_parquet(folder / "fever_state.parquet")
    entry = {**_entries()["fever_state.parquet"], "control_states": ["cold"]}
    entry["selections"] = {"main": entry["selections"]["main"]}         # hot_b named by none
    (folder / labels.CATALOGUE_FILENAME).write_text(json.dumps({"files": {"fever_state.parquet": entry}}), encoding="utf-8", newline="\n")
    got = labels.read_labelling(tmp_path, "fever_state", selection="main")
    assert got.kept_states == ("cold", "hot_a")


@pytest.mark.parametrize("bad_row", [
    ("p4", None, None, None),           # no span and no state: a missing label is no row
    ("p4", "2022-01-01", "2022-01-05", ""),  # an empty-string state
])
def test_a_label_file_the_gate_refuses_raises_a_schema_error_on_reading(tmp_path, bad_row):
    from riseup.preprocessing import schema

    folder = tmp_path / labels.LABELS_DIRNAME
    folder.mkdir()
    pd.concat([STATE, _rows([bad_row])], ignore_index=True).to_parquet(folder / "fever_state.parquet")
    with pytest.raises(schema.SchemaError):
        labels.read_labelling(tmp_path, "fever_state")


# --- session mode and lenient reading ------------------------------------------------------------------------


SESSIONS = pd.DataFrame({
    "participant_id": pd.array(["p1", "p1", "p2"], dtype="string"),
    "session_id": pd.array(["dep-1", "dep-2", "dep-3"], dtype="string"),
    "label_state": pd.array(["low", "high", "low"], dtype="string"),
})


def test_a_session_mode_file_reads_with_its_mode_and_selections(tmp_path):
    (tmp_path / "labels").mkdir()
    SESSIONS.to_parquet(tmp_path / "labels" / "mood.parquet")
    got = labels.read_labelling(tmp_path, "mood")
    assert got.mode == "session" and tuple(got.rows.columns) == labeling.LABEL_FILE_SESSION_COLUMNS
    assert got.label_source_version == labeling.label_source_version(SESSIONS)
    assert labels.read_labelling(tmp_path, "mood", states=["high"]).rows["session_id"].tolist() == ["dep-2"]
    assert got.kept_states == ("high", "low")


def test_a_span_file_reads_with_mode_span(root):
    assert labels.read_labelling(root, "fever_state").mode == "span"


@pytest.mark.parametrize("store", ["date32", "timestamp_us", "object_text", "reordered"])
def test_an_ordinary_file_from_another_writer_reads_as_the_same_labelling(tmp_path, store):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "labels").mkdir()
    frame = STATE.copy()
    if store == "date32":
        table = pa.table({"participant_id": frame["participant_id"].astype(str).tolist(),
                          "label_start": pa.array(frame["label_start"].dt.date.tolist(), pa.date32()),
                          "label_end": pa.array(frame["label_end"].dt.date.tolist(), pa.date32()),
                          "label_state": frame["label_state"].astype(str).tolist()})
    elif store == "timestamp_us":
        table = pa.table({"participant_id": frame["participant_id"].astype(str).tolist(),
                          "label_start": pa.array(frame["label_start"], pa.timestamp("us")),
                          "label_end": pa.array(frame["label_end"], pa.timestamp("us")),
                          "label_state": frame["label_state"].astype(str).tolist()})
    elif store == "object_text":
        table = pa.Table.from_pandas(frame.astype({"participant_id": object, "label_state": object}),
                                     preserve_index=False)
    else:
        table = pa.Table.from_pandas(frame[["label_state", "label_end", "participant_id", "label_start"]],
                                     preserve_index=False)
    pq.write_table(table, tmp_path / "labels" / "fever_state.parquet")
    got = labels.read_labelling(tmp_path, "fever_state")
    assert got.label_source_version == labeling.label_source_version(STATE)
    pd.testing.assert_frame_equal(got.rows, STATE)


def test_a_date_with_a_time_of_day_is_still_refused(tmp_path):
    (tmp_path / "labels").mkdir()
    STATE.assign(label_start=STATE["label_start"] + pd.Timedelta(hours=9)).to_parquet(
        tmp_path / "labels" / "fever_state.parquet")
    with pytest.raises(Exception, match="time component"):
        labels.read_labelling(tmp_path, "fever_state")


def test_a_gate_refusal_on_reading_names_the_labelling(tmp_path):
    (tmp_path / "labels").mkdir()
    SESSIONS.assign(session_id=["dep-1", "dep-1", "dep-3"]).astype({"session_id": "string"}).to_parquet(
        tmp_path / "labels" / "mood.parquet")
    with pytest.raises(Exception, match="label file 'mood'"):
        labels.read_labelling(tmp_path, "mood")


def test_a_catalogue_entry_without_a_version_is_refused_for_lacking_the_key(root):
    catalogue = json.loads((root / "labels" / labels.CATALOGUE_FILENAME).read_text(encoding="utf-8"))
    del catalogue["files"]["fever_state.parquet"]["label_source_version"]
    (root / "labels" / labels.CATALOGUE_FILENAME).write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="lacks the key 'label_source_version'"):
        labels.read_labelling(root, "fever_state")


# --- writing ------------------------------------------------------------------------------------------------


def test_a_written_label_file_is_sealed_in_a_new_catalogue(tmp_path):
    version = labels.write_label_file(tmp_path, "fever_state", STATE, mode="span", entry={"family": "infection"})
    assert version == labeling.label_source_version(STATE)
    catalogue = labels.read_catalogue(tmp_path)
    assert catalogue == {"files": {"fever_state.parquet": {"family": "infection", "label_source_version": version}}}
    got = labels.read_labelling(tmp_path, "fever_state")
    assert got.label_source_version == version and got.entry["family"] == "infection"


def test_a_session_mode_file_is_written_and_read_back(tmp_path):
    version = labels.write_label_file(tmp_path, "mood", SESSIONS[["label_state", "participant_id", "session_id"]],
                                      mode="session")
    got = labels.read_labelling(tmp_path, "mood")
    assert got.mode == "session" and got.label_source_version == version
    pd.testing.assert_frame_equal(got.rows, SESSIONS)


OCCASIONS = SESSIONS.assign(occasion_id=pd.array(["visit-1", "visit-2", "visit-1"], dtype="string"))[
    list(labeling.LABEL_FILE_OCCASION_COLUMNS)]


def test_every_identifier_of_the_label_file_forms_is_restored_from_object():
    forms = (labeling.LABEL_FILE_COLUMNS, labeling.LABEL_FILE_SESSION_COLUMNS, labeling.LABEL_FILE_OCCASION_COLUMNS)
    identifiers = {c for form in forms for c in form} - set(labeling.schema.LABEL_SPAN_COLUMNS)
    assert set(labels._TEXT_COLUMNS) == identifiers
    assert {"participant_id", "session_id", "occasion_id", "label_state"} == identifiers


def test_an_occasion_file_written_without_pandas_metadata_reads_back(tmp_path):
    """pyarrow, polars or R store text as plain strings, which pandas reads as ``object``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "labels").mkdir()
    table = pa.table({c: OCCASIONS[c].astype(str).tolist() for c in OCCASIONS.columns})
    assert table.schema.metadata is None
    pq.write_table(table, tmp_path / "labels" / "mood.parquet")
    got = labels.read_labelling(tmp_path, "mood")
    assert got.mode == "session" and got.label_source_version == labeling.label_source_version(OCCASIONS)
    pd.testing.assert_frame_equal(got.rows, OCCASIONS)


def test_an_occasion_file_with_object_identifiers_is_written(tmp_path):
    version = labels.write_label_file(tmp_path, "mood", OCCASIONS.astype(object), mode="session")
    got = labels.read_labelling(tmp_path, "mood")
    assert got.label_source_version == version
    pd.testing.assert_frame_equal(got.rows, OCCASIONS)


def test_writing_keeps_every_other_entry_and_key_of_the_catalogue(root):
    catalogue = json.loads((root / "labels" / labels.CATALOGUE_FILENAME).read_text(encoding="utf-8"))
    catalogue["cohort"] = "a free-form key"
    (root / "labels" / labels.CATALOGUE_FILENAME).write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    labels.write_label_file(root, "mood", SESSIONS, mode="session", entry={"family": "mood"})
    after = labels.read_catalogue(root)
    assert after["cohort"] == "a free-form key"
    assert after["files"]["fever_state.parquet"] == catalogue["files"]["fever_state.parquet"]
    assert set(after["files"]) == {"fever_state.parquet", "anxiety_trait.parquet", "mood.parquet"}


def test_rewriting_without_an_entry_keeps_the_description_and_updates_the_version(root):
    edited = STATE.assign(label_state=STATE["label_state"].replace({"hot_b": "hot_a"}))
    with pytest.raises(FileExistsError):
        labels.write_label_file(root, "fever_state", edited, mode="span")
    version = labels.write_label_file(root, "fever_state", edited, mode="span", overwrite=True)
    entry = labels.read_catalogue(root)["files"]["fever_state.parquet"]
    assert entry["label_source_version"] == version != labeling.label_source_version(STATE)
    assert entry["family"] == "infection" and "selections" in entry


@pytest.mark.parametrize("kwargs, error, match", [
    ({"entry": {"label_source_version": "sha256:0"}}, ValueError, "the writer computes it"),
    ({"mode": "session"}, ValueError, "session-mode label file has exactly the columns"),
    ({"mode": "visit"}, ValueError, "unknown label file mode"),
    ({"one_day_spans": True}, ValueError, r"4 span\(s\) are longer than one day"),
])
def test_a_bad_write_is_refused_before_anything_is_written(tmp_path, kwargs, error, match):
    kwargs = {"mode": "span", **kwargs}
    with pytest.raises(error, match=match):
        labels.write_label_file(tmp_path, "fever_state", STATE, **kwargs)
    assert not (tmp_path / "labels").exists()


def test_one_day_spans_accept_an_events_file(tmp_path):
    events = _rows([("p1", "2022-01-21", "2022-01-21", "incident"), ("p2", "2022-02-01", "2022-02-01", "incident")])
    labels.write_label_file(tmp_path, "depressive_events", events, mode="span", one_day_spans=True)
    with pytest.raises(ValueError, match="span-mode files"):
        labels.write_label_file(tmp_path, "mood", SESSIONS, mode="session", one_day_spans=True)


def test_write_catalogue_checks_each_entry_against_its_file(root):
    with pytest.raises(FileNotFoundError):
        labels.write_catalogue(root, {"missing": {"label_source_version": "sha256:0"}})
    with pytest.raises(ValueError, match="lacks 'label_source_version'"):
        labels.write_catalogue(root, {"fever_state": {"family": "infection"}})
    with pytest.raises(ValueError, match="an entry seals the file as it is"):
        labels.write_catalogue(root, {"fever_state": {"label_source_version": labeling.label_source_version(TRAIT)}})
    labels.write_catalogue(root, {"fever_state": {"family": "renamed",
                                                  "label_source_version": labeling.label_source_version(STATE)}})
    assert labels.read_catalogue(root)["files"]["fever_state.parquet"] == {
        "family": "renamed", "label_source_version": labeling.label_source_version(STATE)}


def test_a_participants_files_label_rows_become_a_label_file_of_its_mode():
    people = STATE.assign(sex=["f", "f", "m", "m"])
    demographics = pd.DataFrame({"participant_id": pd.array(["p9"], dtype="string"), "label_start": [pd.NaT],
                                 "label_end": [pd.NaT], "label_state": pd.array([pd.NA], dtype="string"),
                                 "sex": ["f"]})
    rows = labels.label_rows_from_participants(pd.concat([people, demographics], ignore_index=True), mode="span",
                                               dictionary=None)
    pd.testing.assert_frame_equal(rows, STATE)
    with pytest.raises(ValueError, match="labels in span mode"):
        labels.label_rows_from_participants(people, mode="session", dictionary=None)
    visits = SESSIONS.assign(sex=["f", "f", "m"])
    unrated = pd.DataFrame({"participant_id": pd.array(["p2"], dtype="string"),
                            "session_id": pd.array(["dep-4"], dtype="string"),
                            "label_state": pd.array([pd.NA], dtype="string"), "sex": ["m"]})
    rows = labels.label_rows_from_participants(pd.concat([visits, unrated], ignore_index=True), mode="session",
                                               dictionary=None)
    pd.testing.assert_frame_equal(rows, SESSIONS)
    with pytest.raises(ValueError, match="no label columns"):
        labels.label_rows_from_participants(people[["participant_id", "sex"]], mode="span", dictionary=None)


# --- label_rows_from_columns: the generic step from participants columns --------------------


def _visits(rows, *, timestamp=False):
    """Participants rows ``(participant_id, session_id, status, phase[, timestamp])``."""
    columns = ["participant_id", "session_id", "status", "phase"] + (["timestamp"] if timestamp else [])
    frame = pd.DataFrame(rows, columns=columns)
    if timestamp:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.astype({"participant_id": "string", "session_id": "string", "status": "string", "phase": "string"})


DICTIONARY = {"status": {"Levels": {"dep": "Depression", "ctl": "Healthy control"}},
              "phase": {"Levels": {"acute": "acute", "remission": "remission"}}}
VISITS = _visits([("p1", "s1", "dep", "acute"), ("p1", "s2", "dep", "remission"), ("p2", "s3", "ctl", None),
                  ("p3", "s4", None, None)])
STORE = pd.DataFrame({"participant_id": ["p1", "p1", "p2"], "session_id": ["s1", "s2", "s3"]}).astype("string")


def test_the_state_is_the_column_qualified_and_described():
    built = labels.label_rows_from_columns(VISITS, column="status", qualifiers=["phase"], mode="session",
                                           dictionary=DICTIONARY, store_sessions=STORE)
    assert built.rows["label_state"].tolist() == ["dep/acute", "dep/remission", "ctl"]
    assert list(built.rows.columns) == list(labeling.LABEL_FILE_SESSION_COLUMNS) and not built.occasions
    assert built.descriptions == {"ctl": "Healthy control", "dep/acute": "Depression; acute",
                                  "dep/remission": "Depression; remission"}
    # p3 has no status: no row; p2 has no phase: written without it
    assert built.counts["no_value"] == (1, 1) and built.counts["qualifier_missing:phase"] == (1, 1)
    assert built.counts["not_in_store"] == (0, 0) and built.unchecked == ()
    assert built.placed_by == labels.PLACED_BY_SESSION_ID
    assert built.entry["built_from"] == {
        "column": "status", "qualifiers": ["phase"], "separator": "/", "mode": "session",
        "participants_fingerprint": labels.participants_fingerprint(VISITS, column="status", qualifiers=["phase"],
                                                                    dictionary=DICTIONARY),
        "placed_by": "participants_session_id"}
    assert built.entry["states"] == ["ctl", "dep/acute", "dep/remission"]
    assert built.states.set_index("label_state")["n_participants"].to_dict() == {
        "ctl": 1, "dep/acute": 1, "dep/remission": 1}


def test_the_participants_fingerprint_follows_the_columns_a_label_file_is_built_from():
    """The key, the state and the qualifiers, over every row: what can move a label file's rows or occasions."""
    def fingerprint(frame, dictionary=DICTIONARY):
        return labels.participants_fingerprint(frame, column="status", qualifiers=["phase"], dictionary=dictionary)

    base = fingerprint(VISITS)
    assert base.startswith("sha256:") and len(base) == len("sha256:") + 16
    assert fingerprint(VISITS.iloc[::-1]) == base  # the file's row order is no content
    assert fingerprint(VISITS.assign(sex=["f", "f", "m", "m"])) == base  # a column it is not built from
    assert fingerprint(VISITS.assign(status=pd.array(["dep", "ctl", "ctl", None], dtype="string"))) != base
    assert fingerprint(VISITS.assign(phase=pd.array(["acute", None, None, None], dtype="string"))) != base
    # A row with no state still moves the key: an earlier visit renumbers the person's occasions.
    earlier = _visits([("p1", "s0", None, None)])
    assert fingerprint(pd.concat([VISITS, earlier], ignore_index=True)) != base
    assert labels.participants_fingerprint(VISITS, column="status", qualifiers=[], dictionary=DICTIONARY) != base
    with pytest.raises(ValueError, match="no column 'grade'"):
        labels.participants_fingerprint(VISITS, column="grade", qualifiers=[], dictionary=None)
    # The Levels keys of the columns read decide a value's written spelling (a true/false word takes its key's),
    # so they are part of it; a description, which spells nothing, is not.
    renamed = {**DICTIONARY, "status": {"Levels": {"dep": "Depression", "CTL": "Healthy control"}}}
    assert fingerprint(VISITS, renamed) != base and fingerprint(VISITS, None) != base
    redescribed = {**DICTIONARY, "phase": {"Levels": {"acute": "Acute", "remission": "In remission"}}}
    assert fingerprint(VISITS, redescribed) == base
    assert fingerprint(VISITS, {**DICTIONARY, "sex": {"Levels": {"f": "F"}}}) == base  # a column not read


def test_the_participants_fingerprint_is_pinned_across_its_refactor():
    """Label catalogues record the fingerprint, so its value never moves.

    The literals were computed before ``participants.columns_fingerprint`` took over the hash, on
    the commit the build started from, with::

        uv run python -c "from tests.preprocessing.outcomes import test_labels as a; \
            from riseup.preprocessing.outcomes import labels; \
            print(labels.participants_fingerprint(a.VISITS, column='status', qualifiers=['phase'], \
                                                  dictionary=a.DICTIONARY)); \
            print(labels.participants_fingerprint(a.VISITS, column='status', qualifiers=[], dictionary=None))"
    """
    assert labels.participants_fingerprint(VISITS, column="status", qualifiers=["phase"],
                                           dictionary=DICTIONARY) == "sha256:b3e74ee2688f8b46"
    assert labels.participants_fingerprint(VISITS, column="status", qualifiers=[],
                                           dictionary=None) == "sha256:fe3a42c4405f2707"


def test_the_participants_fingerprint_feeds_no_id(tmp_path):
    """built_from is a record of how the file was made: the file's version and its labelling id ignore it."""
    root = tmp_path
    (root / "dataset_description.json").write_text('{"TabularFileFormat": "parquet"}', encoding="utf-8", newline="\n")
    built = labels.label_rows_from_columns(VISITS, column="status", qualifiers=["phase"], mode="session",
                                           dictionary=DICTIONARY)
    version = labels.write_label_file(root, "z", built.rows, mode="session", entry=built.entry)
    first = labels.read_labelling(root, "z").labelling_id
    other = {**built.entry, "built_from": {**built.entry["built_from"], "participants_fingerprint": "sha256:0"}}
    assert labels.write_label_file(root, "z", built.rows, mode="session", entry=other, overwrite=True) == version
    assert labels.read_labelling(root, "z").labelling_id == first


def test_a_true_or_false_state_takes_its_levels_key_spelling():
    """A tsv's True and FALSE are the keys "true" and "false": the state is written as the key is spelled."""
    people = VISITS.assign(flag=pd.array(["True", "FALSE", "true", None], dtype="string"))
    built = labels.label_rows_from_columns(people, column="flag", mode="session",
                                           dictionary={"flag": {"Levels": {"true": "Flagged", "false": "Not flagged"}}})
    assert built.rows["label_state"].tolist() == ["true", "false", "true"]
    assert built.descriptions == {"false": "Not flagged", "true": "Flagged"}


def test_a_missing_first_qualifier_shifts_no_description():
    people = VISITS.assign(arm=pd.array(["a", "a", "b", "b"], dtype="string"))
    built = labels.label_rows_from_columns(people, column="status", qualifiers=["phase", "arm"], mode="session",
                                           dictionary={**DICTIONARY, "arm": {"Levels": {"a": "Arm A", "b": "Arm B"}}})
    assert dict(zip(built.rows["label_state"], built.rows["label_state"].map(built.descriptions))) == {
        "dep/acute/a": "Depression; acute; Arm A", "dep/remission/a": "Depression; remission; Arm A",
        "ctl/b": "Healthy control; Arm B"}


def test_without_levels_the_values_are_written_as_they_are():
    built = labels.label_rows_from_columns(VISITS, column="status", mode="session", dictionary=None)
    assert sorted(built.rows["label_state"]) == ["ctl", "dep", "dep"] and set(built.descriptions.values()) == {None}


def test_a_session_label_names_the_store_or_is_counted_and_none_matching_is_refused():
    off = STORE.iloc[:2]
    built = labels.label_rows_from_columns(VISITS, column="status", mode="session", store_sessions=off, dictionary=None)
    assert built.counts["not_in_store"] == (1, 1) and len(built.rows) == 3  # written all the same
    nowhere = STORE.assign(session_id=pd.array(["x1", "x2", "x3"], dtype="string"))
    with pytest.raises(ValueError, match="none of the 3 label row"):
        labels.label_rows_from_columns(VISITS, column="status", mode="session", store_sessions=nowhere, dictionary=None)


def test_two_rows_on_one_session_are_refused():
    twice = pd.concat([VISITS, VISITS.iloc[:1].assign(status=pd.array(["ctl"], dtype="string"))], ignore_index=True)
    with pytest.raises(ValueError, match=r"1 session\(s\) of 1 participant\(s\) are described by two"):
        labels.label_rows_from_columns(twice, column="status", mode="session", dictionary=None)


def test_the_sessions_table_places_rows_and_gives_each_its_occasion():
    from riseup.preprocessing import schema
    from riseup.preprocessing.tables import sessions as sessions_table

    people = _visits([("p1", "V1", "dep", "acute", "2024-01-02 10:00"), ("p1", "V1", "dep", "remission",
                      "2024-03-01 10:00"), ("p2", "V2", "ctl", None, "2024-02-01 09:00"),
                      ("p2", "V3", "ctl", None, "2024-05-01 09:00")], timestamp=True)
    mapped = pd.DataFrame({
        "participant_id": ["p1", "p1", "p1", "p2"], "session_id": ["dep-a", "dep-b", "dep-c", "dep-d"],
        "participants_session_id": ["V1", "V1", "V1", "V2"],
        "participants_timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 10:00", "2024-03-01 10:00",
                                                  "2024-02-01 09:00"])}).astype(schema.SESSIONS_DTYPES)
    built = labels.label_rows_from_columns(people, column="status", qualifiers=["phase"], mode="session",
                                           sessions=mapped, dictionary=None)
    assert built.occasions and built.placed_by == labels.PLACED_BY_SESSIONS_TABLE
    got = built.rows.set_index("session_id")[["occasion_id", "label_state"]].to_dict("index")
    assert got == {"dep-a": {"occasion_id": "occasion-01", "label_state": "dep/acute"},
                   "dep-b": {"occasion_id": "occasion-01", "label_state": "dep/acute"},
                   "dep-c": {"occasion_id": "occasion-02", "label_state": "dep/remission"},
                   "dep-d": {"occasion_id": "occasion-01", "label_state": "ctl"}}
    # p2's second visit maps to no store session: counted, not written
    assert built.counts["not_placed"] == (1, 1)
    assert built.entry["built_from"]["sessions_fingerprint"] == sessions_table.fingerprint(mapped)


def test_span_mode_reads_the_reserved_columns_and_a_half_filled_row_is_refused():
    spans = pd.DataFrame({"participant_id": pd.array(["p1", "p1", "p2"], dtype="string"),
                          "label_start": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-01-05"]),
                          "label_end": pd.to_datetime(["2024-01-10", "2024-02-10", "2024-01-09"]),
                          "group": pd.array(["a", "b", "a"], dtype="string")})
    built = labels.label_rows_from_columns(spans, column="group", mode="span", dictionary=None)
    assert list(built.rows.columns) == list(labeling.LABEL_FILE_COLUMNS) and len(built.rows) == 3
    with pytest.raises(Exception, match="label_state"):
        labels.label_rows_from_columns(spans.assign(group=pd.array(["a", None, "a"], dtype="string")),
                                       column="group", mode="span", dictionary=None)
    with pytest.raises(ValueError, match="span mode reads the reserved columns"):
        labels.label_rows_from_columns(VISITS, column="status", mode="span", dictionary=None)


@pytest.mark.parametrize("people, column, qualifiers, message", [
    (VISITS.assign(code=[1.0, 2.0, 1.0, None]), "code", [], "read as numeric"),
    (VISITS.assign(status=pd.array(["a/b", "c", "c", None], dtype="string")), "status", [], "containing '/'"),
    (VISITS, "status", ["status"], "must be distinct"),
    (VISITS.drop(columns="session_id"), "status", [], "nothing here names one"),
    (VISITS.assign(status=pd.array([None] * 4, dtype="string")), "status", [], "nothing to write"),
])
def test_what_cannot_make_a_label_file_is_refused(people, column, qualifiers, message):
    with pytest.raises(ValueError, match=message):
        labels.label_rows_from_columns(people, column=column, qualifiers=qualifiers, mode="session", dictionary=None)


def test_codes_with_levels_are_states_and_a_code_outside_them_is_refused():
    coded = VISITS.assign(code=[1.0, 2.0, 2.0, None])
    levels = {"code": {"Levels": {"1": "one", "2": "two"}}}
    built = labels.label_rows_from_columns(coded, column="code", mode="session", dictionary=levels)
    assert built.rows["label_state"].tolist() == ["1", "2", "2"] and built.descriptions == {"1": "one", "2": "two"}
    with pytest.raises(ValueError, match="that its Levels do not list"):
        labels.label_rows_from_columns(coded.assign(code=[1.0, 3.0, 2.0, None]), column="code", mode="session",
                                       dictionary=levels)


def test_a_stated_row_with_no_session_is_refused_by_the_gate_not_dropped():
    gap = VISITS.assign(session_id=pd.array(["s1", None, "s3", "s4"], dtype="string"))
    with pytest.raises(Exception, match="session_id"):
        labels.label_rows_from_columns(gap, column="status", mode="session", dictionary=None)


@pytest.mark.parametrize("values, kind", [(pd.array([True, False, True, None], dtype="boolean"), "boolean"),
                                          (pd.to_datetime(["2024-01-01"] * 3 + [None]), "datetime")])
def test_a_truth_value_or_a_date_is_no_state(values, kind):
    with pytest.raises(ValueError, match=f"read as {kind}"):
        labels.label_rows_from_columns(VISITS.assign(flag=values), column="flag", mode="session", dictionary=None)


def test_occasions_count_every_row_of_the_person_in_timestamp_then_session_order():
    from riseup.preprocessing import schema

    people = _visits([("p1", "V2", "dep", None, "2024-01-02 10:00"), ("p1", "V1", None, None, "2024-01-02 10:00"),
                      ("p1", "V3", "dep", None, "2024-01-01 08:00")], timestamp=True)
    mapped = pd.DataFrame({
        "participant_id": ["p1", "p1"], "session_id": ["d-2", "d-3"], "participants_session_id": ["V2", "V3"],
        "participants_timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-01-01 08:00"])}).astype(
            schema.SESSIONS_DTYPES)
    built = labels.label_rows_from_columns(people, column="status", mode="session", dictionary=None,
                                           sessions=mapped)
    # V3 is first in time; V1 (no state, still counted) ties V2 on time and precedes it by session_id
    assert built.rows.set_index("session_id")["occasion_id"].to_dict() == {"d-2": "occasion-03", "d-3": "occasion-01"}


def test_every_stated_row_mapping_nowhere_is_named_as_the_maps_fault():
    from riseup.preprocessing import schema

    people = _visits([("p1", "V1", "dep", None, "2024-01-02 10:00")], timestamp=True)
    mapped = pd.DataFrame({"participant_id": ["p1"], "session_id": ["d-1"], "participants_session_id": ["V9"],
                           "participants_timestamp": pd.to_datetime(["2024-01-02 10:00"])}).astype(
                               schema.SESSIONS_DTYPES)
    with pytest.raises(ValueError, match="maps to a store session through the store's sessions table"):
        labels.label_rows_from_columns(people, column="status", mode="session", dictionary=None, sessions=mapped)


def test_a_refusals_counts_are_exact():
    twice = pd.concat([VISITS, VISITS.iloc[:1].assign(status=pd.array(["ctl"], dtype="string"))], ignore_index=True)
    with pytest.raises(ValueError, match=r"1 session\(s\) of 1 participant\(s\)"):
        labels.label_rows_from_columns(twice, column="status", mode="session", dictionary=None)


def test_the_unchecked_columns_are_those_without_levels():
    built = labels.label_rows_from_columns(VISITS, column="status", qualifiers=["phase"], mode="session",
                                           dictionary={"status": DICTIONARY["status"]})
    assert built.unchecked == ("phase",)


# --- two combinations of values writing one state --------------------------------------------------------


def _two_qualifiers(inpatient, medicated):
    people = _visits([("p1", "s1", "dep", None), ("p2", "s2", "dep", None), ("p3", "s3", "ctl", None)])
    return people.assign(inpatient=pd.array(inpatient, dtype="string"),
                         medicated=pd.array(medicated, dtype="string"))


def test_two_combinations_writing_one_state_are_refused_naming_the_columns_and_counts():
    # dep/yes from inpatient = yes with no medicated, and from no inpatient with medicated = yes
    people = _two_qualifiers(["yes", None, None], [None, "yes", None])
    with pytest.raises(ValueError) as refused:
        labels.label_rows_from_columns(people, column="status", qualifiers=["inpatient", "medicated"],
                                       mode="session", dictionary=None)
    message = str(refused.value)
    assert "'inpatient'" in message and "'medicated'" in message
    assert "2 row(s) of 2 participant(s)" in message and "1 state(s)" in message
    assert "inpatient/outpatient" in message and "unknown" in message and "fewer qualifiers" in message
    assert "dep/yes" not in message  # counts and columns, never a value


def test_qualifiers_that_could_collide_and_do_not_are_written():
    # The same combination twice, and two combinations giving different states: no collision in the file.
    people = _two_qualifiers(["yes", "yes", None], [None, None, "yes"])
    built = labels.label_rows_from_columns(people, column="status", qualifiers=["inpatient", "medicated"],
                                           mode="session", dictionary=None)
    assert sorted(built.rows["label_state"]) == ["ctl/yes", "dep/yes", "dep/yes"]


def test_a_row_written_without_its_qualifier_is_counted_only_when_it_is_written():
    from riseup.preprocessing import schema

    people = _visits([("p1", "V1", "dep", "acute", "2024-01-02 10:00"), ("p2", "V2", "ctl", None, "2024-02-01 09:00"),
                      ("p2", "V3", "ctl", None, "2024-05-01 09:00")], timestamp=True)
    mapped = pd.DataFrame({
        "participant_id": ["p1", "p2"], "session_id": ["dep-a", "dep-d"], "participants_session_id": ["V1", "V2"],
        "participants_timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-02-01 09:00"])}).astype(
            schema.SESSIONS_DTYPES)
    built = labels.label_rows_from_columns(people, column="status", qualifiers=["phase"], mode="session",
                                           sessions=mapped, dictionary=None)
    # p2's second visit lacks the phase too, but maps to no store session: not written, so not counted there
    assert built.counts["not_placed"] == (1, 1) and built.counts["qualifier_missing:phase"] == (1, 1)


@pytest.mark.parametrize("column", ["participant_id", "session_id"])
def test_a_key_column_is_never_a_state(column):
    with pytest.raises(ValueError, match="names a participant or a session"):
        labels.label_rows_from_columns(VISITS, column=column, mode="session", dictionary=None)
    with pytest.raises(ValueError, match="names a participant or a session"):
        labels.label_rows_from_columns(VISITS, column="status", qualifiers=[column], mode="session", dictionary=None)


_SESSION_ROWS = pd.DataFrame({
    "participant_id": pd.array(["p1", "p2"], dtype="string"),
    "session_id": pd.array(["s1", "s2"], dtype="string"),
    "label_state": pd.array(["low", "high"], dtype="string"),
})


@pytest.mark.parametrize("suffix", labels.RESERVED_SUFFIXES)
def test_a_reserved_stem_is_not_a_labelling_name(tmp_path, suffix):
    """A reserved suffix is refused in a labelling's name: ``hdrs.reasons`` would be written and sealed, then hidden
    by the listing."""
    name = f"hdrs{suffix}"
    with pytest.raises(ValueError, match=suffix.lstrip(".")):
        labels.write_label_file(tmp_path, name, _SESSION_ROWS, mode="session")
    assert not list(tmp_path.rglob("*.parquet"))
    with pytest.raises(ValueError, match=suffix.lstrip(".")):
        labels.read_labelling(tmp_path, name)


# --- a label file the user supplies (``riseup.run.labels --from-file``) -------------------------------------------


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".parquet"])
def test_a_supplied_table_reads_as_the_reader_reads_a_label_file(tmp_path, suffix):
    """csv, tsv or parquet: identifiers and states as text (a state ``2`` stays the text ``"2"``), dates restored,
    so the table is the labelling the reader would read, with the same version."""
    coded = STATE.assign(label_state=pd.array(["2", "10", "2", "07"], dtype="string"))
    path = tmp_path / f"mine{suffix}"
    if suffix == ".parquet":
        coded.to_parquet(path, index=False)
    else:
        coded.assign(label_start=coded["label_start"].dt.strftime("%Y-%m-%d"),
                     label_end=coded["label_end"].dt.strftime("%Y-%m-%d")).to_csv(
            path, sep="\t" if suffix == ".tsv" else ",", index=False, lineterminator="\n")
    read = labels.read_label_table(path)
    assert list(read["label_state"]) == ["2", "10", "2", "07"]
    labeling.assert_label_file(read, mode="span")
    assert labeling.label_source_version(read) == labeling.label_source_version(coded)


def test_a_supplied_value_table_reads_its_numbers_as_float64(tmp_path):
    path = tmp_path / "hdrs.csv"
    path.write_text("participant_id,session_id,label_value\np1,s1,12\np2,s2,n/a\n", encoding="utf-8", newline="\n")
    read = labels.read_label_table(path)
    assert str(read["label_value"].dtype) == "float64" and read["label_value"].isna().tolist() == [False, True]
    assert str(read["participant_id"].dtype) == "string"


def test_a_supplied_table_of_another_format_is_refused(tmp_path):
    path = tmp_path / "mine.xlsx"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="csv, tsv or parquet"):
        labels.read_label_table(path)


# --- a label file's dates: ISO 8601 text, or a date type; anything else named by its rows -----------------------

_SPAN_HEADER = "participant_id,label_start,label_end,label_state\n"


def _supplied(tmp_path, lines, suffix=".csv"):
    path = tmp_path / f"mine{suffix}"
    text = _SPAN_HEADER + "".join(f"{line}\n" for line in lines)
    path.write_text(text.replace(",", "\t") if suffix == ".tsv" else text, encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("suffix", [".csv", ".tsv"])
def test_a_supplied_date_in_iso_basic_form_is_read_as_that_day(tmp_path, suffix):
    """``20250218`` is the 18th of February 2025, not a number read as nanoseconds after 1970."""
    read = labels.read_label_table(_supplied(tmp_path, ["p1,20250218,2025-02-20,episode"], suffix))
    assert str(read["label_start"].dtype) == "datetime64[ns]"
    assert read["label_start"].tolist() == [pd.Timestamp("2025-02-18")]
    labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True)


@pytest.mark.parametrize("written", ["03/04/2025", "2025/04/03", "2025", "3 April 2025", "2025-04-03T00:00:00Z"])
def test_a_supplied_date_in_another_form_is_left_as_written_and_refused_with_its_row(tmp_path, written):
    """Never read as a day it might not be (``03/04/2025`` was read month first, as the 4th of March): the reader
    leaves the column as written, and the gate names the column and the row."""
    from riseup.preprocessing import schema

    read = labels.read_label_table(_supplied(tmp_path, ["p1,2025-02-18,2025-02-20,episode",
                                                        f"p2,{written},2025-04-05,episode"]))
    assert read["label_start"].tolist() == ["2025-02-18", written]
    assert str(read["label_end"].dtype) == "datetime64[ns]"
    with pytest.raises(schema.SchemaError) as refused:
        labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True)
    message = str(refused.value)
    assert message.startswith("label file 'mine': 'label_start' holds a value that is not a calendar date in ISO "
                              "8601 without a time zone on 1 row(s): ")
    assert f"row 2 ({written!r}), counting the first row of values as row 1" in message
    assert "'label_end'" not in message


def test_the_first_five_rows_at_fault_are_named_and_the_rest_counted(tmp_path):
    from riseup.preprocessing import schema

    read = labels.read_label_table(_supplied(tmp_path, [f"p{i},0{i}/04/2025,2025-05-01,episode"
                                                        for i in range(1, 9)]))
    with pytest.raises(schema.SchemaError, match=r"on 8 row\(s\): row 1 \('01/04/2025'\), .*row 5 \('05/04/2025'\), "
                                                 r"and 3 more, counting"):
        labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True)


def test_a_column_mixing_dates_and_date_times_is_read_whole_and_the_time_refused(tmp_path):
    """Read by ``format="ISO8601"``, so the second value is not misread by the format of the first; the time of
    day is then refused by the gate's midnight check, never dropped."""
    read = labels.read_label_table(_supplied(tmp_path, ["p1,2025-02-18,2025-02-20,episode",
                                                        "p2,2025-03-01 09:30,2025-03-05,episode"]))
    assert read["label_start"].tolist() == [pd.Timestamp("2025-02-18"), pd.Timestamp("2025-03-01 09:30")]
    with pytest.raises(Exception, match="time component"):
        labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True)


@pytest.mark.parametrize("store", ["date32", "timestamp_us"])
def test_a_supplied_parquet_files_dates_are_still_restored(tmp_path, store):
    import pyarrow as pa
    import pyarrow.parquet as pq

    days = (STATE["label_start"].dt.date.tolist(), STATE["label_end"].dt.date.tolist())
    columns = ([pa.array(d, pa.date32()) for d in days] if store == "date32" else
               [pa.array(STATE[c], pa.timestamp("us")) for c in ("label_start", "label_end")])
    pq.write_table(pa.table({"participant_id": STATE["participant_id"].astype(str).tolist(),
                             "label_start": columns[0], "label_end": columns[1],
                             "label_state": STATE["label_state"].astype(str).tolist()}), tmp_path / "mine.parquet")
    read = labels.read_label_table(tmp_path / "mine.parquet")
    pd.testing.assert_frame_equal(read, STATE)
    assert labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True) == \
        labeling.label_source_version(STATE)


@pytest.mark.parametrize("arrow_type", ["date32", "timestamp_us"])
def test_dates_in_pyarrows_own_types_are_restored_and_keep_their_version(tmp_path, arrow_type):
    """A frame of ``pd.ArrowDtype`` dates saved with ``to_parquet`` reads back in pyarrow's types
    (``date32[day][pyarrow]``), as polars and ``dtype_backend="pyarrow"`` give them: restored as before, so a file
    sealed so reads as the labelling it was, with the same version."""
    import pyarrow as pa

    def arrow(column):
        if arrow_type == "date32":
            return pd.array(list(STATE[column].dt.date), dtype=pd.ArrowDtype(pa.date32()))
        return STATE[column].astype(pd.ArrowDtype(pa.timestamp("us")))

    frame = STATE.assign(label_start=arrow("label_start"), label_end=arrow("label_end"))
    frame.to_parquet(tmp_path / "mine.parquet", index=False)
    assert isinstance(pd.read_parquet(tmp_path / "mine.parquet")["label_start"].dtype, pd.ArrowDtype)
    read = labels.read_label_table(tmp_path / "mine.parquet")
    pd.testing.assert_frame_equal(read, STATE)
    (tmp_path / "labels").mkdir()
    frame.to_parquet(tmp_path / "labels" / "fever_state.parquet", index=False)
    got = labels.read_labelling(tmp_path, "fever_state")
    assert got.label_source_version == labeling.label_source_version(STATE)
    pd.testing.assert_frame_equal(got.rows, STATE)


def test_a_pyarrow_timestamp_with_a_time_zone_is_refused_with_its_rows(tmp_path):
    import pyarrow as pa

    from riseup.preprocessing import schema

    zoned = STATE["label_start"].astype(pd.ArrowDtype(pa.timestamp("us", tz="UTC")))
    with pytest.raises(schema.SchemaError, match=r"'label_start' holds a value .* on 4 row\(s\): row 1 \("):
        labels.write_label_file(tmp_path, "fever_state", STATE.assign(label_start=zoned), mode="span", dry_run=True)


def test_a_number_in_a_date_column_is_never_read_as_a_date(tmp_path):
    """A parquet file that stores ``20250218`` as an integer is refused with its rows, not read as a day nor as
    nanoseconds after 1970."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from riseup.preprocessing import schema

    pq.write_table(pa.table({"participant_id": ["p1"], "label_start": [20250218], "label_end": [20250220],
                             "label_state": ["episode"]}), tmp_path / "mine.parquet")
    read = labels.read_label_table(tmp_path / "mine.parquet")
    assert str(read["label_start"].dtype) == "int64"
    with pytest.raises(schema.SchemaError, match=r"'label_start' holds a value that is not a calendar date .* "
                                                 r"row 1 \('20250218'\); 'label_end' .* a number is never read"):
        labels.write_label_file(tmp_path, "mine", read, mode="span", dry_run=True)


def test_a_python_frame_of_iso_text_dates_is_written_as_its_dates_and_other_text_refused(tmp_path):
    """``write_label_file`` restores a caller's frame as a reader restores a file: the same version as the frame
    of dates, and a date in another form refused with its row."""
    from riseup.preprocessing import schema

    text = STATE.assign(label_start=STATE["label_start"].dt.strftime("%Y-%m-%d"),
                        label_end=STATE["label_end"].dt.strftime("%Y%m%d"))
    assert labels.write_label_file(tmp_path, "fever_state", text, mode="span") == \
        labeling.label_source_version(STATE)
    pd.testing.assert_frame_equal(labels.read_labelling(tmp_path, "fever_state").rows, STATE)
    other = text.assign(label_end=["20/01/2022", "2022-01-31", "2022-02-10", "2022-03-01"])
    with pytest.raises(schema.SchemaError, match=r"'label_end' .* on 1 row\(s\): row 1 \('20/01/2022'\)"):
        labels.write_label_file(tmp_path, "fever_state", other, mode="span", overwrite=True)


def test_a_stored_file_with_dates_as_text_in_another_form_is_refused_on_reading(tmp_path):
    from riseup.preprocessing import schema

    (tmp_path / "labels").mkdir()
    STATE.assign(label_start=["2022-01-01", "21/01/2022", "2022-02-01", "2022-01-01"]).to_parquet(
        tmp_path / "labels" / "fever_state.parquet")
    with pytest.raises(schema.SchemaError, match=r"label file 'fever_state': 'label_start' .* row 2 \('21/01/2022'\)"):
        labels.read_labelling(tmp_path, "fever_state")


def test_a_dry_run_write_makes_every_check_and_writes_nothing(tmp_path):
    """What the label command's ``--dry-run`` asks of the writer: the version it would seal, and every refusal the
    write would make, the file's existence included, with nothing written."""
    version = labels.write_label_file(tmp_path, "fever_state", STATE, mode="span", dry_run=True)
    assert version == labeling.label_source_version(STATE)
    assert not (tmp_path / "labels").exists()
    with pytest.raises(ValueError, match="session-mode label file has exactly the columns"):
        labels.write_label_file(tmp_path, "fever_state", STATE, mode="session", dry_run=True)
    values = pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string"),
                           "session_id": pd.array(["s1"], dtype="string"), "label_value": [3.0]})
    with pytest.raises(ValueError, match="value label file"):
        labels.write_label_file(tmp_path, "hdrs", values, mode="session", entry={"states": ["x"]}, dry_run=True)
    labels.write_label_file(tmp_path, "fever_state", STATE, mode="span")
    with pytest.raises(FileExistsError):
        labels.write_label_file(tmp_path, "fever_state", STATE, mode="span", dry_run=True)
    before = (tmp_path / "labels" / labels.CATALOGUE_FILENAME).read_bytes()
    labels.write_label_file(tmp_path, "fever_state", STATE.iloc[:2], mode="span", overwrite=True, dry_run=True)
    assert (tmp_path / "labels" / labels.CATALOGUE_FILENAME).read_bytes() == before
    assert len(pd.read_parquet(tmp_path / "labels" / "fever_state.parquet")) == len(STATE)


@pytest.mark.parametrize("call", [
    pytest.param(lambda root: labels.read_catalogue(root), id="read_catalogue"),
    pytest.param(lambda root: labels.list_labellings(root), id="list_labellings"),
    pytest.param(lambda root: labels.read_labelling(root, "fever_state"), id="read_labelling"),
    pytest.param(lambda root: labels.read_labelling(root), id="read_labelling-participants"),
    pytest.param(lambda root: labels.read_events(root, "fever_state", role="anchors"), id="read_events"),
    pytest.param(lambda root: labels.read_states(root, "fever_state"), id="read_states"),
    pytest.param(lambda root: labels.write_catalogue(root, {"fever_state": {"family": "infection"}}),
                 id="write_catalogue"),
    pytest.param(lambda root: labels.read_label_table(f"{root}/fever_state.parquet"), id="read_label_table"),
    pytest.param(lambda root: labels.write_label_file(root, "fever_state", STATE, mode="span",
                                                      entry={"family": "infection"}), id="write_label_file"),
    pytest.param(lambda root: labels.write_label_file(root, "fever_state", STATE, mode="span", dry_run=True),
                 id="write_label_file-dry_run"),
    pytest.param(lambda root: labels.write_states_file(root, "detector", _rows([
        ("p1", "2022-01-01", "2022-01-20", "burn_in"), ("p1", "2022-01-21", "2022-01-31", "ready")]), entry=None),
                 id="write_states_file"),
])
def test_a_cloud_location_without_its_filesystem_is_refused_by_every_label_function(tmp_path, monkeypatch, call):
    """Taken as a path of this computer, ``gs://`` names a folder ``gs:`` in the current one, which would read as
    empty and be written to. ``pd.read_parquet`` would look for the bucket itself, so it is stood in for here."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("reached for the cloud location"))
    with pytest.raises(ValueError, match="is a URI but no filesystem= was given"):
        call("gs://bucket/study")
    assert list(tmp_path.iterdir()) == []


def test_a_cloud_location_with_its_filesystem_is_written_and_read(tmp_path, monkeypatch):
    from pyarrow import fs

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bucket").mkdir()
    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    root = "gs://bucket/study"
    version = labels.write_label_file(root, "fever_state", STATE, mode="span", entry={"family": "infection"},
                                      filesystem=bucket)
    assert labels.list_labellings(root, filesystem=bucket)["name"].tolist() == ["fever_state"]
    assert labels.read_labelling(root, "fever_state", filesystem=bucket).label_source_version == version
    assert [p.name for p in tmp_path.iterdir()] == ["bucket"]


# --- every refusal comes before a byte is written, and a dry run makes every one ----------------------------


def _tree(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _too_large(monkeypatch):
    monkeypatch.setattr(labels.budget, "BYTE_BUDGET_WARN", 100)


@pytest.mark.parametrize("entry, prepare, error, match", [
    pytest.param({labels.OTHER_EVENTS_KEY: "mood"}, None, ValueError, "only an other-events table's entry carries",
                 id="another-kind-of-entry"),
    pytest.param({"description": "a mood"}, "catalogue", ValueError, "is not valid JSON", id="a-broken-catalogue"),
    pytest.param(None, "catalogue", ValueError, "is not valid JSON", id="a-broken-catalogue-and-no-entry"),
    pytest.param({"description": "a mood"}, "size", labels.budget.OverBudget, "would be .*, above the byte budget of",
                 id="too-large"),
    pytest.param({"selections": ["main"]}, None, ValueError, "declares selections that cannot be read: 'selections' is "
                 "a list", id="selections-that-cannot-be-read"),
])
def test_a_dry_run_and_the_write_refuse_alike_and_nothing_is_written(root, monkeypatch, entry, prepare, error, match):
    """These came after the label file was written, which stayed without its entry, and a dry run made none of them."""
    if prepare == "catalogue":
        (root / "labels" / labels.CATALOGUE_FILENAME).write_text("{not json", encoding="utf-8", newline="\n")
    elif prepare == "size":
        _too_large(monkeypatch)
    before = _tree(root)
    refusals = []
    for dry_run in (True, False):
        with pytest.raises(error, match=match) as refused:
            labels.write_label_file(root, "mood", SESSIONS, mode="session", entry=entry, dry_run=dry_run)
        refusals.append(str(refused.value))
        assert _tree(root) == before
    assert refusals[0] == refusals[1]


def test_what_a_dry_run_accepts_the_write_accepts_and_seals_with_the_same_version(root):
    entry = {"description": "a mood", "selections": {"main": {"states": ["low"]}}}
    before = _tree(root)
    version = labels.write_label_file(root, "mood", SESSIONS, mode="session", entry=entry, dry_run=True)
    assert _tree(root) == before
    assert labels.write_label_file(root, "mood", SESSIONS, mode="session", entry=entry) == version
    assert labels.read_labelling(root, "mood").label_source_version == version


# --- a malformed catalogue is refused with its reason, and one bad entry hides no other file ----------------


@pytest.mark.parametrize("text, match", [
    ("{not json", "labels/_CATALOGUE.json is not valid JSON"),
    ("[]", "labels/_CATALOGUE.json is a list, and a catalogue is a JSON object holding a 'files' mapping"),
    ("{}", "labels/_CATALOGUE.json has no 'files' mapping"),
    ('{"files": []}', "labels/_CATALOGUE.json has no 'files' mapping"),
])
def test_a_malformed_catalogue_is_refused_with_the_reason(root, text, match):
    (root / "labels" / labels.CATALOGUE_FILENAME).write_text(text, encoding="utf-8", newline="\n")
    for read in (lambda: labels.list_labellings(root), lambda: labels.read_labelling(root, "fever_state"),
                 lambda: labels.write_label_file(root, "mood", SESSIONS, mode="session")):
        with pytest.raises(ValueError, match=match):
            read()


@pytest.mark.parametrize("change, reason", [
    pytest.param({"selections": {"main": {"role": "primary"}}}, "selection 'main' has no 'states'", id="no-states"),
    pytest.param({"selections": ["main"]}, "'selections' is a list", id="selections-a-list"),
    pytest.param({"selections": {"main": "hot_a"}}, "selection 'main' has no 'states'", id="a-selection-a-text"),
    pytest.param({"selections": {"main": {"states": "hot_a"}}}, "the 'states' of selection 'main' is a text",
                 id="states-a-text"),
    pytest.param({"selections": {"main": {"states": [1]}}}, r"the 'states' of selection 'main' holds \[1\]",
                 id="states-numbers"),
    pytest.param({"control_states": 3}, "'control_states' is a number", id="controls-a-number"),
    pytest.param({"control_states": ["cold"], "selections": {"main": {"states": ["cold"]}}},
                 "selections name control states", id="a-control-selected"),
])
def test_one_bad_entry_is_named_and_hides_no_other_file(root, change, reason):
    files = _entries()
    files["fever_state.parquet"].pop("selections")
    files["fever_state.parquet"].update(change)
    _catalogue(root, files)
    with pytest.warns(UserWarning, match=f"the entry of fever_state.parquet cannot be read as it stands.*{reason}"):
        listed = labels.list_labellings(root).set_index("name")
    assert list(listed.index) == ["anxiety_trait", "fever_state"]
    assert listed.loc["fever_state", "selections"] == [] and listed.loc["fever_state", "family"] == "infection"
    assert listed.loc["anxiety_trait", "selections"] == ["main", "strict"]
    assert labels.read_labelling(root, "anxiety_trait", selection="main").selection == "main"
    # The file itself still reads whole; only a selection of it, which the entry cannot give, is refused.
    assert len(labels.read_labelling(root, "fever_state").rows) == len(STATE)
    with pytest.raises(ValueError, match=f"selection 'main' cannot be applied.*fever_state.parquet.*{reason}"):
        labels.read_labelling(root, "fever_state", selection="main")


def test_an_entry_that_is_no_object_refuses_its_own_file_only(root):
    _catalogue(root, {**_entries(), "fever_state.parquet": "a fever"})
    with pytest.warns(UserWarning, match="the entry of fever_state.parquet"):
        listed = labels.list_labellings(root).set_index("name")
    assert listed.loc["fever_state", "in_catalogue"] and listed.loc["fever_state", "label_source_version"] is None
    assert len(labels.read_labelling(root, "anxiety_trait").rows) == len(TRAIT)
    with pytest.raises(ValueError, match="entry of fever_state.parquet is a text, and an entry is an object"):
        labels.read_labelling(root, "fever_state")


def test_states_recorded_with_their_counts_are_read_by_their_names(root):
    """A mapping whose keys are the states is a list of states too, as it always was read."""
    entry = {"control_states": ["cold"], "states": {"cold": 2, "hot_a": 1}, "selections": {"main": {"states": ["hot_a"]}}}
    assert labels.selections_of(entry)["main"] == (frozenset({"hot_a"}), frozenset({"hot_a"}))
