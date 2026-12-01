"""The sessions table: its gate, its place in the store, and its checks against the store
and the participants file (``tables/sessions``)."""

import json

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import sessions as ts


def _sessions(rows):
    """``(participant_id, session_id, participants_session_id, participants_timestamp)`` rows."""
    frame = pd.DataFrame(rows, columns=schema.SESSIONS_COLUMNS)
    frame["participants_timestamp"] = pd.to_datetime(frame["participants_timestamp"])
    return frame.astype(schema.SESSIONS_DTYPES)


def _coverage(pairs):
    return pd.DataFrame(pairs, columns=["participant_id", "session_id"]).astype("string")


def _people(rows, *, timestamp=True):
    frame = pd.DataFrame(rows, columns=["participant_id", "session_id", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.astype({"participant_id": "string", "session_id": "string"})
    return frame if timestamp else frame.drop(columns="timestamp")


MAPPED = _sessions([("a", "dep-1", "V1", "2024-01-02 10:00"), ("a", "dep-2", "V1", "2024-01-02 10:00"),
                    ("b", "dep-3", "V2", "2024-02-01 09:30")])
PEOPLE = _people([("a", "V1", "2024-01-02 10:00"), ("a", "V1", "2024-03-01 10:00"), ("b", "V2", "2024-02-01 09:30")])


def _root(tmp_path, fmt="parquet"):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": fmt}), encoding="utf-8", newline="\n")
    return tmp_path


# --- the gate -------------------------------------------------------------------


def test_the_gate_holds_its_columns_identifiers_and_key():
    schema.assert_canonical_sessions(MAPPED)
    schema.assert_canonical_sessions(MAPPED.iloc[:0])
    with pytest.raises(schema.SchemaError, match="must be unique"):
        schema.assert_canonical_sessions(pd.concat([MAPPED, MAPPED.iloc[:1]], ignore_index=True))
    with pytest.raises(schema.SchemaError, match="'session_id' must be populated"):
        schema.assert_canonical_sessions(MAPPED.assign(session_id=pd.array([None, "x", "y"], dtype="string")))
    with pytest.raises(schema.SchemaError, match="participants_session_id"):
        schema.assert_canonical_sessions(MAPPED.assign(participants_session_id=pd.array(["V 1", "V1", "V2"],
                                                                                        dtype="string")))
    with pytest.raises(schema.SchemaError, match="missing required column"):
        schema.assert_canonical_sessions(MAPPED.drop(columns="participants_timestamp"))


# --- in the store ------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["parquet", "tsv"])
def test_the_store_writes_it_and_reads_it_only_when_named(tmp_path, fmt):
    root = _root(tmp_path, fmt)
    assert ts.sessions_state(root) == canonical.STATE_ABSENT and ts.read_sessions(root) is None
    canonical.write_canonical_tables({"sessions": MAPPED}, root)
    assert canonical.canonical_path(root, "sessions").name == f"sessions.{fmt}"
    assert ts.sessions_state(root) == canonical.STATE_COMPLETE
    pd.testing.assert_frame_equal(ts.read_sessions(root), MAPPED)
    # A default read is the tables every build writes; an optional one is read when named.
    assert "sessions" not in canonical.read_canonical_tables(root, progress=False)
    assert "sessions" in canonical.OPTIONAL_TABLES and "sessions" not in canonical.CANONICAL_TABLES


def test_the_writer_gates_it(tmp_path):
    with pytest.raises(schema.SchemaError):
        canonical.write_canonical_tables({"sessions": pd.concat([MAPPED, MAPPED])}, _root(tmp_path))


def test_a_sharded_table_follows_the_store_states_and_an_unfinished_one_is_refused(tmp_path):
    root = _root(tmp_path)
    plan = canonical.plan_shards(["a", "b"], persons_per_shard=1)
    canonical.write_canonical_shard({"sessions": MAPPED.iloc[:2]}, root, shard_idx=0, shard_index=plan)
    assert ts.sessions_state(root) == canonical.STATE_PARTIAL
    with pytest.raises(ValueError, match="sessions table is partial"):
        ts.read_sessions(root)
    canonical.write_canonical_shard({"sessions": MAPPED.iloc[2:]}, root, shard_idx=1, shard_index=plan)
    canonical.finalize_canonical_table(root, "sessions", shard_index=plan)
    canonical.coalesce_canonical_table(root, "sessions", shard_index=plan, progress=False)
    assert ts.sessions_state(root) == canonical.STATE_COMPLETE
    pd.testing.assert_frame_equal(ts.read_sessions(root), MAPPED)


# --- against the store and the participants file ---------------------------------------


def test_a_table_describing_its_store_and_file_passes():
    coverage = _coverage([("a", "dep-1"), ("a", "dep-1"), ("a", "dep-2"), ("b", "dep-3")])
    assert ts.check_sessions(MAPPED, coverage=coverage, participants=PEOPLE) == []


def test_every_store_session_is_listed_and_no_other():
    coverage = _coverage([("a", "dep-1"), ("a", "dep-2"), ("b", "dep-3"), ("b", "dep-9"), ("c", None)])
    (problem,) = ts.check_sessions(MAPPED, coverage=coverage, participants=None)
    assert "does not list 1 session(s)" in problem and "of 1 participant(s)" in problem
    coverage = _coverage([("a", "dep-1"), ("b", "dep-3")])
    (problem,) = ts.check_sessions(MAPPED, coverage=coverage, participants=None)
    assert "lists 1 session(s) the coverage table does not hold" in problem and "of 1 participant(s)" in problem


def test_each_row_names_exactly_one_participants_row():
    coverage = _coverage([("a", "dep-1"), ("a", "dep-2"), ("b", "dep-3")])
    moved = PEOPLE.assign(timestamp=pd.to_datetime(["2024-01-02 11:00", "2024-03-01 10:00", "2024-02-01 09:30"]))
    (problem,) = ts.check_sessions(MAPPED, coverage=coverage, participants=moved)
    assert "2 row(s) of the sessions table" in problem and "name no participants row" in problem
    assert "participant_id and session_id and timestamp" in problem
    twice = pd.concat([PEOPLE, PEOPLE.iloc[2:].assign(label_state="x")], ignore_index=True)
    (problem,) = ts.check_sessions(MAPPED, coverage=coverage, participants=twice)
    assert "1 row(s)" in problem and "several participants rows" in problem


def test_a_file_without_a_timestamp_is_named_by_an_empty_one():
    people = _people([("a", "V1", None), ("b", "V2", None)], timestamp=False)
    mapped = MAPPED.assign(participants_timestamp=pd.NaT).iloc[[0, 2]]
    coverage = _coverage([("a", "dep-1"), ("b", "dep-3")])
    assert ts.check_sessions(mapped, coverage=coverage, participants=people) == []
    assert ts.participants_keys(people)["participants_timestamp"].isna().all()
    (problem,) = ts.check_sessions(MAPPED.iloc[[0, 2]], coverage=coverage, participants=people)
    assert "name no participants row" in problem


def test_a_stale_table_is_refused_by_the_reader(tmp_path):
    root = _root(tmp_path)
    canonical.write_canonical_tables({"sessions": MAPPED}, root)
    plan = canonical.plan_shards(["a", "b"], persons_per_shard=1)
    canonical.write_canonical_shard({"sessions": MAPPED.iloc[:2]}, root, shard_idx=0, shard_index=plan)
    assert ts.sessions_state(root) == canonical.STATE_STALE
    with pytest.raises(ValueError, match="sessions table is stale"):
        ts.read_sessions(root)


def test_the_two_checks_are_parts_of_one():
    coverage = _coverage([("a", "dep-1"), ("b", "dep-3")])
    assert ts.check_sessions(MAPPED, coverage=coverage, participants=PEOPLE) == (
        ts.check_against_store(MAPPED, coverage=coverage)
        + ts.check_against_participants(MAPPED, participants=PEOPLE))


def test_the_fingerprint_ignores_row_order_and_follows_content():
    assert ts.fingerprint(MAPPED) == ts.fingerprint(MAPPED.iloc[::-1])
    assert ts.fingerprint(MAPPED) != ts.fingerprint(MAPPED.assign(participants_session_id="V9"))


# --- the store's sessions: one reader, only from a store whose every coverage table is complete --------------


def _two_resolution_store(tmp_path):
    """The stranger root's store at 60 s, with a 3600 s epochs table (and so its coverage) beside it."""
    from tests.viz import _fixtures as fx

    root = fx.write_root(tmp_path / "nk")
    ids = fx.participant_ids(6)
    canonical.write_canonical_tables({"epochs": fx.make_epochs(ids, epoch_length_s=3600)}, root)
    return root


def test_the_store_sessions_are_every_coverage_tables_sessions(tmp_path):
    root = _two_resolution_store(tmp_path)
    coverage = pd.concat([canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=length,
                                                          progress=False)["coverage"] for length in (60, 3600)])
    pd.testing.assert_frame_equal(ts.read_store_sessions(root), ts.store_sessions(coverage))


def _leave_coverage(root, state):
    """Leave the 3600 s coverage table absent, partial or stale (its epochs untouched)."""
    single = canonical.canonical_path(root, "coverage", epoch_length_s=3600)
    if state == canonical.STATE_ABSENT:
        single.unlink()
        return
    # An unmarked shard directory: beside the single file a rebuild in progress (stale), alone a derivation
    # that has not finished (partial).
    canonical.canonical_shard_dir(root, "coverage", epoch_length_s=3600).mkdir()
    if state == canonical.STATE_PARTIAL:
        single.unlink()


@pytest.mark.parametrize("state, remedy", [
    (canonical.STATE_ABSENT, "-m riseup.run.coverage --data-root"),
    (canonical.STATE_PARTIAL, "-m riseup.run.coverage --data-root"),
    (canonical.STATE_STALE, "re-run the command that built it without --overwrite"),
])
def test_a_coverage_table_not_complete_at_any_resolution_is_refused(tmp_path, state, remedy):
    """Sessions read from part of a store, or from a previous build, would not be this store's."""
    root = _two_resolution_store(tmp_path)
    _leave_coverage(root, state)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=3600) == state
    with pytest.raises(ts.CoverageNotComplete) as refused:
        ts.read_store_sessions(root)
    message = str(refused.value)
    assert f"coverage table at 3600 s is {state}" in message and remedy in message
    assert "at 60 s" not in message  # only what is not complete is named


def test_an_absent_coverage_table_beside_unfinished_epochs_names_the_build(tmp_path):
    """The coverage runner derives coverage but marks it only beside finished epochs: the build finishes it."""
    root = _two_resolution_store(tmp_path)
    canonical.canonical_path(root, "coverage", epoch_length_s=3600).unlink()
    canonical.canonical_shard_dir(root, "epochs", epoch_length_s=3600).mkdir()  # a rebuild in progress
    with pytest.raises(ts.CoverageNotComplete) as refused:
        ts.read_store_sessions(root)
    message = str(refused.value)
    assert "coverage table at 3600 s is absent" in message and "re-run the command that built it" in message
    assert "riseup.run.coverage" not in message


def test_a_store_without_epochs_holds_no_sessions_to_read(tmp_path):
    with pytest.raises(ts.CoverageNotComplete, match="no epochs table"):
        ts.read_store_sessions(_root(tmp_path))


def test_the_store_sessions_read_is_priced(tmp_path):
    root = _two_resolution_store(tmp_path)
    with pytest.raises(ValueError, match="budget") as refused:
        ts.read_store_sessions(root, byte_budget=1)
    assert not isinstance(refused.value, ts.CoverageNotComplete)
    assert len(ts.read_store_sessions(root, byte_budget=1, force_full_read=True))
