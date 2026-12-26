"""Unit tests for riseup.preprocessing.schema -- column/dtype constants.

No disk I/O -- runs in CI even without data/ICL/.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import rawsignal, schema

_TABLES = [
    pytest.param(schema.EPOCH_COLUMNS, schema.EPOCH_DTYPES, id="epoch"),
    pytest.param(
        schema.SLEEP_EPISODE_COLUMNS, schema.SLEEP_EPISODE_DTYPES, id="sleep_episode"
    ),
    pytest.param(
        schema.WINDOWED_FEATURE_COLUMNS,
        schema.WINDOWED_FEATURE_DTYPES,
        id="windowed_feature",
    ),
    pytest.param(schema.WINDOW_QC_COLUMNS, schema.WINDOW_QC_DTYPES, id="window_qc"),
    pytest.param(schema.DAILY_COLUMNS, schema.DAILY_DTYPES, id="daily"),
    pytest.param(schema.PARTICIPANT_COLUMNS, schema.PARTICIPANT_DTYPES, id="participants"),
]


@pytest.mark.parametrize("columns,dtypes", _TABLES)
def test_every_required_column_declares_a_dtype(columns, dtypes):
    # Not equality: a name in DTYPES but not in COLUMNS is how this schema
    # says "optional, but typed if you supply it".
    assert set(columns) <= set(dtypes)


def test_only_participants_declares_optional_columns():
    # The three PRODUCED tables have no optional tier -- this package writes
    # every one of their columns, so an absent one is a bug, not a choice. The
    # SUPPLIED participants table is the only place a study gets to decide.
    for columns, dtypes in (
        (schema.EPOCH_COLUMNS, schema.EPOCH_DTYPES),
        (schema.SLEEP_EPISODE_COLUMNS, schema.SLEEP_EPISODE_DTYPES),
        (schema.DAILY_COLUMNS, schema.DAILY_DTYPES),
    ):
        assert set(columns) == set(dtypes)
    assert set(schema.PARTICIPANT_DTYPES) - set(schema.PARTICIPANT_COLUMNS) == {
        "session_id",
        "timestamp",
        # The label triple, optional. A cohort with no
        # clinical timeline supplies none of them and still conforms -- which
        # is what lets a self-supervised run consume an unlabelled root.
        "label_start",
        "label_end",
        "label_state",
    }


@pytest.mark.parametrize("columns,dtypes", _TABLES)
def test_empty_frame_casts_cleanly(columns, dtypes):
    declared = {c: t for c, t in dtypes.items() if c in columns}
    df = pd.DataFrame(columns=columns).astype(declared)
    assert list(df.columns) == columns


def test_sleep_stage_is_nullable_and_accelerometer_only_by_convention():
    # Nullable because the vendor path has no raw
    # signal to stage and never populates it.
    assert schema.EPOCH_DTYPES["sleep_stage"] == "string"


# ---------------------------------------------------------------------------
# Conformance gates
# ---------------------------------------------------------------------------


def _epochs(n=3, **overrides):
    """A minimal conformant epoch table."""
    df = pd.DataFrame(
        {
            "participant_id": ["sub-001"] * n,
            "session_id": ["ses-001"] * n,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="60s"),
            "epoch_length_s": [60] * n,
            "enmo": [0.01] * n,
            "mad": [0.02] * n,
            "steps": [float("nan")] * n,
            "hr_avg": [float("nan")] * n,
            "temp_avg": [float("nan")] * n,
            "eda_scl_mean": [float("nan")] * n,
            "eda_valid_fraction": [float("nan")] * n,
            "eda_scr_count": [float("nan")] * n,
            "eda_scr_amplitude_sum": [float("nan")] * n,
            "bvp_quality_mean": [float("nan")] * n,
            "n_valid_minutes": [pd.NA] * n,
            "wear_flag": [True] * n,
            "sleep_stage": ["wake"] * n,
            "source": ["icl_raw"] * n,
        }
    ).astype(schema.EPOCH_DTYPES)
    for k, v in overrides.items():
        df[k] = v
    return df


def _intervals(n=2, **overrides):
    df = pd.DataFrame(
        {
            "participant_id": ["sub-001"] * n,
            "session_id": ["ses-001"] * n,
            "night_date": pd.date_range("2026-01-01", periods=n, freq="D"),
            "sleep_onset": pd.date_range("2026-01-01 23:00", periods=n, freq="D"),
            "wake_time": pd.date_range("2026-01-02 07:00", periods=n, freq="D"),
            "TST": [420.0] * n,
            "WASO": [30.0] * n,
            "sleep_efficiency": [87.5] * n,
            "sleep_latency": [10.0] * n,
            "midpoint": pd.date_range("2026-01-02 03:00", periods=n, freq="D"),
            "coverage_fraction": [1.0] * n,
            "TST_epoch": [420.0] * n,
            "WASO_epoch": [30.0] * n,
            "sleep_latency_epoch": [10.0] * n,
            "sleep_efficiency_epoch": [87.5] * n,
            "night_qc_pass": [True] * n,
            "night_qc_flags": [""] * n,
            "source": ["icl_raw"] * n,
            "prv_rmssd_mean": [float("nan")] * n,
            "prv_rmssd_sd": [float("nan")] * n,
            "prv_sdnn_mean": [float("nan")] * n,
            "prv_sdnn_sd": [float("nan")] * n,
            "prv_n_windows_valid": [pd.NA] * n,
            "prv_n_windows_total": [pd.NA] * n,
            "prv_window_length_s": [pd.NA] * n,
        }
    ).astype(schema.SLEEP_EPISODE_DTYPES)
    for k, v in overrides.items():
        df[k] = v
    return df


def _daily(n=3, **overrides):
    df = pd.DataFrame(
        {
            "participant_id": ["sub-001"] * n,
            "session_id": ["ses-001"] * n,
            "date": pd.date_range("2026-01-01", periods=n, freq="D"),
            "steps_total": [8000.0] * n,
            "wear_minutes": [1400.0] * n,
            "resting_hr": [58.0] * n,
            "n_valid_hours": [20] * n,
            "is_valid_day": [True] * n,
            "min_wear_fraction_per_hour": [0.5] * n,
            "min_valid_hours_per_day": [16] * n,
            "source": ["icl_raw"] * n,
        }
    ).astype(schema.DAILY_DTYPES)
    for k, v in overrides.items():
        df[k] = v
    return df


def _declared(dtypes, columns):
    """The dtype map restricted to columns actually present.

    ``participants`` is the one table with optional columns, so its DTYPES is a
    superset of any given frame's columns and cannot be passed to ``astype``
    wholesale.
    """
    return {c: t for c, t in dtypes.items() if c in columns}


def _participants(n=2, **overrides):
    # No `source` column: participants is supplied by the dataset owner rather
    # than produced here, so its provenance is the file (schema.py).
    df = pd.DataFrame(
        {
            "participant_id": ["sub-001"] * n,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="30D"),
        }
    ).astype(_declared(schema.PARTICIPANT_DTYPES, ["participant_id", "timestamp"]))
    for k, v in overrides.items():
        df[k] = v
    return df


#: gate, frame builder, and one column that gate genuinely requires -- the
#: three produced tables are keyed on `source`, participants is not.
_GATES = [
    pytest.param(schema.assert_canonical_epochs, _epochs, "source", id="epochs"),
    pytest.param(schema.assert_canonical_intervals, _intervals, "source", id="intervals"),
    pytest.param(schema.assert_canonical_daily, _daily, "source", id="daily"),
    pytest.param(
        # `participant_id`, not `timestamp`: timestamp is optional and
        # dropping it is legal (see the participants tests below).
        schema.assert_canonical_participants,
        _participants,
        "participant_id",
        id="participants",
    ),
]

#: The gates that additionally require `source` to be populated. Participants
#: is absent by design: a user-authored file carries no such column.
_SOURCE_GATES = [g for g in _GATES if g.id != "participants"]


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_gate_accepts_conformant_table(gate, build, required):
    gate(build())


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_gate_accepts_empty_table(gate, build, required):
    # "No data" is a legitimate result -- a subject with no detectable sleep
    # contributes no interval rows. Padding it into fake rows is the failure
    # this schema exists to prevent, so empty must pass.
    gate(build().iloc[0:0])


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_gate_rejects_missing_column(gate, build, required):
    df = build().drop(columns=[required])
    with pytest.raises(schema.SchemaError, match="missing required column"):
        gate(df)


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_gate_rejects_wrong_dtype(gate, build, required):
    df = build()
    # `object` rather than a number: it is the realistic wrong dtype now that
    # the identifier is a string -- exactly what pd.read_csv hands back before
    # anything restores the declared type.
    df["participant_id"] = df["participant_id"].astype("object")
    with pytest.raises(schema.SchemaError, match="wrong dtype"):
        gate(df)


@pytest.mark.parametrize("gate,build,required", _SOURCE_GATES)
def test_gate_rejects_unpopulated_source(gate, build, required):
    df = build()
    df.loc[df.index[0], "source"] = None
    with pytest.raises(schema.SchemaError, match="'source' is missing on 1 row"):
        gate(df)


@pytest.mark.parametrize("gate,build,required", _SOURCE_GATES)
def test_gate_rejects_empty_string_source(gate, build, required):
    df = build()
    df.loc[df.index[0], "source"] = ""
    with pytest.raises(schema.SchemaError, match="'source' is empty on 1 row"):
        gate(df)


def test_participants_needs_no_source_column():
    # The one gate guarding an *inbound* contract: the file is authored by the
    # study, which has no reason to carry this package's provenance column.
    assert "source" not in schema.PARTICIPANT_COLUMNS
    schema.assert_canonical_participants(_participants())


def test_participants_rejects_unsorted_timestamps_within_a_person():
    df = _participants(n=3)
    df.loc[df.index[2], "timestamp"] = pd.Timestamp("2025-01-01")
    with pytest.raises(schema.SchemaError, match="monotonic"):
        schema.assert_canonical_participants(df)


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_gate_allows_extra_columns(gate, build, required):
    # A declared core plus a per-dataset channel set:
    # a dataset carrying extra channels is conformant.
    df = build()
    df["some_declared_channel"] = 1.0
    gate(df)


@pytest.mark.parametrize("gate,build,key", [
    pytest.param(schema.assert_canonical_epochs, _epochs, "timestamp", id="epochs"),
    pytest.param(schema.assert_canonical_intervals, _intervals, "night_date", id="intervals"),
    pytest.param(schema.assert_canonical_daily, _daily, "date", id="daily"),
    pytest.param(schema.assert_canonical_participants, _participants, "timestamp", id="participants"),
])
def test_gate_rejects_duplicate_key(gate, build, key):
    df = build(n=2)
    df.loc[df.index[1], key] = df.loc[df.index[0], key]
    with pytest.raises(schema.SchemaError, match="must be unique"):
        gate(df)


@pytest.mark.parametrize("gate,build,ordered", [
    pytest.param(schema.assert_canonical_epochs, _epochs, True, id="epochs"),
    pytest.param(schema.assert_canonical_daily, _daily, True, id="daily"),
    pytest.param(schema.assert_canonical_participants, _participants, True, id="participants"),
    pytest.param(schema.assert_canonical_intervals, _intervals, False, id="intervals"),
])
def test_the_gates_that_refuse_rows_out_of_time_order(gate, build, ordered):
    # The canonical-tables page names these gates (and coverage's, tested with its table);
    # the intervals gate checks no order of a person's nights.
    df = build(n=3).iloc[[0, 2, 1]].reset_index(drop=True)
    if ordered:
        with pytest.raises(schema.SchemaError, match="monotonically increasing"):
            gate(df)
    else:
        gate(df)


# --- epoch-specific ---------------------------------------------------------


def test_epochs_rejects_mixed_resolutions():
    # Two resolutions in one table means downstream QC thresholds silently
    # mean two different things.
    df = _epochs(n=2)
    df.loc[df.index[1], "epoch_length_s"] = 3600
    with pytest.raises(schema.SchemaError, match="exactly one epoch_length_s"):
        schema.assert_canonical_epochs(df)


def test_epochs_rejects_disallowed_resolution():
    df = _epochs(epoch_length_s=7)
    with pytest.raises(schema.SchemaError, match="not one of"):
        schema.assert_canonical_epochs(df)


@pytest.mark.parametrize("length", schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S)
def test_epochs_accepts_every_allowed_resolution(length):
    on_grid = pd.date_range("2026-01-01", periods=3, freq=f"{length}s")
    schema.assert_canonical_epochs(_epochs(epoch_length_s=length, timestamp=on_grid))


@pytest.mark.parametrize("length", schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S)
def test_epochs_refuse_a_timestamp_off_the_epoch_grid(length):
    """An hourly epoch starts on the hour, a minute epoch on the minute."""
    on_grid = pd.date_range("2026-01-01", periods=3, freq=f"{length}s")
    shifted = on_grid.to_series().reset_index(drop=True)
    shifted.iloc[1] += pd.Timedelta(length // 2 if length > 1 else 0.5, "s")
    with pytest.raises(schema.SchemaError, match=f"on the {length} s epoch grid"):
        schema.assert_canonical_epochs(_epochs(epoch_length_s=length, timestamp=shifted.to_numpy()))


def test_the_next_midnight_is_on_the_grid():
    """The coverage table's last epoch ends at the next midnight, which the shared rule accepts."""
    ends = pd.Series(pd.to_datetime(["2026-01-02 00:00", "2026-01-01 23:00"]))
    assert not schema._off_epoch_grid(ends, 3600).any()


def test_epochs_rejects_unsorted_timestamps():
    df = _epochs(n=3)
    df = df.iloc[[0, 2, 1]].reset_index(drop=True)
    with pytest.raises(schema.SchemaError, match="monotonically increasing"):
        schema.assert_canonical_epochs(df)


def test_epochs_allows_unsorted_across_different_people():
    # Monotonicity is required WITHIN a participant, not across the frame.
    a = _epochs(n=2)
    b = _epochs(n=2)
    b["participant_id"] = pd.array(["sub-002"] * 2, dtype="string")
    b["timestamp"] = pd.date_range("2025-01-01", periods=2, freq="60s")
    schema.assert_canonical_epochs(pd.concat([a, b], ignore_index=True))


# --- interval-specific ------------------------------------------------------


def test_intervals_rejects_inverted_interval():
    df = _intervals(n=1)
    df.loc[df.index[0], "sleep_onset"] = df.loc[df.index[0], "wake_time"] + pd.Timedelta("1h")
    with pytest.raises(schema.SchemaError, match="must not be after wake_time"):
        schema.assert_canonical_intervals(df)


def test_intervals_tolerates_null_boundaries():
    # A vendor row may legitimately lack one boundary; that is a null, not an
    # inverted interval, and must not trip the ordering check.
    df = _intervals(n=1)
    df.loc[df.index[0], "sleep_onset"] = pd.NaT
    schema.assert_canonical_intervals(df)


# --- daily-specific ---------------------------------------------------------


def test_daily_rejects_date_with_time_component():
    # Calendar date is the universal join key; a time component breaks it.
    df = _daily(n=1)
    df.loc[df.index[0], "date"] = pd.Timestamp("2026-01-01 13:45")
    with pytest.raises(schema.SchemaError, match="'date' must be a calendar date at midnight; found 1 row") as refused:
        schema.assert_canonical_daily(df)
    # The count, and the first value with a time of day, as this gate has always shown it.
    assert "13:45" in str(refused.value)


# --- a missing key is named as missing, and night_date is checked as date is ------------------------------------


@pytest.mark.parametrize("gate,build,column", [
    pytest.param(schema.assert_canonical_epochs, _epochs, "timestamp", id="epochs"),
    pytest.param(schema.assert_canonical_daily, _daily, "date", id="daily"),
    pytest.param(schema.assert_canonical_intervals, _intervals, "night_date", id="intervals"),
])
@pytest.mark.parametrize("n_missing", [1, 2])
def test_a_missing_key_is_named_as_missing(gate, build, column, n_missing):
    """One missing time used to read as rows out of order, two as a duplicated row; either is now named as
    missing, with the count. The intervals gate let a missing night_date through altogether."""
    df = build(n=3)
    df.loc[df.index[:n_missing], column] = pd.NaT
    with pytest.raises(schema.SchemaError, match=f"'{column}' is missing on {n_missing} row"):
        gate(df)


def test_intervals_refuse_a_night_date_with_a_time_of_day():
    """night_date is checked as daily's date is: a calendar date at midnight, the first offender shown."""
    df = _intervals(n=2)
    df["night_date"] = df["night_date"] + pd.to_timedelta([0, 13 * 60 + 45], unit="min")
    with pytest.raises(schema.SchemaError, match="'night_date' must be a calendar date at midnight; found 1 row") \
            as refused:
        schema.assert_canonical_intervals(df)
    assert "13:45" in str(refused.value)


def test_intervals_still_allow_a_missing_onset_or_wake_time():
    df = _intervals(n=2)
    df.loc[df.index[0], "sleep_onset"] = pd.NaT
    df.loc[df.index[1], "wake_time"] = pd.NaT
    schema.assert_canonical_intervals(df)


def test_the_epoch_keys_are_checked_alone_with_the_gate_s_rules():
    """assert_epoch_keys: the rules the three key columns decide, for a frame holding only them."""
    keys = _epochs(n=3)[["participant_id", "session_id", "timestamp"]]
    schema.assert_epoch_keys(keys, epoch_length_s=60)
    off = keys.assign(timestamp=keys["timestamp"] + pd.to_timedelta([0, 30, 0], unit="s"))
    with pytest.raises(schema.SchemaError, match="on the 60 s epoch grid"):
        schema.assert_epoch_keys(off, epoch_length_s=60)
    schema.assert_epoch_keys(off)  # no epoch length, no grid
    with pytest.raises(schema.SchemaError, match="key .* must be unique, found 1 duplicate"):
        schema.assert_epoch_keys(pd.concat([keys, keys.iloc[[0]]], ignore_index=True))
    with pytest.raises(schema.SchemaError, match="wrong dtype"):
        schema.assert_epoch_keys(keys.assign(timestamp=keys["timestamp"].dt.tz_localize("UTC")))


# --- resolution allow-lists -------------------------------------------------


def test_canonical_resolutions_are_the_union_of_the_two_producer_lists():
    assert set(schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S) == (
        set(schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S) | set(schema.ALLOWED_EPOCH_LENGTHS_S)
    )


def test_sixty_seconds_is_in_both_producer_lists():
    # The only resolution at which the raw and vendor paths are directly
    # comparable -- deliberate overlap, not an accident.
    assert 60 in schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S
    assert 60 in schema.ALLOWED_EPOCH_LENGTHS_S


# --- the gates against real pipeline output --------------------------------
# A gate that rejects what the pipeline actually produces would be worse than
# no gate at all, so these run against the real ICL derivatives rather than
# only against hand-built fixtures. Skip-guarded: data/ICL/ is gitignored.


def test_gates_accept_the_real_icl_store(icl_store):
    # Every table the pipeline actually writes, read back out of the canonical
    # store and put through its own gate. A gate that rejects what the pipeline
    # produces would be worse than no gate at all.
    from riseup.preprocessing.io import canonical

    for length in canonical.available_epoch_lengths(icl_store):
        epochs = canonical.read_canonical_tables(
            icl_store, tables=["epochs"], epoch_length_s=length
        )["epochs"]
        schema.assert_canonical_epochs(epochs)
        assert len(epochs) > 0

    tables = canonical.read_canonical_tables(icl_store, tables=["intervals", "daily"])
    schema.assert_canonical_intervals(tables["intervals"])
    schema.assert_canonical_daily(tables["daily"])


# ---------------------------------------------------------------------------
# Identity: participant_id / session_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("columns,dtypes", _TABLES)
def test_the_participant_identifier_is_a_string_in_every_table(columns, dtypes):
    # A cohort's own identifier is a string --
    # `sub-001`, `ZZZ_036`, `0000-ZZZ_000` -- and a numeric id is a string's
    # degenerate case, not the other way round.
    assert dtypes["participant_id"] == "string"


@pytest.mark.parametrize(
    "columns",
    [schema.EPOCH_COLUMNS, schema.SLEEP_EPISODE_COLUMNS, schema.DAILY_COLUMNS],
    ids=["epochs", "intervals", "daily"],
)
def test_session_id_is_declared_on_every_produced_table(columns):
    assert schema.SESSION_COLUMN in columns


def test_session_id_has_one_definition_shared_with_the_raw_signal_table():
    # The name is a contract with two ends: an adapter writes it onto the raw
    # signal table and the pipeline carries it onto the canonical rows. Two
    # literals would be one rename away from a silent mismatch.
    assert schema.SESSION_COLUMN == rawsignal.SESSION_COLUMN


@pytest.mark.parametrize(
    "gate,build",
    [
        (schema.assert_canonical_epochs, _epochs),
        (schema.assert_canonical_intervals, _intervals),
        (schema.assert_canonical_daily, _daily),
    ],
    ids=["epochs", "intervals", "daily"],
)
def test_an_all_null_session_id_conforms(gate, build):
    # <NA> everywhere is what a cohort with no session concept writes. It is a
    # legitimate value, not a missing column.
    df = build()
    df["session_id"] = pd.array([pd.NA] * len(df), dtype="string")
    gate(df)


@pytest.mark.parametrize(
    "gate,build",
    [
        (schema.assert_canonical_epochs, _epochs),
        (schema.assert_canonical_intervals, _intervals),
        (schema.assert_canonical_daily, _daily),
    ],
    ids=["epochs", "intervals", "daily"],
)
def test_a_missing_session_id_column_is_rejected(gate, build):
    # Declared and nullable, NOT optional: a producer that forgets the column
    # must fail here rather than have it quietly reappear as null downstream.
    df = build().drop(columns=["session_id"])
    with pytest.raises(schema.SchemaError, match="missing required column"):
        gate(df)


def test_a_null_participant_id_is_rejected():
    df = _epochs()
    df.loc[df.index[0], "participant_id"] = pd.NA
    with pytest.raises(schema.SchemaError, match="'participant_id' is missing on 1 row"):
        schema.assert_canonical_epochs(df)


@pytest.mark.parametrize(
    "bad", ["a/b", "has space", "a:b", "..%2e", "sub\\001"], ids=lambda v: repr(v)
)
def test_a_path_unsafe_identifier_is_rejected(bad):
    # These ids become filenames (io/canonical.qc_path) and path segments in
    # the sharded layout, so the character set is enforced at the gate.
    df = _epochs(n=1)
    df["participant_id"] = pd.array([bad], dtype="string")
    with pytest.raises(schema.SchemaError, match="must match"):
        schema.assert_canonical_epochs(df)


def test_a_path_unsafe_session_id_is_rejected_too():
    df = _epochs(n=1)
    df["session_id"] = pd.array(["ses/001"], dtype="string")
    with pytest.raises(schema.SchemaError, match="must match"):
        schema.assert_canonical_epochs(df)


@pytest.mark.parametrize("good", ["sub-001", "ZZZ_036", "0000-ZZZ_000", "9000001", "a.b"])
def test_the_identifiers_real_cohorts_use_are_accepted(good):
    df = _epochs(n=1)
    df["participant_id"] = pd.array([good], dtype="string")
    schema.assert_canonical_epochs(df)


def test_a_malformed_identifier_is_not_echoed_in_the_message():
    # Individual-level identifiers may not leave the workbench, and a
    # malformed-id diagnosis does not need one.
    df = _epochs(n=1)
    df["participant_id"] = pd.array(["secret/patient"], dtype="string")
    with pytest.raises(schema.SchemaError) as exc:
        schema.assert_canonical_epochs(df)
    assert "secret" not in str(exc.value)


def test_session_id_does_not_widen_the_epoch_uniqueness_key():
    # THE load-bearing property of the design. Two deployments overlapping in
    # time must still collide, because that collision is the only thing
    # standing between concatenated per-session output and a corrupt table.
    df = _epochs(n=2)
    df["timestamp"] = df["timestamp"].iloc[0]
    df["session_id"] = pd.array(["ses-001", "ses-002"], dtype="string")
    with pytest.raises(schema.SchemaError, match="must be unique"):
        schema.assert_canonical_epochs(df)


def _two_sessions(first_session, second_session, participants=("sub-001", "sub-001")):
    """Hourly epochs for two sessions, given as lists of 'HH:MM' on 1 January, sorted in time."""
    rows = [
        (participants[0], "ses-001", pd.Timestamp(f"2026-01-01 {t}")) for t in first_session
    ] + [(participants[1], "ses-002", pd.Timestamp(f"2026-01-01 {t}")) for t in second_session]
    rows.sort(key=lambda r: (r[0], r[2]))
    df = _epochs(n=len(rows), epoch_length_s=3600)
    df["participant_id"] = pd.array([r[0] for r in rows], dtype="string")
    df["session_id"] = pd.array([r[1] for r in rows], dtype="string")
    df["timestamp"] = [r[2] for r in rows]
    return df


def test_epochs_refuse_two_sessions_interleaved_within_a_day():
    """No timestamp repeats, so the key cannot see it; the coverage gate's rule can."""
    df = _two_sessions(["08:00", "09:00", "14:00", "15:00"], ["11:00"])
    with pytest.raises(schema.SchemaError, match="overlap within a day") as exc:
        schema.assert_canonical_epochs(df)
    assert "sub-001" not in str(exc.value) and "ses-00" not in str(exc.value)


@pytest.mark.parametrize(
    "first_session, second_session, participants",
    [
        (["06:00", "07:00", "08:00"], ["11:00", "12:00"], ("sub-001", "sub-001")),  # a handover
        (["06:00", "07:00"], ["08:00", "09:00"], ("sub-001", "sub-001")),  # back to back
        (["08:00", "14:00"], ["11:00"], ("sub-001", "sub-002")),  # two people, not two sessions
    ],
)
def test_epochs_accept_sessions_that_do_not_overlap(first_session, second_session, participants):
    schema.assert_canonical_epochs(_two_sessions(first_session, second_session, participants))


def test_epochs_read_a_null_session_as_one_unnamed_session():
    df = _two_sessions(["08:00", "14:00"], ["11:00"])
    df["session_id"] = pd.array([pd.NA] * len(df), dtype="string")
    schema.assert_canonical_epochs(df)


def test_the_epochs_session_rule_is_the_coverage_gates():
    """One rule, two gates: an epochs table is refused for overlapping sessions exactly when
    the coverage table built from it is."""
    from riseup.preprocessing.tables import coverage

    rng = np.random.default_rng(20261008)
    hours = [f"{h:02d}:00" for h in range(24)]
    seen = set()
    for _ in range(300):
        slots = rng.choice(24, size=rng.integers(2, 9), replace=False)
        split = rng.integers(1, len(slots))
        df = _two_sessions([hours[h] for h in slots[:split]], [hours[h] for h in slots[split:]])
        try:
            schema.assert_canonical_coverage(coverage.build_coverage_table(df, 3600))
            coverage_refuses = False
        except schema.SchemaError:
            coverage_refuses = True
        try:
            schema.assert_canonical_epochs(df)
            epochs_refuses = False
        except schema.SchemaError:
            epochs_refuses = True
        assert epochs_refuses == coverage_refuses
        seen.add(epochs_refuses)
    assert seen == {True, False}  # the sample holds both kinds


def test_session_id_does_not_widen_the_daily_uniqueness_key():
    df = _daily(n=2)
    df["date"] = df["date"].iloc[0]
    df["session_id"] = pd.array(["ses-001", "ses-002"], dtype="string")
    with pytest.raises(schema.SchemaError, match="must be unique"):
        schema.assert_canonical_daily(df)


def test_an_inverted_interval_message_does_not_echo_the_participant():
    df = _intervals(n=1)
    df.loc[df.index[0], "sleep_onset"] = df.loc[df.index[0], "wake_time"] + pd.Timedelta(
        hours=1
    )
    with pytest.raises(schema.SchemaError) as exc:
        schema.assert_canonical_intervals(df)
    assert "sub-001" not in str(exc.value)
    # Nor one night's two timestamps -- no identifier, but
    # the bounds of one person's night, in a traceback that gets pasted around.
    assert "2026-01-02" not in str(exc.value)
    assert "1 inverted interval(s)" in str(exc.value)


def test_format_count_withholds_a_count_from_one_to_the_disclosure_floor():
    # One definition of the floor for every printed count. The floor is the
    # largest count withheld (All of Us: no count of 1 to 20 is published; 0 is).
    assert schema.DISCLOSURE_FLOOR == 20
    assert schema.format_count(1234) == "1,234"
    assert schema.format_count(21) == "21"
    assert schema.format_count(20) == "≤20"
    assert schema.format_count(19) == "≤20"
    assert schema.format_count(1) == "≤20"
    # Zero describes nobody, so it is shown.
    assert schema.format_count(0) == "0"
    assert schema.format_count(3, floor=2) == "3"
    assert schema.format_count(2, floor=2) == "≤2"
    assert schema.format_count(5, floor=None) == "5"


def test_the_floors_two_rules_agree_on_every_positive_count():
    """A count is withheld from 1 to the floor; a statistic is reported over more than the floor."""
    import numpy as np

    for n, withheld, exceeds in ((0, False, False), (1, True, False), (19, True, False), (20, True, False),
                                 (21, False, True), (1000, False, True)):
        assert schema.is_withheld(n) is withheld, n
        assert schema.exceeds_floor(n) is exceeds, n
    counts = np.arange(0, 200)
    assert ((schema.is_withheld(counts) ^ schema.exceeds_floor(counts)) == (counts > 0)).all()
    assert schema.is_withheld(30, floor=40) and not schema.exceeds_floor(40, floor=40)


def test_the_disclosure_floor_has_one_definition():
    """The disclosure floor is defined once, so no copy of it can drift.

    Every ``.py`` under ``riseup/`` and ``scripts/`` is scanned. Only ``schema.py``
    may define the floor's rule (``format_count``, ``is_withheld``, ``exceeds_floor``)
    or bind a ``*DISCLOSURE*`` name to an integer literal; an alias of
    ``schema.DISCLOSURE_FLOOR`` is not a second definition.
    """
    import ast
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[2]
    own = (repo / "riseup" / "preprocessing" / "schema.py").resolve()
    offending = []
    for root in ("riseup", "scripts"):
        for path in sorted((repo / root).rglob("*.py")):
            if path.resolve() == own:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.FunctionDef) and node.name in FLOOR_RULE:
                    offending.append(f"{path.relative_to(repo)}:{node.lineno} def {node.name}")
                targets = []
                if isinstance(node, ast.Assign):
                    targets, value = node.targets, node.value
                elif isinstance(node, ast.AnnAssign):
                    targets, value = [node.target], node.value
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and "DISCLOSURE" in target.id
                        and isinstance(value, ast.Constant)
                        and isinstance(value.value, int)
                    ):
                        offending.append(f"{path.relative_to(repo)}:{node.lineno} {target.id}")
    assert not offending, offending


#: The floor and the functions stating its rule: reading any of them is reading the floor.
FLOOR_RULE = {"DISCLOSURE_FLOOR", "format_count", "is_withheld", "exceeds_floor"}

#: The modules under ``riseup/`` that may read the disclosure floor in code, each with why.
FLOOR_READERS = {
    "riseup/preprocessing/schema.py": "its definition, and its rule's (is_withheld, exceeds_floor, format_count)",
    "riseup/models/schema.py": "re-exports it; the export step's floor= on its results gates applies exceeds_floor",
    "riseup/models/train/logging/wandb_sink.py": "the W&B sink, the one export riseup/ makes itself",
    "riseup/run/pretrain.py": "its --wandb help states the sink's floor",
}


def test_only_all_of_us_and_the_wandb_sink_apply_the_disclosure_floor():
    """RISE UP prints every count exactly.

    Under ``riseup/``, code reads ``DISCLOSURE_FLOOR`` or calls its rule (:data:`FLOOR_RULE`)
    only in :data:`FLOOR_READERS` and in the All of Us pathway's own package,
    where it is installed. A new reader is a new floor, and new code in
    ``riseup/`` adds none. Docstrings may name them.
    """
    import ast
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[2]
    aou = repo / "riseup" / "preprocessing" / "datasets" / "aou"
    readers = []
    for path in sorted((repo / "riseup").rglob("*.py")):
        relative = path.relative_to(repo).as_posix()
        if relative in FLOOR_READERS or aou in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                    else None)
            imported = ([a.name for a in node.names] if isinstance(node, ast.ImportFrom) else [])
            if name in FLOOR_RULE or FLOOR_RULE & set(imported):
                readers.append(f"{relative}:{node.lineno}")
    assert not readers, readers


#: Files (by the end of their path) whose own ``floor`` parameter is the disclosure floor, so a comparison with it is
#: a comparison with the floor: the All of Us pathway's ``ehr`` package and the models' export hooks.
FLOOR_PARAMETER_FILES = (
    "/ehr/disclosure.py",
    "/ehr/split.py",
    "models/schema.py",
    "logging/wandb_sink.py",
    "logging/recording.py",
)

#: The comparisons with the floor that compare no count with it (by the end of their file's path), each with why.
FLOOR_COMPARISONS_ALLOWED = {
    ("logging/wandb_sink.py", "floor < schema.DISCLOSURE_FLOOR"):
        "check_floor: a floor handed to the sink is never below the floor",
    ("/ehr/disclosure.py", "step < floor"):
        "format_rounded: the rounding step is at least the floor",
}


def test_no_count_is_compared_with_the_floor_by_hand():
    """The floor's rule is stated once (``is_withheld``, ``exceeds_floor``, ``format_count``).

    Every ``.py`` under ``riseup/`` and ``scripts/`` but ``schema.py`` is scanned for a comparison
    with ``DISCLOSURE_FLOOR``, its alias ``MIN_DISCLOSURE`` or a local ``disclosure`` holding it
    (and, in :data:`FLOOR_PARAMETER_FILES`, a ``floor`` parameter): a hand-written ``>=`` or
    ``<`` is how the rule drifted from "fewer than 20" to "20 or fewer" in one place and not
    another. ``is None`` checks and :data:`FLOOR_COMPARISONS_ALLOWED` pass.
    """
    import ast
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[2]
    own = (repo / "riseup" / "preprocessing" / "schema.py").resolve()
    found = []
    for root in ("riseup", "scripts"):
        for path in sorted((repo / root).rglob("*.py")):
            if path.resolve() == own:
                continue
            relative = path.relative_to(repo).as_posix()
            names = {"DISCLOSURE_FLOOR", "MIN_DISCLOSURE", "disclosure"}
            if relative.endswith(FLOOR_PARAMETER_FILES):
                names.add("floor")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Compare):
                    continue
                if all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops):
                    continue
                operands = [node.left, *node.comparators]
                hit = {o.id if isinstance(o, ast.Name) else o.attr if isinstance(o, ast.Attribute) else None
                       for o in operands} & names
                allowed = any(relative.endswith(end) and ast.unparse(node) == text
                              for end, text in FLOOR_COMPARISONS_ALLOWED)
                if hit and not allowed:
                    found.append(f"{relative}:{node.lineno} {ast.unparse(node)}")
    assert not found, found


def test_the_identifier_pattern_is_compiled_only_in_schema():
    """``ID_PATTERN``'s source is compiled only in ``schema.py``, for path segments as for everything else.

    ``re`` caches compiled patterns, so an identity check cannot tell a second
    compile apart; hence the sweep over the source.
    """
    import ast
    import pathlib

    package = pathlib.Path(__file__).resolve().parents[2] / "riseup"
    own = (package / "preprocessing" / "schema.py").resolve()
    seconds = []
    for path in sorted(package.rglob("*.py")):
        if path.resolve() == own:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "compile" and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == schema.ID_PATTERN.pattern):
                seconds.append(f"{path.relative_to(package.parent)}:{node.lineno}")
    assert not seconds, seconds


# --- participants: timestamp is optional ------------------------------------


def test_participants_without_a_timestamp_conforms():
    # participant_id + session_id, no timestamp. A cohort
    # carrying only fixed demographics has no honest value to put there.
    df = _participants(n=1).drop(columns=["timestamp"])
    schema.assert_canonical_participants(df)


def test_participants_key_is_only_participant_id_when_nothing_else_is_supplied():
    df = _participants(n=1).drop(columns=["timestamp"])
    assert schema.participants_key(df) == ["participant_id"]


def test_participants_key_extends_with_whatever_the_study_supplied():
    df = _participants()
    assert schema.participants_key(df) == ["participant_id", "timestamp"]
    df["session_id"] = pd.array(["ses-001"] * len(df), dtype="string")
    assert schema.participants_key(df) == ["participant_id", "session_id", "timestamp"]


def test_participants_without_a_timestamp_still_rejects_a_duplicate_participant():
    df = _participants(n=2).drop(columns=["timestamp"])
    with pytest.raises(schema.SchemaError, match="must be unique"):
        schema.assert_canonical_participants(df)


def test_session_id_disambiguates_two_rows_of_one_participant():
    # One row per deployment, no timestamp -- legal, because session_id
    # extends the key rather than replacing part of it.
    df = _participants(n=2).drop(columns=["timestamp"])
    df["session_id"] = pd.array(["ses-001", "ses-002"], dtype="string")
    schema.assert_canonical_participants(df)


def test_participants_with_two_timestamped_rows_inside_one_session_conforms():
    # The case a two-separate-keys check would wrongly reject.
    df = _participants(n=2)
    df["session_id"] = pd.array(["ses-001"] * 2, dtype="string")
    schema.assert_canonical_participants(df)


def test_a_supplied_timestamp_is_still_dtype_checked():
    # Optional means "not required", not "unchecked" -- the dtype loop
    # iterates DTYPES so an optional column present-and-wrong still fails.
    df = _participants()
    df["timestamp"] = df["timestamp"].astype("int64")
    with pytest.raises(schema.SchemaError, match="wrong dtype"):
        schema.assert_canonical_participants(df)


def test_a_supplied_session_id_is_still_dtype_checked():
    df = _participants()
    df["session_id"] = ["ses-001"] * len(df)  # object, not string
    with pytest.raises(schema.SchemaError, match="wrong dtype"):
        schema.assert_canonical_participants(df)


# --- the words of a message -------------------------------------------------


def _refusal(gate, frame) -> str:
    with pytest.raises(schema.SchemaError) as caught:
        gate(frame)
    return str(caught.value)


def test_names_are_listed_with_commas_and_values_quoted():
    """``listed`` and ``named_key``: the one way a message names several things, and a key."""
    assert schema.listed(["participant_id", "date"]) == "participant_id, date"
    assert schema.listed(("NA", "a, b"), quote=True) == "'NA', 'a, b'"
    assert schema.listed([30, 60]) == "30, 60"
    assert schema.listed([]) == "none"
    assert schema.named_key(["participant_id"]) == "participant_id"
    assert schema.named_key(("participant_id", "night_date")) == "(participant_id, night_date)"


@pytest.mark.parametrize("gate,build,required", _GATES)
def test_a_missing_column_is_named_in_words_not_as_a_python_list(gate, build, required):
    table = gate.__name__.removeprefix("assert_canonical_")
    message = _refusal(gate, build().drop(columns=[required]))
    assert message.startswith(f"{table}: missing required column(s) {required}. Required: ")
    assert "[" not in message and "'" not in message


def test_the_epochs_gate_names_its_missing_column_and_what_the_table_holds():
    message = _refusal(schema.assert_canonical_epochs, _epochs()[["participant_id", "timestamp"]])
    assert message.startswith("epochs: missing required column(s) session_id, epoch_length_s, enmo, ")
    assert ". Required: participant_id, session_id, timestamp, epoch_length_s, " in message
    assert message.endswith(". Got: participant_id, timestamp")


def test_a_key_of_one_column_is_its_name_and_of_several_is_bracketed():
    """As the pages write a key; the pandas call after it stays code, which the reader may run."""
    people = _participants(n=2).drop(columns=["timestamp"])
    message = _refusal(schema.assert_canonical_participants, people)
    assert message.startswith("participants: key participant_id must be unique, found 1 duplicate row(s). ")
    assert message.endswith("inspect the frame with .duplicated(subset=['participant_id'], keep=False).")
    days = _daily(n=2)
    message = _refusal(schema.assert_canonical_daily, pd.concat([days, days.iloc[[0]]], ignore_index=True))
    assert message.startswith("daily: key (participant_id, date) must be unique, found 1 duplicate row(s). ")
    assert "[" not in message.split("inspect the frame")[0]


def test_the_label_span_refusals_name_their_columns_in_words():
    people = _participants(n=1)
    half = people.assign(label_start=pd.Series([pd.NaT], dtype="datetime64[ns]"))
    assert _refusal(schema.assert_canonical_participants, half).startswith(
        "participants: label span half-declared -- found label_start, missing label_end. ")
    span = half.assign(label_end=pd.Series([pd.NaT], dtype="datetime64[ns]"))
    assert _refusal(schema.assert_canonical_participants, span).startswith(
        "participants: the span (label_start, label_end) supplied without 'label_state'. ")
    state = people.assign(label_state=pd.array(["low"], dtype="string"))
    assert _refusal(schema.assert_canonical_participants, state).startswith(
        "participants: 'label_state' supplied with neither the span (label_start, label_end) nor 'session_id', ")


def test_the_epoch_lengths_a_table_holds_are_named_in_words():
    mixed = _epochs(n=2)
    mixed.loc[mixed.index[1], "epoch_length_s"] = 3600
    mixed["timestamp"] = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"])
    assert _refusal(schema.assert_canonical_epochs, mixed).startswith(
        "epochs: exactly one epoch_length_s per table; got 60, 3600. ")
    message = _refusal(schema.assert_canonical_epochs, _epochs(epoch_length_s=7))
    assert message.startswith("epochs: epoch_length_s=7 is not one of 1, 5, 10, 15, 30, 60, ")
    assert "(" not in message
