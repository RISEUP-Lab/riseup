"""Unit tests for riseup.preprocessing.io.canonical -- the canonical table store.

Everything except the real-ICL tests runs against a tmp_path store, so this
file runs in CI without data/ICL/.
"""

import json

import numpy as np

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests._requires import needs_aou


# --- fixtures ---------------------------------------------------------------


def _store(tmp_path, fmt="parquet"):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": fmt}), encoding="utf-8", newline="\n"
    )
    return tmp_path


def _label(pid):
    """``1`` -> ``"sub-001"``.

    The tests below index participants by rank; the store keys them by the
    study's own string identifier. Formatting here keeps both readable.
    """
    return pid if isinstance(pid, str) else f"sub-{pid:03d}"


def _epochs(n=5, pid=1, length=60, session="ses-001"):
    return pd.DataFrame(
        {
            "participant_id": [_label(pid)] * n,
            "session_id": [session] * n,
            "timestamp": pd.date_range("2026-01-01", periods=n, freq=f"{length}s"),
            "epoch_length_s": [length] * n,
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


def _intervals(n=2, pid=1, session="ses-001"):
    return pd.DataFrame(
        {
            "participant_id": [_label(pid)] * n,
            "session_id": [session] * n,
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
            # Nocturnal PRV: null here, as it is for every source without a raw
            # PPG waveform. sensors/bvp/ has its own fixtures for the populated
            # case; this one only has to be conformant.
            "prv_rmssd_mean": [float("nan")] * n,
            "prv_rmssd_sd": [float("nan")] * n,
            "prv_sdnn_mean": [float("nan")] * n,
            "prv_sdnn_sd": [float("nan")] * n,
            "prv_n_windows_valid": [pd.NA] * n,
            "prv_n_windows_total": [pd.NA] * n,
            "prv_window_length_s": [pd.NA] * n,
        }
    ).astype(schema.SLEEP_EPISODE_DTYPES)


def _daily(n=3, pid=1, session="ses-001"):
    return pd.DataFrame(
        {
            "participant_id": [_label(pid)] * n,
            "session_id": [session] * n,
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


def _all_tables(pid=1):
    # participants is deliberately absent: it is supplied by the dataset owner
    # and owned by tables/participants.py, not written by this store.
    return {
        "epochs": _epochs(pid=pid),
        "intervals": _intervals(pid=pid),
        "daily": _daily(pid=pid),
    }


# --- round-trip -------------------------------------------------------------


@pytest.mark.parametrize("table", canonical.COMPUTED_TABLES)
def test_parquet_round_trips_exactly(tmp_path, table):
    root = _store(tmp_path)
    original = _all_tables()[table]
    canonical.write_canonical_tables({table: original}, root)
    back = canonical.read_canonical_tables(root, tables=[table])[table]
    pd.testing.assert_frame_equal(back, original)


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
@pytest.mark.parametrize("table", canonical.COMPUTED_TABLES)
def test_text_formats_round_trip_after_normalisation(tmp_path, fmt, table):
    # csv/tsv carry no type information; the store reapplies the declared
    # dtypes and restores meaningful empty strings on read.
    root = _store(tmp_path, fmt)
    original = _all_tables()[table]
    canonical.write_canonical_tables({table: original}, root)
    back = canonical.read_canonical_tables(root, tables=[table])[table]
    pd.testing.assert_frame_equal(back, original)


def test_every_table_in_one_call(tmp_path):
    root = _store(tmp_path)
    tables = _all_tables()
    canonical.write_canonical_tables(tables, root)
    back = canonical.read_canonical_tables(root)
    assert set(back) == set(canonical.CANONICAL_TABLES)
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(back[name], frame)


# --- layout -----------------------------------------------------------------


def test_layout_matches_the_spec(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(_all_tables(), root)
    assert (root / "wearables" / "epochs" / "epoch_60s.parquet").is_file()
    assert (root / "wearables" / "intervals.parquet").is_file()
    assert (root / "wearables" / "daily.parquet").is_file()


def test_the_store_refuses_a_participants_frame(tmp_path):
    # participants is supplied by the dataset owner, not produced here, so
    # handing one to the store is an error rather than a silent write --
    # tables/participants.py owns that file.
    root = _store(tmp_path)
    with pytest.raises(ValueError, match="unknown canonical table"):
        canonical.write_canonical_tables({"participants": _epochs()}, root)
    assert not (root / "participants.parquet").exists()


def test_resolution_is_in_the_filename_so_tables_cannot_mix(tmp_path):
    # "Never mix resolutions inside one epochs table",
    # made structural: two resolutions cannot land in the same file.
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(length=60)}, root)
    canonical.write_canonical_tables({"epochs": _epochs(length=3600)}, root)
    epoch_dir = root / "wearables" / "epochs"
    assert (epoch_dir / "epoch_60s.parquet").is_file()
    assert (epoch_dir / "epoch_3600s.parquet").is_file()
    assert canonical.available_epoch_lengths(root) == [60, 3600]


def test_reading_epochs_is_unambiguous_when_several_resolutions_exist(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(length=60)}, root)
    canonical.write_canonical_tables({"epochs": _epochs(length=3600)}, root)
    with pytest.raises(ValueError, match="pass epoch_length_s"):
        canonical.read_canonical_tables(root, tables=["epochs"])
    chosen = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=3600
    )["epochs"]
    assert (chosen["epoch_length_s"] == 3600).all()


def test_single_resolution_needs_no_epoch_length(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(length=60)}, root)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    assert (back["epoch_length_s"] == 60).all()


def test_available_epoch_lengths_empty_for_a_store_without_epochs(tmp_path):
    root = _store(tmp_path)
    assert canonical.available_epoch_lengths(root) == []


def _two_resolution_store(tmp_path):
    """A store holding epochs (and their coverage) at 60 s and 3600 s, with intervals and daily."""
    root = _store(tmp_path)
    canonical.write_canonical_tables(_all_tables(), root)
    canonical.write_canonical_tables({"epochs": _epochs(length=3600)}, root)
    return root


@pytest.mark.parametrize("length", [300, 7])
def test_an_epoch_length_the_store_lacks_is_refused_naming_those_it_holds(tmp_path, length):
    # A slip (300 for 3600, or a length no store can hold) used to return daily and intervals alone, and
    # surfaced later as a KeyError on "epochs".
    root = _two_resolution_store(tmp_path)
    with pytest.raises(ValueError, match=rf"holds epoch lengths \[60, 3600\], not {length}; pass epoch_length_s="):
        canonical.read_canonical_tables(root, epoch_length_s=length)


def test_a_named_epoch_table_at_an_absent_length_keeps_its_file_not_found(tmp_path):
    root = _two_resolution_store(tmp_path)
    with pytest.raises(FileNotFoundError, match="epoch_300s"):
        canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=300)


def test_a_table_with_no_epoch_length_is_read_whatever_epoch_length_s_says(tmp_path):
    root = _two_resolution_store(tmp_path)
    assert sorted(canonical.read_canonical_tables(root, tables=["daily"], epoch_length_s=300)) == ["daily"]


def test_a_store_without_epochs_returns_without_them_whatever_epoch_length_s_says(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"intervals": _intervals(), "daily": _daily()}, root)
    assert sorted(canonical.read_canonical_tables(root, epoch_length_s=60)) == ["daily", "intervals"]
    assert canonical.read_canonical_tables(root, tables=["epochs"]) == {}
    # Named, at a length, the table is looked for and not found.
    with pytest.raises(FileNotFoundError, match="epoch_60s"):
        canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)


def test_a_missing_coverage_beside_its_epochs_is_skipped_in_silence_and_lists_nothing(tmp_path, monkeypatch):
    # The epochs were found, so there is nothing to refuse: listing the resolutions (recursive on an object store)
    # would be a cost for no outcome.
    root = _two_resolution_store(tmp_path)
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    calls = []
    listing = canonical.available_epoch_lengths
    monkeypatch.setattr(canonical, "available_epoch_lengths", lambda *a, **k: calls.append(1) or listing(*a, **k))
    assert sorted(canonical.read_canonical_tables(root, epoch_length_s=60)) == ["daily", "epochs", "intervals"]
    assert calls == []


def test_a_read_that_finds_its_tables_lists_no_resolutions(tmp_path, monkeypatch):
    # The listing is made only where a table is absent, so a read of a bucket costs no extra listing.
    root = _two_resolution_store(tmp_path)

    def listed(*args, **kwargs):
        raise AssertionError("a read that found its tables listed the resolutions")

    monkeypatch.setattr(canonical, "available_epoch_lengths", listed)
    assert sorted(canonical.read_canonical_tables(root, epoch_length_s=60)) == ["coverage", "daily", "epochs",
                                                                                "intervals"]


def test_participant_ids_given_as_one_string_is_refused_asking_for_a_list(tmp_path):
    root = _two_resolution_store(tmp_path)
    with pytest.raises(TypeError, match=r"pass a list, such as \['sub-001'\]"):
        canonical.read_canonical_tables(root, epoch_length_s=60, participant_ids="sub-001")
    # NumPy's text is text too, and is printed as the plain id.
    with pytest.raises(TypeError, match=r"got the text 'sub-001': pass a list, such as \['sub-001'\]$"):
        canonical.read_canonical_tables(root, epoch_length_s=60, participant_ids=np.str_("sub-001"))
    # A tuple is a list of ids too, as it was before.
    read = canonical.read_canonical_tables(root, epoch_length_s=60, participant_ids=("sub-001",))
    assert set(read["epochs"]["participant_id"]) == {"sub-001"}


@pytest.mark.parametrize("argument, given, of", [("tables", "epochs", "table names"),
                                                 ("columns", "timestamp", "column names")])
def test_one_table_or_column_given_as_text_is_refused_asking_for_a_list(tmp_path, argument, given, of):
    """Read as its letters, ``tables="epochs"`` was an unknown table ``e``, ``h``, ... with no word of the cause."""
    root = _two_resolution_store(tmp_path)
    with pytest.raises(TypeError) as refused:
        canonical.read_canonical_tables(root, epoch_length_s=60, **{argument: given})
    assert str(refused.value) == (f"{argument} must be a list of {of}, got the text {given!r}: "
                                  f"pass a list, such as [{given!r}]")


# --- sharding ---------------------------------------------------------------


def _multi_person_epochs(n_persons=5, rows=3):
    return pd.concat(
        [_epochs(n=rows, pid=p) for p in range(1, n_persons + 1)], ignore_index=True
    )


def test_sharded_write_creates_shards_and_an_index(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(5)}, root, persons_per_shard=2
    )
    directory = root / "wearables" / "epochs" / "epoch_60s"
    assert directory.is_dir()
    shards = sorted(p.name for p in directory.glob("shard_*.parquet"))
    assert shards == ["shard_00000.parquet", "shard_00001.parquet", "shard_00002.parquet"]
    index = pd.read_parquet(directory / "index.parquet")
    assert set(index.columns) == {"participant_id", "shard_idx"}
    assert len(index) == 5


def test_a_participant_is_never_split_across_shards(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(5)}, root, persons_per_shard=2
    )
    directory = root / "wearables" / "epochs" / "epoch_60s"
    seen = {}
    for shard in directory.glob("shard_*.parquet"):
        for pid in pd.read_parquet(shard)["participant_id"].unique():
            seen.setdefault(str(pid), set()).add(shard.name)
    assert all(len(shards) == 1 for shards in seen.values()), seen


def test_sharded_round_trips_to_the_same_data(tmp_path):
    root = _store(tmp_path)
    original = _multi_person_epochs(5)
    canonical.write_canonical_tables({"epochs": original}, root, persons_per_shard=2)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    pd.testing.assert_frame_equal(
        back.sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
        original.sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
    )


def test_reading_a_cohort_subset_opens_only_the_shards_holding_it(tmp_path):
    # The point of sharding. Verified behaviourally: delete a shard that the
    # requested participants do not live in, and the read must still succeed.
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(6)}, root, persons_per_shard=2
    )
    directory = root / "wearables" / "epochs" / "epoch_60s"
    index = pd.read_parquet(directory / "index.parquet")
    wanted = [_label(1), _label(2)]
    unneeded = sorted(
        set(index["shard_idx"]) - set(index.loc[index["participant_id"].isin(wanted), "shard_idx"])
    )
    assert unneeded, "expected at least one shard not holding persons 1-2"
    for idx in unneeded:
        (directory / f"shard_{idx:05d}.parquet").unlink()

    back = canonical.read_canonical_tables(
        root, tables=["epochs"], participant_ids=wanted
    )["epochs"]
    assert sorted(back["participant_id"].unique()) == wanted


def test_person_filter_works_on_a_single_file_store(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _multi_person_epochs(4)}, root)
    back = canonical.read_canonical_tables(
        root, tables=["epochs"], participant_ids=[_label(2), _label(3)]
    )["epochs"]
    assert sorted(back["participant_id"].unique()) == [_label(2), _label(3)]


@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
def test_a_sharded_store_round_trips_in_every_declared_format(tmp_path, fmt):
    """The index is not a canonical table, and reading it as one raised.

    Regression for a half-applied fix: ``_read_sharded`` passed
    its ``table`` name when reading ``index.<fmt>``, so ``read_csv`` was asked
    to parse a ``timestamp`` the two-column index does not carry. A sharded
    ``csv``/``tsv`` store could not be read back **at all** -- one shard was
    enough. Parametrised over the three formats ``SUPPORTED_FORMATS`` promises,
    because the parquet branch returns before the date vocabulary is consulted
    and so could never have caught this.
    """
    root = _store(tmp_path, fmt=fmt)
    original = _multi_person_epochs(5)
    canonical.write_canonical_tables({"epochs": original}, root, persons_per_shard=2)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    pd.testing.assert_frame_equal(
        back.sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
        original.sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
    )


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_sharded_store_still_opens_only_the_shards_it_needs(tmp_path, fmt):
    """The index-driven shard filter, on the branch that used to raise.

    Same behavioural check as the parquet test above: a shard the requested
    participants do not live in is deleted, and the read must still succeed --
    which it can only do by having actually read the index.
    """
    root = _store(tmp_path, fmt=fmt)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(6)}, root, persons_per_shard=2
    )
    directory = root / "wearables" / "epochs" / "epoch_60s"
    index = pd.read_csv(directory / f"index.{fmt}", sep="," if fmt == "csv" else "\t")
    wanted = [_label(1), _label(2)]
    unneeded = sorted(
        set(index["shard_idx"]) - set(index.loc[index["participant_id"].isin(wanted), "shard_idx"])
    )
    assert unneeded, "expected at least one shard not holding persons 1-2"
    for idx in unneeded:
        (directory / f"shard_{idx:05d}.{fmt}").unlink()

    back = canonical.read_canonical_tables(
        root, tables=["epochs"], participant_ids=wanted
    )["epochs"]
    assert sorted(back["participant_id"].unique()) == wanted


@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
def test_a_subset_read_equals_the_whole_read_filtered(tmp_path, fmt):
    """Filtering each shard before the join changes no row and no order.

    The ids look like numbers, so a text store parses them as integers: the
    per-shard filter has to cast them as ``_normalise`` does, or it keeps nobody.
    """
    root = _store(tmp_path, fmt=fmt)
    epochs = pd.concat([_epochs(n=3, pid=str(1000 + p)) for p in range(1, 7)], ignore_index=True)
    canonical.write_canonical_tables({"epochs": epochs}, root, persons_per_shard=2)
    wanted = ["1002", "1003", "1005"]

    whole = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    subset = canonical.read_canonical_tables(
        root, tables=["epochs"], participant_ids=wanted
    )["epochs"]

    expected = whole[whole["participant_id"].isin(wanted)].reset_index(drop=True)
    pd.testing.assert_frame_equal(subset, expected)
    assert sorted(subset["participant_id"].unique()) == wanted


@pytest.mark.parametrize("columns", [None, ["timestamp", "enmo"]], ids=["every-column", "projection"])
@pytest.mark.parametrize(
    "wanted",
    [["1002", "1005", "1099"], ["1099"], [], [str(1000 + p) for p in range(1, 7)]],
    ids=["some-and-one-absent", "only-absent", "nobody", "everyone"],
)
@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
def test_a_single_file_subset_read_equals_the_whole_read_filtered(tmp_path, fmt, wanted, columns):
    """A single parquet file is filtered as it is read, and no row, order or dtype moves.

    The expected frame is the read as it was before the filter reached the file:
    the whole table, normalised, then filtered. The rows are interleaved across
    participants and, in parquet, spread over several row groups, so every
    participant's rows sit in more than one of them. An empty list cannot be
    built into an Arrow filter (``ArrowTypeError``), so it takes the whole-read
    fallback; a text file is always read whole.
    """
    import pyarrow.parquet as pq

    root = _store(tmp_path, fmt=fmt)
    persons, rows = 6, 4
    epochs = pd.concat(
        [_epochs(n=rows, pid=str(1000 + p)) for p in range(1, persons + 1)], ignore_index=True
    )
    canonical.write_canonical_tables({"epochs": epochs}, root)
    if fmt == "parquet":
        path = root / "wearables" / "epochs" / "epoch_60s.parquet"
        interleaved = (np.arange(persons)[None, :] * rows + np.arange(rows)[:, None]).ravel()
        pq.write_table(pq.read_table(path).take(interleaved), path, row_group_size=5)
        assert pq.ParquetFile(path).metadata.num_row_groups == 5

    whole = canonical.read_canonical_tables(root, tables=["epochs"], columns=columns)["epochs"]
    subset = canonical.read_canonical_tables(
        root, tables=["epochs"], participant_ids=wanted, columns=columns
    )["epochs"]

    expected = whole[whole["participant_id"].isin(wanted)].reset_index(drop=True)
    pd.testing.assert_frame_equal(subset, expected, check_exact=True, check_index_type=True)
    assert subset.dtypes.equals(expected.dtypes)
    assert type(subset.index) is type(expected.index)


def test_a_single_file_store_is_filtered_before_it_becomes_a_frame(tmp_path, monkeypatch):
    """A batch of a single-file store is read as that batch, never as the cohort."""
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _multi_person_epochs(4)}, root)
    read_parquet = canonical._read_parquet
    frame_lengths = []

    def spy(path, filesystem, columns, filters):
        frame = read_parquet(path, filesystem, columns, filters)
        frame_lengths.append(len(frame))
        return frame

    monkeypatch.setattr(canonical, "_read_parquet", spy)
    back = canonical.read_canonical_tables(root, tables=["epochs"], participant_ids=[_label(2)])

    assert frame_lengths == [3], "only person 2's three rows should ever become a frame"
    assert back["epochs"]["participant_id"].tolist() == [_label(2)] * 3


def test_a_subset_read_joins_only_the_subsets_rows(tmp_path, monkeypatch):
    """Each shard is filtered before the join, so the join never holds the whole table.

    One requested participant per shard, each beside two others: joining whole
    shards first would hold all six.
    """
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(6)}, root, persons_per_shard=3
    )
    wanted = [_label(1), _label(4)]
    joined = []
    concat = pd.concat

    def spy(frames, *args, **kwargs):
        frames = list(frames)
        joined.extend(frames)
        return concat(frames, *args, **kwargs)

    monkeypatch.setattr(canonical.pd, "concat", spy)
    canonical.read_canonical_tables(root, tables=["epochs"], participant_ids=wanted)

    assert len(joined) == 2, "expected one frame per shard"
    assert {str(p) for frame in joined for p in frame["participant_id"]} == set(wanted)


def test_persons_per_shard_must_be_positive(tmp_path):
    root = _store(tmp_path)
    with pytest.raises(ValueError, match="persons_per_shard must be >= 1"):
        canonical.write_canonical_tables({"epochs": _epochs()}, root, persons_per_shard=0)


# --- validation on write ----------------------------------------------------


def test_write_runs_the_conformance_gate(tmp_path):
    root = _store(tmp_path)
    bad = _epochs(n=2)
    bad.loc[bad.index[1], "epoch_length_s"] = 3600  # two resolutions in one table
    with pytest.raises(schema.SchemaError, match="exactly one epoch_length_s"):
        canonical.write_canonical_tables({"epochs": bad}, root)


def test_nothing_is_written_when_any_table_fails_its_gate(tmp_path):
    # Validation runs up front: a store half-written with a bad table is worse
    # than one not written at all.
    root = _store(tmp_path)
    bad_daily = _daily(n=1)
    bad_daily.loc[bad_daily.index[0], "date"] = pd.Timestamp("2026-01-01 13:45")
    with pytest.raises(schema.SchemaError):
        canonical.write_canonical_tables(
            {"epochs": _epochs(), "daily": bad_daily}, root
        )
    assert not (root / "wearables").exists()


def test_validate_false_skips_the_gate(tmp_path):
    root = _store(tmp_path)
    bad = _epochs(n=2)
    # A defect the coverage table does not read: it is still derived from the
    # keys, so only the epochs gate is being skipped.
    bad.loc[bad.index[1], "source"] = ""
    canonical.write_canonical_tables({"epochs": bad}, root, validate=False)
    assert (root / "wearables" / "epochs" / "epoch_60s.parquet").is_file()


def test_read_can_validate_a_store_written_elsewhere(tmp_path):
    root = _store(tmp_path)
    bad = _epochs(n=2)
    # A defect the coverage table does not read: it is still derived from the
    # keys, so only the epochs gate is being skipped.
    bad.loc[bad.index[1], "source"] = ""
    canonical.write_canonical_tables({"epochs": bad}, root, validate=False)
    with pytest.raises(schema.SchemaError):
        canonical.read_canonical_tables(root, tables=["epochs"], validate=True)


# --- guards and errors ------------------------------------------------------


def _files(root):
    """Every file under ``wearables/``, with its bytes."""
    folder = canonical.wearables_dir(root)
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def test_an_existing_table_refuses_the_write_and_is_left_untouched(tmp_path):
    """Kept in place of the one passed without a word, it would look written."""
    root = _store(tmp_path)
    first = _epochs(n=5)
    canonical.write_canonical_tables({"epochs": first}, root)
    with pytest.raises(FileExistsError, match="already holds epochs .*overwrite=True"):
        canonical.write_canonical_tables({"epochs": _epochs(n=2)}, root)  # no overwrite=
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    assert len(back) == 5


def test_every_table_the_folder_holds_is_named_and_none_of_the_others_is_written(tmp_path):
    """The refusal names all of them at once, and comes before a byte is written: the table the
    folder lacks is still lacking after it."""
    root = _store(tmp_path)
    tables = _all_tables()
    canonical.write_canonical_tables({"epochs": tables["epochs"], "daily": tables["daily"]}, root)
    before = _files(root)
    with pytest.raises(FileExistsError) as refused:
        canonical.write_canonical_tables(tables, root)
    message = str(refused.value)
    assert "epochs (" in message and "daily (" in message and "intervals" not in message
    assert _files(root) == before


def test_a_table_the_folder_lacks_and_another_epoch_length_are_added(tmp_path):
    root = _store(tmp_path)
    tables = _all_tables()
    canonical.write_canonical_tables({"epochs": tables["epochs"]}, root)
    before = _files(root)
    canonical.write_canonical_tables({"daily": tables["daily"]}, root)
    canonical.write_canonical_tables({"epochs": _epochs(length=300)}, root)
    after = _files(root)
    assert before.items() <= after.items()
    assert canonical.available_epoch_lengths(root) == [60, 300]
    assert canonical.canonical_table_state(root, "daily") == canonical.STATE_COMPLETE


def test_overwrite_true_replaces(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(n=5)}, root)
    canonical.write_canonical_tables({"epochs": _epochs(n=2)}, root, overwrite=True)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    assert len(back) == 2


def test_unknown_table_name_is_rejected(tmp_path):
    root = _store(tmp_path)
    with pytest.raises(ValueError, match="unknown canonical table"):
        canonical.write_canonical_tables({"widgets": _epochs()}, root)
    with pytest.raises(ValueError, match="unknown canonical table"):
        canonical.read_canonical_tables(root, tables=["widgets"])


def test_missing_dataset_description_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="must declare"):
        canonical.write_canonical_tables({"epochs": _epochs()}, tmp_path)


def test_explicit_tabular_format_bypasses_the_declaration(tmp_path):
    # A brand-new root need not carry a dataset_description.json yet.
    canonical.write_canonical_tables(
        {"epochs": _epochs()}, tmp_path, tabular_format="parquet"
    )
    back = canonical.read_canonical_tables(
        tmp_path, tables=["epochs"], tabular_format="parquet"
    )["epochs"]
    assert len(back) == 5


def test_unsupported_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="tabular_format must be one of"):
        canonical.write_canonical_tables(
            {"epochs": _epochs()}, tmp_path, tabular_format="feather"
        )


def test_empty_epochs_needs_an_explicit_resolution(tmp_path):
    root = _store(tmp_path)
    empty = _epochs().iloc[0:0]
    with pytest.raises(ValueError, match="cannot derive epoch_length_s"):
        canonical.write_canonical_tables({"epochs": empty}, root)
    canonical.write_canonical_tables({"epochs": empty}, root, epoch_length_s=60)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    assert back.empty
    assert list(back.columns) == schema.EPOCH_COLUMNS


@pytest.mark.parametrize("given", [7, 7.9, 0, -60, 7200, True, "60"])
def test_an_epoch_length_the_canonical_tables_do_not_hold_is_refused_before_writing(tmp_path, given):
    """An empty table has no rows for the gate to check, so the length given would otherwise name the file."""
    root = _store(tmp_path)
    with pytest.raises(ValueError, match="epoch_length_s must be a whole number of seconds, one of"):
        canonical.write_canonical_tables({"epochs": _epochs().iloc[0:0]}, root, epoch_length_s=given)
    assert sorted(p.name for p in root.rglob("*")) == ["dataset_description.json"]


def test_a_whole_length_given_as_a_float_names_the_file_as_an_int(tmp_path):
    root = _store(tmp_path)
    written = canonical.write_canonical_tables({"epochs": _epochs().iloc[0:0]}, root, epoch_length_s=60.0)
    assert written["epochs"] == canonical.canonical_path(root, "epochs", epoch_length_s=60)
    assert written["epochs"].name == "epoch_60s.parquet"


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize(("table", "held"), [("daily", "csv"), ("epochs", "tsv")])
def test_a_table_held_in_another_format_is_refused_and_never_deleted(tmp_path, overwrite, table, held):
    """Written beside it, the folder would hold the table twice; overwrite replaces only the format the call writes,
    since the other file may be the user's own."""
    root = _store(tmp_path)
    tables = _all_tables()
    canonical.write_canonical_tables({table: tables[table]}, root, tabular_format=held)
    path = canonical.canonical_path(root, table, tabular_format=held, epoch_length_s=60 if table == "epochs" else None)
    before = sorted(str(p) for p in root.rglob("*"))
    assert str(path) in before
    with pytest.raises(FileExistsError, match=rf"{table} as .*{path.name}.*another format than the 'parquet'") as refused:
        canonical.write_canonical_tables(tables, root, tabular_format="parquet", overwrite=overwrite)
    assert "tabular_format=" in str(refused.value)
    # Refused before anything is written: no other table first, and the held file stays.
    assert sorted(str(p) for p in root.rglob("*")) == before


def test_another_formats_table_at_another_epoch_length_is_another_table(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(length=30)}, root, tabular_format="csv")
    written = canonical.write_canonical_tables({"epochs": _epochs()}, root, tabular_format="parquet")
    assert written["epochs"] == canonical.canonical_path(root, "epochs", epoch_length_s=60)
    assert canonical.canonical_path(root, "epochs", tabular_format="csv", epoch_length_s=30).exists()


def test_requesting_an_absent_table_explicitly_raises(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs()}, root)
    with pytest.raises(FileNotFoundError, match="neither"):
        canonical.read_canonical_tables(root, tables=["daily"])


def test_reading_a_partial_store_returns_only_what_is_there(tmp_path):
    # No `tables=` means "whatever the store holds" -- absent tables are
    # simply not returned, rather than erroring.
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs()}, root)
    back = canonical.read_canonical_tables(root)
    # Coverage is written with every epochs frame (DERIVED_TABLES).
    assert set(back) == {"epochs", "coverage"}


# --- against real pipeline output -------------------------------------------


def test_real_icl_epochs_round_trip_through_the_store(tmp_path, icl_store):
    original = canonical.read_canonical_tables(
        icl_store, tables=["epochs"], epoch_length_s=60
    )["epochs"]
    root = _store(tmp_path)
    canonical.write_canonical_tables({"epochs": original}, root)
    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    pd.testing.assert_frame_equal(back, original)


# --- paths the store owns but does not gate ---------------------------------
#
# QC and features live at paths this module builds, so the layout cannot drift
# between one script and the next -- but neither is a canonical table, and the
# tests below pin exactly that asymmetry.


def test_qc_lives_inside_the_store_keyed_by_participant_id(tmp_path):
    assert canonical.qc_dir(tmp_path) == tmp_path / "wearables" / "qc"
    assert (
        canonical.qc_path(tmp_path, "sub-003")
        == tmp_path / "wearables" / "qc" / "sub-003_qc_summary.json"
    )


def test_qc_path_accepts_an_identifier_that_is_not_already_a_str(tmp_path):
    # A numpy/pandas scalar off a `string` column must not end up in the
    # filename as "np.str_('sub-003')".
    assert canonical.qc_path(tmp_path, np.str_("sub-003")).name == "sub-003_qc_summary.json"


@pytest.mark.parametrize("bad", ["a/b", "../escape", "has space", ""])
def test_qc_path_refuses_an_identifier_that_is_not_path_safe(tmp_path, bad):
    # This function is the one place a participant identifier becomes a path
    # segment. An id containing "/" would write outside wearables/qc/.
    with pytest.raises(ValueError, match="path segment"):
        canonical.qc_path(tmp_path, bad)


def test_qc_path_does_not_echo_the_identifier_it_refused(tmp_path):
    with pytest.raises(ValueError) as exc:
        canonical.qc_path(tmp_path, "secret/patient")
    assert "secret" not in str(exc.value)


def test_the_shard_index_keys_on_a_string(tmp_path):
    # Not int64: a store written with a string key and read back expecting an
    # int silently matches nothing.
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(3)}, root, persons_per_shard=2
    )
    index = pd.read_parquet(
        root / "wearables" / "epochs" / "epoch_60s" / "index.parquet"
    )
    assert str(index["participant_id"].dtype) == "string"
    assert sorted(index["participant_id"]) == ["sub-001", "sub-002", "sub-003"]


def test_features_live_outside_the_store(tmp_path):
    # Analysis products, many per dataset -- one set per window configuration.
    # Putting them under wearables/ would imply they share its lifetime.
    assert canonical.features_dir(tmp_path) == tmp_path / "features"
    assert canonical.wearables_dir(tmp_path) not in canonical.features_dir(tmp_path).parents


def test_qc_is_not_a_canonical_table(tmp_path):
    # Its content is dataset-specific by design -- an accelerometer run reports
    # a calibration status a vendor run has no equivalent of -- so it has no
    # schema and no gate, and the store must refuse it as a table.
    assert "qc" not in canonical.CANONICAL_TABLES
    with pytest.raises(ValueError, match="table must be one of"):
        canonical.table_stem("qc")
    _store(tmp_path)
    with pytest.raises(ValueError, match="unknown canonical table"):
        canonical.write_canonical_tables({"qc": _epochs(4)}, tmp_path)


def test_reading_a_store_ignores_the_qc_directory(tmp_path):
    # qc/ sits inside wearables/, so a reader that globbed the directory rather
    # than naming its tables would trip over it.
    _store(tmp_path)
    canonical.write_canonical_tables({"epochs": _epochs(4)}, tmp_path)
    canonical.qc_dir(tmp_path).mkdir(parents=True, exist_ok=True)
    (canonical.qc_path(tmp_path, 1)).write_text("{}", encoding="utf-8", newline="\n")

    tables = canonical.read_canonical_tables(tmp_path)
    assert set(tables) == {"epochs", "coverage"}
    assert canonical.available_epoch_lengths(tmp_path) == [60]


# --- the shard-filename parser -----------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("shard_00000.parquet", 0),
        ("shard_00007.parquet", 7),
        ("shard_12345.parquet", 12345),
        ("index.parquet", None),          # the index is not a shard
        ("_COMPLETE", None),              # nor is the marker
        (".shard_00000.parquet.tmp", None),  # nor a killed run's temp file
        ("shard_notes.parquet", None),    # nor a name that merely looks like one
        ("shard_00000.csv", None),        # nor another format's shard
    ],
)
def test_shard_idx_of_name_reads_back_what_shard_stem_wrote(name, expected):
    assert canonical.shard_idx_of_name(name, "parquet") == expected


def test_a_non_shard_file_does_not_crash_a_sharded_read(tmp_path):
    # `_read_sharded` parsed the index out of a filename WITHOUT the try/except
    # its sibling `_present_shards` had, so a directory holding anything matching
    # `shard_*.parquet` but not `shard_<int>` raised ValueError mid-read. Both go
    # through `shard_idx_of_name` now.
    root = _store(tmp_path)
    canonical.write_canonical_tables(
        {"epochs": _multi_person_epochs(5)}, root, persons_per_shard=2
    )
    directory = root / "wearables" / "epochs" / "epoch_60s"
    (directory / "shard_notes.parquet").write_bytes(b"not parquet at all")

    epochs = canonical.read_canonical_tables(root)["epochs"]
    assert epochs["participant_id"].nunique() == 5


# --- DeploymentRegime --------------------------------------------------------


def test_an_undeclared_regime_reads_as_none(tmp_path):
    # A root written before the field existed must keep working. The field only
    # ever closes doors -- it never changes what a conformant call produces --
    # so "undeclared" costs a caller nothing except the guard.
    assert canonical.dataset_deployment_regime(_store(tmp_path)) is None


def test_a_root_with_no_description_reads_as_none(tmp_path):
    assert canonical.dataset_deployment_regime(tmp_path) is None


@pytest.mark.parametrize("regime", canonical.DEPLOYMENT_REGIMES)
def test_a_declared_regime_reads_back(tmp_path, regime):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet", "DeploymentRegime": regime}), encoding="utf-8", newline="\n"
    )
    assert canonical.dataset_deployment_regime(tmp_path) == regime


def test_an_unrecognised_regime_raises_rather_than_reading_as_undeclared(tmp_path):
    # Absence is a legitimate state; a wrong answer is not. A typo'd "episodal"
    # coming back as None would silently restore the permissiveness the
    # declaration was written to remove.
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet", "DeploymentRegime": "episodal"}), encoding="utf-8", newline="\n"
    )
    with pytest.raises(ValueError, match="DeploymentRegime must be one of"):
        canonical.dataset_deployment_regime(tmp_path)


# --- the disclosure floor as the root's declaration -----------------------------


def _describe(root, **fields):
    import json as _json

    (root / "dataset_description.json").write_text(_json.dumps({"TabularFileFormat": "parquet", **fields}), encoding="utf-8", newline="\n")
    return root


def test_the_declared_disclosure_floor_is_read(tmp_path):
    from riseup.preprocessing.io import canonical as store

    assert store.dataset_disclosure_floor(tmp_path) is None  # no file
    assert store.dataset_disclosure_floor(_describe(tmp_path)) is None  # no key
    assert store.dataset_disclosure_floor(_describe(tmp_path, DisclosureFloor=20)) == 20
    assert store.dataset_disclosure_floor(_describe(tmp_path, DisclosureFloor=5)) == 5


@pytest.mark.parametrize("value", [0, -1, "20", 20.5, True, [20]])
def test_a_malformed_disclosure_floor_is_refused_not_read_as_undeclared(tmp_path, value):
    from riseup.preprocessing.io import canonical as store

    with pytest.raises(ValueError, match="positive integer"):
        store.dataset_disclosure_floor(_describe(tmp_path, DisclosureFloor=value))


def test_the_store_floors_nothing():
    """No console or refusal floor is left to key on a root.

    A root's declaration is read (:func:`dataset_disclosure_floor`), by the W&B sink and an export
    step only (``wandb_sink.floor_for_root``).
    """
    from riseup.preprocessing.io import canonical as store

    assert not hasattr(store, "console_floor") and not hasattr(store, "refusal_floor")


def test_format_count_with_no_floor_is_exact():
    from riseup.preprocessing import schema as contract

    assert contract.format_count(5, floor=None) == "5"
    assert contract.format_count(1234, floor=None) == "1,234"
    assert contract.format_count(5) == "≤20"


@needs_aou
def test_aou_declares_its_floor():
    from riseup.preprocessing import schema as contract
    from riseup.preprocessing.datasets.aou import synthetic

    assert synthetic.DATASET_DESCRIPTION["DisclosureFloor"] == contract.DISCLOSURE_FLOOR


def test_the_resolution_listing_reads_back_the_name_the_writer_composes(tmp_path, monkeypatch):
    """The listing parses names by ``_RESOLUTION_PREFIX``, as the writer
    composes them, never by a hand-spelled ``epoch_``."""
    monkeypatch.setitem(canonical._RESOLUTION_PREFIX, "epochs", "epochs")
    directory = canonical.table_dir(tmp_path, "epochs")
    directory.mkdir(parents=True)
    (directory / f"{canonical.table_stem('epochs', epoch_length_s=60)}.parquet").write_bytes(b"")
    assert canonical.available_epoch_lengths(tmp_path, tabular_format="parquet") == [60]


@pytest.mark.parametrize("table", canonical.PER_RESOLUTION_TABLES)
def test_epoch_length_of_name_inverts_table_stem(table):
    assert canonical.epoch_length_of_name(canonical.table_stem(table, epoch_length_s=3600), table) == 3600
    assert canonical.epoch_length_of_name("index", table) is None


# --- columns_without_values: which columns of a table hold no value, measured -------------------------------------


def _write_intervals_like(directory, files, *, fmt="parquet", statistics=True):
    """A root whose ``intervals`` table is ``files`` (one frame: a single file; several: a shard directory)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    wearables = directory / "wearables"
    wearables.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "TabularFileFormat": fmt}), encoding="utf-8", newline="\n")
    if fmt != "parquet":
        (frame,) = files
        frame.to_csv(wearables / f"intervals.{fmt}", sep=canonical.SEPARATORS[fmt], index=False, na_rep="n/a",
                     lineterminator="\n")
        return directory
    paths_written = []
    if len(files) == 1:
        paths_written.append(wearables / "intervals.parquet")
    else:
        (wearables / "intervals").mkdir()
        paths_written += [wearables / "intervals" / f"shard_{i:05d}.parquet" for i in range(len(files))]
    for path, frame in zip(paths_written, files):
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, write_statistics=statistics)
    return directory, paths_written


def _nights(prv, tst=(400.0, 410.0)):
    return pd.DataFrame({"participant_id": pd.array(["a", "b"], dtype="string"), "TST": list(tst),
                         "prv_rmssd_mean": pd.array(list(prv), dtype="float64")})


def test_columns_without_values_reads_parquet_footers_and_every_shard(tmp_path, monkeypatch):
    """A column null in every row group of every file is without values; a value in one shard makes it not; a column
    no file carries holds no value; and where the footers tell, no column is read."""
    root, files = _write_intervals_like(tmp_path / "one", [_nights([None, None])])
    monkeypatch.setattr(canonical, "table_files", lambda *a, **k: files)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("a column was read where the footer tells"))
    asked = ["TST", "prv_rmssd_mean", "absent"]
    assert canonical.columns_without_values(root, "intervals", asked, read_unrecorded=True) == [
        "prv_rmssd_mean", "absent"]
    root, files = _write_intervals_like(tmp_path / "two", [_nights([None, None]), _nights([None, 31.0])])
    assert canonical.columns_without_values(root, "intervals", asked) == ["absent"]
    root, files = _write_intervals_like(tmp_path / "three", [_nights([None, None]), _nights([None, None])])
    assert canonical.columns_without_values(root, "intervals", asked) == ["prv_rmssd_mean", "absent"]


def test_columns_without_values_reads_the_column_only_where_no_footer_tells_and_never_remotely(tmp_path, monkeypatch):
    """Without row-group statistics: nothing is said unless asked to read (``read_unrecorded``), then the columns are
    read on a local root; through a filesystem (a bucket) nothing is read and nothing said."""
    import pyarrow.fs as pafs

    root, files = _write_intervals_like(tmp_path / "bare", [_nights([None, None])], statistics=False)
    monkeypatch.setattr(canonical, "table_files", lambda *a, **k: files)
    asked = ["TST", "prv_rmssd_mean"]
    assert canonical.columns_without_values(root, "intervals", asked) == []
    assert canonical.columns_without_values(root, "intervals", asked, read_unrecorded=True) == ["prv_rmssd_mean"]
    assert canonical.columns_without_values(root, "intervals", asked, read_unrecorded=True,
                                            filesystem=pafs.LocalFileSystem()) == []


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_columns_without_values_reads_a_local_text_table_only_when_asked(tmp_path, monkeypatch, fmt):
    root = _write_intervals_like(tmp_path / fmt, [_nights([None, None])], fmt=fmt)
    monkeypatch.setattr(canonical, "table_files", lambda *a, **k: [root / "wearables" / f"intervals.{fmt}"])
    asked = ["TST", "prv_rmssd_mean"]
    assert canonical.columns_without_values(root, "intervals", asked) == []
    assert canonical.columns_without_values(root, "intervals", asked, read_unrecorded=True) == ["prv_rmssd_mean"]


def test_columns_without_values_says_nothing_of_an_absent_table(tmp_path):
    (tmp_path / "wearables").mkdir()
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "t", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    assert canonical.columns_without_values(tmp_path, "intervals", ["TST"], read_unrecorded=True) == []
