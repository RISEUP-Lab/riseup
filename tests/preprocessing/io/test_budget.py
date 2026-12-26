"""``io/budget.py`` -- the byte budget, in one place.

The budget's arithmetic and the shard sampler are defined here once, for
every runner and script. These tests pin the one definition, and pin the
property that makes it usable at all: it opens no file.
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, canonical
from tests._requires import symlink_or_skip


def _epochs(pid: str, n_hours: int = 48) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "participant_id": pid,
            "session_id": pd.NA,
            "timestamp": pd.date_range("2026-01-01", periods=n_hours, freq="h"),
            "epoch_length_s": 3600,
            "enmo": np.nan, "mad": np.nan, "steps": 1.0, "hr_avg": 60.0, "temp_avg": np.nan,
            "eda_scl_mean": np.nan, "eda_valid_fraction": np.nan, "eda_scr_count": np.nan,
            "eda_scr_amplitude_sum": np.nan, "bvp_quality_mean": np.nan,
            "n_valid_minutes": 60, "wear_flag": True, "sleep_stage": pd.NA, "source": "test",
        }
    )
    return frame[schema.EPOCH_COLUMNS].astype(schema.EPOCH_DTYPES)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    epochs = pd.concat([_epochs(f"sub-00{i}") for i in (1, 2, 3)], ignore_index=True)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path, persons_per_shard=2)
    return tmp_path


def _size_of(directory) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def test_table_bytes_prices_one_table_from_the_listing(root):
    assert budget.table_bytes(root, table="epochs") == _size_of(root / "wearables" / "epochs")


def test_table_bytes_without_a_table_prices_the_whole_store(root):
    assert budget.table_bytes(root) == _size_of(root / "wearables")


def test_table_bytes_is_none_not_zero_when_there_is_nothing_to_price(tmp_path):
    """A zero would price the read as free and let it past every budget."""
    assert budget.table_bytes(tmp_path) is None
    assert budget.table_bytes(tmp_path / "absent") is None


def test_table_bytes_opens_no_file(root, monkeypatch):
    """The tool that decides whether a read is affordable must not be the read."""

    def _refuse(*args, **kwargs):
        raise AssertionError("budget opened a data file")

    monkeypatch.setattr(pq, "read_table", _refuse)
    monkeypatch.setattr(pd, "read_parquet", _refuse)
    monkeypatch.setattr(pq, "ParquetFile", _refuse)
    assert budget.table_bytes(root, table="epochs") > 0


def test_prorate_is_a_per_shard_average():
    assert budget.prorate(1000, 3, 10) == 300
    assert budget.prorate(1000, 10, 10) == 1000
    assert budget.prorate(1000, 1, 0) == 1000  # a zero total never divides


def test_estimate_read_bytes_measures_when_it_can_and_falls_back_when_told(root, tmp_path):
    measured = budget.estimate_read_bytes(root, n_selected=1, n_total=2, table="epochs")
    assert measured == budget.prorate(budget.table_bytes(root, table="epochs"), 1, 2)
    assert budget.estimate_read_bytes(tmp_path / "absent", n_selected=3, n_total=9) is None
    assert budget.estimate_read_bytes(
        tmp_path / "absent", n_selected=3, n_total=9, fallback_bytes_per_shard=10
    ) == 30


def test_select_shards_spread_and_prefix():
    assert budget.select_shards(list(range(10)), 3, "spread") == [0, 4, 9]
    assert budget.select_shards(list(range(10)), 3, "prefix") == [0, 1, 2]
    assert budget.select_shards(list(range(10)), 1) == [0]
    assert budget.select_shards(list(range(10)), 400) == list(range(10))
    assert budget.select_shards([7], 5) == [7]


def test_select_shards_refuses_an_unknown_mode_and_an_empty_store():
    with pytest.raises(ValueError, match="mode must be one of"):
        budget.select_shards([0, 1], 1, "random")
    with pytest.raises(ValueError, match="empty"):
        budget.select_shards([], 1)


@pytest.mark.parametrize("spec, match", [
    ("abc", "not a shard number"), ("0-", "not a shard number"), ("-3", "not a shard number"),
    ("5-3", "runs backwards"),
])
def test_a_malformed_shard_range_is_refused_never_read_as_no_shard(spec, match):
    with pytest.raises(ValueError, match=match):
        budget.parse_shards(spec)
    with pytest.raises(argparse.ArgumentTypeError, match=match):
        budget.shards_argument(spec)


def test_the_shards_argument_keeps_the_text_it_accepts():
    assert budget.shards_argument("0-2, 5") == "0-2, 5"
    assert budget.parse_shards("3-3") == [3]


def test_human_picks_the_unit_that_does_not_read_as_zero():
    assert budget.human(1.5 * 1024**3) == "1.50 GiB"
    assert budget.human(2 * 1024**2) == "2.0 MiB"


def test_refusal_is_none_under_budget_and_text_over_it():
    assert budget.refusal(budget.BYTE_BUDGET_WARN, force=False, hint="x") is None
    message = budget.refusal(budget.BYTE_BUDGET_WARN + 1, force=False, hint="run --shards 25")
    assert message is not None
    assert "run --shards 25" in message and "--force-full-read" in message


def test_refusal_treats_an_unpriced_read_as_over_budget():
    """An unpriced read is exactly the one the rule exists to stop."""
    message = budget.refusal(None, force=False, hint="x")
    assert message is not None and "could not be priced" in message


def test_a_refusal_with_no_smaller_read_to_name_proposes_none():
    message = budget.refusal(budget.BYTE_BUDGET_WARN + 1, force=False, hint="")
    assert "smaller read" not in message and "raise --byte-budget-gib or add --force-full-read" in message


def test_force_lifts_the_refusal():
    assert budget.refusal(None, force=True, hint="x") is None
    assert budget.refusal(10**12, force=True, hint="x") is None


def test_an_explicit_budget_replaces_the_default_and_the_message_names_both_flags():
    assert budget.refusal(10 * 1024**3, force=False, hint="x", budget=20 * 1024**3) is None
    message = budget.refusal(2 * 1024**3, force=False, hint="x", budget=1024**3)
    assert message is not None and "1.00 GiB" in message
    assert "--byte-budget-gib" in message and "--force-full-read" in message


@pytest.mark.parametrize("root", [None, "gs://bucket/root", pathlib.Path("local-root")], ids=["unknown", "gcs",
                                                                                              "local"])
def test_a_write_over_the_budget_is_refused_in_words_that_say_write(root):
    """The same budget prices what a run would write; the refusal says "write" wherever it said "read"."""
    message = budget.refusal(2 * 1024**3, force=False, hint="x", budget=1024**3, root=root, writes=True)
    assert message is not None and "would write about 2.00 GiB" in message
    assert "A smaller write answers the same question" in message and "If you really want this write" in message
    assert " read" not in message
    unpriced = budget.refusal(None, force=False, hint="x", root=root, writes=True)
    assert unpriced is not None and "could not be priced" in unpriced and " read" not in unpriced
    # A read keeps its words.
    assert "would read about 2.00 GiB" in budget.refusal(2 * 1024**3, force=False, hint="x", budget=1024**3,
                                                          root=root)


def _parse(*argv):
    parser = argparse.ArgumentParser()
    budget.add_budget_arguments(parser)
    return parser.parse_args(list(argv))


def test_the_budget_flag_defaults_to_the_constant_read_at_call_time(monkeypatch):
    """Unset means None, so `refusal` reads BYTE_BUDGET_WARN when it runs."""
    args = _parse()
    assert budget.budget_from_args(args) is None and args.force_full_read is False
    assert budget.budget_in_force(args) == budget.BYTE_BUDGET_WARN
    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    assert budget.budget_in_force(args) == 1


def test_the_budget_flag_is_read_in_gib_and_force_lifts_it_in_the_record():
    assert budget.budget_from_args(_parse("--byte-budget-gib", "10")) == 10 * 1024**3
    assert budget.budget_from_args(_parse("--byte-budget-gib", "0.5")) == 1024**3 // 2
    assert budget.budget_in_force(_parse("--byte-budget-gib", "10", "--force-full-read")) is None


@pytest.mark.parametrize("value", ["0", "-1", "lots"])
def test_a_budget_that_is_not_a_positive_number_is_refused(value):
    with pytest.raises(SystemExit):
        _parse("--byte-budget-gib", value)


#: Every command that refuses an oversized read. Each must take its budget
#: from the shared flags, so "the budget" means one thing on every command line.
_REPO = pathlib.Path(__file__).resolve().parents[3]


def test_every_command_that_refuses_a_read_takes_the_shared_budget_flags():
    callers = []
    for path in [*(_REPO / "riseup").rglob("*.py"), *(_REPO / "scripts").rglob("*.py")]:
        text = path.read_text(encoding="utf-8")
        if "budget.refusal(" in text and "args.force_full_read" in text:
            callers.append(path)
            assert "add_budget_arguments" in text, path
            assert "budget_from_args" in text, path
            assert 'add_argument("--force-full-read"' not in text, path
    assert len(callers) >= 8


def test_table_bytes_prices_a_single_file_daily_table(tmp_path):
    """`wearables/daily.parquet` has no directory of its own, so the directory
    listing alone would price it as `None` -- an unpriceable read -- on every
    single-file store (ICL, E4). It falls through to the file listing."""
    from riseup.preprocessing.tables import daily as daily_table

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    epochs = _epochs("sub-001")
    daily = daily_table.build_daily_table(epochs)
    canonical.write_canonical_tables({"epochs": epochs, "daily": daily}, tmp_path)

    assert (tmp_path / "wearables" / "daily.parquet").is_file()
    assert budget.table_bytes(tmp_path, table="daily") == (
        tmp_path / "wearables" / "daily.parquet"
    ).stat().st_size
    # Still `None`, never `0`, for a table the store does not hold.
    assert budget.table_bytes(tmp_path, table="intervals") is None


# --- symlinked stores, the wording by root kind, the price by resolution -------


def test_a_store_shared_by_a_directory_link_is_priced(root, tmp_path_factory):
    """A second analysis root whose store is a directory link prices it in full:
    a walk that did not descend the link would price it as nothing and refuse
    every read."""
    other = tmp_path_factory.mktemp("second-study")
    (other / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    symlink_or_skip(other / "wearables", root / "wearables", target_is_directory=True)

    assert budget.table_bytes(other, table="epochs") == budget.table_bytes(root, table="epochs")
    assert budget.table_bytes(other) == budget.table_bytes(root)


def test_the_unpriced_refusal_speaks_of_a_vm_only_on_a_bucket(tmp_path):
    local = budget.refusal(None, force=False, hint="x", root=tmp_path)
    bucket = budget.refusal(None, force=False, hint="x", root="gs://some-bucket/study")
    unknown = budget.refusal(None, force=False, hint="x")
    assert "could not be priced" in local and "could not be priced" in bucket
    assert "VM" not in local and "governed platform" not in local
    assert "governed platform" in bucket and "through the VM" in bucket
    assert "governed platform" in unknown  # a caller that does not say keeps the cautious wording


def test_the_over_budget_refusal_speaks_of_a_vm_only_on_a_bucket(tmp_path):
    over = budget.BYTE_BUDGET_WARN + 1
    local = budget.refusal(over, force=False, hint="run --shards 2", root=tmp_path)
    bucket = budget.refusal(over, force=False, hint="run --shards 2", root="gs://b")
    assert "VM" not in local and "governed platform" not in local and "run --shards 2" in local
    assert "governed platform" in bucket and "--force-full-read" in local


def _epochs_at(pid: str, epoch_length_s: int, n: int) -> pd.DataFrame:
    frame = _epochs(pid, n_hours=n)
    frame["timestamp"] = pd.date_range("2026-01-01", periods=n, freq=f"{epoch_length_s}s")
    frame["epoch_length_s"] = epoch_length_s
    return frame.astype(schema.EPOCH_DTYPES)


def test_table_bytes_prices_one_resolution(tmp_path):
    """On a store holding two resolutions, an hourly read is priced on the hourly
    table alone, never with the minute table in it."""
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    for length, n in ((3600, 48), (60, 2880)):
        frame = pd.concat([_epochs_at(f"sub-00{i}", length, n) for i in (1, 2, 3)], ignore_index=True)
        canonical.write_canonical_tables({"epochs": frame}, tmp_path, persons_per_shard=2)

    epochs = tmp_path / "wearables" / "epochs"
    hourly = budget.table_bytes(tmp_path, table="epochs", epoch_length_s=3600)
    minute = budget.table_bytes(tmp_path, table="epochs", epoch_length_s=60)
    assert hourly == _size_of(epochs / "epoch_3600s")
    assert minute == _size_of(epochs / "epoch_60s")
    assert hourly + minute == budget.table_bytes(tmp_path, table="epochs")
    assert budget.estimate_read_bytes(
        tmp_path, n_selected=1, n_total=2, table="epochs", epoch_length_s=3600
    ) == budget.prorate(hourly, 1, 2)
    # A resolution the store does not hold is unpriced, never zero.
    assert budget.table_bytes(tmp_path, table="epochs", epoch_length_s=30) is None
    # Ignored for a table stored once.
    assert budget.table_bytes(tmp_path, table="daily", epoch_length_s=60) == budget.table_bytes(
        tmp_path, table="daily")


def test_table_bytes_prices_a_single_file_resolution(tmp_path):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    canonical.write_canonical_tables({"epochs": _epochs_at("sub-001", 3600, 48)}, tmp_path)
    single = tmp_path / "wearables" / "epochs" / "epoch_3600s.parquet"
    assert single.is_file()
    assert budget.table_bytes(tmp_path, table="epochs", epoch_length_s=3600) == single.stat().st_size


# --- the price lists the store, never the root -------------------------------------------------


def _root_listing_table_bytes(root, *, table=None, filesystem=None, epoch_length_s=None):
    """The implementation that listed the whole dataset root (verbatim but for its name): the oracle."""
    from riseup.preprocessing.io import paths, tree

    try:
        sizes = tree.store_sizes(root, filesystem=filesystem)
    except (FileNotFoundError, OSError):
        return None
    by_path = dict(zip(sizes["path"], sizes["n_bytes"]))
    if table is None:
        return int(by_path[paths.WEARABLES_DIRNAME]) if paths.WEARABLES_DIRNAME in by_path else None
    directory = f"{paths.WEARABLES_DIRNAME}/{table}"
    if epoch_length_s is not None:
        if table in canonical.PER_RESOLUTION_TABLES:
            stem = f"{directory}/{canonical.table_stem(table, epoch_length_s=epoch_length_s)}"
            if stem in by_path:
                return int(by_path[stem])
            try:
                files = tree.file_sizes(root, filesystem=filesystem)
            except (FileNotFoundError, OSError):
                return None
            by_file = dict(zip(files["path"], files["n_bytes"]))
            for suffix in paths.SUPPORTED_FORMATS:
                if f"{stem}.{suffix}" in by_file:
                    return int(by_file[f"{stem}.{suffix}"])
            return None
    if directory in by_path:
        return int(by_path[directory])
    try:
        files = tree.file_sizes(root, filesystem=filesystem)
    except (FileNotFoundError, OSError):
        return None
    by_file = dict(zip(files["path"], files["n_bytes"]))
    for suffix in paths.SUPPORTED_FORMATS:
        candidate = f"{directory}.{suffix}"
        if candidate in by_file:
            return int(by_file[candidate])
    return None


def _layouts(tmp_path):
    """Stores in every layout table_bytes prices: sharded and single-file, one and two resolutions, a
    single-file daily, a store with no wearables/, no root at all, and bytes beside the store."""
    from riseup.preprocessing.tables import daily as daily_table

    out = {}
    for name, kwargs, lengths, with_daily in (
        ("sharded", {"persons_per_shard": 2}, ((3600, 48),), False),
        ("two_resolutions", {"persons_per_shard": 2}, ((3600, 48), (60, 2880)), False),
        ("single_file", {}, ((3600, 48),), True),
    ):
        root = tmp_path / name
        root.mkdir()
        (root / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
        for length, n in lengths:
            frame = pd.concat([_epochs_at(f"sub-00{i}", length, n) for i in (1, 2, 3)], ignore_index=True)
            tables = {"epochs": frame}
            if with_daily:
                people = frame["participant_id"].unique()
                tables["daily"] = pd.concat([daily_table.build_daily_table(
                    frame.loc[frame["participant_id"] == p]) for p in people], ignore_index=True)
            canonical.write_canonical_tables(tables, root, **kwargs)
        (root / "runs").mkdir()
        (root / "runs" / "big.bin").write_bytes(b"x" * 4096)  # beside the store: never part of a price
        (root / "wearables" / "qc").mkdir(exist_ok=True)
        (root / "wearables" / "qc" / "sub-001_qc_summary.json").write_text("{}", encoding="utf-8", newline="\n")
        out[name] = root
    bare = tmp_path / "bare"
    bare.mkdir()
    out["no_store"] = bare
    out["no_root"] = tmp_path / "absent"
    return out


def test_the_price_equals_the_root_listing_s_in_every_layout(tmp_path):
    for name, root in _layouts(tmp_path).items():
        for table in (None, "epochs", "coverage", "daily", "intervals", "sessions", "qc"):
            for length in (None, 60, 3600, 30):
                want = _root_listing_table_bytes(root, table=table, epoch_length_s=length)
                assert budget.table_bytes(root, table=table, epoch_length_s=length) == want, (name, table, length)
                assert budget.table_bytes(str(root), table=table, epoch_length_s=length) == want, (name, table, length)


def test_the_price_never_lists_the_root(root, monkeypatch):
    """On a bucket a recursive listing costs a request per thousand objects, and a dataset root holds
    every run's files beside the store: an experiment priced its coverage read with one listing of all
    of it, several times a run."""
    from riseup.preprocessing.io import paths

    listed = []
    original = paths.list_tree

    def recording(directory, filesystem):
        listed.append(pathlib.Path(directory))
        return original(directory, filesystem)

    monkeypatch.setattr(paths, "list_tree", recording)
    budget.table_bytes(root, table="coverage", epoch_length_s=3600)
    budget.table_bytes(root, table="epochs")
    budget.table_bytes(root)
    assert listed and all(p != root for p in listed)
    assert all(root / "wearables" in [p, *p.parents] for p in listed)


def test_a_uri_without_a_filesystem_still_raises():
    with pytest.raises(ValueError, match="no filesystem"):
        budget.table_bytes("gs://bucket/study", table="coverage", epoch_length_s=3600)
