"""The canonical store against a pyarrow filesystem.

``io/canonical.py`` used to annotate ``root: Path`` and call ``Path(root)`` on
entry, so ``gs://bucket/key`` collapsed to the *relative local* path
``gs:/bucket/key`` and the store could not address a bucket at all. These tests
pin its resolution.

Two properties are being defended, and they pull in opposite directions:

1. **The local path did not change.** Every new parameter is keyword-only with
   a default, and ``_write_frame``'s local branch is still
   ``DataFrame.to_parquet``. :func:`test_local_bytes_are_unchanged_against_the_real_icl_store`
   is the strong form of this -- it rebuilds the local ICL store and
   compares bytes.
2. **The remote path works**, provably, without a Workbench. Two surrogates,
   because they fail in opposite ways: an fsspec **memory** filesystem has
   string paths and implicit directories, like GCS; ``LocalFileSystem`` has
   *real* directories that ``pq.write_table`` will not create, which is what
   makes the capability-based ``mkdir`` guard non-vacuous. A guard written as
   ``if filesystem is None`` passes the memory test and fails this one.

``GcsFileSystem`` itself is exercised only for path algebra and its
``type_name`` -- it constructs offline with ``anonymous=True`` but cannot be
written to from here. The one thing no local surrogate can prove is GCS's own
prefix semantics under real credentials; that is the Workbench smoke test.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.fs
import pytest

from riseup.preprocessing.io import canonical, paths

from .test_canonical import _all_tables, _store

ICL_ROOT = Path(__file__).resolve().parents[3] / "data" / "ICL"


@pytest.fixture
def memory_fs():
    """A fresh fsspec in-memory filesystem: string paths, implicit directories."""
    fsspec = pytest.importorskip("fsspec")
    from fsspec.implementations.memory import MemoryFileSystem

    MemoryFileSystem.store.clear()
    MemoryFileSystem.pseudo_dirs[:] = [""]
    return pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(MemoryFileSystem()))


def _remote_store(filesystem, root="memory://ds", fmt="parquet"):
    """Stamp ``dataset_description.json`` into a remote root."""
    key = root.split("://", 1)[1]
    filesystem.create_dir(key)
    with filesystem.open_output_stream(f"{key}/dataset_description.json") as handle:
        handle.write(json.dumps({"TabularFileFormat": fmt}).encode())
    return root


# --- 1. the local path is unchanged -----------------------------------------


def test_path_helpers_still_return_paths_for_a_local_root(tmp_path):
    """A ``Path`` in must stay a ``Path`` out -- callers do ``/`` and ``.write_text``."""
    for path in (
        canonical.wearables_dir(tmp_path),
        canonical.table_dir(tmp_path, "epochs"),
        canonical.qc_dir(tmp_path),
        canonical.qc_path(tmp_path, "sub-001"),
        canonical.features_dir(tmp_path),
    ):
        assert isinstance(path, Path), path


def test_written_paths_are_paths_for_a_local_root(tmp_path):
    written = canonical.write_canonical_tables(_all_tables(), _store(tmp_path))
    assert all(isinstance(p, Path) for p in written.values())


@pytest.mark.parametrize("table", canonical.COMPUTED_TABLES)
def test_local_branch_still_goes_through_pandas(tmp_path, table):
    """The local writer's bytes must equal ``DataFrame.to_parquet``'s.

    This is what pins ``_write_frame``'s local branch to an unchanged line of
    source rather than to an equivalence with ``pq.write_table`` that a future
    pandas could break.
    """
    frame = _all_tables()[table]
    written = canonical.write_canonical_tables({table: frame}, _store(tmp_path))[table]
    reference = tmp_path / "reference.parquet"
    frame.to_parquet(reference, compression="zstd", index=False)
    assert written.read_bytes() == reference.read_bytes()


@pytest.mark.skipif(not (ICL_ROOT / "wearables").is_dir(),
                    reason="needs the local Axivity study root's canonical tables, which the public tree leaves out")
def test_local_bytes_are_unchanged_against_the_real_icl_store(tmp_path):
    """Rebuild the local ICL store and compare bytes, table by table.

    The strongest available statement that this change is inert locally: not
    "the tests still pass" but "the same frames still serialize to the same
    bytes as the store on disk today".

    **The anchor was reset** when ``wear_flag`` became a nullable
    ``boolean``. That changes the parquet encoding -- a required bool becomes an
    optional one -- so the store had to be regenerated and this test
    re-anchored. It was verified content-inert first: rebuilding the store
    under the new dtype gave epochs identical row-for-row, zero
    ``<NA>`` (raw signal always determines wear), and byte-identical ``daily``
    values. Any future schema change will land here the same way, which is the
    point -- a silent re-encoding of the reference store should be loud.
    """
    read = canonical.read_canonical_tables(ICL_ROOT, epoch_length_s=60)
    # The derived coverage table is never supplied: the writer builds it.
    tables = {name: read[name] for name in canonical.COMPUTED_TABLES}
    root = _store(tmp_path)
    shutil.copy(ICL_ROOT / "dataset_description.json", root / "dataset_description.json")

    for name, path in canonical.write_canonical_tables(tables, root).items():
        committed = canonical.canonical_path(
            ICL_ROOT, name, epoch_length_s=60 if name in canonical.PER_RESOLUTION_TABLES else None
        )
        if name in canonical.DERIVED_TABLES and not committed.exists():
            continue  # a store written before the coverage table: compared once backfilled
        assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(
            committed.read_bytes()
        ).digest(), f"{name} no longer serializes to the committed bytes"


# --- 2. path algebra, with no filesystem and no credentials -----------------


def test_a_uri_root_keeps_its_scheme_through_the_path_helpers():
    """``Path()`` would collapse ``gs://b`` to ``gs:/b``; joining must not."""
    assert (
        canonical.canonical_path(
            "gs://bucket/AoU", "epochs", tabular_format="parquet", epoch_length_s=3600
        )
        == "gs://bucket/AoU/wearables/epochs/epoch_3600s.parquet"
    )
    assert canonical.qc_path("gs://bucket/AoU", "9000001") == (
        "gs://bucket/AoU/wearables/qc/9000001_qc_summary.json"
    )
    assert canonical.features_dir("gs://bucket/AoU") == "gs://bucket/AoU/features"


def test_path_helpers_need_no_filesystem():
    """They are pure path math -- resolving a URI here would acquire credentials."""
    assert canonical.wearables_dir("gs://b/AoU") == "gs://b/AoU/wearables"


def test_a_uri_root_without_a_filesystem_raises(tmp_path):
    """The module docstring's bug itself: refuse rather than write to a local directory named ``gs:``."""
    with pytest.raises(ValueError, match="URI but no filesystem"):
        canonical.write_canonical_tables(
            _all_tables(), "gs://bucket/AoU", tabular_format="parquet"
        )
    with pytest.raises(ValueError, match="URI but no filesystem"):
        canonical.read_canonical_tables("gs://bucket/AoU", tabular_format="parquet")
    assert not (Path("gs:") / "bucket").exists()


def test_resolve_hands_back_a_local_root_untouched_and_with_no_filesystem(tmp_path):
    """The property every caller depends on: a local root behaves as it always did."""
    root, filesystem = paths.resolve(tmp_path)
    assert root == tmp_path and isinstance(root, Path)
    assert filesystem is None


def test_resolve_keeps_a_uris_scheme_and_supplies_the_filesystem_it_needs():
    """A URI stays a printable ``str`` -- the scheme is stripped at ``fs_path``, not here."""
    root, filesystem = paths.resolve("gs://bucket/AoU")
    assert root == "gs://bucket/AoU"
    assert isinstance(filesystem, pyarrow.fs.GcsFileSystem)
    # The pairing is usable: `location` is what would otherwise refuse it.
    assert paths.location(root, filesystem) == "gs://bucket/AoU"


def test_gcs_is_known_to_have_implicit_directories():
    """``create_dir`` on GCS would make a bucket or a phantom placeholder object."""
    gcs = pyarrow.fs.GcsFileSystem(anonymous=True)
    assert not paths.creates_directories(gcs)
    assert paths.creates_directories(pyarrow.fs.LocalFileSystem())
    assert paths.fs_path("gs://bucket/AoU/x.parquet", gcs) == "bucket/AoU/x.parquet"


# --- 3. the remote path round-trips -----------------------------------------


def test_round_trip_through_a_remote_filesystem(memory_fs):
    root = _remote_store(memory_fs)
    tables = _all_tables()
    written = canonical.write_canonical_tables(tables, root, filesystem=memory_fs)
    assert written["epochs"] == "memory://ds/wearables/epochs/epoch_60s.parquet"

    back = canonical.read_canonical_tables(root, epoch_length_s=60, filesystem=memory_fs)
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, back[name])


def test_remote_bytes_equal_local_bytes(tmp_path, memory_fs):
    """The two branches must not drift -- this fires the day pandas changes.

    ``to_parquet`` dispatches to ``pq.write_table`` today, so the local and
    remote writers agree byte for byte. If that ever stops being true, a store
    built half locally and half on the Workbench would differ.
    """
    tables = _all_tables()
    local = canonical.write_canonical_tables(tables, _store(tmp_path))["epochs"]
    canonical.write_canonical_tables(
        tables, _remote_store(memory_fs), filesystem=memory_fs
    )
    with memory_fs.open_input_stream(
        "ds/wearables/epochs/epoch_60s.parquet"
    ) as handle:
        assert handle.readall() == local.read_bytes()


def test_local_filesystem_with_a_string_root_creates_directories(tmp_path):
    """The capability-based ``mkdir`` guard, and the test that makes it necessary.

    ``pq.write_table`` into a missing parent raises ``FileNotFoundError`` on
    ``LocalFileSystem``. A guard written as ``if filesystem is None: mkdir``
    would skip the call here and fail -- the memory filesystem alone would not
    catch it, because its directories are implicit.
    """
    root = str(_store(tmp_path))
    filesystem = pyarrow.fs.LocalFileSystem()
    assert not (tmp_path / "wearables").exists()

    tables = _all_tables()
    canonical.write_canonical_tables(tables, root, filesystem=filesystem)
    back = canonical.read_canonical_tables(root, epoch_length_s=60, filesystem=filesystem)
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, back[name])


def test_available_epoch_lengths_over_a_remote_filesystem(memory_fs):
    """Listing must work off ``FileSelector``, whose paths carry a leading ``/``."""
    root = _remote_store(memory_fs)
    for length in (60, 3600):
        tables = _all_tables()
        # On that resolution's grid: minute stamps labelled 3600 s would be epochs
        # an hour long starting every minute, which the coverage gate refuses.
        epochs = tables["epochs"].assign(epoch_length_s=length)
        epochs["timestamp"] = epochs["timestamp"].iloc[0] + pd.to_timedelta(range(len(epochs)), unit="s") * length
        canonical.write_canonical_tables({"epochs": epochs}, root, filesystem=memory_fs)
    assert canonical.available_epoch_lengths(root, filesystem=memory_fs) == [60, 3600]


class _GcsListing(pyarrow.fs.FSSpecHandler):
    """Lists the way GCS does: objects only, never the folders their keys imply.

    Measured with pyarrow 25 on a public bucket: a non-recursive
    ``FileSelector`` returns only the files directly under a prefix, and a
    recursive one every file below it, with no directory entries at all. The
    plain memory surrogate reports folders, which is how
    ``available_epoch_lengths`` came to read "no epochs" on the real bucket
    while every test here passed.
    """

    def get_type_name(self):
        return "gcs-like"

    def get_file_info_selector(self, selector):
        return [i for i in super().get_file_info_selector(selector) if i.type != pyarrow.fs.FileType.Directory]


@pytest.fixture
def gcs_like_fs(memory_fs, monkeypatch):
    from fsspec.implementations.memory import MemoryFileSystem

    filesystem = pyarrow.fs.PyFileSystem(_GcsListing(MemoryFileSystem()))
    monkeypatch.setattr(paths, "_IMPLICIT_PREFIX_FILESYSTEMS",
                        paths._IMPLICIT_PREFIX_FILESYSTEMS | {filesystem.type_name})
    return filesystem


def test_a_store_on_an_object_store_lists_its_folders(gcs_like_fs):
    """The sub-folders a store is made of are found although no listing reports a folder."""
    root = _remote_store(gcs_like_fs)
    tables = {"epochs": pd.concat([_all_tables(pid=p)["epochs"] for p in (1, 2, 3)])}
    canonical.write_canonical_tables(tables, root, persons_per_shard=1, filesystem=gcs_like_fs)

    assert ("epoch_60s", False) in paths.list_dir("memory://ds/wearables/epochs", gcs_like_fs)
    assert dict(paths.list_dir(root, gcs_like_fs)) == {"dataset_description.json": True, "wearables": False}
    assert canonical.available_epoch_lengths(root, filesystem=gcs_like_fs) == [60]
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60, filesystem=gcs_like_fs) == "complete"
    assert canonical.plan_coverage(root, epoch_length_s=60, filesystem=gcs_like_fs) == []

    # The Workbench backfill, on a store that predates the coverage table: plan, derive, complete.
    gcs_like_fs.delete_dir("ds/wearables/coverage")
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60, filesystem=gcs_like_fs) == "absent"
    assert len(canonical.plan_coverage(root, epoch_length_s=60, filesystem=gcs_like_fs)) == 3
    canonical.derive_coverage(root, epoch_length_s=60, filesystem=gcs_like_fs, shards=[0, 1], progress=False)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60, filesystem=gcs_like_fs) == "partial"
    canonical.derive_coverage(root, epoch_length_s=60, filesystem=gcs_like_fs, progress=False)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60, filesystem=gcs_like_fs) == "complete"
    back = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60, filesystem=gcs_like_fs,
                                           require_complete=True, progress=False)["coverage"]
    assert back["participant_id"].nunique() == 3


def test_sharded_round_trip_over_a_remote_filesystem(memory_fs):
    root = _remote_store(memory_fs)
    tables = {"epochs": pd.concat([_all_tables(pid=p)["epochs"] for p in (1, 2, 3)])}
    canonical.write_canonical_tables(
        tables, root, persons_per_shard=1, filesystem=memory_fs
    )

    selector = pyarrow.fs.FileSelector("ds/wearables/epochs/epoch_60s")
    names = sorted(info.path.rsplit("/", 1)[-1] for info in memory_fs.get_file_info(selector))
    assert names == [
        canonical.COMPLETE_MARKER,
        "index.parquet",
        "shard_00000.parquet",
        "shard_00001.parquet",
        "shard_00002.parquet",
    ]

    subset = canonical.read_canonical_tables(
        root,
        tables=["epochs"],
        epoch_length_s=60,
        participant_ids=["sub-002"],
        filesystem=memory_fs,
    )
    assert subset["epochs"]["participant_id"].unique().tolist() == ["sub-002"]


def test_overwrite_guard_holds_over_a_remote_filesystem(memory_fs):
    """``overwrite=False`` must see an existing remote object, prefix or file."""
    root = _remote_store(memory_fs)
    first = _all_tables()
    canonical.write_canonical_tables(first, root, filesystem=memory_fs)

    # `source` is a nullable `string` in the schema; a bare assign gives object.
    second = {
        k: v.assign(source=pd.array(["changed"] * len(v), dtype="string"))
        for k, v in first.items()
    }
    with pytest.raises(FileExistsError, match="already holds epochs .*, intervals .*, daily "):
        canonical.write_canonical_tables(second, root, filesystem=memory_fs)
    back = canonical.read_canonical_tables(root, epoch_length_s=60, filesystem=memory_fs)
    assert back["epochs"]["source"].iloc[0] != "changed"

    canonical.write_canonical_tables(second, root, filesystem=memory_fs, overwrite=True)
    back = canonical.read_canonical_tables(root, epoch_length_s=60, filesystem=memory_fs)
    assert back["epochs"]["source"].iloc[0] == "changed"


# --- 4. csv/tsv are refused remotely, loudly and early ----------------------


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_text_formats_are_refused_on_a_remote_filesystem(memory_fs, fmt):
    """Refused at format resolution, so a misdeclared bucket fails on call 1.

    Not at the first write, which for a batched AoU run would be forty batches
    in.
    """
    root = _remote_store(memory_fs, fmt=fmt)
    with pytest.raises(ValueError, match="not supported on a remote filesystem"):
        canonical.write_canonical_tables(_all_tables(), root, filesystem=memory_fs)
    with pytest.raises(ValueError, match="not supported on a remote filesystem"):
        canonical.read_canonical_tables(root, filesystem=memory_fs)


def test_remove_file_is_idempotent_locally_and_remotely(tmp_path, memory_fs):
    """The single-file sibling of ``remove_tree``: gone afterwards, and a missing
    target is not an error, on both kinds of backend."""
    local = tmp_path / "one.json"
    local.write_text("{}", encoding="utf-8", newline="\n")
    paths.remove_file(local, None)
    assert not local.exists()
    paths.remove_file(local, None)  # already gone

    remote = "memory://ds/one.json"
    paths.mkdir("memory://ds", memory_fs)
    paths.write_text(remote, "{}", memory_fs)
    assert paths.exists(remote, memory_fs)
    paths.remove_file(remote, memory_fs)
    assert not paths.exists(remote, memory_fs)
    paths.remove_file(remote, memory_fs)


def test_discard_qc_summaries_removes_only_the_records(tmp_path, memory_fs):
    """Per-recording records go; a reconciliation JSON in the same directory stays;
    an absent directory counts as zero. Same answer locally and on a bucket."""
    for root, filesystem in ((tmp_path / "ds", None), ("memory://ds2", memory_fs)):
        assert canonical.discard_qc_summaries(root, filesystem=filesystem) == 0
        qc = canonical.qc_dir(paths.location(root, filesystem))
        paths.mkdir(qc, filesystem)
        for pid in ("sub-001", "sub-002"):
            paths.write_text(canonical.qc_path(root, pid), "{}", filesystem)
        other = paths.join(qc, "e4_session_reconciliation.json")
        paths.write_text(other, "{}", filesystem)

        assert canonical.discard_qc_summaries(root, filesystem=filesystem) == 2
        assert not paths.exists(canonical.qc_path(root, "sub-001"), filesystem)
        assert paths.exists(other, filesystem)
        assert canonical.discard_qc_summaries(root, filesystem=filesystem) == 0
