"""Measuring a store from directory listings alone.

Two properties carry the module, and they are the first two tests: the figures
are **recursive** (a parent's bytes include its children's, so the root row is
the whole store), and the measurement **reads no file content** -- which is the
entire reason to reach for it before deciding whether a cohort-scale read is
affordable.

The rest pins the local and filesystem branches against each other, since a
divergence there would be invisible until someone ran it on the Workbench.
"""

import pandas as pd
import pyarrow.fs
import pytest

from riseup.preprocessing.io import tree


def _fixture(tmp_path):
    """A store-shaped tree with known, distinct sizes."""
    (tmp_path / "wearables" / "epochs" / "epoch_3600s").mkdir(parents=True)
    (tmp_path / "wearables" / "qc").mkdir(parents=True)
    (tmp_path / "wearables" / "epochs" / "epoch_3600s" / "shard_00000.parquet").write_bytes(b"x" * 100)
    (tmp_path / "wearables" / "epochs" / "epoch_3600s" / "shard_00001.parquet").write_bytes(b"x" * 200)
    (tmp_path / "wearables" / "qc" / "a_qc_summary.json").write_bytes(b"x" * 30)
    (tmp_path / "wearables" / "qc" / "b_qc_summary.json").write_bytes(b"x" * 70)
    (tmp_path / "dataset_description.json").write_bytes(b"x" * 10)
    return tmp_path


def _by_path(sizes):
    return {row.path: (row.n_bytes, row.n_files) for row in sizes.itertuples()}


# --- the two properties that carry the module -------------------------------


def test_sizes_are_recursive_and_the_root_row_is_the_whole_store(tmp_path):
    sizes = _by_path(tree.store_sizes(_fixture(tmp_path)))
    assert sizes[""] == (410, 5)                       # everything
    assert sizes["wearables"] == (400, 4)              # everything but the description
    assert sizes["wearables/epochs"] == (300, 2)       # rolled up from epoch_3600s/
    assert sizes["wearables/epochs/epoch_3600s"] == (300, 2)
    assert sizes["wearables/qc"] == (100, 2)


def test_measuring_reads_no_file_content(tmp_path, monkeypatch):
    # The tool you reach for to decide whether a read is affordable must not
    # itself be the read.
    import builtins
    import pathlib

    root = _fixture(tmp_path)
    real_open, real_path_open = builtins.open, pathlib.Path.open

    def _refuse(*args, **kwargs):
        raise AssertionError("store_sizes opened a file")

    monkeypatch.setattr(builtins, "open", _refuse)
    monkeypatch.setattr(pathlib.Path, "open", _refuse)
    try:
        assert tree.store_sizes(root)["n_bytes"].iloc[0] == 410
    finally:
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(pathlib.Path, "open", real_path_open)


# --- shape ------------------------------------------------------------------


def test_the_frame_has_the_declared_columns_and_dtypes(tmp_path):
    sizes = tree.store_sizes(_fixture(tmp_path))
    assert list(sizes.columns) == tree.SIZE_COLUMNS
    assert sizes["n_bytes"].dtype == "int64"
    assert sizes["n_files"].dtype == "int64"
    assert sizes.attrs["root"] == str(tmp_path)


def test_depth_counts_levels_below_the_root(tmp_path):
    sizes = tree.store_sizes(_fixture(tmp_path))
    depths = dict(zip(sizes["path"], sizes["depth"]))
    assert depths[""] == 0
    assert depths["wearables"] == 1
    assert depths["wearables/epochs"] == 2
    assert depths["wearables/epochs/epoch_3600s"] == 3


def test_paths_are_slash_separated(tmp_path):
    sizes = tree.store_sizes(_fixture(tmp_path))
    assert "wearables/epochs/epoch_3600s" in set(sizes["path"])
    assert not any("\\\\" in p for p in sizes["path"])


def test_an_absent_root_measures_as_empty(tmp_path):
    sizes = tree.store_sizes(tmp_path / "never-written")
    assert list(sizes["path"]) == [""]
    assert sizes["n_bytes"].tolist() == [0]


def test_a_uri_without_a_filesystem_raises(tmp_path):
    # pathlib.Path would collapse gs://bucket/key to the relative local path
    # gs:/bucket/key.
    with pytest.raises(ValueError, match="filesystem="):
        tree.store_sizes("gs://bucket/key")


# --- the two backends must agree --------------------------------------------


def test_the_local_and_filesystem_branches_measure_identically(tmp_path):
    root = _fixture(tmp_path)
    plain = tree.store_sizes(root)
    through_fs = tree.store_sizes(str(root), filesystem=pyarrow.fs.LocalFileSystem())
    pd.testing.assert_frame_equal(plain, through_fs)


# --- rendering --------------------------------------------------------------


def test_the_tree_names_every_directory_and_the_total(tmp_path):
    text = tree.format_tree(tree.store_sizes(_fixture(tmp_path)), unit="B")
    assert str(tmp_path) in text.splitlines()[0]
    assert "410 B" in text.splitlines()[0]
    for name in ("wearables/", "epochs/", "epoch_3600s/", "qc/"):
        assert name in text


def test_max_depth_trims_the_display_but_not_the_figures(tmp_path):
    sizes = tree.store_sizes(_fixture(tmp_path))
    text = tree.format_tree(sizes, max_depth=2, unit="B")
    assert "epoch_3600s/" not in text
    # epochs/ still reports what its hidden child contributes.
    assert "300 B" in text


def test_the_size_column_is_aligned(tmp_path):
    lines = tree.format_tree(tree.store_sizes(_fixture(tmp_path)), unit="B").splitlines()[1:]
    columns = {line.index(" B") for line in lines}
    assert len(columns) == 1


def test_an_unknown_unit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unit must be one of"):
        tree.format_tree(tree.store_sizes(_fixture(tmp_path)), unit="gigabytes")


def test_an_empty_store_renders_rather_than_raising(tmp_path):
    assert "empty" in tree.format_tree(tree.store_sizes(tmp_path / "nothing"))


def test_the_label_defaults_to_the_root_and_can_be_overridden(tmp_path):
    sizes = tree.store_sizes(_fixture(tmp_path))
    assert tree.format_tree(sizes).startswith(str(tmp_path))
    assert tree.format_tree(sizes, label="gs://bucket").startswith("gs://bucket")


# --- file_sizes -------------------------------------------------------------


def test_file_sizes_lists_every_file_with_its_size(tmp_path):
    files = tree.file_sizes(_fixture(tmp_path))
    assert list(files.columns) == tree.FILE_SIZE_COLUMNS
    assert files["n_bytes"].sum() == 410
    assert files["path"].str.startswith("wearables/").sum() == 4
    assert files["path"].is_monotonic_increasing


def test_file_sizes_reads_no_file_content(tmp_path, monkeypatch):
    import builtins
    import pathlib

    root = _fixture(tmp_path)
    real_open, real_path_open = builtins.open, pathlib.Path.open

    def _refuse(*args, **kwargs):
        raise AssertionError("file_sizes opened a file")

    monkeypatch.setattr(builtins, "open", _refuse)
    monkeypatch.setattr(pathlib.Path, "open", _refuse)
    try:
        assert tree.file_sizes(root)["n_bytes"].sum() == 410
    finally:
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(pathlib.Path, "open", real_path_open)
