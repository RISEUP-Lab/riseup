"""What the frozen splits on a root were drawn on, and the check a label writer makes before its first write.

``split_files.frozen_label_versions`` reads every freeze record under ``splits/`` (never a split file) for the
labellings each split was drawn on; ``split_files.refuse_named_labels`` refuses a writer whose labellings another split
was frozen on, by name, whatever the version, while its own split's pass. Made-up identifiers throughout.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import split_files


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "participant_id": pd.array(["p1", "p2", "p3", "p4"], dtype="string"),
        "pretrain_set": pd.array(["pretrain_fit", "pretrain_select", "pretrain_held_out", "pretrain_held_out"],
                                 dtype="string"),
        "task_fold": pd.array([None, None, 0, 1], dtype="Int64"),
    })


def _freeze(root, name, versions):
    split_files.freeze_split(root, name, _frame(), provenance={"strategy": "supplied",
                                                               split_files.LABEL_VERSIONS_KEY: versions})


@pytest.fixture
def root(tmp_path):
    _freeze(tmp_path, "first_split", {"mood_state": "sha256:aaaa", "mood_state__states": "sha256:bbbb"})
    _freeze(tmp_path, "second_split", {"mood_state": "sha256:cccc", "sleep_state": "sha256:dddd"})
    split_files.freeze_split(tmp_path, "plain_split", _frame(), provenance={"strategy": "supplied"})
    return tmp_path


def test_every_frozen_splits_label_versions_are_read_from_its_record(root):
    assert split_files.frozen_label_versions(root) == {
        "first_split": {"mood_state": "sha256:aaaa", "mood_state__states": "sha256:bbbb"},
        "second_split": {"mood_state": "sha256:cccc", "sleep_state": "sha256:dddd"},
    }                                                       # a record naming no labelling is left out


def test_only_records_are_read_never_a_split_file(root):
    """A split file that would fail its gate does not matter: the records alone are read."""
    (root / "splits" / "first_split.parquet").write_bytes(b"not a parquet file")
    assert set(split_files.frozen_label_versions(root)) == {"first_split", "second_split"}


def test_a_record_left_without_its_split_file_still_counts(root):
    (root / "splits" / "second_split.parquet").unlink()
    (root / "splits" / split_files.matching_file("second_split")).unlink(missing_ok=True)
    assert set(split_files.frozen_label_versions(root)) == {"first_split", "second_split"}


def test_a_root_without_splits_holds_none(tmp_path):
    assert split_files.frozen_label_versions(tmp_path) == {}


def test_a_legacy_record_names_its_split(tmp_path):
    folder = tmp_path / "splits"
    folder.mkdir()
    (folder / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps({
        "split": "old_split", "provenance": {split_files.LABEL_VERSIONS_KEY: {"mood_state": "sha256:eeee"}}}),
        encoding="utf-8", newline="\n")
    assert split_files.frozen_label_versions(tmp_path) == {"old_split": {"mood_state": "sha256:eeee"}}


def test_a_labelling_another_split_recorded_is_refused_at_any_version(root):
    frozen = split_files.frozen_label_versions(root)
    with pytest.raises(ValueError) as refused:
        split_files.refuse_named_labels(frozen, ["mood_state", "sleep_state", "new_state"], own_split="first_split")
    message = str(refused.value)
    assert "split second_split was frozen on ['mood_state', 'sleep_state'], which this run writes" in message
    assert "move that split's files out of the root's labels/ and splits/" in message
    assert "first_split" not in message                     # its own split is never refused
    # By name, whatever the version: nothing here reads one.
    with pytest.raises(ValueError, match="split first_split was frozen on \\['mood_state__states'\\]"):
        split_files.refuse_named_labels(frozen, ["mood_state__states"], own_split="a_third_split")


def test_every_other_split_is_named(root):
    frozen = split_files.frozen_label_versions(root)
    with pytest.raises(ValueError) as refused:
        split_files.refuse_named_labels(frozen, ["mood_state"], own_split="a_third_split")
    assert "split first_split was frozen on ['mood_state']" in str(refused.value)
    assert "split second_split was frozen on ['mood_state']" in str(refused.value)


def test_a_writer_whose_labellings_no_other_split_names_passes(root):
    frozen = split_files.frozen_label_versions(root)
    split_files.refuse_named_labels(frozen, ["mood_state__states"], own_split="first_split")   # its own split's
    split_files.refuse_named_labels(frozen, ["sleep_state"], own_split="second_split")
    split_files.refuse_named_labels(frozen, ["new_state"], own_split="a_third_split")
    split_files.refuse_named_labels({}, ["mood_state"], own_split="a_third_split")
