"""``tasks.support``: what a root can run, on small roots written by the tests.

Every root here is built in a temporary folder, so nothing reads a dataset on disk.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from riseup.models.tasks import spec, support, units
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import split_files
from tests.models.tasks._frames import PRIMARY


def _spec(**changes):
    raw = json.loads(json.dumps(PRIMARY))
    raw.update(changes)
    return spec.load(raw)


def test_the_requirements_are_the_presets():
    from riseup.models.tasks import presets

    assert support.TASK_REQUIREMENTS == {n: p.requirements for n, p in presets.PRESETS.items()}


def _root_with_epochs_only(tmp_path):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    epochs = tmp_path / "wearables" / "epochs"
    epochs.mkdir(parents=True)
    (epochs / "epoch_3600s.parquet").write_bytes(b"never opened")
    return tmp_path


def test_a_store_without_a_coverage_table_is_told_how_to_derive_it(tmp_path):
    root = _root_with_epochs_only(tmp_path)
    with pytest.raises(support.NotSupported, match="riseup.run.coverage"):
        support.read_coverage(root, 3600)
    report = support.check_root(root)
    assert report["supported"].eq(False).all()


def test_a_partial_coverage_table_is_refused_rather_than_read(tmp_path):
    root = _root_with_epochs_only(tmp_path)
    shards = root / "wearables" / "coverage" / "coverage_3600s"
    shards.mkdir(parents=True)
    pd.DataFrame({"participant_id": ["p1"], "shard_idx": [0]}).to_parquet(shards / "index.parquet")
    (shards / "shard_00000.parquet").write_bytes(b"never opened")
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=3600) == "partial"
    with pytest.raises(support.NotSupported, match="partial"):
        support.read_coverage(root, 3600)


def test_a_class_missing_from_a_part_is_refused_naming_the_part():
    frame = pd.DataFrame({"outer_fold": pd.array([0, 0, 1], dtype="Int64"),
                          "target": pd.array(["case", "control", "control"], dtype="string")})
    with pytest.raises(support.NotSupported, match=r"part 1 has no unit of \['case'\]"):
        support._check_folds(frame, _spec(), 2)


def test_the_task_layer_imports_no_torch():
    code = ("import sys; import riseup.models.tasks.support; "
            "assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_an_unfrozen_split_is_an_answer_not_a_crash(tmp_path):
    root = _root_with_epochs_only(tmp_path)
    (root / "splits").mkdir()
    pd.DataFrame({"participant_id": ["p1", "p2"], "pretrain_set": ["pretrain_held_out", "pretrain_held_out"],
                  "task_fold": [0, 1]}).to_parquet(root / "splits" / "study_v1.parquet")
    report = support.check_spec(root, _spec())
    assert not report.supported and "not frozen" in report.reason


def test_check_root_offers_a_split_drawn_from_fractions_alone_as_build_task_runs_on_it(tmp_path):
    pytest.importorskip("sklearn")
    from tests.models.test_protocols_on_a_root import LABELLING, SPLIT, TASK, _split_main, write_root

    root = write_root(tmp_path / "root", n_parts=3)
    for path in (root / "splits").iterdir():
        if path.name.startswith(SPLIT):
            path.unlink()
    assert _split_main(["--data-root", root, "--name", "frac_v1", "--seed", 0,
                        "--fractions", "fit=0.5,select=0.25,evaluate=0.25"]) == 0
    frozen = split_files.read_frozen_split(root, "frac_v1")
    assert frozen.subsets_frozen and not frozen.folds_frozen  # task sets, no parts

    assert support.check_spec(root, spec.load({**TASK, "split": "frac_v1"})).supported
    row = support.check_root(root).set_index(["labelling", "task"]).loc[(LABELLING, "trait_supervised")]
    assert row["supported"], row["reason"]


def test_the_splits_support_reads_are_the_ones_split_files_lists(tmp_path, monkeypatch):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    frame = pd.DataFrame({"participant_id": [f"p{i}" for i in range(6)], "pretrain_set": ["pretrain_held_out"] * 6,
                          "task_fold": [0, 1, 2, 0, 1, 2]})
    # A split may be named like another's matched sets: with no "ep" beside it, "ep_matching" is a split.
    split_files.freeze_split(tmp_path, "ep_matching", frame, provenance={})
    # A split frozen under the legacy record, which names it.
    split_files.freeze_split(tmp_path, "legacy", frame, provenance={})
    own = tmp_path / "splits" / split_files.frozen_record_file("legacy")
    record = {**json.loads(own.read_text(encoding="utf-8")), "split": "legacy"}
    (tmp_path / "splits" / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    own.unlink()
    assert split_files.list_splits(tmp_path) == ["ep_matching", "legacy"]
    assert support.frozen_split_names(tmp_path) == ["ep_matching", "legacy"]

    # Everything but the splits answered, so the split listing is the only question asked.
    monkeypatch.setattr(support, "coverage_resolutions",
                        lambda root, filesystem=None: {3600: canonical.STATE_COMPLETE})
    monkeypatch.setattr(support.labels, "list_labellings",
                        lambda root, filesystem=None: pd.DataFrame({"name": ["status"]}))
    monkeypatch.setattr(support.labels, "read_catalogue",
                        lambda root, filesystem=None: {"files": {"status.parquet": {
                            "states": ["case", "control"], "control_states": ["control"]}}})
    row = support.check_root(tmp_path).set_index(["labelling", "task"]).loc[("status", "trait_supervised")]
    assert row["supported"], row["reason"]


def test_the_fold_hint_names_a_shorter_unit_only_when_a_class_has_no_unit_at_all():
    """With every class present somewhere, the remedy is the split, not a shorter unit."""
    uneven = pd.DataFrame({"outer_fold": pd.array([0, 0, 1], dtype="Int64"),
                           "target": pd.array(["case", "control", "control"], dtype="string")})
    with pytest.raises(support.NotSupported) as caught:
        support._check_folds(uneven, _spec(), 2)
    assert "--stratify-labelling" in str(caught.value) and "shorter unit.length" not in str(caught.value)

    empty = pd.DataFrame({"outer_fold": pd.array([0, 1], dtype="Int64"),
                          "target": pd.array(["control", "control"], dtype="string")})
    with pytest.raises(support.NotSupported) as caught:
        support._check_folds(empty, _spec(), 2)
    assert "shorter unit.length" in str(caught.value) and "--stratify-labelling" not in str(caught.value)


def test_the_fold_hint_reads_the_freeze_record_when_the_split_is_already_stratified():
    """Stratified on the spec's own labelling, the remedy is fewer folds or a merged class."""
    s = _spec()
    uneven = pd.DataFrame({"outer_fold": pd.array([0, 0, 1], dtype="Int64"),
                           "target": pd.array(["case", "control", "control"], dtype="string")})
    record = {"provenance": {"strategy": "random", "stratified_on": {"labelling": s.labelling,
                                                                     "label_source_version": "x"}}}
    assert support._stratified_on(record) == s.labelling
    with pytest.raises(support.NotSupported) as caught:
        support._check_folds(uneven, s, 2, stratified_labelling=support._stratified_on(record))
    message = str(caught.value)
    assert "already stratified" in message and "--n-folds" in message and "merge the class" in message
    assert "--stratify-labelling" not in message
    # Stratified on another labelling, or not at all: the remedy is still the stratified split.
    for other in ({"provenance": {"stratified_on": {"labelling": "another"}}},
                  {"provenance": {"stratified_on": None}}, {}, None):
        with pytest.raises(support.NotSupported, match="--stratify-labelling"):
            support._check_folds(uneven, s, 2, stratified_labelling=support._stratified_on(other))

def test_units_per_length_counts_the_grid_from_the_coverage_table(tmp_path):
    """What each L holds, before any spec is written; longer units never hold more."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from viz import _fixtures as fx

    root = fx.write_root(tmp_path / "nk")
    table = support.units_per_length(root, [1, 2, 7, 400], epoch_length_s=60, max_gap_days=0)
    assert list(table.columns) == list(support.UNITS_PER_LENGTH_COLUMNS)
    assert list(table["length"]) == [1, 2, 7, 400] and (table["step_size"] == table["length"]).all()
    assert table["n_units"].iloc[0] > 0 and table["n_units"].is_monotonic_decreasing
    assert table["n_units"].iloc[-1] == 0 and table["n_participants"].iloc[-1] == 0
    assert list(table["circadian_applicable"]) == [False, False, True, True]
    grid = units.unit_grid(
        support.read_coverage(root, 60),
        spec.UnitSpec(epoch_length_s=60, length=1, step_size=1, max_gap_days=0, anchor="calendar"),
        deployment_regime=canonical.dataset_deployment_regime(root))
    assert table["n_units"].iloc[0] == len(grid)
    with pytest.raises(ValueError, match=">= 1"):
        support.units_per_length(root, [0], epoch_length_s=60, max_gap_days=0)


def _varied_epochs(ids):
    """Hourly epochs over twelve days with the shapes a grid clips on: second sessions, a two-day hole,
    an incomplete first day and an incomplete last one."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from viz import _fixtures as fx

    epochs = fx.make_epochs(ids, n_days=12, epoch_length_s=3600)
    hours = (epochs["timestamp"] - pd.Timestamp("2026-03-02")) // pd.Timedelta(1, "h")
    person = epochs["participant_id"].map({pid: i for i, pid in enumerate(ids)})
    epochs["session_id"] = epochs["session_id"].mask((person % 2 == 0) & (hours >= 6 * 24), "ses-02")
    drop = ((person % 3 == 0) & hours.between(2 * 24, 4 * 24 - 1)) | ((person % 4 == 1) & (hours < 10)) \
        | ((person % 5 == 2) & (hours >= 12 * 24 - 30))
    return epochs.loc[~drop].reset_index(drop=True)


def test_units_per_length_counts_shard_by_shard_exactly_as_over_the_whole_table(tmp_path, monkeypatch):
    """A sharded coverage table is counted one shard at a time,
    never holding more than one shard's people, and every count equals the whole table's."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from viz import _fixtures as fx

    ids = fx.participant_ids(10)
    epochs = _varied_epochs(ids)
    roots = {}
    for layout, per_shard in (("single", None), ("sharded", 4)):
        root = fx.write_root(tmp_path / layout, n_participants=10, declare_regime=True, with_store=False)
        canonical.write_canonical_tables({"epochs": epochs}, root, persons_per_shard=per_shard)
        roots[layout] = root
    assert canonical.canonical_table_state(roots["sharded"], "coverage", epoch_length_s=3600) == "complete"
    shards = canonical.cohort_participants(roots["sharded"], "coverage", epoch_length_s=3600)
    assert shards["shard_idx"].nunique() == 3

    reads = []
    original = canonical.read_canonical_tables

    def recording(*args, **kwargs):
        reads.append(len(kwargs["participant_ids"]))
        return original(*args, **kwargs)

    whole = support.read_coverage(roots["single"], 3600)
    regime = canonical.dataset_deployment_regime(roots["single"])
    lengths = [1, 2, 3, 7, 12]
    for gap in (0, 1, 2):
        monkeypatch.setattr(canonical, "read_canonical_tables", recording)
        reads.clear()
        sharded = support.units_per_length(roots["sharded"], lengths, epoch_length_s=3600, max_gap_days=gap)
        assert reads == [4, 4, 2]  # one read per shard, each of that shard's people only
        single = support.units_per_length(roots["single"], lengths, epoch_length_s=3600, max_gap_days=gap)
        monkeypatch.setattr(canonical, "read_canonical_tables", original)
        pd.testing.assert_frame_equal(sharded, single)
        for row in single.itertuples():
            grid = units.unit_grid(whole, spec.UnitSpec(epoch_length_s=3600, length=row.length, step_size=row.length,
                                                        max_gap_days=gap, anchor="calendar"),
                                   deployment_regime=regime)
            assert row.n_units == len(grid)
            assert row.n_participants == grid["participant_id"].nunique()
            assert row.n_sessions == len(grid[["participant_id", "session_id"]].drop_duplicates())
    assert single["n_sessions"].iloc[0] > single["n_participants"].iloc[0] > 0  # second sessions counted
