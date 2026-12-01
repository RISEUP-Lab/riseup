"""``riseup.experiments.readers`` on a clustering: its clusters rebuilt, read against any label file, its criteria.

The Results tab reads a finished clustering
experiment's clusters on its held-out side and their overlap with **any** label file on the
root, refitting nothing. What it pins, on the clustering root of
:mod:`tests.experiments._analyse_roots`:

- the rebuilt assignments are the ones the record was scored on: a grouping the spec named reads
  **exactly** as the record's results table holds it, under ``single_split`` and per held-out part
  under ``nested_cv``;
- a label file the spec never named reads the same way, a value label file and an absent one are
  refused;
- ``descriptive`` is read on everyone, marked; a clustering with no labelling is marked not validated;
- the label-free criteria are the record's own, a floor's absent; the record's groupings are offered first;
- the spec read back from a descriptive or unlabelled record loads (it ran).
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis import clustering
from riseup.analysis.io import results as results_io
from riseup.experiments import readers
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> ar.ClusteringRoot:
    return ar.clustering_root(tmp_path_factory.mktemp("readers-clustering"))


def _recorded(root, analysis_id, stratum: str, subset) -> pd.DataFrame:
    table = results_io.read_experiment(root, analysis_id).results
    mask = table["stratum"] == stratum
    mask &= table["task_set"].isna() if subset is None else (table["task_set"] == subset)
    return table.loc[mask.to_numpy(dtype=bool)].set_index(["rung", "fold", "metric"]).sort_index()


def _assert_same(reading: clustering.GroupingReading, recorded: pd.DataFrame) -> None:
    mine = reading.scores.set_index(["rung", "fold", "metric"]).sort_index()
    # Under nested_cv the results also hold the procedure's row (each part read by the rung its round chose): not
    # a rung's, and not rebuilt.
    recorded = recorded.loc[recorded.index.get_level_values("rung").isin(set(reading.scores["rung"]))]
    assert list(mine.index) == list(recorded.index) and len(mine)
    for column in ("value", "ci_low", "ci_high", "n_participants"):
        pd.testing.assert_series_equal(mine[column].astype("float64"), recorded[column].astype("float64"),
                                       check_names=False, atol=1e-12, rtol=0)


def test_a_single_split_clustering_is_read_on_test_evaluate_and_its_named_grouping_reads_as_recorded(made):
    found = readers.clusters(made.root, made.single)
    assert found.scored_on == "task_evaluate" and found.protocol == "single_split"
    assert set(found.rows["rung"]) == {"kmeans", "gmm"} and set(found.rows["task_set"]) == {"task_evaluate"}
    assert found.groupings == (kr.LABELLING, "sex") and found.labelling == kr.LABELLING
    assert found.validated and found.descriptive is None
    sizes = clustering.cluster_sizes(found.rows, level=found.level)
    assert sizes.groupby("rung")["n_keys"].sum().eq(12).all()  # task_evaluate's twelve people, each assigned
    for name in ("sex", kr.LABELLING):
        _assert_same(readers.overlap_with(made.root, found, name),
                     _recorded(made.root, made.single, clustering.grouping_stratum(name), "task_evaluate"))


def test_any_label_file_on_the_root_is_read_against_the_clusters_refitting_nothing(made, tmp_path):
    ar.write_sex_labels(made.root, name="sex_again")  # a label file the spec never named, made after it ran
    try:
        found = readers.clusters(made.root, made.single)
        before = sorted(p.name for p in (made.root / "runs").rglob("*") if p.is_file())
        reading = readers.overlap_with(made.root, found, "sex_again")
        after = sorted(p.name for p in (made.root / "runs").rglob("*") if p.is_file())
        assert before == after  # nothing written, nothing fitted
        named = readers.overlap_with(made.root, found, "sex")
        # The task's answer to how its people were chosen says nothing of a file it never
        # named, so no AMI or ARI is read there; the table is the named file's, and a cluster comparison asks.
        assert reading.scores.empty and not named.scores.empty
        for key, unnamed in reading.overlaps.items():
            assert unnamed.ami is None and unnamed.ari is None and unnamed.note == clustering.UNNAMED_GROUPING
            assert unnamed.contingency == named.overlaps[key].contingency
            assert unnamed.enrichment == [] and unnamed.column_shares  # read as case-control: no share, no AMI
            assert named.overlaps[key].note != clustering.UNNAMED_GROUPING
        table = clustering.contingency_table(reading.overlaps[("kmeans", 0)])
        assert int(table.to_numpy().sum()) == 12
        # A recorded reading (Overlap.record()) lays out the same table.
        pd.testing.assert_frame_equal(clustering.contingency_table(reading.overlaps[("kmeans", 0)].record()), table)
    finally:
        (made.root / "labels" / "sex_again.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        readers.overlap_with(made.root, found, "no_such_labelling")


def test_a_value_label_file_is_refused_as_a_grouping(made):
    from riseup.preprocessing.outcomes import labels

    ar.write_value_labels(made.root, "a_number")
    try:
        assert labels.read_labelling(made.root, "a_number").kind == "value"  # a readable value file
        with pytest.raises(ValueError, match="a grouping is a partition into states"):
            readers.overlap_with(made.root, readers.clusters(made.root, made.single), "a_number")
    finally:
        (made.root / "labels" / "a_number.parquet").unlink()


def test_a_nested_clustering_is_read_on_each_held_out_part_as_recorded(made):
    found = readers.clusters(made.root, made.nested)
    assert found.scored_on is None and found.rows["task_set"].isna().all()
    assert sorted(set(found.rows["fold"].astype(int))) == list(range(kr.N_PARTS))
    sizes = clustering.cluster_sizes(found.rows, level=found.level)
    assert sizes.groupby("fold")["n_keys"].sum().sum() == kr.N_PEOPLE  # every person held out once
    _assert_same(readers.overlap_with(made.root, found, kr.LABELLING),
                 _recorded(made.root, made.nested, clustering.grouping_stratum(kr.LABELLING), None))


def test_a_descriptive_clustering_is_read_on_everyone_and_marked(made):
    found = readers.clusters(made.root, made.descriptive)
    assert found.scored_on == "descriptive" and found.descriptive == clustering.DESCRIPTIVE_MARK
    assert set(found.rows["rung"]) == {"dummy", "kmeans2", "ward"}
    sizes = clustering.cluster_sizes(found.rows, level=found.level)
    assert sizes.groupby("rung")["n_keys"].sum().eq(kr.N_PEOPLE).all()
    _assert_same(readers.overlap_with(made.root, found, "sex"),
                 _recorded(made.root, made.descriptive, clustering.grouping_stratum("sex"), "descriptive"))
    criteria = readers.clustering_criteria(results_io.read_record(made.root, made.descriptive))
    assert list(criteria.columns) == readers.CRITERIA_COLUMNS
    assert set(criteria["rung"]) == {"kmeans2", "ward"}  # the floor reads no column and reports none
    assert {"silhouette", "davies_bouldin", "calinski_harabasz"} <= set(criteria["criterion"])
    assert set(criteria["task_set"]) == {"descriptive"}


def test_a_clustering_without_labelling_is_marked_not_validated_and_reads_its_grouping_without_ami(made):
    found = readers.clusters(made.root, made.unlabelled)
    assert not found.validated and found.labelling is None and found.target_kind == "none"
    assert found.groupings == (kr.LABELLING,)
    reading = readers.overlap_with(made.root, found, kr.LABELLING)
    # No labelling, so no representative sample: the tables are read, AMI and ARI are not.
    assert reading.scores.empty
    overlap = reading.overlaps[("kmeans", 0)]
    assert overlap.note == clustering.NO_REPRESENTATIVE_GROUPING and sum(c["n"] for c in overlap.contingency) == 12


def test_the_record_offers_its_own_groupings_first_and_names_nothing_else(made):
    record = results_io.read_record(made.root, made.single)
    assert readers.grouping_order(record, ["zeta", "sex", kr.LABELLING, "alpha"]) == [
        kr.LABELLING, "sex", "alpha", "zeta"]
    assert readers.grouping_order(record, ["zeta"]) == ["zeta"]  # a grouping gone from the root is not offered


def test_a_supervised_record_is_not_read_as_a_clustering(made, tmp_path):
    root, analysis_id = ar.supervised_root(tmp_path)
    assert not readers.is_clustering(results_io.read_record(root, analysis_id))
    with pytest.raises(ValueError, match="not a clustering"):
        readers.clusters(root, analysis_id)


@pytest.mark.parametrize("which", ["descriptive", "unlabelled"])
def test_the_spec_read_back_from_a_clustering_record_loads_as_it_ran(made, which):
    record = results_io.read_record(made.root, getattr(made, which))
    spec = readers.spec_of_record(record)
    assert experiments.load(spec).raw == record["spec"]
    # Its groupings, recorded beside the spec (outside every identity), are put back: opened from its record, it
    # reads the groupings it read.
    assert spec.get("groupings") and spec["groupings"] == record["spec_source"]["groupings"]
