"""``riseup.experiments.cluster_comparisons``: a recorded clustering compared with a label file chosen afterwards.

On the clustering root of :mod:`tests.experiments._analyse_roots` (36 invented people in three parts;
``single_split``, ``nested_cv``, ``descriptive`` and an unlabelled clustering, each recorded), with label
files the experiments never named: ``sex`` (span mode, as ``riseup.run.labels`` places it) and
``sex_by_session`` (session mode). What it pins:

- under each protocol and with each mode, the AMI and ARI recorded are scikit-learn's on the people read,
  on the side the record scored (``task_evaluate``, each outer round's evaluate part, everyone);
- case-control reads no AMI or ARI, and the odds ratios are the contingency table's;
- the sampling flags read back as they were written, the column form's values as the split column's type;
- each refusal: no person on the side read holding a category, a value file, the clustering's own labelling,
  a column the split lacks or a value nobody holds, a column on a clustering with no split, the units moved;
- nothing under ``analysis/ex-…/`` or ``runs/`` changes, nothing that chooses lists a comparison;
- a label file rewritten since gives another id and leaves the old record ``changed``; gone, ``missing``;
- an experiment recorded before this change still compares, its id unchanged.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from riseup.analysis import clustering
from riseup.analysis import leaderboard
from riseup.analysis.io import results
from riseup.experiments import cluster_comparisons as cc
from riseup.experiments import readers
from riseup.models import schema
from riseup.models.tasks import spec as task_spec
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr

#: The fixture's experiment ids as the code before cluster comparisons gives them: a comparison moves no id. An id
#: reads the version of the circadian formulas its feature set was computed with (``CIRCADIAN_DEFINITIONS``), so a new
#: version moves all four, and they are pinned again: check first that the version alone moved them.
IDS_BEFORE = {"single": "ex-df00d2e3cc1911db", "nested": "ex-2cb294fa50bd59af",
              "descriptive": "ex-e6398c8e5e15d528", "unlabelled": "ex-28124ef21d77fa2b"}


def write_session_labels(root: pathlib.Path, name: str = "sex_by_session") -> None:
    """A session-mode state label file: each person's sex on each of their recording sessions."""
    coverage = pd.read_parquet(next((root / "wearables").rglob("coverage_*.parquet")))
    sessions = coverage[["participant_id", "session_id"]].drop_duplicates().reset_index(drop=True)
    sex = pd.read_parquet(root / "participants.parquet").set_index("participant_id")["sex"]
    sessions["label_state"] = [str(sex.loc[p]) for p in sessions["participant_id"]]
    sessions.astype({"participant_id": "string", "session_id": "string", "label_state": "string"}).to_parquet(
        root / "labels" / f"{name}.parquet", index=False)


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> ar.ClusteringRoot:
    found = ar.clustering_root(tmp_path_factory.mktemp("cluster-comparisons"))
    write_session_labels(found.root)
    return found


def _copy(made: ar.ClusteringRoot, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the root to change, without the comparisons other tests wrote on it."""
    root = pathlib.Path(shutil.copytree(made.root, tmp_path / "root"))
    for directory in (root / "analysis").glob("cc-*"):
        shutil.rmtree(directory)
    return root


def _plan(root, analysis_id, labelling="sex", sampling="population", **kwargs) -> cc.ClusterComparisonPlan:
    return cc.plan_cluster_comparison(root, analysis_id, labelling, sampling=sampling, **kwargs)


def _hashes(root: pathlib.Path) -> dict[str, str]:
    """Every file of the experiments' records and of the run tree, by path: their bytes' hashes."""
    files = [p for p in (root / "runs").rglob("*") if p.is_file()]
    files += [p for d in (root / "analysis").glob("ex-*") for p in d.rglob("*") if p.is_file()]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def _people_read(found: readers.Clusters, states: pd.DataFrame, rung: str, fold: int) -> pd.DataFrame:
    """Each person on the side read in one category and one cluster: their cluster and category, computed here
    from the rebuilt assignments and the label file (participant-level task: one key per person)."""
    rows = found.rows
    mine = rows.loc[(rows["rung"] == rung).to_numpy() & (rows["fold"].astype(int) == fold).to_numpy()
                    & (rows["output"] == schema.ASSIGNMENT_OUTPUT).to_numpy()]
    clusters = mine.set_index(mine["participant_id"].astype(str))["value"].astype(int)
    held = states.assign(participant_id=states["participant_id"].astype(str)).groupby("participant_id")["state"]
    one = held.agg(lambda s: s.iloc[0] if s.notna().all() and s.nunique() == 1 else None).dropna()
    people = sorted(set(clusters.index) & set(one.index))
    return pd.DataFrame({"cluster": clusters.loc[people].to_numpy(), "category": one.loc[people].to_numpy()},
                        index=people)


@pytest.mark.parametrize("which", ["single", "nested", "descriptive", "unlabelled"])
@pytest.mark.parametrize("labelling", ["sex", "sex_by_session"])
def test_ami_and_ari_are_scikit_learns_on_the_people_read(made, which, labelling):
    analysis_id = getattr(made, which)
    plan = _plan(made.root, analysis_id, labelling)
    record, _ = cc.compare_clusters(plan, overwrite=True)
    assert record["labelling_mode"] == ("span" if labelling == "sex" else "session")
    assert record["side"] == results.CLUSTER_COMPARISON_SIDES[record["protocol"]]
    found = plan.clusters
    assert {r["rung"] for r in record["readings"]} == set(found.rows["rung"])  # every rung, the floor included
    for reading in record["readings"]:
        people = _people_read(found, plan.states, reading["rung"], reading["fold"])
        overlap = reading["overlap"]
        assert overlap["n_read"] == len(people)
        assert overlap["ami"] == pytest.approx(adjusted_mutual_info_score(people["category"], people["cluster"]))
        assert overlap["ari"] == pytest.approx(adjusted_rand_score(people["category"], people["cluster"]))
    folds = {r["fold"] for r in record["readings"]}
    assert folds == ({0, 1, 2} if which == "nested" else {0})
    assert {row["fold"] for row in record["scores"]} == {*(str(f) for f in folds), schema.FOLD_ALL}
    side = {"single": 12, "nested": kr.N_PEOPLE, "descriptive": kr.N_PEOPLE, "unlabelled": 12}[which]
    assert record["funnel"] == {"in_file": kr.N_PEOPLE, "clustered": side, "on_side": side}
    assert results.read_cluster_comparison(made.root, record["comparison_id"]) == record


def test_case_control_reads_no_ami_and_the_odds_ratios_are_the_tables(made):
    plan = _plan(made.root, made.descriptive, sampling="case-control")
    assert plan.reference_category == "M"  # the first category in the file's order (kp000 is M)
    record, _ = cc.compare_clusters(plan, overwrite=True)
    assert record["representative"] is None and record["sampling"] == "case-control"
    assert record["reference_category"] == "M" and record["scores"] == []
    for reading in record["readings"]:
        overlap = reading["overlap"]
        assert overlap["ami"] is None and overlap["ari"] is None and overlap["enrichment"] == []
        assert overlap["n_read"] == kr.N_PEOPLE and sum(overlap["class_mix"].values()) == kr.N_PEOPLE
        cells = {(c["cluster"], c["state"]): c["n"] for c in overlap["contingency"]}
        clusters = sorted({k for k, _ in cells})
        for ratio in overlap["odds_ratios"]:
            k = ratio["cluster"]
            assert ratio["a"] == cells.get((k, "F"), 0) and ratio["c"] == cells.get((k, "M"), 0)
            assert ratio["b"] == sum(cells.get((j, "F"), 0) for j in clusters if j != k)
            if ratio["odds_ratio"] is not None:
                assert ratio["odds_ratio"] == pytest.approx(ratio["a"] * ratio["d"] / (ratio["b"] * ratio["c"]))
                assert ratio["ci_low"] < ratio["odds_ratio"] < ratio["ci_high"]
        assert {r["category"] for r in overlap["column_shares"]} == {"F", "M"}
    other = _plan(made.root, made.descriptive, sampling="case-control", reference_category="F")
    assert other.comparison_id != plan.comparison_id  # another reference reads other odds ratios


def test_a_comparison_reads_its_intervals_at_the_experiments_one_alpha(monkeypatch):
    """The central interval is named once (``analysis.experiment.ALPHA``): the experiment's defaults and the
    clusterings' are it, and a comparison reads it, so its intervals are the experiment's own."""
    import inspect

    from riseup.analysis import experiment as evaluation
    from riseup.analysis import importance

    for function in (evaluation.evaluate, clustering.overlap, clustering.grouping_readings):
        assert inspect.signature(function).parameters["alpha"].default == evaluation.ALPHA == 0.05, function
    assert importance.ALPHA == evaluation.ALPHA  # an importance's interval reads as the experiment's tables do
    monkeypatch.setattr(evaluation, "ALPHA", 0.1)
    assert cc._evaluate_alpha() == 0.1


def test_the_sampling_flags_read_back_as_written():
    for answer in (None, "all", {"column": "recruited", "values": ["community", "a,b=c"]}):
        assert cc.parse_sampling_arguments(cc.sampling_arguments(answer)) == answer
    held = task_spec.Representative(column="test_reason", values=("core",))
    assert cc.sampling_arguments(held) == ["--sampling", "column", "--sampling-column", "test_reason",
                                           "--sampling-value", "core"]
    with pytest.raises(ValueError, match="needs --sampling-column"):
        cc.parse_sampling("column", "c", [])
    with pytest.raises(ValueError, match="go with --sampling column"):
        cc.parse_sampling("population", "c", ["v"])
    with pytest.raises(ValueError):
        cc.parse_sampling("everyone")


def test_the_column_forms_values_are_read_as_the_split_columns_type(made):
    plan = _plan(made.root, made.single, sampling="column", sampling_column="task_fold",
                 sampling_values=["0", "2", "0"])
    assert plan.representative == {"column": "task_fold", "values": [0, 2]} and plan.sampling == "column"
    record, _ = cc.compare_clusters(plan, overwrite=True)
    assert record["representative"] == {"column": "task_fold", "values": [0, 2]}
    reading = record["readings"][0]["overlap"]
    assert reading["n_representative"] == 12 and reading["ami"] is not None  # task_evaluate is part 0
    same = _plan(made.root, made.single, sampling="column", sampling_column="task_fold", sampling_values=["2", "0"])
    assert same.comparison_id == plan.comparison_id  # the parsed answer is hashed, never the command's text
    nobody = _plan(made.root, made.single, sampling="column", sampling_column="task_fold", sampling_values=["1"])
    marked = cc.compare_clusters(nobody, overwrite=True)[0]["readings"][0]["overlap"]
    assert marked["n_representative"] == 0 and marked["ami"] is None and marked["n_read"] == 0


@pytest.mark.parametrize("kwargs, words", [
    ({"sampling": "column", "sampling_column": "no_such", "sampling_values": ["x"]}, "has no column 'no_such'"),
    ({"sampling": "column", "sampling_column": "task_fold", "sampling_values": ["7"]}, "holds '7'"),
    ({"sampling": "case-control", "reference_category": "X"}, "reference category 'X'"),
])
def test_an_answer_the_split_or_file_cannot_give_is_refused(made, kwargs, words):
    with pytest.raises(cc.ComparisonRefused, match=words):
        _plan(made.root, made.single, **kwargs)


def test_bad_arguments_are_value_errors_not_refusals(made):
    for kwargs in ({"sampling": "population", "reference_category": "M"},
                   {"sampling": "column", "sampling_column": "task_fold"}):
        with pytest.raises(ValueError) as caught:
            _plan(made.root, made.single, **kwargs)
        assert not isinstance(caught.value, cc.ComparisonRefused)
    with pytest.raises(ValueError, match="ex-<16 hex>"):
        _plan(made.root, "cc-0123456789abcdef")


def test_the_clusterings_own_labelling_a_value_file_and_an_unknown_experiment_are_refused(made):
    with pytest.raises(cc.ComparisonRefused, match="the clustering's own labelling"):
        _plan(made.root, made.single, kr.LABELLING)
    ar.write_value_labels(made.root, "age")
    try:
        with pytest.raises(cc.ComparisonRefused, match="--bands"):
            _plan(made.root, made.single, "age")
    finally:
        (made.root / "labels" / "age.parquet").unlink()
    with pytest.raises(cc.ComparisonRefused, match="no experiment"):
        _plan(made.root, "ex-0000000000000000")
    with pytest.raises(cc.ComparisonRefused, match="no label file"):
        _plan(made.root, made.single, "no_such_file")


def test_a_file_nobody_on_the_side_read_holds_a_category_in_is_refused_with_the_counts(made, tmp_path):
    root = _copy(made, tmp_path)
    rows = pd.read_parquet(root / "labels" / "sex.parquet")
    held_out = {pid for i, pid in enumerate(kr.people()) if kr.part_of(i) == 0}  # task_evaluate's people
    rows.loc[~rows["participant_id"].isin(held_out)].to_parquet(root / "labels" / "fit_only.parquet", index=False)
    rows.loc[rows["participant_id"].isin(held_out)].to_parquet(root / "labels" / "evaluate_only.parquet", index=False)
    with pytest.raises(cc.ComparisonRefused, match=r"of its 24 people, 0 were assigned there \(12 people in all\)"):
        _plan(root, made.single, "fit_only")
    assert _plan(root, made.single, "evaluate_only").funnel == {"in_file": 12, "clustered": 12, "on_side": 12}


def test_a_column_on_a_clustering_with_no_split_is_refused(tmp_path):
    from riseup import experiments

    root = kr.write_root(tmp_path / "root", split=False)
    kr.build_features(root)
    ar.write_sex_labels(root)
    task = {"task": "trait_unsupervised", "labelling": None, "split": None, "unit": dict(kr.TASK["unit"])}
    path = ar._clustering_spec(tmp_path / "specs", "nosplit", {"kmeans": ar.KMEANS}, task=task,
                               protocol="descriptive", metrics=("silhouette",))
    analysis_id = experiments.run(root, path, progress=False).scored["analysis_id"]
    with pytest.raises(cc.ComparisonRefused, match="no split"):
        _plan(root, analysis_id, sampling="column", sampling_column="sex", sampling_values=["F"])
    assert _plan(root, analysis_id, sampling="population").funnel["on_side"] == kr.N_PEOPLE


def test_units_moved_since_the_record_are_refused(made, tmp_path):
    root = _copy(made, tmp_path)
    rows = pd.read_parquet(root / "labels" / f"{kr.LABELLING}.parquet")
    rows.loc[rows["participant_id"] != "kp000"].to_parquet(root / "labels" / f"{kr.LABELLING}.parquet", index=False)
    with pytest.raises(cc.ComparisonRefused, match="Run it again") as caught:
        _plan(root, made.single)
    assert isinstance(caught.value.__cause__, readers.RecordMoved)


def test_a_comparison_writes_nothing_under_the_experiments_or_runs_and_nothing_that_chooses_reads_it(made, tmp_path):
    root = _copy(made, tmp_path)
    before = _hashes(root)
    nodes = leaderboard.recorded_task_nodes(root)
    views = {node: leaderboard.experiments_view(root, node) for node in nodes["task_node"]}
    experiments_before = results.list_experiments(root)
    record, directory = cc.compare_clusters(_plan(root, made.nested), overwrite=False)
    assert _hashes(root) == before  # byte-identical: the ex- records and the run tree
    assert sorted(p.name for p in pathlib.Path(directory).iterdir()) == [results.RECORD]
    assert results.list_experiments(root) == experiments_before  # a cc- directory is no experiment
    pd.testing.assert_frame_equal(leaderboard.recorded_task_nodes(root), nodes)
    for node, view in views.items():
        pd.testing.assert_frame_equal(leaderboard.experiments_view(root, node), view)
    assert results.list_cluster_comparisons(root) == [record["comparison_id"]]
    with pytest.raises(ValueError, match="already recorded"):
        cc.compare_clusters(_plan(root, made.nested))


def test_a_rewritten_label_file_is_another_comparison_and_the_old_one_reads_changed(made, tmp_path):
    root = _copy(made, tmp_path)
    first, _ = cc.compare_clusters(_plan(root, made.single), created="2026-11-20T10:00:00.000000+00:00")
    listed = readers.cluster_comparisons(root, made.single)
    assert [(r["comparison_id"], r["label_file"], r["stale"]) for r in listed] == [
        (first["comparison_id"], "current", False)]
    rows = pd.read_parquet(root / "labels" / "sex.parquet")
    rows.loc[rows["participant_id"] == "kp000", "label_state"] = "F"
    rows.to_parquet(root / "labels" / "sex.parquet", index=False)
    second, _ = cc.compare_clusters(_plan(root, made.single), created="2026-11-20T11:00:00.000000+00:00")
    assert second["comparison_id"] != first["comparison_id"]
    assert second["label_source_version"] != first["label_source_version"]
    listed = readers.cluster_comparisons(root, made.single)
    assert [(r["comparison_id"], r["label_file"], r["stale"]) for r in listed] == [
        (second["comparison_id"], "current", False), (first["comparison_id"], "changed", True)]
    (root / "labels" / "sex.parquet").unlink()
    assert {r["label_file"] for r in readers.cluster_comparisons(root, made.single)} == {"missing"}
    assert readers.cluster_comparisons(root, made.nested) == []  # none of that clustering's


def test_the_reader_lists_newest_first_ties_by_id_and_never_an_orphan(made, tmp_path):
    root = _copy(made, tmp_path)
    same = "2026-11-20T10:00:00.000000+00:00"
    ids = [cc.compare_clusters(_plan(root, made.descriptive, labelling), created=same)[0]["comparison_id"]
           for labelling in ("sex", "sex_by_session")]
    later = cc.compare_clusters(_plan(root, made.descriptive, sampling="case-control"),
                                created="2026-11-21T10:00:00.000000+00:00")[0]["comparison_id"]
    listed = [r["comparison_id"] for r in readers.cluster_comparisons(root, made.descriptive)]
    assert listed == [later, *sorted(ids)]
    (root / "analysis" / made.descriptive / results.RECORD).unlink()  # the experiment's record gone: orphans
    assert readers.cluster_comparisons(root, made.descriptive) == []


def test_an_experiment_recorded_before_this_change_still_compares_with_its_id_unchanged(made, tmp_path):
    assert {k: getattr(made, k) for k in IDS_BEFORE} == IDS_BEFORE
    root = _copy(made, tmp_path)
    path = root / "analysis" / made.single / results.RECORD
    record = json.loads(path.read_text(encoding="utf-8"))
    # As the code before this change wrote it: no case-control readings in its groupings' overlaps.
    for entry in record["clustering"]["groupings"]:
        for key in ("column_shares", "odds_ratios", "n_representative"):
            entry.pop(key, None)
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    assert results.compute_experiment_id(record) == made.single
    compared, _ = cc.compare_clusters(_plan(root, made.single))
    assert compared["analysis_id"] == made.single and compared["readings"]


def test_the_instant_reading_of_a_named_grouping_is_unchanged_by_comparisons(made):
    found = readers.clusters(made.root, made.single)
    named = readers.overlap_with(made.root, found, "sex")
    assert not named.scores.empty and all(o.note is None for o in named.overlaps.values())
    assert np.isfinite(named.scores["value"]).all()


def test_force_full_read_lifts_the_budget_on_the_clusterings_sources(made, tmp_path):
    from riseup.preprocessing.io import budget

    root = _copy(made, tmp_path)
    # A budget the split file fits under and the clustering's sources do not: the split is held to it whatever
    # force says (a split over the budget is no split), the sources the clustering is planned from are not.
    small = (root / "splits" / f"{kr.SPLIT}.parquet").stat().st_size
    with pytest.raises(budget.OverBudget):
        readers.clusters(root, made.single, byte_budget=small)
    assert not readers.clusters(root, made.single, byte_budget=small, force_full_read=True).rows.empty
    with pytest.raises(budget.OverBudget):
        _plan(root, made.single, byte_budget=small)
    forced = _plan(root, made.single, byte_budget=small, force_full_read=True)
    assert forced.funnel == {"in_file": kr.N_PEOPLE, "clustered": 12, "on_side": 12}


def test_an_unreadable_comparison_is_left_out_with_a_warning_and_the_others_still_list(made, tmp_path):
    root = _copy(made, tmp_path)
    kept = cc.compare_clusters(_plan(root, made.single))[0]["comparison_id"]

    def write(comparison_id: str, text: str) -> None:
        directory = root / "analysis" / comparison_id
        directory.mkdir()
        (directory / results.RECORD).write_text(text, encoding="utf-8", newline="\n")

    write("cc-aaaaaaaaaaaaaaaa", "{ not json")  # names no clustering: warned of in every listing
    write("cc-bbbbbbbbbbbbbbbb", json.dumps({"analysis_id": made.single, "kind": "cluster_comparison"}))
    write("cc-cccccccccccccccc", json.dumps({"analysis_id": made.nested}))  # another clustering's: not warned of here
    with pytest.warns(UserWarning, match="cannot be read and is left out") as caught:
        listed = readers.cluster_comparisons(root, made.single)
    assert [r["comparison_id"] for r in listed] == [kept]
    named = sorted(str(w.message).split()[2] for w in caught if "left out" in str(w.message))
    assert named == ["cc-aaaaaaaaaaaaaaaa", "cc-bbbbbbbbbbbbbbbb"]
    assert results.list_cluster_comparisons(root, analysis_id=made.single) == sorted([kept, "cc-bbbbbbbbbbbbbbbb"])
