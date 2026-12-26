"""A clustering's readings.

- ``ami`` and ``ari`` equal scikit-learn's, whole-number weights read as repeated rows; both are
  prevalence-dependent, ``cluster_auroc`` is not; each registers its chance value.
- The label-free criteria are model-reported: registered, never computed here.
- The enrichment and Cramér's V (1 where clusters are people).
- ``overlap``: on a known partition its AMI and ARI equal scikit-learn's over the keys in one
  state, and ``mixed`` (two states among a key's units) and ``unlabelled`` (a unit with no
  state) are counted.
- The positive cluster: the largest share of the positive class, ties by count then index.
- The permutation reading against the control metric's chance: 0 for AMI, 0.5 kept for the rest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skmetrics

from riseup.analysis import clustering, permutation
from riseup.analysis.metrics import get_metric
from riseup.analysis.metrics import clustering as clustering_metrics
from riseup.models import schema

LABELS = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 0])
CLUSTERS = np.array([1, 1, 0, 0, 0, 0, 2, 2, 2, 1])


def test_ami_and_ari_equal_scikit_learns_and_read_weights_as_repeated_rows():
    assert clustering_metrics.adjusted_mutual_information(LABELS, CLUSTERS) == pytest.approx(
        skmetrics.adjusted_mutual_info_score(LABELS, CLUSTERS))
    assert clustering_metrics.adjusted_rand(LABELS, CLUSTERS) == pytest.approx(
        skmetrics.adjusted_rand_score(LABELS, CLUSTERS))
    weights = np.array([2, 0, 1, 1, 3, 1, 1, 1, 0, 2])
    repeated_labels, repeated_clusters = np.repeat(LABELS, weights), np.repeat(CLUSTERS, weights)
    assert clustering_metrics.adjusted_mutual_information(LABELS, CLUSTERS, sample_weight=weights) == pytest.approx(
        skmetrics.adjusted_mutual_info_score(repeated_labels, repeated_clusters))
    assert clustering_metrics.adjusted_rand(LABELS, CLUSTERS, sample_weight=weights) == pytest.approx(
        skmetrics.adjusted_rand_score(repeated_labels, repeated_clusters))
    with pytest.raises(TypeError, match="whole-number"):
        clustering_metrics.adjusted_rand(LABELS, CLUSTERS, sample_weight=np.full(10, 0.5))
    # Invariant to how clusters are numbered (an index means nothing across fits).
    assert clustering_metrics.adjusted_mutual_information(LABELS, (CLUSTERS + 1) % 3) == pytest.approx(
        clustering_metrics.adjusted_mutual_information(LABELS, CLUSTERS))


def test_the_registry_declares_prevalence_dependence_chance_and_the_model_reported_criteria():
    ami, ari, auroc = (get_metric(n, schema.CLUSTERING) for n in ("ami", "ari", "cluster_auroc"))
    assert ami.prevalence_dependent and ari.prevalence_dependent and not auroc.prevalence_dependent
    assert ami.chance == 0.0 and ari.chance == 0.0 and auroc.chance == 0.5
    assert ami.family == "clustering" and auroc.family == "discrimination"
    for name in clustering_metrics.LABEL_FREE:
        metric = get_metric(name, schema.CLUSTERING)
        assert metric.model_reported and metric.fn is None and not metric.prevalence_dependent
    assert get_metric("silhouette", schema.CLUSTERING).selectable
    assert get_metric("log_likelihood", schema.CLUSTERING).selectable
    assert not get_metric("davies_bouldin", schema.CLUSTERING).selectable
    assert not get_metric("davies_bouldin", schema.CLUSTERING).greater_is_better
    # Every existing control metric keeps chance 0.5.
    assert get_metric("auroc", schema.BINARY).chance == 0.5 == permutation.CHANCE
    # A clustering metric belongs to the clustering task alone.
    with pytest.raises((KeyError, ValueError)):
        get_metric("ami", schema.BINARY)


def test_cluster_auroc_reads_the_given_clusters_score():
    y = np.array([1, 1, 0, 0, 1, 0])
    score = np.array([-0.1, -0.5, -3.0, -2.0, -0.2, -0.4])
    assert clustering_metrics.cluster_auroc(y, score) == pytest.approx(skmetrics.roc_auc_score(y, score))
    with pytest.raises(ValueError, match="both classes"):
        clustering_metrics.cluster_auroc(np.ones(4), np.arange(4.0))


def test_enrichment_counts_shares_and_odds_ratios():
    rows = clustering.enrichment([0, 0, 0, 1, 1, 1, 1], ["a", "a", "b", "a", "b", "b", "b"])
    cell = {(r["cluster"], r["class"]): r for r in rows}
    assert cell[(0, "a")]["n"] == 2 and cell[(0, "a")]["n_cluster"] == 3
    assert cell[(0, "a")]["share"] == pytest.approx(2 / 3)
    # Cluster 0 against the rest for class a: (2 * 3) / (1 * 1).
    assert cell[(0, "a")]["odds_ratio"] == pytest.approx(6.0)
    assert cell[(1, "b")]["odds_ratio"] == pytest.approx(6.0)
    # A zero cell: no finite ratio, the counts say why.
    assert clustering.enrichment([0, 0, 1], ["a", "a", "b"])[1]["odds_ratio"] in (None, 0.0)


def test_cramers_v_is_one_where_clusters_are_people_and_none_where_undefined():
    people = ["p1", "p1", "p2", "p2", "p3", "p3"]
    assert clustering.cramers_v([0, 0, 1, 1, 2, 2], people) == pytest.approx(1.0)
    assert clustering.cramers_v([0, 1, 0, 1, 0, 1], people) == pytest.approx(0.0, abs=1e-12)
    assert clustering.cramers_v([0, 0, 0, 0, 0, 0], people) is None


def _assignment_rows(assignment: dict[str, int], *, representative: dict[str, bool] | None = None) -> pd.DataFrame:
    ids = list(assignment)
    return pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"), "output": "assignment",
        "value": [float(assignment[i]) for i in ids],
        "representative": [True if representative is None else representative[i] for i in ids],
    })


def _unit_states(states: dict[str, list[str | None]]) -> pd.DataFrame:
    rows = [(pid, s) for pid, unit_states in states.items() for s in unit_states]
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "state": pd.array([r[1] for r in rows], dtype="string")})


def test_overlap_on_a_known_partition_equals_scikit_learn_and_counts_mixed_and_unlabelled():
    assignment = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1, "f": 0, "g": 1, "h": 0}
    states = _unit_states({
        "a": ["F", "F"], "b": ["F"], "c": ["M", "M", "M"], "d": ["M"], "e": ["F"],
        "f": ["F", "M"],          # two states among its units: mixed
        "g": ["M", None],          # a unit carrying none: unlabelled
        # h has no row at all: unlabelled
    })
    reading = clustering.overlap(_assignment_rows(assignment), states, level="participant", representative=False)
    assert reading.n_keys == 8 and reading.n_mixed == 1 and reading.n_unlabelled == 2 and reading.n_read == 5
    read = ["a", "b", "c", "d", "e"]
    truth = [{"F": 0, "M": 1}[s] for s in ["F", "F", "M", "M", "F"]]
    assert reading.ami == pytest.approx(skmetrics.adjusted_mutual_info_score(truth, [assignment[k] for k in read]))
    assert reading.ari == pytest.approx(skmetrics.adjusted_rand_score(truth, [assignment[k] for k in read]))
    table = {(r["cluster"], r["state"]): r["n"] for r in reading.contingency}
    assert table == {(0, "F"): 2, (1, "M"): 2, (1, "F"): 1, (0, clustering.MIXED): 1,
                     (1, clustering.UNLABELLED): 1, (0, clustering.UNLABELLED): 1}
    assert reading.class_mix == {"F": 3, "M": 2}
    assert reading.participants_by_state == {"F": 3, "M": 2}
    record = reading.record()
    assert "draws" not in record and "ami_interval" not in record  # no draws, no interval in the record


def test_overlap_reads_the_representative_keys_and_none_without_a_representative_sample():
    assignment = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 0, "f": 1}
    states = _unit_states({k: [s] for k, s in zip(assignment, ["x", "x", "y", "y", "y", "x"])})
    representative = {"a": True, "b": True, "c": True, "d": True, "e": False, "f": False}
    reading = clustering.overlap(_assignment_rows(assignment, representative=representative), states,
                                 level="participant", representative=True)
    assert reading.n_read == 4 and reading.ami == pytest.approx(1.0)
    unread = clustering.overlap(_assignment_rows(assignment), states, level="participant", representative=None)
    assert unread.ami is None and unread.ari is None and unread.note == clustering.NO_REPRESENTATIVE_GROUPING
    assert sum(r["n"] for r in unread.contingency) == 6  # the table is recorded all the same


def test_overlap_gives_people_resampling_intervals():
    rng = np.random.default_rng(0)
    ids = [f"p{i:02d}" for i in range(40)]
    truth = ["x" if i % 2 else "y" for i in range(40)]
    assignment = {k: (int(s == "x") if rng.random() < 0.8 else int(s != "x")) for k, s in zip(ids, truth)}
    states = _unit_states({k: [s] for k, s in zip(ids, truth)})
    reading = clustering.overlap(_assignment_rows(assignment), states, level="participant", representative=False,
                                 bootstrap_n=50, seed=3)
    low, high = reading.ami_interval
    assert low <= reading.ami <= high and np.isfinite(low) and np.isfinite(high)
    assert reading.record()["ami_interval"] == [low, high]


def test_key_states_at_session_level_reads_each_session():
    states = pd.DataFrame({"participant_id": pd.array(["a", "a", "a", "b"], dtype="string"),
                           "session_id": pd.array(["s1", "s1", "s2", "s1"], dtype="string"),
                           "state": pd.array(["x", "x", "y", pd.NA], dtype="string")})
    held = clustering.key_states(states, level="session").set_index(["participant_id", "session_id"])["state"]
    assert held.to_dict() == {("a", "s1"): "x", ("a", "s2"): "y", ("b", "s1"): clustering.UNLABELLED}


def test_the_positive_cluster_is_the_richest_in_the_positive_class():
    table = pd.DataFrame({"assignment": [0, 0, 1, 1, 1, 2], "target": ["case", "ctrl", "case", "case", "ctrl",
                                                                       "ctrl"]})
    assert clustering.positive_cluster(table, positive_class="case") == 1  # 2/3 beats 1/2
    tied = pd.DataFrame({"assignment": [0, 0, 1, 1, 1, 1], "target": ["case", "ctrl", "case", "case", "ctrl",
                                                                      "ctrl"]})
    assert clustering.positive_cluster(tied, positive_class="case") == 1  # one half each: more cases wins
    even = pd.DataFrame({"assignment": [0, 1], "target": ["case", "case"]})
    assert clustering.positive_cluster(even, positive_class="case") == 0  # then the lower index
    assert clustering.positive_cluster(table.iloc[:0], positive_class="case") is None


def test_a_control_is_read_against_its_metrics_chance():
    draws = [0.01, -0.02, 0.0, 0.015, -0.01, 0.005]
    at_zero = permutation.read_draws(draws, family_size=1, chance=0.0)
    assert not at_zero["flagged"] and at_zero["chance"] == 0.0
    at_half = permutation.read_draws(draws, family_size=1)
    assert at_half["flagged"] and "chance" not in at_half  # the default reading keeps its form
    family = permutation.read_family([draws, [0.3, 0.32, 0.29, 0.31]], chance=0.0)
    assert [r["flagged"] for r in family] == [False, True]


def test_the_descriptive_mark_has_one_wording():
    from riseup.models import experiment

    assert experiment.DESCRIPTIVE_MARK == clustering.DESCRIPTIVE_MARK
    assert experiment.DESCRIPTIVE_SUBSET in schema.SCORED_SETS


def _scored(assignment: dict[str, int], target: dict[str, str], representative: dict[str, bool],
            rung: str = "km") -> pd.DataFrame:
    """Clustering scored rows at level participant: one key per person, its assignment and two cluster scores."""
    rows = []
    for pid, cluster in assignment.items():
        for output, kind, value in (("assignment", "assignment", float(cluster)),
                                    ("cluster_0", "score", float(cluster == 0)),
                                    ("cluster_1", "score", float(cluster == 1))):
            rows.append({"rung": rung, "analysis": "unmatched", "fold": 0, "participant_id": pid,
                         "session_id": pd.NA, "occasion_id": pd.NA, "window_start": pd.Timestamp("2031-01-01"),
                         "window_end": pd.Timestamp("2031-02-01"), "set_id": pd.NA, "role": pd.NA,
                         "representative": representative[pid], "label_state": target[pid], "target": target[pid],
                         "output": output, "output_kind": kind, "value": value})
    return pd.DataFrame(rows).astype(schema.scored_row_dtypes("classes"))[schema.scored_row_columns("classes")]


def test_a_session_level_key_table_holds_only_the_keys_scored():
    # Three sessions of two people: never the six (person, session) pairs a product of the key's levels gives.
    keys = {"a": ("p0", "ses-01"), "b": ("p0", "ses-02"), "c": ("p1", "ses-03")}
    rows = _scored({k: i % 2 for i, k in enumerate(keys)}, {k: "case" for k in keys}, {k: True for k in keys})
    rows["session_id"] = rows["participant_id"].map(lambda k: keys[k][1]).astype("string")
    rows["participant_id"] = rows["participant_id"].map(lambda k: keys[k][0]).astype("string")
    table = clustering.key_table(rows, level="session")
    assert list(zip(table["participant_id"], table["session_id"])) == list(keys.values())
    assert table["assignment"].tolist() == [0.0, 1.0, 0.0]
    sizes = clustering.cluster_sizes(rows, level="session")
    assert sizes["cluster"].notna().all() and sizes["n_keys"].sum() == 3


def test_a_person_holding_sessions_of_both_classes_is_counted_in_each_as_the_classes_evaluator_counts():
    from riseup.analysis import experiment

    # A holds a case and a control session, B a control session, C a case session.
    keys = {"a": ("A", "s1", "case", 1), "b": ("A", "s2", "control", 0), "c": ("B", "s1", "control", 0),
            "d": ("C", "s1", "case", 1)}
    rows = _scored({k: v[3] for k, v in keys.items()}, {k: v[2] for k, v in keys.items()},
                   {k: True for k in keys})
    rows["session_id"] = rows["participant_id"].map(lambda k: keys[k][1]).astype("string")
    rows["participant_id"] = rows["participant_id"].map(lambda k: keys[k][0]).astype("string")
    results, _ = clustering.evaluate(
        rows, target_kind="classes", level="session", representative="all", positive_class="case",
        metrics=["cluster_auroc"], bootstrap_n=0, seed=0, alpha=0.05, aggregation="key_value", analysis_id=None,
        task_set="task_evaluate", marks=None, positive_clusters={("km", 0): 1})
    row = results.loc[(results["metric"] == "cluster_auroc") & (results["fold"] == "0")
                      & (results["stratum"] == "all")].iloc[0]
    persons = np.array([v[0] for v in keys.values()], dtype=object)
    y = np.array([int(v[2] == "case") for v in keys.values()])
    assert experiment._people_by_class(persons, y, 1, 2) == (3, 2, 2)
    # Two people (A, B) hold a control session: computed, never n_participants minus n_positive.
    assert (int(row["n_participants"]), int(row["n_positive"]), int(row["n_negative"])) == (3, 2, 2)


def test_a_representative_sample_holding_one_class_counts_the_metric_undefined():
    ids = [f"p{i}" for i in range(8)]
    target = {p: ("case" if i < 3 else "control") for i, p in enumerate(ids)}
    assignment = {p: (1 if i < 4 else 0) for i, p in enumerate(ids)}
    core = {p: i >= 3 for i, p in enumerate(ids)}  # the core holds controls only
    results, _ = clustering.evaluate(
        _scored(assignment, target, core), target_kind="classes", level="participant",
        representative={"column": "subsample", "values": ["random"]}, positive_class="case",
        metrics=["ami", "cluster_auroc"], bootstrap_n=0, seed=0, alpha=0.05, aggregation="key_value",
        analysis_id=None, task_set="task_evaluate", marks=None, positive_clusters={("km", 0): 1})
    by = results.set_index(["stratum", "metric", "fold"])["value"]
    # AMI on the core is undefined (one class), counted, never refused and never a number.
    assert by[("representative", "ami:n_folds_undefined", "all")] == 1
    assert ("representative", "ami", "all") not in by.index
    # The cluster-score AUROC reads everyone, where both classes are held.
    assert by[("all", "cluster_auroc", "all")] == pytest.approx(skmetrics.roc_auc_score(
        [1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]))


def test_a_label_free_criterion_undefined_in_a_fold_is_counted_as_a_labelled_metric_is():
    """A model-reported criterion undefined on a fold's keys (``None``: one cluster among them) is counted in
    ``<metric>:n_folds_undefined`` over the people of every fold, and its values are then not reported, as a
    labelled metric's are; a rung that reports no such criterion (the floor's empty mapping) gets no row."""
    ids = [f"p{i}" for i in range(8)]
    target = {p: ("case" if i < 4 else "control") for i, p in enumerate(ids)}
    assignment = {p: i % 2 for i, p in enumerate(ids)}
    everyone = {p: True for p in ids}
    rows = []
    for rung in ("km", "floor"):
        for fold, people in ((0, ids[:2] + ids[4:6]), (1, ids[2:4] + ids[6:])):
            keep = {p: assignment[p] for p in people}
            rows.append(_scored(keep, target, everyone, rung=rung).assign(fold=fold))
    rows = pd.concat(rows, ignore_index=True).astype(schema.scored_row_dtypes("classes"))

    def read(km):
        results, _ = clustering.evaluate(
            rows, target_kind="classes", level="participant", representative="all", positive_class="case",
            metrics=["ami", "silhouette"], bootstrap_n=0, seed=0, alpha=0.05, aggregation="key_value",
            analysis_id=None, task_set="task_evaluate", marks=None,
            reported={("km", 0): km[0], ("km", 1): km[1], ("floor", 0): {}, ("floor", 1): {}})
        return results.loc[results["metric"].str.startswith("silhouette")].set_index(["rung", "metric", "fold"])

    defined = read(({"silhouette": 0.4}, {"silhouette": 0.2}))
    assert defined.loc[("km", "silhouette", "all"), "value"] == pytest.approx(0.3)
    assert set(defined.index.get_level_values("rung")) == {"km"}
    found = read(({"silhouette": 0.4}, {"silhouette": None}))
    assert list(found.index) == [("km", "silhouette:n_folds_undefined", "all")]
    row = found.iloc[0]
    assert row["value"] == 1 and int(row["n_participants"]) == 4 + 4


def test_a_clustering_control_is_read_where_ami_is_and_not_read_where_it_is_undefined():
    from riseup.experiments import pipeline

    draws = [f"c@seed{i}" for i in range(4)]
    defined = pd.DataFrame({
        "analysis_id": "x", "rung": [*draws, "real"], "fold": "all",
        "task_set": pd.array(["task_select"] * 5, dtype="string"), "stratum": "representative",
        "analysis": "unmatched", "metric": "ami", "value": [0.01, -0.02, 0.0, 0.015, 0.4],
        "ci_low": float("nan"), "ci_high": float("nan")})
    undefined = defined.assign(task_set=pd.array(["task_evaluate"] * 5, dtype="string"),
                               metric="ami:n_folds_undefined", value=1.0)
    controls = {"c": {"rungs": draws, "originals": ["real"]}}
    readings, p_values = pipeline.read_controls(pd.concat([defined, undefined], ignore_index=True), controls,
                                                metric="ami", chance=0.0, stratum="representative")
    by = {r["task_set"]: r for r in readings}
    assert by["task_select"]["stratum"] == "representative" and not by["task_select"]["flagged"]
    assert by["task_select"]["chance"] == 0.0
    assert by["task_evaluate"]["mark"] == permutation.NOT_READ and by["task_evaluate"]["mean"] is None
    assert [p["task_set"] for p in p_values] == ["task_select"]
    # On the all stratum (where AMI is not read for this task), the draws have nothing to read: refused, as ever.
    with pytest.raises(ValueError, match="have no 'ami'"):
        pipeline.read_controls(defined.assign(stratum="all").iloc[:2], {"c": {"rungs": draws, "originals": []}},
                               metric="ami", chance=0.0)


def test_a_metric_named_twice_is_refused_never_collapsed():
    """``metrics.report`` naming one metric twice is refused, as every evaluator refuses it
    (``analysis.metrics.registry.check_named_once``), never read once without a word."""
    ids = [f"p{i}" for i in range(8)]
    rows = _scored({p: i % 2 for i, p in enumerate(ids)},
                   {p: ("case" if i < 4 else "control") for i, p in enumerate(ids)}, {p: True for p in ids})
    with pytest.raises(schema.SchemaError, match=r"a metric is named twice in \['ami', 'ari', 'ami'\]"):
        clustering.evaluate(
            rows, target_kind="classes", level="participant", representative="all", positive_class="case",
            metrics=["ami", "ari", "ami"], bootstrap_n=0, seed=0, alpha=0.05, aggregation="key_value",
            analysis_id=None, task_set="task_evaluate", marks=None)
