"""A clustering experiment end to end.

On the kept-models fixture root (``tests/models/_kept_root``: 36 invented people in three parts, a
third ``unwell`` and walking less), a ``trait_unsupervised`` task over its labelling ``mood``:

- **Label blindness**: permuting ``task_fit``'s and ``task_select``'s targets moves no
  round id, no prediction and no fitted parameter (imputer, scaler, centres).
- **Only ``task_select`` chooses**: perturbing ``task_evaluate``'s features and targets
  changes no chosen setting, no cluster-to-class mapping, no overall choice.
- **A rung's own label-free selection**: its setting is the best silhouette on
  ``task_select``; the overall choice still ranks every rung by AMI there.
- **Identity**: ``pool`` moves the learner's hash alone, ``n_clusters`` the setting's.
- **Refusals**: the clustering spec's contract at loading.
- **Groupings**: adding a grouping and rescoring refits nothing, moves no id, and records the grouping.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from tests.models import _kept_root as kr

TASK = {**{k: v for k, v in kr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
SOURCE = kr.FEATURES
METRICS = ("ami", "ari", "cluster_auroc", "silhouette")


@pytest.fixture(scope="module")
def base_root(tmp_path_factory) -> pathlib.Path:
    root = kr.write_root(tmp_path_factory.mktemp("clustering") / "root")
    kr.build_features(root)
    return root


def _copy(base: pathlib.Path, where: pathlib.Path) -> pathlib.Path:
    shutil.copytree(base, where)
    return where


def _spec(directory: pathlib.Path, rungs: dict, *, task: dict | None = None, name: str = "experiment.json",
          metrics=METRICS, selection: dict | None = None, **fields) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    body = {
        "task": dict(task or TASK), "protocol": "single_split", "weighting": "none",
        "level_aggregation": {"units": "key_value", "blocks": "mean"}, "rungs": rungs,
        "selection": selection or {"metric": "ami", "level": "participant"},
        "metrics": {"report": list(metrics), "threshold_policy": None},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0, **fields,
    }
    path = directory / name
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def _record(root: pathlib.Path) -> dict:
    records = sorted((root / "analysis").glob("*/record.json"))
    assert len(records) == 1, records
    return json.loads(records[0].read_text(encoding="utf-8"))


def _round_dirs(root: pathlib.Path) -> list[str]:
    return sorted(p.parent.relative_to(root / "runs").as_posix() for p in (root / "runs").rglob("manifest.json")
                  if p.parent.name.startswith("round-"))


def _part_people(parts: set[int]) -> list[str]:
    return [pid for i, pid in enumerate(kr.people()) if kr.part_of(i) in parts]


def _relabel(root: pathlib.Path, people: list[str], seed: int) -> None:
    """Permute the ``mood`` states among ``people`` (each keeps their spans)."""
    path = root / "labels" / f"{kr.LABELLING}.parquet"
    rows = pd.read_parquet(path)
    state = rows.groupby("participant_id")["label_state"].first()
    drawn = np.random.default_rng(seed).permutation(people)
    moved = dict(zip(people, state.loc[drawn].tolist()))
    rows["label_state"] = [moved.get(p, s) for p, s in zip(rows["participant_id"], rows["label_state"])]
    rows.to_parquet(path, index=False)


FIXED = {
    "kmeans": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2}},
    "gmm": {"model": "gaussian_mixture", "sources": [SOURCE], "params": {"n_clusters": 2, "covariance_type": "diag"}},
}


def _fitted_parameters(root: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Every kept clustering model's pipeline statistics, by its round directory."""
    from riseup.models.io import artifacts

    out = {}
    for directory in sorted((root / "runs").rglob("model")):
        model = artifacts.load_model(directory)
        pipeline = model._estimator
        estimator = pipeline[-1]
        stats = {"median": pipeline[0].statistics_, "mean": pipeline[1].mean_, "scale": pipeline[1].scale_}
        stats["centres"] = getattr(estimator, "cluster_centers_", getattr(estimator, "means_", None))
        out[str(directory.parent.relative_to(root))] = stats
    return out


def test_permuting_fit_and_select_targets_moves_no_fit(base_root, tmp_path):
    original = _copy(base_root, tmp_path / "original")
    permuted = _copy(base_root, tmp_path / "permuted")
    _relabel(permuted, _part_people({1, 2}), seed=7)  # parts 1 and 2: task_select and task_fit
    assert not pd.read_parquet(permuted / "labels" / "mood.parquet").equals(
        pd.read_parquet(original / "labels" / "mood.parquet"))
    for root in (original, permuted):
        assert kr.run_experiment(root, _spec(root / "specs", FIXED)) == 0
    # The fits' identities (the label-free fit's identity reads no label) and their outputs.
    assert _round_dirs(original) == _round_dirs(permuted)
    for name in _round_dirs(original):
        for file in ("predictions.parquet", "select_predictions.parquet"):
            a, b = (root / "runs" / name / file for root in (original, permuted))
            if a.exists():
                pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))
    # The imputer's and the scaler's statistics and the centres, kept model by kept model.
    a, b = _fitted_parameters(original), _fitted_parameters(permuted)
    assert set(a) == set(b) and a
    for name in a:
        for stat in a[name]:
            np.testing.assert_array_equal(a[name][stat], b[name][stat])


def test_under_a_label_based_selection_permuting_moves_only_the_choice(base_root, tmp_path):
    rungs = {"kmeans": {"model": "kmeans", "sources": [SOURCE],
                        "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3, 4]}}}}}
    original = _copy(base_root, tmp_path / "original")
    permuted = _copy(base_root, tmp_path / "permuted")
    _relabel(permuted, _part_people({1, 2}), seed=3)
    for root in (original, permuted):
        assert kr.run_experiment(root, _spec(root / "specs", rungs)) == 0
    # Every trial's fit is the same fit: its round and its predictions on task_select.
    trials = [d for d in _round_dirs(original) if "-select-" in d]
    assert len(trials) == 3 and set(trials) <= set(_round_dirs(permuted))
    for name in trials:
        pd.testing.assert_frame_equal(*(pd.read_parquet(root / "runs" / name / "select_predictions.parquet")
                                        for root in (original, permuted)))


def _perturb_evaluate(root: pathlib.Path) -> None:
    """``task_evaluate``'s people (part 0): their features scaled and their classes flipped."""
    evaluate = set(_part_people({0}))
    for path in (root / "features" / kr.STORE / "windowed_features").rglob("*.parquet"):
        frame = pd.read_parquet(path)
        mine = frame["participant_id"].astype(str).isin(evaluate).to_numpy()
        for column in frame.columns:
            if column.startswith("steps__") and pd.api.types.is_float_dtype(frame[column]):
                frame.loc[mine, column] = frame.loc[mine, column] * 3.0 + 50.0
        frame.to_parquet(path, index=False)
    labels = root / "labels" / f"{kr.LABELLING}.parquet"
    rows = pd.read_parquet(labels)
    flip = {"unwell": "well", "well": "unwell"}
    rows["label_state"] = [flip[s] if p in evaluate else s for p, s in zip(rows["participant_id"], rows["label_state"])]
    rows.to_parquet(labels, index=False)


CHOOSING = {
    "dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}},
    "kmeans": {"model": "kmeans", "sources": [SOURCE],
               "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3, 4]}}}},
    "kmeans_sil": {"model": "kmeans", "sources": [SOURCE], "selection": {"metric": "silhouette"},
                   "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3, 4]}}}},
    "gmm": {"model": "gaussian_mixture", "sources": [SOURCE],
            "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3]},
                                                                   "covariance_type": {"values": ["diag", "full"]}}}},
}


def _choices(record: dict) -> dict:
    overall = record["overall_choice"]
    return {
        "chosen": overall["chosen"],
        "settings": {r: [x["setting"] for x in v["rounds"]] for r, v in overall["rungs"].items()},
        "positive_clusters": sorted((r["rung"], r["task_set"], r["fold"], r["positive_cluster"])
                                    for r in record["clustering"]["rounds"]),
    }


def test_perturbing_test_evaluate_changes_no_choice(base_root, tmp_path):
    original = _copy(base_root, tmp_path / "original")
    perturbed = _copy(base_root, tmp_path / "perturbed")
    _perturb_evaluate(perturbed)
    for root in (original, perturbed):
        assert kr.run_experiment(root, _spec(root / "specs", CHOOSING)) == 0
    a, b = _record(original), _record(perturbed)
    assert _choices(a) == _choices(b)
    assert a["overall_choice"]["per_round"] == b["overall_choice"]["per_round"]
    # And task_evaluate was read differently: the perturbation reached the results. Every task_evaluate reading
    # is compared, not AMI alone: on this small fixture the evaluate keys' partition can survive the shift (it
    # does on macOS), and AMI ignores the flipped class names; the label-free criteria cannot stay put.
    ra, rb = (pd.read_parquet(next((root / "analysis").glob("*/results.parquet"))) for root in (original, perturbed))

    def evaluate(frame):
        rows = frame[frame["task_set"] == "task_evaluate"]
        return rows.sort_values(["rung", "metric", "stratum"])["value"].reset_index(drop=True)

    assert not evaluate(ra).equals(evaluate(rb))


def test_a_rungs_own_criterion_chooses_its_setting_and_ami_the_overall_choice(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    assert kr.run_experiment(root, _spec(root / "specs", CHOOSING)) == 0
    record = _record(root)
    trials = pd.read_parquet(next((root / "analysis").glob("*/trials.parquet")))
    target = trials.loc[trials["is_target"].astype(bool)]
    own = target.loc[target["rung"] == "kmeans_sil"]
    # kmeans_sil's trials are ranked by the silhouette on task_select, the others' by AMI.
    assert set(own["metric"]) == {"silhouette"}
    assert set(target.loc[target["rung"] != "kmeans_sil", "metric"]) == {"ami"}
    # Its chosen setting is the silhouette's best on task_select.
    chosen = record["overall_choice"]["rungs"]["kmeans_sil"]["rounds"][0]["setting"]
    assert chosen == own.loc[own["value"].idxmax(), "setting"]
    assert set(own.loc[own["chosen"].astype(bool), "setting"]) == {chosen}
    # The overall choice still ranks every rung by AMI on task_select (its score is kmeans_sil's AMI there).
    sil_ami = trials.loc[(trials["rung"] == "kmeans_sil") & (trials["setting"] == chosen) & (trials["metric"] == "ami"),
                         "value"]
    assert record["overall_choice"]["rungs"]["kmeans_sil"]["rounds"][0]["score"] == pytest.approx(float(sil_ami.iloc[0]))
    ami = {r: v["rounds"][0]["score"] for r, v in record["overall_choice"]["rungs"].items()}
    assert ami[record["overall_choice"]["chosen"]] == max(ami.values())
    # The clustering node's task view ranks its learners by the experiment's target, AMI on task_select.
    from riseup.analysis import leaderboard

    node = _round_dirs(root)[0].split("/")[0]
    view = leaderboard.task_view(root, node)
    assert set(view["target"]) == {"ami"} and view["score"].is_monotonic_decreasing


def test_pool_moves_the_learner_alone_and_n_clusters_the_setting(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    rungs = {
        "mean2": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2}},
        "mean_sd2": {"model": "kmeans", "sources": [SOURCE], "pool": "mean_sd", "params": {"n_clusters": 2}},
        "mean3": {"model": "kmeans", "sources": [SOURCE], "pool": "mean", "params": {"n_clusters": 3}},
    }
    assert kr.run_experiment(root, _spec(root / "specs", rungs)) == 0
    rungs_record = _record(root)["overall_choice"]["rungs"]
    learner = {r: v["learner"] for r, v in rungs_record.items()}
    setting = {r: v["rounds"][0]["setting"] for r, v in rungs_record.items()}
    assert learner["mean2"] == learner["mean3"] != learner["mean_sd2"]
    assert setting["mean2"] != setting["mean3"]
    tasks = {d.split("/")[0] for d in _round_dirs(root)}
    assert len(tasks) == 1 and tasks.pop().startswith("task-mood.clustering-")
    # The pooling is hashed in the learner as its input level.
    levels = {json.loads(p.read_text(encoding="utf-8"))["content"]["level"] for p in (root / "runs").rglob("learner.json")}
    assert levels == {"key:mean", "key:mean_sd"}


@pytest.mark.parametrize("change,match", [
    ({"rungs": {"ward": {"model": "ward", "sources": [SOURCE], "params": {"n_clusters": 2}}}}, "descriptive"),
    ({"rungs": {"km": {"model": "kmeans", "sources": [SOURCE]}}}, "n_clusters"),
    ({"rungs": {"km": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2}, "pool": "median"}}},
     "pool must be one of"),
    ({"rungs": {"km": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2},
                       "selection": {"metric": "ami"}}}}, "label-free criterion"),
    ({"rungs": {"km": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2},
                       "selection": {"metric": "log_likelihood"}}}}, "log_likelihood"),
    ({"rungs": {"hgb": {"model": "hgb", "sources": [SOURCE]}}}, "not clustering models|clustering"),
    ({"selection": {"metric": "ami", "level": "unit"}}, "selection.level"),
    ({"weighting": "per_person"}, "weight"),
    ({"metrics": {"report": [], "threshold_policy": None}}, "no metric asked for"),
    ({"metrics": {"report": ["ami", "ami"], "threshold_policy": None}}, "a metric is named twice"),
])
def test_a_clustering_spec_is_refused_at_loading(tmp_path, change, match):
    from riseup import experiments

    body = json.loads(_spec(tmp_path, FIXED).read_text(encoding="utf-8"))
    body.update(change)
    with pytest.raises((ex.ExperimentError, ValueError), match=match):
        experiments.load(body)


def test_a_label_free_rung_stays_refused_in_a_supervised_task(tmp_path):
    from riseup import experiments

    body = json.loads(_spec(tmp_path, FIXED, task=kr.TASK).read_text(encoding="utf-8"))
    with pytest.raises((ex.ExperimentError, ValueError), match="label") as refused:
        experiments.load(body)
    # It names the task where such a rung is admitted, and no task the public documentation holds out.
    assert "admitted in a clustering task (trait_unsupervised), not in this" in str(refused.value)
    assert "novelty" not in str(refused.value) and "(state)" not in str(refused.value)


UNLABELLED = {"task": "trait_unsupervised", "labelling": None, "split": kr.SPLIT, "unit": dict(kr.TASK["unit"])}


@pytest.mark.parametrize("change,match", [
    ({"selection": {"metric": "ami", "level": "participant"}}, "no labelling"),
    ({"metrics": {"report": ["silhouette", "ari"], "threshold_policy": None}}, "no labelling"),
    ({"rungs": {"km": {**FIXED["kmeans"], "permute_targets": "persons"}}}, "nothing to permute"),
])
def test_no_labelling_refuses_what_reads_a_label(tmp_path, change, match):
    from riseup import experiments

    body = json.loads(_spec(tmp_path, FIXED, task=UNLABELLED, metrics=("silhouette",),
                            selection={"metric": "silhouette", "level": "participant"}).read_text(encoding="utf-8"))
    body.update(change)
    with pytest.raises((ex.ExperimentError, ValueError), match=match):
        experiments.load(body)


def test_split_null_is_refused_outside_descriptive(tmp_path):
    from riseup import experiments

    task = {**TASK, "split": None}
    body = json.loads(_spec(tmp_path, FIXED, task=task).read_text(encoding="utf-8"))
    with pytest.raises((ex.ExperimentError, ValueError), match="descriptive"):
        experiments.load(body)


def test_no_labelling_runs_unvalidated_and_reads_its_groupings(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    path = _spec(root / "specs", {**FIXED, "km_sil": {"model": "kmeans", "sources": [SOURCE],
                                                      "search": {"method": "grid", "seed": 0,
                                                                 "parameters": {"n_clusters": {"values": [2, 3]}}}}},
                 task=UNLABELLED, metrics=("silhouette", "davies_bouldin"),
                 selection={"metric": "silhouette", "level": "participant"}, groupings=[kr.LABELLING])
    assert kr.run_experiment(root, path) == 0
    record = _record(root)
    assert record["clustering"]["validated"] is False
    assert record["groupings"] == [kr.LABELLING]
    blocks = record["clustering"]["groupings"]
    assert {b["grouping"] for b in blocks} == {kr.LABELLING} and all(b["contingency"] for b in blocks)
    # With no labelling nothing validates the clusters: every kept model says so too.
    kept = [json.loads(p.read_text(encoding="utf-8")) for p in (root / "runs").rglob("kept.json")]
    assert kept and all(k.get("validated") is False for k in kept)


def _write_sex_grouping(root: pathlib.Path) -> None:
    """A second label file: each person's sex over their spans, as ``riseup.run.labels`` would place it."""
    rows = pd.read_parquet(root / "labels" / f"{kr.LABELLING}.parquet")
    sex = pd.read_parquet(root / "participants.parquet").set_index("participant_id")["sex"]
    rows["label_state"] = pd.array([sex.loc[p] for p in rows["participant_id"]], dtype="string")
    rows.to_parquet(root / "labels" / "sex.parquet", index=False)


def test_adding_a_grouping_and_rescoring_refits_nothing_and_moves_no_id(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    _write_sex_grouping(root)
    assert kr.run_experiment(root, _spec(root / "specs", FIXED)) == 0
    before = {d: (root / "runs" / d / "manifest.json").stat().st_mtime_ns for d in _round_dirs(root)}
    analysis_before = sorted(p.name for p in (root / "analysis").iterdir())
    record = _record(root)
    assert {b["grouping"] for b in record["clustering"]["groupings"]} == {kr.LABELLING}
    grouped = _spec(root / "specs", FIXED, name="grouped.json", groupings=["sex"])
    # A recorded experiment is refused without --rescore: the grouping is outside its identity.
    assert kr.run_experiment(root, grouped) == 3
    assert kr.run_experiment(root, grouped, "--rescore") == 0
    after = {d: (root / "runs" / d / "manifest.json").stat().st_mtime_ns for d in _round_dirs(root)}
    assert after == before  # no round refitted or rewritten
    assert sorted(p.name for p in (root / "analysis").iterdir()) == analysis_before
    record = _record(root)
    assert record["groupings"] == [kr.LABELLING, "sex"]
    assert {b["grouping"] for b in record["clustering"]["groupings"]} == {kr.LABELLING, "sex"}
    results = pd.read_parquet(next((root / "analysis").glob("*/results.parquet")))
    assert "grouping:sex" in set(results["stratum"])
    # A listed labelling absent from the root is refused at planning, named.
    missing = _spec(root / "specs", FIXED, name="missing.json", groupings=["no_such_labelling"])
    assert kr.run_experiment(root, missing, "--dry-run") != 0


# --- the descriptive mode, Ward's memory, apply -----------------------------------------------------------------

DESCRIBING = {
    "dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}},
    "kmeans2": {"model": "kmeans", "sources": [SOURCE], "params": {"n_clusters": 2}},
    "ward": {"model": "ward", "sources": [SOURCE], "params": {"n_clusters": 2}},
}


def _descriptive(directory: pathlib.Path, rungs: dict = DESCRIBING, *, task: dict | None = None,
                 name: str = "describe.json", **fields) -> pathlib.Path:
    path = _spec(directory, rungs, task=task, name=name, metrics=("ami", "ari", "silhouette"), **fields)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["protocol"] = "descriptive"
    body.pop("selection")
    path.write_text(json.dumps({**body, **fields}), encoding="utf-8", newline="\n")
    return path


def test_descriptive_fits_once_on_everyone_chooses_nothing_and_reads_its_groupings(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    _write_sex_grouping(root)
    assert kr.run_experiment(root, _descriptive(root / "specs", groupings=["sex"])) == 0
    record = _record(root)
    # One round per rung, role describe, fitted on every pretrain_held_out person.
    rounds = _round_dirs(root)
    assert len(rounds) == 3 and all("/round-describe-" in d for d in rounds)
    for name in rounds:
        manifest = json.loads((root / "runs" / name / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["n_fit_participants"] == kr.N_PEOPLE
    # Nothing chosen: no overall choice, every rung listed without one.
    assert "overall_choice" not in record
    results = pd.read_parquet(next((root / "analysis").glob("*/results.parquet")))
    assert set(results["task_set"]) == {"descriptive"} and set(results["choice"]) == {"no_choice"}
    assert {"ami", "silhouette"} <= set(results["metric"])
    # The mark, and one overlap table per grouping for every rung, Ward's included.
    assert record["clustering"]["descriptive"] == "descriptive: fitted and read on the same people; nothing held out"
    tables = {(b["rung"], b["grouping"]) for b in record["clustering"]["groupings"]}
    assert tables == {(r, g) for r in DESCRIBING for g in (kr.LABELLING, "sex")}
    # The task node's views list every rung, without a choice or a score.
    from riseup.analysis import leaderboard

    node = rounds[0].split("/")[0]
    view = leaderboard.task_view(root, node)
    assert set(view["protocol"]) == {"descriptive"} and set(view["rung"]) == set(DESCRIBING)
    assert view["score"].isna().all() and not view["chosen_overall"].any()
    experiments_view = leaderboard.experiments_view(root, node)
    assert len(experiments_view) == 1 and experiments_view["chosen"].isna().all()
    # Ward keeps no model (it assigns no other key); the others keep one that identifies no cluster.
    assert set(record["kept"]) == {"dummy", "kmeans2"}
    for entry in record["kept"].values():
        assert entry["decision_rule"]["positive_cluster"] is None
        assert entry["decision_rule"]["positive_cluster_from"] is None


def test_explaining_a_descriptive_kept_model_is_refused_naming_its_protocol(base_root, tmp_path, capsys):
    """Its record names no selection to score permutation importance by, and an explanation knows whom
    single_split and nested_cv models were evaluated on only: the runner refuses (exit 1), saying so."""
    from riseup.run import explain as runner

    root = _copy(base_root, tmp_path / "root")
    assert kr.run_experiment(root, _descriptive(root / "specs", {"kmeans2": DESCRIBING["kmeans2"]})) == 0
    record = _record(root)
    assert record["spec"].get("selection") is None and "kmeans2" in record["kept"]
    capsys.readouterr()
    code = runner.main(["--data-root", str(root), "--kept", f"{record['analysis_id']}/kmeans2", "--dry-run"])
    assert code == 1 and "protocol is 'descriptive'" in capsys.readouterr().err


def test_explaining_a_chosen_clustering_kept_model_is_refused_by_the_plan(base_root, tmp_path, capsys):
    """A single_split clustering chosen on AMI records a selection, so the runner finds a metric to score
    permutation importance by; its outputs are cluster assignments all the same, which no explanation reads.
    The plan refuses it with the reason (exit 1), the dry run included, before anything is scored."""
    from riseup.models import explain as explain_pkg
    from riseup.models.explain import explanations
    from riseup.run import explain as runner

    root = _copy(base_root, tmp_path / "root")
    assert kr.run_experiment(root, _spec(root / "specs", {"kmeans": FIXED["kmeans"]})) == 0
    record = _record(root)
    assert record["spec"]["protocol"] == "single_split" and record["spec"]["selection"]["metric"] == "ami"
    reference = f"{record['analysis_id']}/kmeans"
    capsys.readouterr()
    code = runner.main(["--data-root", str(root), "--kept", reference, "--dry-run"])
    err = capsys.readouterr().err
    assert code == 1 and "REFUSED" in err and "clustering" in err, err
    with pytest.raises(explain_pkg.ExplainRefused, match="clustering"):
        explanations.plan(root, reference, methods=["permutation"],
                          scoring=explanations.Scoring(metric="ami", level="participant", aggregation="key_value",
                                                       n_draws=20, seed=0, source="default"))


@pytest.mark.parametrize("change,match", [
    ({"selection": {"metric": "ami", "level": "participant"}}, "chooses nothing"),
    ({"refit": True}, "chooses nothing"),
    ({"metrics": {"report": ["ami"], "threshold_policy": {"policy": "fixed", "value": 0.5}}}, "threshold"),
    ({"inner": "holdout"}, "inner"),
    ({"choose_among": ["kmeans2"]}, "chooses nothing"),
    ({"rungs": {"km": {"model": "kmeans", "sources": [SOURCE], "search": {"method": "grid", "seed": 0, "parameters": {
        "n_clusters": {"values": [2, 3]}}}}}}, "search is refused"),
    ({"rungs": {"km": {**DESCRIBING["kmeans2"], "selection": {"metric": "silhouette"}}}}, "selection is refused"),
    ({"rungs": {"km": {**DESCRIBING["kmeans2"], "permute_targets": "persons"}}}, "permute_targets is refused"),
    ({"rungs": {"km": {**DESCRIBING["kmeans2"], "keep_weights": "all"}}}, "keep_weights is refused"),
])
def test_descriptive_refuses_what_chooses(tmp_path, change, match):
    from riseup import experiments

    body = json.loads(_descriptive(tmp_path).read_text(encoding="utf-8"))
    body.update(change)
    with pytest.raises((ex.ExperimentError, ValueError), match=match):
        experiments.load(body)


def test_wards_memory_is_estimated_and_refused_above_the_limit(base_root, tmp_path, capsys):
    assert ex.ward_bytes(11_500) == 11_500 * 11_499 // 2 * 8
    assert 0.5e9 < ex.ward_bytes(11_500) < 0.55e9 and 1.4e9 < ex.ward_bytes(19_000) < 1.5e9
    root = _copy(base_root, tmp_path / "root")
    path = _descriptive(root / "specs", {"ward": DESCRIBING["ward"]})
    assert kr.run_experiment(root, path, "--dry-run") == 0
    printed = capsys.readouterr().out
    assert "memory: at least" in printed and "36 keys" in printed and "keys imputed" in printed
    # 36 keys hold 5,040 bytes of distances: a limit below them refuses the rung at planning.
    assert kr.run_experiment(root, path, "--dry-run", "--memory-limit-gib", "0.000001") == 1
    assert "above the memory limit" in capsys.readouterr().err


def test_split_null_reads_everyone_with_coverage_on_a_root_without_a_split(tmp_path):
    root = kr.write_root(tmp_path / "root", split=False, labels=False)
    kr.build_features(root)
    task = {"task": "trait_unsupervised", "labelling": None, "split": None, "unit": dict(kr.TASK["unit"])}
    path = _descriptive(root / "specs", {"kmeans2": DESCRIBING["kmeans2"]}, task=task)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["metrics"] = {"report": ["silhouette"], "threshold_policy": None}
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    assert kr.run_experiment(root, path) == 0
    record = _record(root)
    assert record["clustering"]["validated"] is False and "descriptive" in record["clustering"]
    manifest = json.loads(next((root / "runs").rglob("round-describe-*/manifest.json")).read_text(encoding="utf-8"))
    assert manifest["n_fit_participants"] == kr.N_PEOPLE


def test_a_split_less_record_stays_readable_once_a_split_is_frozen(tmp_path):
    """The refusal of a split-less task on a root holding a frozen split is a launch rule: an experiment recorded
    before the split was frozen is still read as recorded, while a new launch of it is refused."""
    import pandas as pd

    from riseup.experiments import readers
    from riseup.preprocessing.outcomes import split_files

    root = kr.write_root(tmp_path / "root", split=False, labels=False)
    kr.build_features(root)
    task = {"task": "trait_unsupervised", "labelling": None, "split": None, "unit": dict(kr.TASK["unit"])}
    path = _descriptive(root / "specs", {"kmeans2": DESCRIBING["kmeans2"]}, task=task)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["metrics"] = {"report": ["silhouette"], "threshold_policy": None}
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    assert kr.run_experiment(root, path) == 0
    analysis_id = next((root / "analysis").iterdir()).name
    before = readers.clusters(root, analysis_id)
    ids = sorted(before.units["participant_id"].astype(str).unique())
    split_files.freeze_split(root, "later", pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string")}), provenance={})
    after = readers.clusters(root, analysis_id)
    pd.testing.assert_frame_equal(after.rows, before.rows)
    assert kr.run_experiment(root, path, "--dry-run") != 0  # launching it again is refused


def test_split_null_is_refused_on_a_root_holding_a_frozen_split(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    task = {**TASK, "split": None, "representative": "all"}
    assert kr.run_experiment(root, _descriptive(root / "specs", {"kmeans2": DESCRIBING["kmeans2"]}, task=task),
                             "--dry-run") != 0


def test_apply_reproduces_the_kept_assignments_and_identifies_no_cluster(base_root, tmp_path):
    root = _copy(base_root, tmp_path / "root")
    assert kr.run_experiment(root, _spec(root / "specs", FIXED)) == 0
    record = _record(root)
    analysis = next((root / "analysis").iterdir()).name
    key = ["participant_id", "window_start", "window_end", "output"]
    for rung, entry in record["kept"].items():
        rule = entry["decision_rule"]
        assert rule["rule"] == "nearest_cluster" and rule["positive_cluster_from"] == "task_select"
        assert kr.run_apply("--data-root", root, "--kept", f"{analysis}/{rung}") == 0
        application = max((root / "runs").glob("apply-*"), key=lambda p: p.stat().st_mtime_ns)
        applied = pd.read_parquet(application / "predictions.parquet")
        kept = pd.concat([pd.read_parquet(root / "runs" / entry["round"] / name)
                          for name in ("predictions.parquet", "select_predictions.parquet")])
        merged = kept.merge(applied, on=key, suffixes=("_kept", "_applied"))
        assert len(merged) == len(kept) and (merged["value_kept"] == merged["value_applied"]).all()
        manifest = json.loads((application / "manifest.json").read_text(encoding="utf-8"))
        # The positive cluster it decides by is the kept round's, identified on task_select, never on this root.
        assert manifest["decision_rule"]["positive_cluster"] == rule["positive_cluster"]
    # Ward is never kept, and an application of a model that assigns no new key is refused.
    from riseup.models import apply as apply_mod

    assert "ward" in apply_mod.registry.FIT_ONLY_MODELS


def test_ami_needs_a_representative_sample(tmp_path):
    # AMI and ARI depend on the class mix: with no representative sample named, refused at loading.
    from riseup import experiments

    task = {k: v for k, v in TASK.items() if k != "representative"}
    body = json.loads(_spec(tmp_path, FIXED, task=task, metrics=("ami",)).read_text(encoding="utf-8"))
    with pytest.raises((ex.ExperimentError, ValueError), match="representative"):
        experiments.load(body)


def test_the_enrichment_is_recorded_only_where_a_representative_sample_is_named(base_root, tmp_path):
    """Each cluster's share of a class moves with the sampling fractions, so a case-control task (no representative
    sample) records no enrichment in its readings, as its groupings' overlap reads none; ``"all"`` records it."""
    label_free = {"metrics": ("silhouette", "davies_bouldin"), "selection": {"metric": "silhouette",
                                                                              "level": "participant"}}
    case_control = {k: v for k, v in TASK.items() if k != "representative"}
    for task, recorded in ((case_control, False), (TASK, True)):
        root = _copy(base_root, tmp_path / f"root-{recorded}")
        assert kr.run_experiment(root, _spec(root / "specs", FIXED, task=task, **label_free)) == 0
        readings = _record(root)["clustering"]["readings"]
        assert readings and all(("enrichment" in r) is recorded for r in readings), task


def test_a_value_label_file_the_package_wrote_is_refused_as_a_grouping_at_planning(base_root, tmp_path):
    """A value label file made by the package's own writer (``riseup.run.labels --kind value``), whose catalogue
    entry records its kind under ``built_from`` (``outcomes.labels``), named as a grouping: refused at planning,
    since a grouping is a partition into states."""
    from riseup.preprocessing.outcomes import labels
    from riseup.run import labels as labels_runner

    root = _copy(base_root, tmp_path / "root")
    # A value is placed per visit: the participants file names each person's sessions, as an owner supplies it.
    people = pd.read_parquet(root / "participants.parquet")
    sessions = pd.read_parquet(next((root / "wearables").rglob("coverage_*.parquet")))[
        ["participant_id", "session_id"]].drop_duplicates()
    people.merge(sessions, on="participant_id").astype({"session_id": "string"}).to_parquet(
        root / "participants.parquet", index=False)
    # Once the catalogue exists every label file is in it: the task's own, written through the same writer.
    labels.write_label_file(root, kr.LABELLING, pd.read_parquet(root / "labels" / f"{kr.LABELLING}.parquet"),
                            mode="span", overwrite=True)
    assert labels_runner.main(["--data-root", str(root), "--labelling", "age_years", "--column", "age",
                               "--mode", "session", "--kind", "value"]) == 0
    entry = (labels.read_catalogue(root) or {})["files"]["age_years.parquet"]
    assert entry["built_from"]["kind"] == "value" and "kind" not in entry  # where the writer records it
    path = _spec(root / "specs", FIXED, groupings=["age_years"])
    with pytest.raises(ex.ExperimentError, match="a grouping is a partition into states"):
        ex.plan_experiment(root, ex.load_experiment(path))


def test_the_page_says_what_a_searched_number_of_clusters_tried_and_what_won(base_root, tmp_path):
    """On a real record, Results says the model chose its own number of clusters, which, and by how much
    (``viz.views.results.search_words`` reads the record's ``runs`` as ``models.fit`` writes them)."""
    import json as _json

    from riseup.viz.views import results as results_view

    rungs = {"kmeans": {"model": "kmeans", "sources": [SOURCE],
                        "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3, 4]}}}}}
    root = _copy(base_root, tmp_path / "searched")
    assert kr.run_experiment(root, _spec(root / "specs", rungs)) == 0
    (record_path,) = (root / "analysis").glob("*/record.json")
    (line,) = results_view.search_words(_json.loads(record_path.read_text(encoding="utf-8")))
    assert line.startswith("kmeans tried 2, 3 and 4 clusters; ")
    assert " scored best " in line and "the next best " in line and "so the results below use " in line



def test_a_descriptive_model_run_under_several_seeds_is_scored_and_recorded(base_root, tmp_path):
    """Each seed's rows and their summary over seeds (``<base>@seeds``) take the rung's mark, as under a protocol
    that chooses: a descriptive experiment with seeds is recorded, its rows listed without a choice."""
    root = _copy(base_root, tmp_path / "root")
    rungs = {"kmeans2": {**DESCRIBING["kmeans2"], "seeds": [0, 1, 2]}, "ward": DESCRIBING["ward"]}
    assert kr.run_experiment(root, _descriptive(root / "specs", rungs)) == 0
    results = pd.read_parquet(next((root / "analysis").glob("*/results.parquet")))
    assert {"kmeans2@seed0", "kmeans2@seeds", "ward"} <= set(results["rung"])
    assert set(results["choice"]) == {"no_choice"}


def test_the_experiments_view_counts_a_descriptive_models_seeds_once(base_root, tmp_path):
    """``n_rungs`` counts each model once wherever it is run with several seeds, a descriptive experiment's
    included: k-means under three seeds and Ward are two models."""
    from riseup.analysis import leaderboard

    root = _copy(base_root, tmp_path / "root")
    rungs = {"kmeans2": {**DESCRIBING["kmeans2"], "seeds": [0, 1, 2]}, "ward": DESCRIBING["ward"]}
    assert kr.run_experiment(root, _descriptive(root / "specs", rungs)) == 0
    assert set(_record(root)["described"]) == {"kmeans2@seed0", "kmeans2@seed1", "kmeans2@seed2", "ward"}
    node = _round_dirs(root)[0].split("/")[0]
    assert leaderboard.experiments_view(root, node)["n_rungs"].tolist() == [2]
