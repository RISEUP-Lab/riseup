"""``metrics.json`` on a root: a round's scores on its selection data.

``metrics.json`` holds the target and tracked metrics on the selection data,
threshold metrics only under ``fixed`` or ``train_prevalence``. What it pins:

- written by ``fit.py`` through ``runs.write_metrics`` on **every round with selection
  data** -- ``select`` (``single_split``; ``nested_cv`` with ``inner: "holdout"``) and
  ``inner`` (``inner: "cv"``) -- every learner's, one with nothing to choose included,
  and on **no** ``refit`` or ``final`` round;
- its numbers are those ``riseup.analysis.selection.score`` gives the round's own
  ``select_predictions.parquet`` at the selection level (``participant``): the target
  (``selection.metric``) and every metric of ``metrics.report``; a threshold metric at
  the threshold the policy gives (``fixed``: its value; ``train_prevalence``: the
  positive share among the people the round is fitted on) and none under ``tuned``;
  ``threshold`` null with no policy;
- ``part`` names the selection part (``task_select`` under ``single_split``; under
  ``nested_cv`` the part the manifest lists as ``parts["select"]``), ``level`` the
  selection level as written, ``n`` the scoring keys it is computed on (people here,
  task level ``participant``) and per class, ``status`` ``"ok"``, ``reason`` null.

Conventions these tests assume: ``threshold`` is ``{"policy", "value"}``
(as ``kept.json``'s decision rule writes it); ``part`` is the part's name or a
one-element list of it; ``metrics`` holds every tracked metric, and the target there
too or not at all; under ``tuned`` no threshold metric is in ``metrics.json``, the
chosen setting's included (once its cut-off is chosen, it is in the analysis record);
under ``inner: "cv"`` each outer round's inner rounds are its own directories
(``round-o<k>-inner-*``), each with its own ``metrics.json``, even where a fixed
learner fits the same people in two outer rounds and scores two different parts.

Each experiment runs on its own root: the threshold policy and the report list are in
no round's hash, so two experiments differing only in them would share a select
round and its ``metrics.json``. ``metrics.json`` holds one entry per scoring
configuration: a round scored by one experiment holds one entry, which
:func:`_metrics` reads (and checks ``runs.read_metrics`` returns for the
experiment's configuration).

Also here: under ``inner: "cv"`` a learner with nothing to choose writes a
one-visit search record per outer round, whose inner scores are its inner rounds'
targets, so the overall choice reads one place.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis import selection, thresholds
from riseup.models import schema
from riseup.models.io import runs
from riseup.models.tasks import units as task_units
from tests.models import _parts_root as pr

pytest.importorskip("sklearn")

RUNGS = {
    "prior": {"model": "dummy_prior", "sources": []},
    "boost": {"model": "hgb", "params": pr.HGB_FIXED, "sources": ["calendar"]},
    "linear": {"model": "logreg", "sources": ["calendar"]},
}
KEYS = ("dummy_prior", "hgb", "logreg")
PLAIN = ("auroc", "brier")
THRESHOLD_METRICS = ("recall", "specificity")

POLICIES = {
    "none": None,
    "fixed": {"policy": "fixed", "value": 0.5},
    "train_prevalence": {"policy": "train_prevalence"},
    "tuned": {"policy": "tuned", "objective": "youden"},
}


def _run(directory: pathlib.Path, protocol: str, inner=None, *, policy=None, rungs=RUNGS):
    root = pr.write_parts_root(directory / "root")
    report = PLAIN if policy is None else PLAIN + THRESHOLD_METRICS
    path = pr.spec(directory, protocol, inner, rungs=rungs, metrics=report, threshold_policy=policy)
    done = experiments.run(root, path, progress=False)
    return root, done


def _metrics(round_dir: pathlib.Path) -> dict:
    """The round's one ``metrics.json`` entry (one experiment per root; ``{"entries": [...]}``)."""
    document = json.loads((round_dir / "metrics.json").read_text(encoding="utf-8"))
    (entry,) = document["entries"]
    assert runs.read_metrics(round_dir, scoring=entry["scoring"]) == entry
    return entry


def _selection_rows(round_dir: pathlib.Path, units: pd.DataFrame) -> pd.DataFrame:
    """The round's own selection predictions as one rung's scored rows (the unmatched reading)."""
    predictions = pd.read_parquet(round_dir / "select_predictions.parquet")
    key = list(schema.UNIT_KEY)
    facts = units[key + ["session_id", "label_state", "target"]].astype({"participant_id": str})
    joined = predictions.astype({"participant_id": str}).merge(facts, on=key, how="left", validate="many_to_one")
    assert joined["target"].notna().all(), "a selection prediction for no unit"
    n = len(joined)
    rows = pd.DataFrame({
        "rung": "r", "analysis": "unmatched", "fold": pd.array([0] * n, dtype="Int64"),
        "participant_id": joined["participant_id"], "session_id": joined["session_id"],
        "occasion_id": pd.array([pd.NA] * n, dtype="string"), "window_start": joined["window_start"],
        "window_end": joined["window_end"], "set_id": pd.array([pd.NA] * n, dtype="Int64"),
        "role": pd.array([pd.NA] * n, dtype="string"), "representative": True,
        "label_state": joined["label_state"], "target": joined["target"], "output": joined["output"],
        "output_kind": "probability", "value": joined["value"]})
    return rows[schema.SCORED_ROW_COLUMNS].astype(schema.SCORED_ROW_DTYPES)


def _score(rows, metric, threshold=None) -> float:
    return selection.score(rows, metric=metric, level=pr.SELECTION["level"], task_level=pr.TASK["level"],
                           task_kind="binary", positive_class=pr.POSITIVE, aggregation="mean_probability",
                           threshold=threshold)


def _people(rows: pd.DataFrame) -> pd.Series:
    """People per class among the rows."""
    return rows.drop_duplicates("participant_id")["target"].astype(str).value_counts()


# --- single_split, under each threshold policy -----------------------------------------------


@pytest.fixture(scope="module", params=list(POLICIES), ids=list(POLICIES))
def single(request, tmp_path_factory):
    root, done = _run(tmp_path_factory.mktemp(f"a6-metrics-{request.param}"), "single_split",
                      policy=POLICIES[request.param])
    return request.param, root, done


def test_every_select_round_and_no_other_has_metrics_json(single):
    policy, root, _ = single
    rounds = pr.round_dirs(root)
    selects = [d for d in rounds if pr.role_of(d)[0] == "select"]
    assert sorted(pr.model_of(d, KEYS) for d in selects) == sorted(KEYS), "one select round per rung"
    for round_dir in rounds:
        role, _ = pr.role_of(round_dir)
        has = (round_dir / "metrics.json").exists()
        assert has is (role == "select"), f"{round_dir.name}: metrics.json {'written' if has else 'missing'}"
    if policy != "tuned":
        assert any(pr.role_of(d)[0] == "refit" for d in rounds), "single_split refits outside a tuned threshold"


def _expected_threshold(policy: str, units: pd.DataFrame) -> float | None:
    if policy == "fixed":
        return POLICIES["fixed"]["value"]
    if policy == "train_prevalence":
        fitted = units.loc[(units[task_units.TASK_SET_COLUMN] == "task_fit").to_numpy(dtype=bool)]
        return thresholds.train_prevalence_threshold(fitted[["participant_id", "target"]],
                                                     positive_class=pr.POSITIVE, level=pr.TASK["level"])
    return None


def test_it_holds_the_target_and_every_tracked_metric_on_the_selection_data(single):
    policy, root, done = single
    units = done.plan.task_units.units
    threshold = _expected_threshold(policy, units)
    for round_dir in (d for d in pr.round_dirs(root) if pr.role_of(d)[0] == "select"):
        got = _metrics(round_dir)
        rows = _selection_rows(round_dir, units)
        assert got["target"]["name"] == pr.SELECTION["metric"]
        assert got["target"]["value"] == pytest.approx(_score(rows, "auroc"), rel=1e-9, abs=1e-12)
        # The target is in the report too: under metrics it is the target's value, or left to "target".
        assert got["metrics"].get("auroc") in (None, pytest.approx(got["target"]["value"]))
        for name in set(PLAIN) - {pr.SELECTION["metric"]}:
            assert got["metrics"][name] == pytest.approx(_score(rows, name), rel=1e-9, abs=1e-12), name
        for name in THRESHOLD_METRICS:
            if policy in ("fixed", "train_prevalence"):
                expected = _score(rows, name, threshold=threshold)
                assert got["metrics"][name] == pytest.approx(expected, rel=1e-9, abs=1e-12), (policy, name)
            else:
                assert got["metrics"].get(name) is None, f"{name} recorded per trial under {policy}"


def test_it_names_its_part_level_counts_and_status(single):
    _, root, done = single
    units = done.plan.task_units.units
    in_select = units.loc[(units[task_units.TASK_SET_COLUMN] == "task_select").to_numpy(dtype=bool)]
    people = _people(in_select)
    for round_dir in (d for d in pr.round_dirs(root) if pr.role_of(d)[0] == "select"):
        got = _metrics(round_dir)
        assert got["part"] in ("task_select", ["task_select"]), got["part"]
        assert got["level"] == pr.SELECTION["level"]
        assert got["n"]["scoring_keys"] == int(people.sum())
        assert {k: int(v) for k, v in got["n"]["per_class"].items()} == {k: int(v) for k, v in people.items()}
        assert got["status"] == "ok" and got["reason"] is None


def test_the_threshold_it_was_scored_at_is_recorded(single):
    policy, root, done = single
    expected = _expected_threshold(policy, done.plan.task_units.units)
    scoring = runs.metrics_scoring(target=pr.SELECTION["metric"], level=pr.SELECTION["level"],
                                   tracked=PLAIN if POLICIES[policy] is None else PLAIN + THRESHOLD_METRICS,
                                   threshold=POLICIES[policy])
    for round_dir in (d for d in pr.round_dirs(root) if pr.role_of(d)[0] == "select"):
        assert runs.read_metrics(round_dir, scoring=scoring) == _metrics(round_dir), "keyed by the experiment's scoring"
        got = _metrics(round_dir)["threshold"]
        if policy == "none":
            assert got is None
        elif policy in ("fixed", "train_prevalence"):
            assert got["policy"] == policy and got["value"] == pytest.approx(expected), got


# --- nested_cv: the select parts, and the inner rounds -------------------------------------------


@pytest.fixture(scope="module", params=["holdout", "cv"])
def nested(request, tmp_path_factory):
    rungs = {name: RUNGS[name] for name in ("prior", "boost")}
    root, done = _run(tmp_path_factory.mktemp(f"a6-metrics-nested-{request.param}"), "nested_cv", request.param,
                      rungs=rungs)
    return request.param, root, done


def _selection_part(round_dir: pathlib.Path):
    manifest = json.loads((round_dir / "manifest.json").read_text(encoding="utf-8"))
    return manifest["parts"]["select"]


def test_under_nested_cv_every_round_with_selection_data_and_no_other_has_metrics_json(nested):
    inner, root, _ = nested
    scored_on = "select" if inner == "holdout" else "inner"
    rounds = pr.round_dirs(root)
    for model in ("dummy_prior", "hgb"):
        mine = [d for d in rounds if pr.model_of(d, ("dummy_prior", "hgb")) == model]
        with_data = [d for d in mine if pr.role_of(d)[0] == scored_on]
        outers = {pr.role_of(d)[1] for d in with_data}
        # Under inner cv the final round runs the inner scheme over every part, so its K inner rounds --
        # each chosen on one part, no o<k> label -- hold metrics.json too; under inner holdout the final round is
        # chosen from the outer rounds' trials and has no select round of its own.
        assert outers == ({0, 1, 2, None} if inner == "cv" else {0, 1, 2}), (model, outers)
        if inner == "cv":
            assert len(with_data) == 3 * 2 + 3, (model, len(with_data))  # K - 1 per outer round, K in the final
    for round_dir in rounds:
        role, _ = pr.role_of(round_dir)
        has = (round_dir / "metrics.json").exists()
        assert has is (role == scored_on), f"{round_dir.name}: metrics.json {'written' if has else 'missing'}"


def test_under_nested_cv_it_holds_the_target_on_the_rounds_selection_part(nested):
    inner, root, done = nested
    units = done.plan.task_units.units
    scored_on = "select" if inner == "holdout" else "inner"
    for round_dir in (d for d in pr.round_dirs(root) if pr.role_of(d)[0] == scored_on):
        got = _metrics(round_dir)
        rows = _selection_rows(round_dir, units)
        assert got["target"]["name"] == "auroc" and got["level"] == pr.SELECTION["level"]
        assert got["target"]["value"] == pytest.approx(_score(rows, "auroc"), rel=1e-9, abs=1e-12)
        assert got["metrics"]["brier"] == pytest.approx(_score(rows, "brier"), rel=1e-9, abs=1e-12)
        people = _people(rows)
        assert got["n"]["scoring_keys"] == int(people.sum())
        assert {k: int(v) for k, v in got["n"]["per_class"].items()} == {k: int(v) for k, v in people.items()}
        listed = _selection_part(round_dir)
        assert got["part"] == listed or [got["part"]] == listed, (got["part"], listed)
        assert got["status"] == "ok" and got["reason"] is None
        if inner == "holdout":
            outer = pr.role_of(round_dir)[1]
            parts = units.loc[units["participant_id"].astype(str).isin(rows["participant_id"].astype(str)),
                              "outer_fold"]
            assert set(parts.astype(int)) == {(outer + 1) % 3}, "inner holdout selects on part k + 1 mod K"


def test_under_inner_cv_a_learner_with_nothing_to_choose_writes_a_one_visit_search_record(nested):
    """The overall choice reads every learner's selection score from one place."""
    inner, root, _ = nested
    if inner != "cv":
        pytest.skip("inner cv only")
    rounds = pr.round_dirs(root)
    for model in ("dummy_prior", "hgb"):
        learner = next(d for d in rounds if pr.model_of(d, ("dummy_prior", "hgb")) == model).parents[1]
        records = [runs.read_search(p) for p in sorted((learner / "searches").glob("search-*.json"))]
        assert sorted(r["outer_round"] for r in records if r["outer_round"] != "final") == [0, 1, 2], model
        for record in (r for r in records if r["outer_round"] != "final"):
            assert record["target"] == {"name": "auroc", "greater_is_better": True}
            (visit,) = record["visits"]
            assert visit["status"] == "ok" and record["chosen"]["trial"] == visit["trial"]
            mine = [d for d in rounds if pr.model_of(d, ("dummy_prior", "hgb")) == model
                    and pr.role_of(d) == ("inner", record["outer_round"])]
            inner_targets = sorted(_metrics(d)["target"]["value"] for d in mine)
            assert sorted(visit["inner_scores"]) == pytest.approx(inner_targets)
            assert visit["score"] == pytest.approx(float(np.mean(inner_targets)))


def test_every_metrics_json_is_written_through_the_one_writer(tmp_path, monkeypatch):
    """``runs.write_metrics``, called from the fit once the selection part is scored."""
    written = []
    real = runs.write_metrics

    def spy(round_dir, payload, *args, **kwargs):
        written.append(pathlib.Path(str(round_dir)).resolve())
        return real(round_dir, payload, *args, **kwargs)

    monkeypatch.setattr(runs, "write_metrics", spy)
    root, _ = _run(tmp_path, "single_split", rungs={"prior": RUNGS["prior"]})
    on_disk = sorted(d.resolve() for d in pr.round_dirs(root) if (d / "metrics.json").exists())
    assert on_disk and sorted(written) == on_disk
