"""Kept models: which model each rung keeps, in which format, with which record of purpose.

Applying a kept model is ``test_apply.py``'s; ``top_k`` and
the weights budget ``test_keep_weights.py``'s; ``nested_cv``'s final round
``test_nested_cv_final.py``'s. What this file pins:

- **the deployable model only, by default**: under ``single_split`` each rung keeps
  its refit round's model, and no other round of the experiment holds weights; with
  ``refit`` false (a ``tuned`` threshold) the chosen select round's model, which
  also wrote ``task_evaluate``'s predictions; a searched rung's refit is the one
  under the setting its search chose;
- **replicates**: a rung with replicate seeds keeps the replicate of the **first listed** seed
  (never the best one), and ``kept.json`` records that seed;
- **the pointer**: ``learner-*/kept/<analysis_id>.json`` is exactly
  ``{"analysis_id", "rungs": {<rung>: {"round", "kept_id"}}}``, ``round`` relative to
  ``runs/``; rungs sharing a learner share its pointer; ``models.kept.record_experiment(plan,
  outcome, analysis_id)`` writes it, the same again when called again;
- **``kept.json``**: exactly ``kept_id``, ``task``, ``inputs``, ``learner``,
  ``setting``, ``chosen_iteration``, ``decision_rule``, ``normalisation``,
  ``provenance``, ``format``; the task's classes, positive class, unit, level, labelling
  and states; a feature store's ``CONFIG_KEYS`` with the columns in order, or a network's
  channels and epoch length; the decision rule (threshold, aggregation, level); the
  normalisation of a network; the provenance (cohort, split, build, code, round); the
  iteration count the kept fit ran;
- **``kept_id``** is the round's identity: 16 hexadecimal characters, one per round, the
  same whichever experiment (and rung name) keeps it;
- **formats**: a scikit-learn model as ``model/model.skops`` whose types need trust
  only for scikit-learn, NumPy, SciPy and RISE UP's own wrappers; a network as
  ``model/model.safetensors`` and ``model/spec.json`` (``io/artifacts.py``'s format); an
  XGBoost model as XGBoost's own JSON; never a pickle (no ``.pkl``, ``.pickle``,
  ``joblib``, ``torch.save`` file); ``skops`` declared in ``riseup[models]``;
- **no checkpoint outlives its round**: no round ends holding ``checkpoints/``;
- **the kept side of a rerun**: a kept round keeps its ``model/`` through a rerun
  that skips it, and a crashed kept round resumes and keeps its model again.

Where no form is pinned (the ``format`` string, how ``kept_id`` is hashed, where
a replicate's seed sits in ``kept.json``), the tests read the substance. The roots are
``tests/models/_kept_root.py``'s: invented people ``kp000``..., dates in 2031.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib

import pandas as pd
import pytest

from riseup import experiments
from riseup.models import fit
from riseup.models.data import tabular
from riseup.models.io import artifacts
from riseup.models.tasks import units as task_units
from riseup.preprocessing.io import features
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

REPO = pathlib.Path(__file__).resolve().parents[2]

#: The record of purpose's fields, exactly; ``weights_sha256`` on every model written since its weights'
#: checksum was recorded, as every model here is.
KEPT_FIELDS = {"kept_id", "task", "inputs", "learner", "setting", "chosen_iteration", "decision_rule",
               "normalisation", "provenance", "format", "weights_sha256"}
TASK_FIELDS = {"classes", "positive_class", "unit", "level", "labelling", "states"}
DECISION_FIELDS = {"threshold", "aggregation", "level"}
PROVENANCE_FIELDS = {"cohort", "split", "canonical_build_id", "code_version", "round"}
KEPT_ID = re.compile(r"(?:[a-z]+-)?[0-9a-f]{16}")

BRIER = {"metric": "brier", "level": "participant"}
FIXED_THRESHOLD = {"policy": "fixed", "value": 0.3}
GRID = {"method": "grid", "seed": 0, "parameters": {"max_iter": {"values": [4, 12]}}}
SEARCHED = {"early_stopping": False, "min_samples_leaf": 5}

#: The ladder of the main experiment: every table model family RISE UP wraps in scikit-learn, a search,
#: early stopping, replicate seeds, rungs sharing a learner (every hgb rung on FEATURES) and a network.
RUNGS = {
    "prior": {"model": "dummy_prior", "sources": []},
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "longer": {"model": "hgb", "params": {**kr.HGB, "max_iter": 16}, "sources": [kr.FEATURES]},
    "stop": {"model": "hgb", "params": kr.HGB_STOPPING, "sources": [kr.FEATURES]},
    "grid": {"model": "hgb", "params": SEARCHED, "sources": [kr.FEATURES], "search": GRID},
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "replicates": {"model": "hgb", "params": {**kr.HGB, "max_iter": 14}, "sources": [kr.FEATURES],
                   "seeds": [3, 1, 2]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]},
}
#: The rungs whose kept model is a scikit-learn estimator behind RISE UP's wrapper.
SKLEARN_RUNGS = ("prior", "hgb", "longer", "stop", "grid", "logreg", "replicates")
HGB_RUNGS = ("hgb", "longer", "stop", "grid", "replicates")


@dataclasses.dataclass(frozen=True)
class Ran:
    root: pathlib.Path
    run: experiments.ExperimentRun
    specs: pathlib.Path

    @property
    def analysis_id(self) -> str:
        return self.run.scored["analysis_id"]

    def pointed(self) -> dict[str, dict]:
        return kr.kept_by_rung(self.root, self.analysis_id)

    def entries(self, base: str) -> dict[str, dict]:
        """The pointer entries of a rung as the spec names it: its own, or its replicates' (``<rung>@seed<k>``)."""
        return {k: v for k, v in self.pointed().items() if k == base or k.startswith(f"{base}@")}

    def round_of(self, base: str) -> kr.Round:
        rounds = {v["round"] for v in self.entries(base).values()}
        assert len(rounds) == 1, f"rung {base!r} keeps {len(rounds)} models: {sorted(rounds)}"
        return kr.Round(self.root / "runs" / rounds.pop())


def _run(directory: pathlib.Path, rungs: dict, *, name: str = "experiment.json", root: pathlib.Path | None = None,
         **fields) -> Ran:
    if root is None:
        root = kr.write_root(directory / "root")
        kr.build_features(root)
    specs = directory / "specs"
    fields.setdefault("selection", BRIER)
    path = kr.spec(specs, rungs=rungs, name=name, **fields)
    return Ran(root, experiments.run(root, path, progress=False), specs)


@pytest.fixture(scope="module")
def single(tmp_path_factory) -> Ran:
    """The ladder under ``single_split`` with a fixed threshold, on a root of its own."""
    return _run(tmp_path_factory.mktemp("kept-single"), RUNGS, threshold_policy=FIXED_THRESHOLD,
                metrics=("auroc", "brier", "recall"))


# --- the deployable model, and nothing else -------------------------------------------------------


def test_each_rung_keeps_its_refit_and_no_other_round_holds_weights(single):
    pointed = single.pointed()
    for base in RUNGS:
        assert single.entries(base), f"rung {base!r} has no kept model in the pointer"
    for rung, entry in pointed.items():
        assert kr.Round(single.root / "runs" / entry["round"]).role == "refit", (rung, entry["round"])
    holding = {r.rel for r in kr.holding(single.root)}
    assert holding == {entry["round"] for entry in pointed.values()}, (
        "under keep_weights 'chosen' (the default) only the deployable models keep weights: "
        f"{sorted(holding - {e['round'] for e in pointed.values()})} hold some too")


def _grid_records(learner: pathlib.Path) -> list[dict]:
    return [r for r in kr.searches(learner)
            if isinstance(r.get("search"), dict) and r["search"].get("method") == "grid"]


def test_a_searched_rung_keeps_the_refit_of_the_setting_its_search_chose(single):
    kept = single.round_of("grid")
    records = _grid_records(kept.learner)
    assert len(records) == 1, f"{len(records)} grid search records under {kept.learner.name}"
    (record,) = records
    assert record["chosen"]["setting"] == kept.setting_hash
    # Each setting tried has its select round, and none of them keeps weights: only the refit does.
    tried = {visit["setting"] for visit in record["visits"]}
    assert len(tried) == 2 and kept.setting_hash in tried
    select = {r.setting_hash: r for r in kr.tree(single.root) if r.learner == kept.learner and r.role == "select"}
    assert tried <= set(select), "a trial without its select round"
    assert not [select[s].rel for s in tried if select[s].holds_model()]


def test_a_rung_with_replicate_seeds_keeps_the_first_listed_seeds_model(single):
    """Seeds [3, 1, 2] keep seed 3's refit, never the best replicate's, and kept.json records the seed."""
    kept = single.round_of("replicates")
    manifest = kept.manifest()
    if "seed" in manifest:
        assert manifest["seed"] == 3
    record = kept.kept()
    assert record is not None
    assert 3 in kr.values_under(record, r"(^|_)seed$"), "kept.json records no seed 3"
    siblings = [r for r in kr.tree(single.root) if r.setting == kept.setting and r.role == "refit"]
    assert len(siblings) == 3, "each replicate is fitted (a seed is a replicate below the setting)"
    assert [r.rel for r in siblings if r.holds_model()] == [kept.rel]


def test_without_a_refit_the_chosen_select_round_is_kept_and_scored_test_evaluate(tmp_path):
    """With refit false (a tuned threshold) the chosen select round's model is the deployable one, and
    it writes task_evaluate's predictions into that same round."""
    ran = _run(tmp_path, {"hgb": RUNGS["hgb"], "grid": RUNGS["grid"]},
               threshold_policy={"policy": "tuned", "objective": "youden"})
    assert ran.run.plan.spec.raw["refit"] is False
    evaluate = {kr.people()[i] for i in range(kr.N_PEOPLE) if kr.SUBSET_OF_PART[kr.part_of(i)] == "task_evaluate"}
    for base in ("hgb", "grid"):
        kept = ran.round_of(base)
        assert kept.role == "select", (base, kept.rel)
        scored = set(pd.read_parquet(kept.path / "predictions.parquet")["participant_id"].astype(str))
        assert scored == evaluate, base
    (search,) = _grid_records(ran.round_of("grid").learner)
    assert search["chosen"]["setting"] == ran.round_of("grid").setting_hash
    assert {r.rel for r in kr.holding(ran.root)} == {e["round"] for e in ran.pointed().values()}


# --- the pointer -----------------------------------------------------------------------------------


def test_the_pointer_names_each_rungs_round_and_kept_id_and_rungs_sharing_a_learner_share_it(single):
    files = kr.pointers(single.root, single.analysis_id)
    assert files, "no learner-*/kept/<analysis_id>.json"
    by_learner: dict[str, set[str]] = {}
    for path, body in files.items():
        assert path.name == f"{single.analysis_id}.json" and path.parent.name == kr.KEPT_DIRNAME
        assert set(body) == {"analysis_id", "rungs"} and body["analysis_id"] == single.analysis_id
        learner = path.parent.parent
        for rung, entry in body["rungs"].items():
            assert set(entry) == {"round", "kept_id", "weights_sha256"}, (rung, entry)
            kept = kr.Round(single.root / "runs" / entry["round"])
            assert kept.path.is_dir() and kept.learner == learner, (rung, entry["round"])
            assert kept.rel == entry["round"], "the round is given relative to runs/"
            assert kept.kept()["kept_id"] == entry["kept_id"]
        by_learner[learner.name] = {r.split("@")[0] for r in body["rungs"]}
    assert set(HGB_RUNGS) in by_learner.values(), by_learner
    for alone in ("prior", "logreg", "mlp"):
        assert {alone} in by_learner.values(), by_learner


def test_record_experiment_writes_the_same_pointer_again(single):
    from riseup.models import kept

    files = kr.pointers(single.root, single.analysis_id)
    aside = {path: path.with_suffix(".aside") for path in files}
    for path, moved in aside.items():
        path.rename(moved)
    try:
        kept.record_experiment(single.run.plan, single.run.outcome, single.analysis_id)
        assert kr.pointers(single.root, single.analysis_id) == files
        kept.record_experiment(single.run.plan, single.run.outcome, single.analysis_id)
        assert kr.pointers(single.root, single.analysis_id) == files
    finally:
        for path, moved in aside.items():
            if moved.exists():
                moved.replace(path)


def test_a_recording_removes_a_pointer_its_experiment_left_under_another_learner_whatever_the_listing_order(
        tmp_path, monkeypatch):
    """A recording is the whole of an experiment's pointers (``kept.record_experiment``). The experiment's id hashes
    the build and each rung's inputs (``results.OPTIONAL_IDENTITY_FIELDS``) but not, for instance, a setting's
    library defaults, which the setting level does: so an earlier recording of the same id may have left a pointer
    under another learner. Recording again removes it, and the reference names one round whichever order a
    directory is listed in. (A re-run over a rebuilt root is another experiment: ``test_result_identity.py``.)"""
    from riseup.models import kept
    from riseup.preprocessing.io import paths

    ran = _run(tmp_path, {"prior": RUNGS["prior"]})
    (path, body), = kr.pointers(ran.root, ran.analysis_id).items()
    held = body["rungs"]["prior"]["round"]
    stale = "task-mood-0000000000000000/" + held.split("/", 1)[1]
    elsewhere = ran.root / "runs" / stale.rsplit("/", 2)[0] / kr.KEPT_DIRNAME / path.name
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_text(json.dumps({"analysis_id": ran.analysis_id,
                                     "rungs": {"prior": {**body["rungs"]["prior"], "round": stale}}}),
                         encoding="utf-8", newline="\n")
    kept.record_experiment(ran.run.plan, ran.run.outcome, ran.analysis_id)
    assert not elsewhere.exists()
    (pointer,) = kr.pointers(ran.root, ran.analysis_id).values()
    assert pointer["rungs"]["prior"]["round"] == held
    real = paths.list_dir
    for reverse in (False, True):
        monkeypatch.setattr(paths, "list_dir", lambda d, fs, _r=reverse: sorted(real(d, fs), reverse=_r))
        assert kept.resolve(f"{ran.analysis_id}/prior", target_root=ran.root).round_id == held


def test_two_pointers_naming_one_rung_with_different_rounds_are_refused_naming_both(tmp_path):
    from riseup.models import kept

    ran = _run(tmp_path, {"prior": RUNGS["prior"]})
    (path, body), = kr.pointers(ran.root, ran.analysis_id).items()
    stale = "task-mood-0000000000000000/" + body["rungs"]["prior"]["round"].split("/", 1)[1]
    elsewhere = ran.root / "runs" / stale.rsplit("/", 2)[0] / kr.KEPT_DIRNAME / path.name
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_text(json.dumps({"analysis_id": ran.analysis_id,
                                     "rungs": {"prior": {**body["rungs"]["prior"], "round": stale}}}), encoding="utf-8", newline="\n")
    with pytest.raises(kept.KeptRefused) as refused:
        kept.resolve(f"{ran.analysis_id}/prior", target_root=ran.root)
    assert body["rungs"]["prior"]["round"] in str(refused.value) and stale in str(refused.value)


# --- kept.json, the record of purpose -----------------------------------------------------------------


def _lists(value) -> list[list]:
    found = [value] if isinstance(value, list) else []
    if isinstance(value, dict):
        for v in value.values():
            found += _lists(v)
    elif isinstance(value, list):
        for v in value:
            found += _lists(v)
    return found


def _dicts(value) -> list[dict]:
    found = [value] if isinstance(value, dict) else []
    for v in (value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()):
        found += _dicts(v)
    return found


def _holds_items(value, wanted: dict) -> bool:
    return any(all(k in d and d[k] == v for k, v in wanted.items()) for d in _dicts(value))


def test_kept_json_holds_exactly_the_record_of_purpose(single):
    kept = single.round_of("hgb")
    record = kept.kept()
    assert record is not None, f"{kept.rel} holds no kept.json"
    assert set(record) == KEPT_FIELDS
    task = record["task"]
    assert TASK_FIELDS <= set(task), sorted(TASK_FIELDS - set(task))
    classes = task["classes"]
    assert (classes == kr.TASK["classes"]) if isinstance(classes, dict) else (set(classes) == {"unwell", "well"})
    assert task["positive_class"] == kr.POSITIVE
    assert kr.TASK["unit"].items() <= dict(task["unit"]).items()
    assert task["level"] == kr.TASK["level"]
    assert kr.LABELLING in json.dumps(task["labelling"])
    assert {"unwell", "well"} <= set(re.findall(r"[a-z_]+", json.dumps(task["states"])))

    decision = record["decision_rule"]
    assert DECISION_FIELDS <= set(decision)
    assert decision["threshold"]["policy"] == "fixed" and decision["threshold"]["value"] == pytest.approx(0.3)
    assert decision["aggregation"] == "mean_probability"
    assert decision["level"] == kr.TASK["level"]
    assert record["normalisation"] is None, "a table model has no fitted normalisation"

    provenance = record["provenance"]
    assert PROVENANCE_FIELDS <= set(provenance)
    assert provenance["cohort"] == kr.ACRONYM
    assert kr.SPLIT in json.dumps(provenance["split"])
    assert provenance["canonical_build_id"] == single.run.plan.build_id
    assert kept.path.name in json.dumps(provenance["round"])

    assert "hgb" in json.dumps(record["learner"])
    assert _holds_items(record["setting"], fit.resolve_params("hgb", kr.HGB)), record["setting"]
    assert "skops" in str(record["format"]).lower()
    assert KEPT_ID.fullmatch(record["kept_id"]), record["kept_id"]


def test_kept_json_names_the_feature_stores_configuration_and_the_columns_in_order(single):
    record = single.round_of("hgb").kept()
    config = features.read_config(single.root, kr.STORE)
    wanted = {key: config[key] for key in features.CONFIG_KEYS if key in config}
    assert _holds_items(record["inputs"], wanted), "kept.json's inputs lack the store's CONFIG_KEYS"
    units = single.run.plan.task_units.units[list(task_units.OBSERVATION_COLUMNS)]
    columns = tabular.assemble(units, [kr.FEATURES], single.root, unit=single.run.plan.spec.task.unit).columns
    assert list(columns) in _lists(record["inputs"]), "kept.json's inputs lack the model's columns, in order"


def test_a_networks_kept_json_names_its_channels_epoch_length_and_normalisation(single):
    kept = single.round_of("mlp")
    record = kept.kept()
    assert set(record) == KEPT_FIELDS
    assert ["steps"] in _lists(record["inputs"])
    assert 3600 in kr.values_under(record["inputs"], r"epoch_length")
    assert record["normalisation"], "a network's fitted normalisation travels with it"
    assert "steps" in json.dumps(record["normalisation"])
    assert "safetensors" in str(record["format"]).lower()
    manifest = kept.manifest()
    if manifest.get("chosen_iteration") is not None:
        assert record["chosen_iteration"] == manifest["chosen_iteration"]


def test_the_kept_iteration_count_is_the_one_the_refit_ran_chosen_on_test_select(single):
    kept = single.round_of("stop")
    record = kept.kept()
    count = record["chosen_iteration"]
    assert isinstance(count, int) and not isinstance(count, bool) and count >= 1, count
    assert kept.manifest()["chosen_iteration"] == count
    select = [r for r in kr.tree(single.root) if r.setting == kept.setting and r.role == "select"]
    assert len(select) == 1 and select[0].manifest()["chosen_iteration"] == count


def test_kept_ids_are_one_per_round(single):
    by_round: dict[str, set[str]] = {}
    assert single.pointed(), "no kept pointer"
    for entry in single.pointed().values():
        by_round.setdefault(entry["round"], set()).add(entry["kept_id"])
    assert all(len(ids) == 1 for ids in by_round.values()), by_round
    ids = [next(iter(v)) for v in by_round.values()]
    assert len(set(ids)) == len(ids), "two kept rounds share a kept_id"
    assert all(KEPT_ID.fullmatch(i) for i in ids), ids


# --- the formats ---------------------------------------------------------------------------------


def test_scikit_learn_models_are_kept_as_skops_and_networks_as_safetensors_never_a_pickle(single):
    for base in SKLEARN_RUNGS:
        model = single.round_of(base).model_dir
        assert (model / "model.skops").is_file(), (base, sorted(p.name for p in model.iterdir()))
    network = single.round_of("mlp").model_dir
    assert {"model.safetensors", "spec.json"} <= {p.name for p in network.iterdir()}
    assert artifacts.read_spec(network) and artifacts.load_weights(network)
    for kept in kr.holding(single.root):
        assert not kr.pickles_in(kept.model_dir), (kept.rel, kr.pickles_in(kept.model_dir))


#: What a kept scikit-learn model may ask to be trusted: scikit-learn and NumPy types, and RISE UP's own wrappers,
#: each by its exact name in ``artifacts.TRUSTED_TYPES``. Never a function, a module of
#: the operating system, or anything of the caller's.
ALLOWED_TYPE_PREFIXES = ("sklearn.", "numpy.", "scipy.", "riseup.", "builtins.")
FORBIDDEN_TYPES = re.compile(r"^(builtins\.(eval|exec|compile|getattr|setattr|__import__|function|open)$|"
                             r"functools\.|os\.|posix\.|subprocess\.|importlib\.|__main__\.|tests\.)")


def test_a_skops_file_needs_trust_only_for_scikit_learn_numpy_scipy_and_riseups_own_types(single):
    from skops import io as skops_io

    for base in ("prior", "hgb", "logreg"):
        path = single.round_of(base).model_dir / "model.skops"
        untrusted = skops_io.get_untrusted_types(file=path)
        assert all(name.startswith(ALLOWED_TYPE_PREFIXES) for name in untrusted), (base, untrusted)
        assert not [name for name in untrusted if FORBIDDEN_TYPES.match(name)], (base, untrusted)
        assert set(untrusted) <= set(artifacts.TRUSTED_TYPES), (base, set(untrusted) - set(artifacts.TRUSTED_TYPES))


def test_skops_is_declared_in_the_models_extra():
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert any(re.match(r"skops\b", dependency) for dependency in extras["models"]), extras["models"]


def _in_a_fresh_process(code: str) -> str:
    """Run ``code`` where torch was never loaded, and return what it printed: on macOS XGBoost crashes beside a
    torch that has run threaded work (``models/openmp.guard_second_runtime``), and this session loads torch first."""
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                            timeout=600, cwd=REPO, encoding="utf-8")
    assert result.returncode == 0, (result.stdout[-2000:], result.stderr[-3000:])
    return result.stdout


def test_an_xgboost_model_is_kept_as_xgboosts_own_json(tmp_path):
    pytest.importorskip("xgboost")
    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    path = kr.spec(tmp_path / "specs", selection=BRIER, rungs={
        "xgb": {"model": "xgboost", "params": {"n_estimators": 10, "max_depth": 3, "n_jobs": 1},
                "sources": [kr.FEATURES]}})
    _in_a_fresh_process(f"""
        from riseup.run import experiment
        raise SystemExit(experiment.main(["--data-root", {str(root)!r}, "--experiment", {str(path)!r}]))
    """)
    (analysis_id,) = kr.analysis_ids(root)
    kept = kr.kept_round(root, analysis_id, "xgb")
    model = kept.model_dir
    assert kept.holds_model() and not kr.pickles_in(model), kr.pickles_in(model)
    loaded = json.loads(_in_a_fresh_process(f"""
        import json, pathlib, xgboost
        loaded = []
        for path in sorted(pathlib.Path({str(model)!r}).glob("*.json")):
            try:
                loaded.append([path.name, xgboost.Booster(model_file=str(path)).num_boosted_rounds()])
            except xgboost.core.XGBoostError:
                pass
        print(json.dumps(loaded))
    """).strip().splitlines()[-1])
    assert loaded and all(n == 10 for _, n in loaded), (sorted(p.name for p in model.iterdir()), loaded)
    assert re.search(r"xgboost|json", str(kept.kept()["format"]).lower())


# --- no checkpoint outlives its round ----------------------------------------------------------------


def test_no_round_ends_holding_checkpoints(single):
    left = [r.rel for r in kr.tree(single.root)
            if (r.path / kr.CHECKPOINTS).is_dir() and any(p.is_file() for p in (r.path / kr.CHECKPOINTS).rglob("*"))]
    assert not left, f"rounds ended holding checkpoints: {left}"
    assert single.round_of("mlp").holds_model(), "the network's kept round keeps its weights in model/"


# --- the kept side of a rerun -------------------------------------------------------------------------


def _fingerprint(directory: pathlib.Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def test_a_kept_round_keeps_its_model_through_a_rerun_that_skips_it(single):
    """Another experiment (the same rungs renamed: names move no hash) reaches the kept rounds, skips them,
    and points at them with the same kept_id; their weights are untouched."""
    bases = ("prior", "hgb", "mlp")
    before = {base: single.round_of(base) for base in bases}
    models = {base: _fingerprint(r.model_dir) for base, r in before.items()}
    stamps = {base: (r.path / "predictions.parquet").stat().st_mtime_ns for base, r in before.items()}
    again = _run(single.root.parent, {f"{b}_again": RUNGS[b] for b in bases}, root=single.root, name="again.json",
                 threshold_policy=FIXED_THRESHOLD, metrics=("auroc", "brier", "recall"))
    assert again.analysis_id != single.analysis_id
    for base, kept in before.items():
        entry = again.entries(f"{base}_again")
        (only,) = entry.values()
        assert only["round"] == kept.rel and only["kept_id"] == kept.kept()["kept_id"], base
        assert (kept.path / "predictions.parquet").stat().st_mtime_ns == stamps[base], f"{base}'s round was refitted"
        assert _fingerprint(kept.model_dir) == models[base], f"{base}'s kept weights changed on a skipped rerun"


def test_a_crashed_kept_round_resumes_and_keeps_its_model_again(tmp_path):
    rungs = {"prior": RUNGS["prior"], "hgb": RUNGS["hgb"]}
    first = _run(tmp_path, rungs)
    crashed = first.round_of("hgb")
    untouched = first.round_of("prior")
    stamp = (untouched.path / "predictions.parquet").stat().st_mtime_ns
    manifest = crashed.manifest()
    manifest["status"] = "stopped"
    (crashed.path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    shutil.rmtree(crashed.model_dir)
    (crashed.path / kr.KEPT_JSON).unlink()
    second = _run(tmp_path, {f"{k}_again": v for k, v in rungs.items()}, root=first.root, name="again.json")
    resumed = second.round_of("hgb_again")
    assert resumed.rel == crashed.rel
    assert resumed.manifest()["status"] == "complete"
    assert resumed.holds_model() and (resumed.model_dir / "model.skops").is_file()
    assert resumed.kept() is not None and set(resumed.kept()) == KEPT_FIELDS
    assert (untouched.path / "predictions.parquet").stat().st_mtime_ns == stamp, "a complete round was refitted"
    assert untouched.holds_model()
