"""Explaining a kept model end to end: ``models.explanations`` and ``python -m riseup.run.explain``.

A model is kept on the kept-models fixture root (``tests/models/_kept_root.py``: ``unwell`` people walk
less, so a steps feature store and the ``steps`` channel carry the signal; ``hr_avg`` is noise) by a
``single_split`` experiment (``hgb``, ``logreg``, ``mlp`` on both channels, the ``dummy_prior`` floor) and a
``nested_cv`` one (an ``hgb`` that keeps every setting's select-round weights, the same with two seeds, and
one that keeps nothing but its final round). What it pins:

- **on whom**: a ``single_split`` model on ``task_evaluate`` alone, not in sample; ``--subset`` select,
  fit and all marked in sample; a ``nested_cv`` final round explained by its outer rounds' kept models, each
  on its own evaluate part, or in sample when they kept nothing, with ``in_sample: true`` in the manifest and
  every figure's sidecar, a network's outer rounds each standardised with its own round's
  statistics, a replicate rung's outer rounds found under its kept seed's name; a ``nested_cv`` model has no
  select or fit people;
- **the run**: ``runs/explain-<h16>/`` with its manifest, tables (gated) and ``metrics.json``; the same
  command twice gives a byte-identical ``importance.parquet``; a complete run is refused
  (exit 3) without ``--overwrite``;
- **nothing else moves**: no file of the experiment's records and no run it read changes,
  and no round is added to the run tree;
- **the dry run** prints the people, units and methods and writes nothing;
- **the methods**: the steps feature leads the table models, the ``steps`` channel the network, each with
  its family's group; a floor explained against another model's inputs loses exactly nothing, and with no
  inputs has nothing to permute; a method that does not apply, or a missing extra, is refused naming it;
- **figures**: saved under ``figures/explain/<run id>/``, each with a sidecar naming the model, the
  rung and the run;
- **another root**: explained through ``models.apply``, on its labelled units.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import pandas as pd
import pytest

from riseup import experiments
from tests.models import _kept_root as kr

pytest.importorskip("shap")
pytest.importorskip("captum")
pytest.importorskip("torch")

RUNGS = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps", "hr_avg"]},
    "prior": {"model": "dummy_prior", "sources": []},
}
NESTED = {
    "kept_outer": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES], "keep_weights": "all"},
    "kept_seeded": {"model": "hgb", "params": dict(kr.HGB, max_iter=12), "sources": [kr.FEATURES],
                    "keep_weights": "all", "seeds": [0, 1]},
    "final_only": {"model": "hgb", "params": dict(kr.HGB, max_iter=14), "sources": [kr.FEATURES]},
}
EXPLAIN_DIR = "explain-"


@dataclasses.dataclass(frozen=True)
class Source:
    root: pathlib.Path
    single: str
    nested: str


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Source:
    directory = tmp_path_factory.mktemp("explain-source")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    single = experiments.run(root, kr.spec(directory / "specs", rungs=RUNGS, name="single.json"), progress=False)
    nested = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "holdout", rungs=NESTED,
                                           name="nested.json"), progress=False)
    return Source(root, single.scored["analysis_id"], nested.scored["analysis_id"])


def _explain(root: pathlib.Path, kept: str, *extra) -> int:
    from riseup.run import explain as runner

    try:
        code = runner.main(["--data-root", str(root), "--kept", kept, *[str(e) for e in extra]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


def _runs(root: pathlib.Path) -> list[pathlib.Path]:
    base = root / "runs"
    return sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(EXPLAIN_DIR))


def _newest(root: pathlib.Path, before: list[pathlib.Path]) -> pathlib.Path:
    added = [p for p in _runs(root) if p not in before]
    assert len(added) == 1, added
    return added[0]


def _manifest(run: pathlib.Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def _importance(run: pathlib.Path) -> pd.DataFrame:
    return pd.read_parquet(run / "importance.parquet")


def _snapshot(root: pathlib.Path) -> dict[str, str]:
    """Every file of the root but explanations and their figures, with a hash of its bytes."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or rel.startswith("runs/explain-") or rel.startswith("figures/explain"):
            continue
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def hgb_run(source) -> pathlib.Path:
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/hgb") == 0
    return _newest(source.root, before)


def test_a_single_split_model_is_explained_on_test_evaluate_and_not_in_sample(source, hgb_run):
    manifest = _manifest(hgb_run)
    assert manifest["status"] == "complete" and manifest["verb"] == "explain"
    assert manifest["subset"] == "evaluate" and manifest["in_sample"] is False
    split = pd.read_parquet(source.root / "splits" / f"{kr.SPLIT}.parquet")
    evaluate = set(split.loc[split["task_set"] == "task_evaluate", "participant_id"].astype(str))
    attributions = pd.read_parquet(hgb_run / "attributions.parquet")
    assert set(attributions["participant_id"]) == evaluate
    assert manifest["methods"] == ["permutation", "shap"]
    assert manifest["checks"]["additivity_max_error"] < 1e-6


def test_the_steps_feature_leads_and_its_family_is_a_group(hgb_run):
    importance = _importance(hgb_run)
    permuted = importance.loc[(importance["method"] == "permutation") & (importance["kind"] == "input")]
    assert permuted.set_index("input")["value"].idxmax() == "steps__mean"
    groups = importance.loc[importance["kind"] == "group", "input"]
    assert set(groups) == {f"features:{kr.STORE}[descriptive]"}
    metrics = json.loads((hgb_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metric"] == "auroc" and metrics["n_people"] == 12


def test_the_same_command_twice_gives_byte_identical_importance(source, hgb_run):
    first = (hgb_run / "importance.parquet").read_bytes()
    assert _explain(source.root, f"{source.single}/hgb") == 3  # complete: refused without --overwrite
    assert _explain(source.root, f"{source.single}/hgb", "--overwrite") == 0
    assert (hgb_run / "importance.parquet").read_bytes() == first


def test_explaining_moves_nothing_of_the_experiment_or_its_runs(source, hgb_run):
    before = _snapshot(source.root)
    rounds = {r.rel for r in kr.tree(source.root)}
    assert _explain(source.root, f"{source.single}/logreg") == 0
    assert _snapshot(source.root) == before
    assert {r.rel for r in kr.tree(source.root)} == rounds


def test_a_dry_run_says_on_whom_and_how_and_writes_nothing(source, capsys):
    before = _snapshot(source.root), _runs(source.root)
    figures = sorted((source.root / "figures").rglob("*")) if (source.root / "figures").exists() else []
    assert _explain(source.root, f"{source.single}/mlp", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "people" in out and "units" in out and "permutation, integrated_gradients" in out
    assert (_snapshot(source.root), _runs(source.root)) == before
    assert (sorted((source.root / "figures").rglob("*")) if (source.root / "figures").exists() else []) == figures


def test_a_network_leans_on_steps_not_hr_avg_and_its_maps_are_written(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/mlp") == 0
    run = _newest(source.root, before)
    importance = _importance(run).set_index(["method", "input"])
    assert importance.loc[("permutation", "steps"), "value"] > importance.loc[("permutation", "hr_avg"), "value"]
    attributions = pd.read_parquet(run / "attributions.parquet")
    assert set(attributions["axis"]) == {"channel", "hour", "day", "person_day_hour"}
    assert _manifest(run)["checks"]["completeness_max_delta"] < 1e-3
    names = {p.stem for p in (source.root / "figures" / "explain" / run.name).glob("*.png")}
    assert {"ig_hours_unwell", "ig_days_unwell"} <= names


@pytest.mark.parametrize("subset", ["select", "fit", "all"])
def test_anything_but_evaluate_is_marked_in_sample(source, subset):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/logreg", "--subset", subset, "--methods", "linear") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is True and "in sample: these people were fitted" in manifest["in_sample_reason"]


def test_a_nested_final_round_without_kept_outer_weights_is_in_sample_and_every_sidecar_says_so(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.nested}/final_only") == 0
    run = _newest(source.root, before)
    manifest = _manifest(run)
    assert manifest["in_sample"] is True and len(manifest["pieces"]) == 1
    sidecars = list((source.root / "figures" / "explain" / run.name).glob("*.json"))
    assert sidecars
    for path in sidecars:
        body = json.loads(path.read_text(encoding="utf-8"))
        assert body["in_sample"] is True and body["in_sample_mark"] == "in sample: these people were fitted"
        assert body["run_id"] == run.name and body["rung"] == "final_only" and body["model"] == "hgb"


def test_a_nested_final_round_is_explained_by_its_kept_outer_rounds_each_on_its_own_part(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.nested}/kept_outer") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is False
    parts = sorted(p["part"] for p in manifest["pieces"])
    assert parts == list(range(kr.N_PARTS))
    assert all("-select-" in p["round"] for p in manifest["pieces"])
    assert sum(p["n_people"] for p in manifest["pieces"]) == kr.N_PEOPLE


def test_each_outer_rounds_network_is_standardised_with_its_own_rounds_statistics(tmp_path, monkeypatch):
    """A network's outer rounds were fitted on inputs standardised by statistics fitted on their own fit parts
    (``model/spec.json``), never by the final round's, fitted on every part; a round recording none is refused,
    naming it."""
    from riseup.models import apply as apply_mod
    from riseup.models import explanations
    from riseup.models import kept as kept_mod
    from riseup.models.io import artifacts
    from riseup.run import explain as runner

    root = kr.write_root(tmp_path / "root")
    rungs = {"mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"], "keep_weights": "all"}}
    ran = experiments.run(root, kr.spec(tmp_path / "specs", "nested_cv", "holdout", rungs=rungs,
                                        selection={"metric": "brier", "level": "participant"}), progress=False)
    planned = runner.plan_reference(root, f"{ran.scored['analysis_id']}/mlp", methods=["integrated_gradients"])
    assert len(planned.pieces) == kr.N_PARTS and planned.in_sample is False
    final = planned.kept.record["normalisation"]["statistics"]
    used: dict[str, dict] = {}
    real = apply_mod.array_inputs

    def spy(record, units, root_, *, round_id, **kwargs):
        used[round_id] = (record["normalisation"] or {}).get("statistics")
        return real(record, units, root_, round_id=round_id, **kwargs)

    monkeypatch.setattr(apply_mod, "array_inputs", spy)
    for piece in planned.pieces:
        explanations._load(planned, piece, device="cpu", byte_budget=None, force_full_read=False)
        own = artifacts.read_spec(kept_mod.model_dir(root, piece.round_id))["normalisation"]["statistics"]
        assert own != final and used[piece.round_id] == own, piece.round_id

    piece = planned.pieces[0]
    spec_path = kept_mod.model_dir(root, piece.round_id) / artifacts.SPEC_NAME
    spec_path.write_text(json.dumps({**json.loads(spec_path.read_text(encoding="utf-8")), "normalisation": None}), encoding="utf-8", newline="\n")
    with pytest.raises(kept_mod.KeptRefused, match=piece.round_id):
        explanations._load(planned, piece, device="cpu", byte_budget=None, force_full_read=False)


def test_a_replicate_rung_is_explained_by_its_kept_seeds_outer_rounds(source):
    """The record keys a replicate's rounds by ``<rung>@seed<k>`` and the reference names ``<rung>``: the outer
    rounds are those of the seed the rung kept, so its final round is explained out of sample."""
    from riseup.analysis.io import results
    from riseup.run import explain as runner

    record = results.read_record(source.root, source.nested)
    assert "kept_seeded" not in record["runs"] and record["kept"]["kept_seeded"]["rung"] == "kept_seeded@seed0"
    planned = runner.plan_reference(source.root, f"{source.nested}/kept_seeded", methods=["permutation"])
    assert planned.in_sample is False, planned.in_sample_reason
    assert sorted(p.part for p in planned.pieces) == list(range(kr.N_PARTS))


def test_a_nested_model_has_no_select_or_fit_people(source, capsys):
    assert _explain(source.root, f"{source.nested}/final_only", "--subset", "select") == 1
    assert "no select people" in capsys.readouterr().err


def test_a_floor_loses_nothing_on_another_models_inputs_and_has_nothing_of_its_own(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/prior", "--inputs-of", f"{source.single}/hgb") == 0
    importance = _importance(_newest(source.root, before))
    assert len(importance) and (importance["value"] == 0).all()
    assert (importance["ci_low"] <= 0).all() and (importance["ci_high"] >= 0).all()
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/prior") == 0
    run = _newest(source.root, before)
    assert _importance(run).empty and any("nothing to permute" in n for n in _manifest(run)["notes"])


@pytest.mark.parametrize("methods, named", [("shap", "do not apply"), ("saliency", "unknown method")])
def test_a_method_that_does_not_apply_is_refused_naming_it(source, capsys, methods, named):
    assert _explain(source.root, f"{source.single}/mlp", "--methods", methods) == 1
    assert named in capsys.readouterr().err


def test_a_missing_extra_is_a_refusal_naming_it(source, capsys, monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "shap" else real(name, *a))
    assert _explain(source.root, f"{source.single}/hgb", "--seed", "7") == 1
    assert "riseup[explain]" in capsys.readouterr().err


def test_another_root_is_explained_on_its_labelled_units_through_apply(source, tmp_path):
    other = kr.write_root(tmp_path / "other", seed=1, acronym="kept_fixture_other")
    kr.build_features(other)
    assert _explain(other, f"{source.single}/hgb", "--kept-root", source.root) == 0
    run = _runs(other)[0]
    manifest = _manifest(run)
    assert manifest["in_sample"] is False and manifest["pieces"][0]["n_people"] == kr.N_PEOPLE
    assert any("another root" in n for n in manifest["notes"])
    assert _explain(other, f"{source.single}/hgb", "--kept-root", source.root, "--subset", "select") == 1


def test_a_round_directory_on_a_root_named_relatively_is_the_kept_root(source, monkeypatch):
    """A kept model named by its round's absolute path, on a ``--data-root`` given relative to the working
    directory, is explained on its own root's split (not as another root's application), scored by the default
    scoring (a directory names no experiment). Its own seed, so that no other test on the shared fixture has
    written the same explanation already."""
    monkeypatch.chdir(source.root.parent)
    directory = kr.kept_round(source.root, source.single, "hgb").path
    before = _runs(source.root)
    assert _explain(pathlib.Path(source.root.name), str(directory), "--n-draws", "20", "--seed", "17") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is False and manifest["scoring"]["source"] == "default"
    assert not any("another root" in n for n in manifest["notes"])
