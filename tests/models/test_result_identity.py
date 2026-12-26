"""What identifies a result (``docs/developer/models/developer-guide/identity.md``).

A model is kept on a small root (``tests/models/_kept_root.py``) whose canonical build is
recorded, and the root is then rebuilt by rewriting its build record (what a rebuild
changes, as far as the code can tell). What it pins:

- **gap 1**: a feature set swept from another build than the root's is refused by every
  reader, at planning (``--dry-run`` included, exit 1) and on apply, naming both builds;
- **gap 2**: the experiment id moves with the build and with what each rung read, so a
  re-run over a rebuilt root writes a new record instead of stopping at "already recorded";
- **gap 3**: the versions are recorded on every run and a reused result under other
  versions warns; the weights' checksum is written with them, pinned by the kept record
  and the experiment's pointer, and checked when a kept model is loaded.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shutil

import pytest

from riseup import experiments
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

BUILD_A = "a" * 32
BUILD_B = "b" * 32
RUNGS = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]},
    "prior": {"model": "dummy_prior", "sources": []},
}


@dataclasses.dataclass(frozen=True)
class Source:
    root: pathlib.Path
    spec: pathlib.Path
    run: experiments.ExperimentRun

    @property
    def analysis_id(self) -> str:
        return self.run.scored["analysis_id"]


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Source:
    """A root at build A, its feature set swept from it, and a ``single_split`` experiment keeping two models."""
    directory = tmp_path_factory.mktemp("identity-source")
    root = kr.write_root(directory / "root")
    kr.set_build(root, BUILD_A)
    kr.build_features(root)
    spec = kr.spec(directory / "specs", rungs=RUNGS, selection={"metric": "brier", "level": "participant"})
    return Source(root, spec, experiments.run(root, spec, progress=False))


def _copy(source: Source, tmp_path: pathlib.Path) -> pathlib.Path:
    """A scratch copy of the source root, to rebuild without touching the module's."""
    copy = tmp_path / "root"
    shutil.copytree(source.root, copy)
    return copy


# --- gap 1: a feature set from another build ------------------------------------------------------


def test_the_source_records_the_build_its_feature_set_was_swept_from(source):
    from riseup.preprocessing.io import features

    assert features.read_config(source.root, kr.STORE)["canonical_build_id"] == BUILD_A
    assert source.run.outcome.record["canonical_build_id"] == BUILD_A


def test_planning_over_a_rebuilt_root_refuses_its_stale_feature_set_naming_both_builds(source, tmp_path, capsys):
    root = _copy(source, tmp_path)
    kr.set_build(root, BUILD_B)
    assert kr.run_experiment(root, source.spec, "--dry-run") == 1
    err = capsys.readouterr().err
    assert kr.STORE in err and BUILD_A in err and BUILD_B in err and "--overwrite" in err


def test_a_feature_set_with_no_recorded_build_is_still_read(source, tmp_path):
    """Unknown is never out of date: a set swept before build records existed plans as before."""
    import json

    from riseup.preprocessing.io import features

    root = _copy(source, tmp_path)
    kr.set_build(root, BUILD_B)
    path = features.config_path(root, kr.STORE)
    config = json.loads(path.read_text(encoding="utf-8"))
    config.pop("canonical_build_id")
    path.write_text(json.dumps(config), encoding="utf-8", newline="\n")
    assert kr.run_experiment(root, source.spec, "--dry-run") == 0


def test_applying_to_a_root_whose_feature_set_is_stale_is_refused(source, tmp_path):
    from riseup.models.apply import apply

    target = kr.write_root(tmp_path / "target", seed=3, labels=False, split=False)
    kr.set_build(target, BUILD_A)
    kr.build_features(target)
    kr.set_build(target, BUILD_B)
    with pytest.raises(ValueError, match=f"build {BUILD_A}.*rebuilt \\(build {BUILD_B}\\)"):
        apply(target, f"{source.analysis_id}/hgb", kept_root=source.root)


# --- gap 2: the experiment id hashes the build and what each rung read ----------------------------


def test_the_record_holds_what_each_rung_read_and_its_id_hashes_it(source):
    from riseup.analysis.io import results

    record = source.run.outcome.record
    (feature_set,) = record["inputs"]["hgb"]  # the feature set's whole config.json, as the learner level hashes it
    assert feature_set["source"] == kr.FEATURES and feature_set["config"]["canonical_build_id"] == BUILD_A
    assert record["inputs"]["prior"] == []
    assert source.analysis_id == results.compute_experiment_id(record)
    old_shape = {k: v for k, v in record.items() if k not in ("canonical_build_id", "inputs")}
    assert results.compute_experiment_id(old_shape) != source.analysis_id


def test_a_rerun_over_a_rebuilt_root_is_a_new_experiment_beside_the_old(source, tmp_path):
    """Not "already recorded" (exit 3): a new record, and each reference names its own experiment's round."""
    from riseup.models import kept

    root = _copy(source, tmp_path)
    kr.set_build(root, BUILD_B)
    kr.build_features(root, overwrite=True)
    assert kr.run_experiment(root, source.spec) == 0
    (new_id,) = kr.analysis_ids(root) - {source.analysis_id}
    assert kr.record(root, new_id)["canonical_build_id"] == BUILD_B
    old_round = kept.resolve(f"{source.analysis_id}/hgb", target_root=root).round_id
    new_round = kept.resolve(f"{new_id}/hgb", target_root=root).round_id
    assert old_round != new_round and old_round == source.run.outcome.record["kept"]["hgb"]["round"]


def test_a_feature_set_swept_again_with_other_settings_moves_the_id(source, tmp_path):
    root = _copy(source, tmp_path)
    kr.build_features(root, max_signal_value=20000, overwrite=True)
    assert kr.run_experiment(root, source.spec) == 0
    assert len(kr.analysis_ids(root) - {source.analysis_id}) == 1


def test_the_same_spec_on_the_same_build_and_inputs_is_already_recorded(source, tmp_path):
    root = _copy(source, tmp_path)
    assert kr.run_experiment(root, source.spec) == 3
    assert kr.analysis_ids(root) == {source.analysis_id}


@pytest.mark.parametrize("version", [None, "0.0.1"])
def test_the_version_that_computed_a_feature_set_moves_no_id(source, tmp_path, version):
    """A set that records the version of RISE UP, one that records another and one written before the key existed are
    one input: the same learner, whose rounds are reused, and the same experiment."""
    import json

    from riseup.preprocessing.io import features

    def learners(root):
        return sorted(p.relative_to(root).as_posix() for p in (root / "runs").glob("task-*/learner-*"))

    root = _copy(source, tmp_path)
    path = features.config_path(root, kr.STORE)
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config.pop("riseup_version")
    path.write_text(json.dumps({**config, **({} if version is None else {"riseup_version": version})}),
                    encoding="utf-8", newline="\n")
    shutil.rmtree(root / "analysis")
    assert kr.run_experiment(root, source.spec) == 0
    assert kr.analysis_ids(root) == {source.analysis_id}
    assert learners(root) == learners(source.root)


def test_an_apply_records_each_applications_model_and_inputs(source, tmp_path):
    root = _copy(source, tmp_path)
    spec = kr.apply_spec(tmp_path / "specs", kept={"hgb": f"{source.analysis_id}/hgb"})
    assert kr.run_experiment(root, spec) == 0
    (applied,) = kr.analysis_ids(root) - {source.analysis_id}
    entry = kr.record(root, applied)["inputs"]["hgb"]
    assert entry["source"]["kept_id"] == source.run.outcome.record["kept"]["hgb"]["kept_id"]
    assert entry["inputs"]["stores"][kr.STORE]["max_signal_value"] == 15000.0  # the target's set, as apply checks it


# --- gap 3: the versions, recorded and compared on reuse ------------------------------------------


def _age(manifest_path: pathlib.Path) -> None:
    """Make a run look made under another numpy: what an upgrade between two runs leaves."""
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["packages"] = {**manifest["packages"], "numpy": "0.0.1"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")


def _drift(caught) -> list[str]:
    from riseup.models.io import runs

    return [str(w.message) for w in caught if issubclass(w.category, runs.VersionDrift)]


def test_rerunning_a_recorded_experiment_warns_of_rounds_made_under_other_versions_and_registers_nothing(
        source, tmp_path):
    """A plain rerun of a recorded experiment answers exit 3 without registering (it reads nothing of the dataset, so
    a run writing the tables does not refuse it), and still says which of its rounds were made under other versions:
    their manifests are under runs/."""
    import warnings

    from riseup.preprocessing.io import run_marker

    root = _copy(source, tmp_path)
    rounds = list((root / "runs").glob("task-*/learner-*/setting-*/round-*/manifest.json"))
    assert rounds and all("packages" in p.read_text(encoding="utf-8") for p in rounds)
    with run_marker.hold(root, command="python -m riseup.run.coverage --apply", writes=run_marker.parts(tables=True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert kr.run_experiment(root, source.spec) == 3  # a registration would have been refused: exit 4
        assert _drift(caught) == []  # nothing differs: nothing said
        for path in rounds:
            _age(path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert kr.run_experiment(root, source.spec) == 3
    assert not (root / run_marker.READING).exists()
    drift = _drift(caught)
    assert len(drift) >= len(rounds) and len(set(drift)) == 1  # one wording for every round
    assert "a complete fit round" in drift[0] and "numpy 0.0.1 -> " in drift[0]


def test_reusing_complete_rounds_made_under_other_versions_warns_once_per_difference(source, tmp_path):
    import warnings

    root = _copy(source, tmp_path)
    rounds = list((root / "runs").glob("task-*/learner-*/setting-*/round-*/manifest.json"))
    assert rounds and all("packages" in p.read_text(encoding="utf-8") for p in rounds)
    # A rescore reuses every round, registered as reading the dataset.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kr.run_experiment(root, source.spec, "--rescore") == 0
    assert _drift(caught) == []  # nothing differs: nothing said
    for path in rounds:
        _age(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kr.run_experiment(root, source.spec, "--rescore") == 0
    drift = _drift(caught)
    assert len(drift) >= len(rounds) and len(set(drift)) == 1  # one wording for every round
    assert "a complete fit round" in drift[0] and "numpy 0.0.1 -> " in drift[0]


def test_reading_back_an_application_or_an_explanation_made_under_other_versions_warns(source, tmp_path):
    import warnings

    from riseup.models.explain import explanations
    from riseup.models.apply import apply

    pytest.importorskip("shap")
    root = _copy(source, tmp_path)
    reference = f"{source.analysis_id}/hgb"
    first = apply(root, reference)
    explained = explanations.explain(root, reference, methods=["shap"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert apply(root, reference).state == "skipped"
        assert explanations.explain(root, reference, methods=["shap"]).state == "skipped"
    assert _drift(caught) == []
    _age(pathlib.Path(first.directory) / "manifest.json")
    _age(pathlib.Path(explained.directory) / "manifest.json")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        apply(root, reference)
        explanations.explain(root, reference, methods=["shap"])
    drift = _drift(caught)
    assert any("a complete application" in m for m in drift) and any("a complete explanation" in m for m in drift)


# --- gap 3: the weights' checksum, pinned by the records and checked when loaded ---------------------


def _kept(root: pathlib.Path, analysis_id: str, rung: str) -> kr.Round:
    return kr.kept_round(root, analysis_id, rung)


@pytest.mark.parametrize("rung", ["hgb", "mlp"])
def test_the_kept_record_and_the_pointer_pin_the_weights_written(source, rung):
    import json

    from riseup.models.io import artifacts

    kept = _kept(source.root, source.analysis_id, rung)
    written = artifacts.read_written(kept.model_dir)
    assert written["files"] and set(written["files"]) == set(artifacts.FORMAT_FILES[written["format"]])
    record = kept.kept()
    assert record["weights_sha256"] == written["files"]
    # The provenance names the code and packages that wrote the weights, not the keeping's.
    assert record["provenance"]["code_version"] == written["code_version"]
    assert record["provenance"]["packages"] == written["packages"]
    (pointer,) = [b for b in kr.pointers(source.root, source.analysis_id).values() if rung in b["rungs"]]
    assert pointer["rungs"][rung]["weights_sha256"] == written["files"]
    assert json.dumps(written["files"]) in json.dumps(record)


@pytest.mark.parametrize("rung, file", [("hgb", "model.skops"), ("mlp", "model.safetensors")])
def test_a_kept_model_whose_files_changed_is_refused_when_loaded(source, tmp_path, rung, file):
    from riseup.models.apply import apply
    from riseup.models.io import artifacts

    root = _copy(source, tmp_path)
    path = _kept(root, source.analysis_id, rung).model_dir / file
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(artifacts.WeightsMismatch, match=f"{file}.*not the file it was kept with"):
        apply(root, f"{source.analysis_id}/{rung}")
    assert not kr.applications(root)


def test_a_round_refitted_after_an_experiment_recorded_it_is_refused_by_that_experiments_reference(
        source, tmp_path):
    """The round's model/ is written again (a refit) and kept again: its kept.json is replaced (it described the
    old weights), and the earlier experiment's pointer, holding the old checksum, no longer names those weights."""
    from riseup.models import kept as kept_mod
    from riseup.models.apply import apply
    from riseup.models.io import artifacts

    root = _copy(source, tmp_path)
    reference = f"{source.analysis_id}/hgb"
    kept = _kept(root, source.analysis_id, "hgb")
    before = kept.kept()
    model = artifacts.load_model(kept.model_dir)
    artifacts.save_model(kept.model_dir, model, key="hgb")  # what a refit leaves: other bytes
    refitted = artifacts.weights_checksum(kept.model_dir)
    assert refitted != before["weights_sha256"]
    # Not kept again yet: the reference resolves (pointer and kept.json agree), and the load refuses the bytes.
    found = kept_mod.resolve(reference, target_root=root)
    with pytest.raises(artifacts.WeightsMismatch):
        kept_mod.load_model(found)
    # Kept again (by any experiment keeping the round): kept.json now describes the weights on disk.
    held = kept_mod.write_kept(root, kept.rel, before)
    assert held["weights_sha256"] == refitted and kept.kept()["weights_sha256"] == refitted
    with pytest.raises(kept_mod.KeptRefused, match="fitted again after .* recorded it"):
        kept_mod.resolve(reference, target_root=root)
    # Named by its directory, the round is taken as it is now.
    assert apply(root, str(kept.path)).state == "applied"


def test_keeping_a_round_again_with_its_weights_unchanged_leaves_its_kept_json(source, tmp_path):
    from riseup.models import kept as kept_mod

    root = _copy(source, tmp_path)
    kept = _kept(root, source.analysis_id, "hgb")
    before = (kept.path / kr.KEPT_JSON).read_bytes()
    kept_mod.write_kept(root, kept.rel, {**kept.kept(), "decision_rule": {**kept.kept()["decision_rule"]}})
    assert (kept.path / kr.KEPT_JSON).read_bytes() == before


def test_a_model_kept_before_the_checksum_existed_loads_and_its_application_is_named_as_before(source, tmp_path):
    """Unknown is never a mismatch: no written.json, no weights_sha256 anywhere, and the application's id hashes no
    checksum (as before the checksum existed), while a pinned model's does."""
    from riseup.models import apply as apply_mod

    root = _copy(source, tmp_path)
    reference = f"{source.analysis_id}/hgb"
    pinned = apply_mod.plan(root, reference)
    assert pinned.spec.source["weights_sha256"] == pinned.kept.record["weights_sha256"]
    kr.unpin_weights(root, _kept(root, source.analysis_id, "hgb"))
    unknown = apply_mod.plan(root, reference)
    assert "weights_sha256" not in unknown.spec.source and unknown.kept.weights_sha256 is None
    assert unknown.run_id != pinned.run_id  # other weights (or unknown ones) make another application
    assert apply_mod.run(unknown).state == "applied"


# --- the smaller items -------------------------------------------------------------------------------


def test_apply_compares_every_feature_set_setting_reading_one_the_kept_record_lacks_as_none(source, tmp_path):
    """A model kept from a feature set swept before a setting existed is refused until kept again."""
    import json

    from riseup.models import kept as kept_mod
    from riseup.models.apply import apply

    root = _copy(source, tmp_path)
    path = _kept(root, source.analysis_id, "hgb").path / kr.KEPT_JSON
    record = json.loads(path.read_text(encoding="utf-8"))
    record["inputs"]["stores"][kr.STORE].pop("respect_sessions")
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    with pytest.raises(kept_mod.KeptRefused, match="(?s)respect_sessions: True here, None for the model.*"
                                                   "compute a feature set here with the model's settings"):
        apply(root, f"{source.analysis_id}/hgb")
    # A model kept before the circadian formulas last changed: the experiment is what to run again.
    record["inputs"]["stores"][kr.STORE].update(respect_sessions=True, circadian_definitions="2000-01-01")
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    with pytest.raises(kept_mod.KeptRefused, match="'2000-01-01' for the model.*run the model's experiment again") as no:
        apply(root, f"{source.analysis_id}/hgb")
    assert "with the model's settings" not in str(no.value)
