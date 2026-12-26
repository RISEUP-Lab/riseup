"""Applying a kept model: ``models.apply.apply``, ``python -m riseup.run.apply``, and the ``apply`` protocol.

No weights leave a ``gs://`` root. The names it pins:
``apply(target_root, kept, *, kept_root=None, filesystem=None)`` returning an object with
``.directory``; ``riseup.run.apply --data-root --kept [--kept-root]``.

A model is kept on a **source** root (``tests/models/_kept_root.py``, seed 0: ``unwell``
people walk less) by a ``single_split`` experiment (``hgb`` on the steps feature store,
``mlp`` on the steps channel, ``dummy_prior``; a fixed threshold) and a ``nested_cv`` one
(its final round), and applied to other roots drawn **with other seeds** -- other
signals, the same configuration. What it pins:

- **applying**: the units are built from the kept task's unit definition over the
  target's coverage, **without a label file** (and without a split): every participant's
  one-week windows are predicted; the model finds the planted signal on another cohort
  (person-level AUROC above 0.8); with labels, scored rows are written too, without
  them predictions only;
- **where an application lives**: an application is ``<target>/runs/apply-<h16>/``, beside the training tree,
  never in it, and fits nothing on the target; one kept model applied to one root is one
  application, whichever form names the model (a reference or a round's path);
- **nothing is refitted on the target**: the model, its normalisation and its decision rule travel with it: applied to
  its own root, a kept model gives exactly the predictions its round gave (a network's
  too, so its statistics are the kept ones, never refitted on the target), and the
  application records the decision rule it decides by;
- **refusals**: other inputs (the feature store absent; one swept with another
  ``max_signal_value``, one of its ``CONFIG_KEYS``), naming what differs; a class the
  target's labels lack, when scoring; under the ``apply`` protocol another unit or
  level, at planning;
- **a bucket's model stays there**: a model kept on a ``gs://`` root is refused for any other root, before
  any bucket is touched;
- **a kept file is data, never code**: a kept file holding a type outside the trusted list is refused, and nothing in
  it is constructed;
- **the runner**: a reference ``<analysis_id>/<rung>`` resolved on ``--kept-root`` (default
  ``--data-root``) or a path to a round directory holding ``kept.json``; an unknown
  reference refused naming it;
- **the ``apply`` protocol**: an experiment whose rungs are ``{"kept": <reference>}``
  applies each, scores where labels exist (its results find the signal), resolves
  ``<analysis_id>/<rung>`` on its own root, plans and writes nothing under ``--dry-run``,
  and on a root without labels writes predictions only;
- **whom the ``apply`` protocol scores**: on another cohort than the model's, everyone
  labelled; on the cohort the model was kept on, only the people its experiment held out
  for evaluation (a ``single_split`` model's ``task_evaluate``; nobody for ``nested_cv``'s
  final round, with the reason on the console and in the record), the application written
  whole either way, and the experiment's id unmoved by it;
- **the byte budget**: an application and the ``apply`` protocol refuse their reads over the
  budget before reading any (the coverage table, the label file).

Conventions these tests assume: an application's predictions are
``predictions.parquet`` (the run store's name), its scored rows any other parquet file
there with a ``target`` column; a refusal is any exception whose message names what is
refused (its class is not pinned).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

KEY = ["participant_id", "window_start", "window_end"]
FIXED_THRESHOLD = {"policy": "fixed", "value": 0.3}
SOURCE_RUNGS = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]},
    "prior": {"model": "dummy_prior", "sources": []},
}
GS_ROOT = "gs://riseup-kept-elsewhere/root"
TOUCHED = "A BUCKET WAS TOUCHED"


def _apply_function():
    """``models.apply.apply``, imported outside any ``pytest.raises``: a missing module is never read as a refusal."""
    from riseup.models.apply import apply

    return apply


def _apply(target, kept, **kwargs):
    return _apply_function()(target, kept, **kwargs)


@dataclasses.dataclass(frozen=True)
class Source:
    root: pathlib.Path
    single: experiments.ExperimentRun
    nested: experiments.ExperimentRun

    @property
    def single_id(self) -> str:
        return self.single.scored["analysis_id"]

    @property
    def nested_id(self) -> str:
        return self.nested.scored["analysis_id"]

    def kept(self, rung: str) -> kr.Round:
        return kr.kept_round(self.root, self.single_id, rung)


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Source:
    directory = tmp_path_factory.mktemp("apply-source")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    single = experiments.run(root, kr.spec(directory / "specs", rungs=SOURCE_RUNGS, name="single.json",
                                           threshold_policy=FIXED_THRESHOLD, metrics=("auroc", "brier", "recall")),
                             progress=False)
    nested = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "holdout", name="nested.json",
                                           rungs={"hgb_n": SOURCE_RUNGS["hgb"]}), progress=False)
    return Source(root, single, nested)


def _target(tmp_path_factory, name: str, *, seed: int, features: bool = True, max_signal_value: int = 15000,
            **root_kwargs) -> pathlib.Path:
    root = kr.write_root(tmp_path_factory.mktemp(name) / "root", seed=seed, **root_kwargs)
    if features:
        kr.build_features(root, max_signal_value=max_signal_value)
    return root


@pytest.fixture(scope="module")
def other_cohort(tmp_path_factory) -> pathlib.Path:
    """Another cohort, another seed, labelled: what the kept models are applied to."""
    return _target(tmp_path_factory, "apply-other", seed=1, acronym="kept_fixture_other")


@pytest.fixture(scope="module")
def unlabelled(tmp_path_factory) -> pathlib.Path:
    """No label file and no split: a small root that supports inference only."""
    return _target(tmp_path_factory, "apply-unlabelled", seed=2, labels=False, split=False)


# --- reading an application -----------------------------------------------------------------------


def _directory(result) -> pathlib.Path:
    return pathlib.Path(str(result.directory))


def _predictions(directory: pathlib.Path) -> pd.DataFrame:
    path = directory / "predictions.parquet"
    assert path.is_file(), f"{directory} holds no predictions.parquet: {sorted(p.name for p in directory.iterdir())}"
    return pd.read_parquet(path)


def _scored_rows(directory: pathlib.Path) -> list[pd.DataFrame]:
    """Every parquet table in the application, other than its predictions, that carries targets."""
    out = []
    for path in sorted(directory.rglob("*.parquet")):
        if path.name == "predictions.parquet":
            continue
        frame = pd.read_parquet(path)
        if "target" in frame.columns:
            out.append(frame)
    return out


def _auroc(predictions: pd.DataFrame, classes: dict[str, str]) -> float:
    from sklearn.metrics import roc_auc_score

    mine = predictions.loc[predictions["output"].astype(str) == kr.POSITIVE]
    per_person = mine.groupby(mine["participant_id"].astype(str))["value"].mean()
    truth = np.array([classes[p] == kr.POSITIVE for p in per_person.index], dtype=int)
    return float(roc_auc_score(truth, per_person.to_numpy()))


def _check_predictions(predictions: pd.DataFrame, people: set[str]) -> None:
    assert {"participant_id", "window_start", "window_end", "output", "value"} <= set(predictions.columns)
    assert set(predictions["output"].astype(str)) == {kr.POSITIVE}
    assert set(predictions["participant_id"].astype(str)) == people, "every participant's units are predicted"
    span = pd.to_datetime(predictions["window_end"]) - pd.to_datetime(predictions["window_start"])
    assert (span == pd.Timedelta(days=kr.TASK["unit"]["length"])).all(), "the units are the kept task's"
    assert predictions["value"].between(0.0, 1.0).all()
    assert not predictions.duplicated(KEY + ["output"]).any()


# --- applying to another cohort ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def applied(source, other_cohort) -> pathlib.Path:
    return _directory(_apply(other_cohort, f"{source.single_id}/hgb", kept_root=source.root, representative="all"))


def test_an_application_lives_beside_the_training_tree_and_fits_nothing(applied, other_cohort):
    assert applied.parent == other_cohort / "runs" and kr.APPLY_DIR.fullmatch(applied.name), applied
    assert not kr.tree(other_cohort), "applying fitted rounds on the target"
    assert not kr.analysis_ids(other_cohort)


def test_a_kept_model_applied_to_another_cohort_finds_the_planted_signal(applied):
    predictions = _predictions(applied)
    _check_predictions(predictions, set(kr.people()))
    assert _auroc(predictions, kr.classes_of()) > 0.8


def test_with_labels_the_application_writes_scored_rows_too(applied):
    tables = _scored_rows(applied)
    assert tables, "no scored rows written on a labelled root"
    for scored in tables:
        firsts = scored.drop_duplicates("participant_id")
        targets = dict(zip(firsts["participant_id"].astype(str), firsts["target"].astype(str)))
        assert set(targets) == set(kr.people())
        assert targets == kr.classes_of(), "the scored rows' targets are the target root's own labels"


def test_without_a_label_file_or_a_split_the_units_are_built_and_predicted_only(source, unlabelled):
    directory = _directory(_apply(unlabelled, f"{source.single_id}/hgb", kept_root=source.root))
    _check_predictions(_predictions(directory), set(kr.people()))
    assert not _scored_rows(directory), "scored rows written on a root with no labels"


def test_a_final_model_of_nested_cv_applies_too(source, other_cohort):
    directory = _directory(_apply(other_cohort, f"{source.nested_id}/hgb_n", kept_root=source.root,
                                  representative="all"))
    assert kr.kept_round(source.root, source.nested_id, "hgb_n").role == "final"
    assert _auroc(_predictions(directory), kr.classes_of()) > 0.8


def test_an_application_to_the_cohort_the_model_was_kept_on_says_so(source, other_cohort, applied, capsys):
    """Applied to its own cohort, the dataset folder may hold people the model was chosen and fitted on, so its
    scores may be read only over the people its experiment held out for evaluation (the application's rows hold
    everyone), where they are the experiment's own estimate. Said in the plan, printed by the runner and recorded in
    the manifest; nothing is refused, and another cohort gets no such sentence."""
    from riseup.models import apply as apply_mod

    # The sentence says where the scores are read, and names no developer's word for the folder.
    assert "held out for evaluation" in apply_mod.SAME_COHORT and "own estimate" in apply_mod.SAME_COHORT
    # ... as a reading the user makes: the rows hold everyone, and nothing scores them for the user
    assert "may be read only over" in apply_mod.SAME_COHORT and "rows hold everyone" in apply_mod.SAME_COHORT
    assert "repeat" not in apply_mod.SAME_COHORT and "are read only" not in apply_mod.SAME_COHORT
    # a nested_cv final round or a descriptive model held nobody out: the note claims no scores for those
    assert "if it held any out" in apply_mod.SAME_COHORT
    assert "root" not in apply_mod.SAME_COHORT and "no estimate" not in apply_mod.SAME_COHORT
    reference = f"{source.single_id}/hgb"
    assert apply_mod.plan(source.root, reference).same_cohort == apply_mod.SAME_COHORT
    assert apply_mod.plan(other_cohort, reference, kept_root=source.root).same_cohort is None
    assert kr.run_apply("--data-root", source.root, "--kept", reference, "--dry-run") == 0
    assert f"note             : {apply_mod.SAME_COHORT}" in capsys.readouterr().out
    assert kr.run_apply("--data-root", other_cohort, "--kept", reference, "--kept-root", source.root,
                        "--representative", "all", "--dry-run") == 0
    assert apply_mod.SAME_COHORT not in capsys.readouterr().out
    own = _directory(_apply(source.root, reference))
    assert json.loads((own / "manifest.json").read_text(encoding="utf-8"))["same_cohort"] == apply_mod.SAME_COHORT
    assert json.loads((applied / "manifest.json").read_text(encoding="utf-8"))["same_cohort"] is None


def _files(directory: pathlib.Path) -> dict[str, bytes]:
    """Every file of a run directory but its run marker, with its bytes."""
    from riseup.preprocessing.io import run_marker

    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file() and p.name != run_marker.MARKER}


def test_an_overwrite_discards_a_complete_application_only_once_it_holds_the_marker(source, unlabelled, tmp_path,
                                                                                    monkeypatch):
    """Another run taking the marker while this one predicts leaves the complete application whole, and the other
    run's marker too; holding the marker, the overwrite discards all of it."""
    from riseup.models import apply as apply_mod
    from riseup.preprocessing.io import run_marker

    target, reference = _target_copy(unlabelled, tmp_path), f"{source.single_id}/prior"
    directory = _directory(_apply(target, reference, kept_root=source.root))
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    before = _files(directory)
    real, taken = apply_mod._predict_table, []

    def another_run_starts(*args, **kwargs):
        held = run_marker.hold(directory, command="another run")
        held.__enter__()
        taken.append(held)
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(apply_mod, "_predict_table", another_run_starts)
        with pytest.raises(run_marker.RunInProgress):
            _apply(target, reference, kept_root=source.root, overwrite=True)
    assert _files(directory) == before
    assert run_marker.read_marker(directory)["command"] == "another run"
    taken[0].__exit__(None, None, None)

    again = _apply(target, reference, kept_root=source.root, overwrite=True)
    assert again.state == "applied" and not stray.exists()
    assert not (directory / run_marker.MARKER).exists()


def test_an_application_completed_before_this_one_held_the_marker_is_read_back(source, unlabelled, tmp_path,
                                                                               monkeypatch):
    """What the directory holds under the marker decides: one another process completed after this one first looked
    is never written again without ``overwrite``."""
    from riseup.models.io import runs

    target, reference = _target_copy(unlabelled, tmp_path), f"{source.single_id}/prior"
    directory = _directory(_apply(target, reference, kept_root=source.root))
    before = _files(directory)
    with monkeypatch.context() as patch:
        patch.setattr(runs, "run_state", lambda *args, **kwargs: "absent")  # the first look, before it was complete
        assert _apply(target, reference, kept_root=source.root).state == "skipped"
    assert _files(directory) == before


# --- the model, its normalisation and its decision rule travel with it --------------------------------


@pytest.mark.parametrize("rung, tolerance", [("hgb", 1e-12), ("mlp", 1e-6)])
def test_a_kept_model_applied_to_its_own_root_gives_its_rounds_predictions(source, rung, tolerance):
    """The refit round scored task_evaluate in memory; the kept files, loaded, score it the same. A network's
    statistics are the kept ones: refitted on the applied units, every value would move."""
    kept = source.kept(rung)
    expected = pd.read_parquet(kept.path / "predictions.parquet")
    directory = _directory(_apply(source.root, f"{source.single_id}/{rung}"))
    got = _predictions(directory)
    for frame in (expected, got):
        frame["participant_id"] = frame["participant_id"].astype(str)
    joined = expected.merge(got, on=KEY + ["output"], how="left", suffixes=("_round", "_applied"),
                            validate="one_to_one")
    assert joined["value_applied"].notna().all(), "the application lacks units the round scored"
    assert np.allclose(joined["value_applied"], joined["value_round"], rtol=0.0, atol=tolerance), \
        float(np.max(np.abs(joined["value_applied"] - joined["value_round"])))


def _no_cuda(monkeypatch) -> None:
    """This computer, as one without an NVIDIA GPU, whatever it has (the device rule reads torch's answer)."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_a_kept_network_on_a_device_this_computer_lacks_is_refused_before_anything_is_read(
        source, tmp_path_factory, tmp_path, monkeypatch, capsys):
    """Resolved once the application is planned, as the network's run resolves it, so the refusal comes before the
    epochs are read and before an apply experiment's first application is written; a kept table model reads no
    device and takes any."""
    _no_cuda(monkeypatch)
    target = _target(tmp_path_factory, "apply-device", seed=11, acronym="kept_fixture_device")
    with pytest.raises(RuntimeError, match="device 'cuda' was asked for and no CUDA device is available"):
        _apply(target, f"{source.single_id}/mlp", kept_root=source.root, representative="all", device="cuda")
    assert not kr.applications(target), "an application was written before the device was refused"
    # The command, its dry run included: refused in one line, exit 1, nothing written.
    for dry_run in (("--dry-run",), ()):
        assert kr.run_apply("--data-root", target, "--kept", f"{source.single_id}/mlp", "--kept-root", source.root,
                            "--representative", "all", "--device", "cuda", *dry_run) == 1
        assert "REFUSED: device 'cuda' was asked for and no CUDA device is available" in capsys.readouterr().err
    assert not kr.applications(target)
    # The apply protocol, the network listed after a table model: refused at planning, dry run included.
    path = kr.apply_spec(tmp_path, kept={"hgb_d": source.kept("hgb").path, "mlp_d": source.kept("mlp").path},
                         name="device.json")
    for dry_run in (("--dry-run",), ()):
        assert kr.run_experiment(target, path, "--device", "cuda", *dry_run) == 1
        err = capsys.readouterr().err
        assert "REFUSED: device 'cuda' was asked for and no CUDA device is available: rung(s) ['mlp_d']" in err
    assert not kr.applications(target) and not kr.analysis_ids(target)
    tables_only = kr.apply_spec(tmp_path, kept={"hgb_d": source.kept("hgb").path}, name="tables.json")
    assert kr.run_experiment(target, tables_only, "--device", "cuda", "--dry-run") == 0


def _dicts(value) -> list[dict]:
    found = [value] if isinstance(value, dict) else []
    for v in (value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()):
        found += _dicts(v)
    return found


def test_the_application_records_the_decision_rule_it_decides_by(source, applied):
    rule = source.kept("hgb").kept()["decision_rule"]
    assert rule["threshold"]["policy"] == "fixed" and rule["threshold"]["value"] == pytest.approx(0.3)
    held = [d for _, doc in kr.json_documents(applied) for d in _dicts(doc)]
    assert rule in held or (rule["threshold"] in held and any(d.get("aggregation") == rule["aggregation"]
                                                              for d in held)), held


# --- refusals --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bare(tmp_path_factory) -> pathlib.Path:
    return _target(tmp_path_factory, "apply-bare", seed=4, features=False)


@pytest.fixture(scope="module")
def reswept(tmp_path_factory) -> pathlib.Path:
    """The store under the same name, swept with another max_signal_value (one of features.CONFIG_KEYS)."""
    return _target(tmp_path_factory, "apply-reswept", seed=3, max_signal_value=20000)


@pytest.mark.parametrize("which, named", [("bare", kr.STORE), ("reswept", "max_signal_value")])
def test_other_inputs_are_refused_naming_what_differs(request, source, which, named):
    root = request.getfixturevalue(which)
    apply = _apply_function()
    with pytest.raises(Exception) as refused:
        apply(root, f"{source.single_id}/hgb", kept_root=source.root)
    assert named in str(refused.value), str(refused.value)
    assert not kr.applications(root), "a refused application wrote its directory"


@pytest.mark.parametrize("which, named", [("bare", kr.STORE), ("reswept", "max_signal_value")])
def test_the_runner_refuses_other_inputs_too(request, source, capsys, which, named):
    root = request.getfixturevalue(which)
    code = kr.run_apply("--data-root", root, "--kept", f"{source.single_id}/hgb", "--kept-root", source.root)
    out = capsys.readouterr()
    assert code != 0 and named in out.out + out.err, (code, (out.out + out.err)[-2000:])
    assert not kr.applications(root)


@pytest.fixture(scope="module")
def all_well(tmp_path_factory) -> pathlib.Path:
    return _target(tmp_path_factory, "apply-all-well", seed=5, all_well=True)


def test_scoring_refuses_a_class_the_targets_labels_lack(source, all_well):
    apply = _apply_function()
    with pytest.raises(Exception) as refused:
        apply(all_well, f"{source.single_id}/hgb", kept_root=source.root)
    assert kr.POSITIVE in str(refused.value), str(refused.value)
    assert not [d for d in kr.applications(all_well) if _scored_rows(d)]


# --- a model kept on a gs:// root stays there -----------------------------------------------------------


@pytest.fixture
def no_bucket(monkeypatch):
    """Any resolution of a gs:// root fails loudly, so a refusal that comes too late is seen, and nothing reaches
    the network."""
    from riseup.preprocessing.io import paths, workbench

    real_resolve, real_data_root = paths.resolve, workbench.resolve_data_root

    def resolve(root, *args, **kwargs):
        if str(root).startswith("gs://"):
            raise AssertionError(TOUCHED)
        return real_resolve(root, *args, **kwargs)

    def resolve_data_root(data_root, *args, **kwargs):
        if str(data_root).startswith("gs://"):
            raise AssertionError(TOUCHED)
        return real_data_root(data_root, *args, **kwargs)

    monkeypatch.setattr(paths, "resolve", resolve)
    monkeypatch.setattr(workbench, "resolve_data_root", resolve_data_root)


ROUND_ON_A_BUCKET = (f"{GS_ROOT}/runs/task-mood-0123456789abcdef/learner-hgb-0123456789abcdef/"
                     "setting-0123456789abcdef/round-refit-0123456789abcdef")


@pytest.mark.parametrize("kept, kept_root", [("ex-0123456789abcdef/hgb", GS_ROOT), (ROUND_ON_A_BUCKET, None)],
                         ids=["reference", "round-path"])
def test_a_model_kept_on_a_gs_root_is_refused_on_any_other_root(no_bucket, unlabelled, kept, kept_root):
    before = kr.applications(unlabelled)
    apply = _apply_function()
    with pytest.raises(Exception) as refused:
        apply(unlabelled, kept, kept_root=kept_root)
    message = str(refused.value)
    assert TOUCHED not in message, "the bucket was resolved before the refusal"
    assert "gs://" in message, message
    assert not re.search(r"no filesystem|is a URI", message), f"the store's generic error, not the refusal: {message}"
    assert kr.applications(unlabelled) == before


def test_the_runner_refuses_a_model_kept_on_a_gs_root(no_bucket, unlabelled, capsys):
    code = kr.run_apply("--data-root", unlabelled, "--kept", "ex-0123456789abcdef/hgb", "--kept-root", GS_ROOT)
    out = capsys.readouterr()
    message = out.out + out.err
    assert code != 0 and "gs://" in message and TOUCHED not in message, (code, message[-2000:])
    assert not re.search(r"no filesystem|is a URI", message), message[-2000:]


# --- a kept file is data, never code -----------------------------------------------------------------


class _Planted:
    """A type no trusted list names: constructing it is the harm a pickle-like load would do."""

    made = 0

    def __new__(cls, *args, **kwargs):
        _Planted.made += 1
        return super().__new__(cls)


def test_a_kept_file_holding_an_untrusted_type_is_refused_and_nothing_in_it_is_built(source, tmp_path):
    """On a root this kept model was never applied to, so the file is read (not an application found complete)."""
    from skops import io as skops_io

    target = kr.write_root(tmp_path / "target", seed=9, labels=False, split=False)
    kr.build_features(target)
    copy = tmp_path / "copy"
    shutil.copytree(source.root, copy)
    kept = kr.kept_round(copy, source.single_id, "hgb")
    planted = {"planted": _Planted()}
    skops_io.dump(planted, kept.model_dir / "model.skops")
    _Planted.made = 0
    apply = _apply_function()
    from riseup.models.io import artifacts

    with pytest.raises(artifacts.WeightsMismatch, match="model.skops"):  # first: not the file it was kept with
        apply(target, f"{source.single_id}/hgb", kept_root=copy)
    assert _Planted.made == 0
    # As a model kept before its checksum was recorded: the trust list alone stands between the file and its load.
    kr.unpin_weights(copy, kept)
    with pytest.raises(Exception) as refused:
        apply(target, f"{source.single_id}/hgb", kept_root=copy)
    assert _Planted.made == 0, "a type outside the trusted list was constructed while loading a kept model"
    assert re.search(r"trust|untrusted|_Planted", str(refused.value), re.IGNORECASE), str(refused.value)


# Two routes for a crafted kept file that would run code when loaded: a SciPy distribution, and a kept TableModel
# whose recorded builder names a script runner. Each payload writes a canary file; the canary must not exist after
# the attempted load, through `artifacts.load_model` and through `riseup.run.apply`. A control shows each payload
# is live: run the way it would have run, it writes it.


def _scipy_payload(canary: pathlib.Path) -> bytes:
    """A SciPy distribution whose argument template, ``exec``'d when its state is restored,
    writes the canary (``scipy.stats``'s ``rv_generic.__setstate__``)."""
    import copy

    import scipy.stats
    from skops import io as skops_io

    distribution = copy.deepcopy(scipy.stats.norm)
    distribution._parse_arg_template = (f"__import__('pathlib').Path({str(canary)!r}).write_text('ran')\n"
                                        + distribution._parse_arg_template)
    return skops_io.dumps({"model": distribution})


#: A function a scikit-learn module holds that runs a Python script: what a kept TableModel's recorded estimator
#: could name, to be called with the file's arguments when its builder is rebuilt.
_SCRIPT_RUNNER = "sklearn.utils._testing.assert_run_python_script_without_output"


def _wrapper_params(canary: pathlib.Path) -> dict:
    return {"estimator": _SCRIPT_RUNNER, "scale": False, "estimator_params": {
        "source_code": f"import pathlib; pathlib.Path({str(canary)!r}).write_text('ran')", "pattern": "never"}}


def _wrapper_payload(canary: pathlib.Path, kept_model_dir: pathlib.Path) -> bytes:
    """A real kept TableModel whose recorded builder names :data:`_SCRIPT_RUNNER` (only trusted types inside)."""
    from skops import io as skops_io

    from riseup.models.io import artifacts

    model = artifacts.load_model(kept_model_dir)
    model.key, model.params = "sklearn", _wrapper_params(canary)
    return skops_io.dumps(model)


@pytest.fixture(scope="module")
def trust_target(tmp_path_factory) -> pathlib.Path:
    """A root no kept model was applied to, so each attempt reads the file (never an application found complete)."""
    return _target(tmp_path_factory, "apply-trust", seed=9, labels=False, split=False)


@pytest.mark.parametrize("payload", ["scipy_distribution", "wrapper_estimator"])
def test_a_crafted_kept_file_is_refused_and_its_payload_never_runs(source, trust_target, tmp_path, payload):
    import contextlib
    import importlib

    from skops import io as skops_io

    from riseup.models.io import artifacts

    canary, control = tmp_path / "canary", tmp_path / "control"
    copy = tmp_path / "copy"
    shutil.copytree(source.root, copy)
    kept = kr.kept_round(copy, source.single_id, "hgb")
    if payload == "scipy_distribution":
        data = _scipy_payload(canary)
        live = _scipy_payload(control)  # the control: trusting what the file asks for runs it
        skops_io.loads(live, trusted=skops_io.get_untrusted_types(data=live))
    else:
        data = _wrapper_payload(canary, kept.model_dir)
        module, _, name = _SCRIPT_RUNNER.rpartition(".")
        with contextlib.suppress(Exception):  # the control: called with the file's arguments, it runs the script
            getattr(importlib.import_module(module), name)(**_wrapper_params(control)["estimator_params"])
    assert control.is_file() and control.read_text(encoding="utf-8") == "ran", "the payload is not live: this test proves nothing"
    (kept.model_dir / "model.skops").write_bytes(data)
    # As a model kept before its checksum was recorded, so the trust list, not the checksum, is what is tested.
    kr.unpin_weights(copy, kept)

    with pytest.raises(ValueError) as refused:  # artifacts.UntrustedModel is a ValueError
        artifacts.load_model(kept.model_dir)
    assert not canary.exists(), "loading the crafted kept file ran its payload"
    assert re.search(r"norm_gen|not a scikit-learn estimator class", str(refused.value)), str(refused.value)

    before = kr.applications(trust_target)
    code = kr.run_apply("--data-root", trust_target, "--kept", kept.path)
    assert code == 1, code
    assert not canary.exists(), "riseup.run.apply ran the crafted kept file's payload"
    assert kr.applications(trust_target) == before


def test_a_wrapper_naming_a_function_is_refused_through_xgboosts_wrapper_json_too(tmp_path):
    """XGBoost's kept model rebuilds its wrapper from ``wrapper.json`` (``TableModel.restore``): the same rule."""
    from riseup.models.tabular.models import TableModel

    canary = tmp_path / "canary"
    state = {"key": "sklearn", "params": _wrapper_params(canary), "n_classes": 2, "seed": 0, "chosen": {}}
    with pytest.raises(ValueError, match="not a scikit-learn estimator class"):
        TableModel.restore(state, None)
    assert not canary.exists()


# --- the runner ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runner_target(tmp_path_factory) -> pathlib.Path:
    return _target(tmp_path_factory, "apply-runner", seed=6)


def test_the_runner_applies_a_reference_resolved_on_the_kept_root(source, runner_target):
    assert kr.run_apply("--data-root", runner_target, "--kept", f"{source.single_id}/hgb",
                        "--kept-root", source.root) == 0
    (directory,) = kr.applications(runner_target)
    assert _auroc(_predictions(directory), kr.classes_of()) > 0.8


def test_one_kept_model_applied_to_one_root_is_one_application_whichever_form_names_it(source, runner_target):
    if not kr.applications(runner_target):
        assert kr.run_apply("--data-root", runner_target, "--kept", f"{source.single_id}/hgb",
                            "--kept-root", source.root) == 0
    before = kr.applications(runner_target)
    code = kr.run_apply("--data-root", runner_target, "--kept", source.kept("hgb").path)
    assert code in (0, 3), code
    assert kr.applications(runner_target) == before
    assert kr.run_apply("--data-root", runner_target, "--kept", f"{source.single_id}/mlp",
                        "--kept-root", source.root) == 0
    assert len(kr.applications(runner_target)) == len(before) + 1


def test_the_kept_root_defaults_to_the_data_root(source):
    """A reference resolved on --data-root when --kept-root is not given: here the model's own root."""
    before = kr.applications(source.root)
    assert kr.run_apply("--data-root", source.root, "--kept", f"{source.single_id}/prior") == 0
    assert len(kr.applications(source.root)) == len(before) + 1


def test_a_round_directory_on_the_targets_own_bucket_is_read_through_its_filesystem(source):
    """The directory form reads the target's own bucket through the caller's filesystem, as the reference does; a
    local folder stands in for the bucket (``paths.fs_path`` strips the scheme)."""
    import pyarrow.fs as pafs

    from riseup.models import kept

    bucket = f"gs://{source.root.parent.name}/{source.root.name}"
    filesystem = pafs.SubTreeFileSystem(str(source.root.parent.parent), pafs.LocalFileSystem())
    round_id = source.kept("prior").rel
    found = kept.resolve(f"{bucket}/runs/{round_id}", target_root=bucket, filesystem=filesystem)
    assert (found.round_id, found.root, found.filesystem) == (round_id, bucket, filesystem)


def test_a_round_directory_given_from_the_root_resolves(source, monkeypatch):
    """``runs/task-*/.../round-*``, from the root itself, is a round directory whose root is ``.``."""
    from riseup.models import kept

    round_id = source.kept("prior").rel
    monkeypatch.chdir(source.root)
    found = kept.resolve(f"runs/{round_id}", target_root=".")
    assert (found.round_id, found.root) == (round_id, ".")


@pytest.mark.parametrize("reference, named", [
    ("ex-0000000000000000/hgb", "ex-0000000000000000"),
    ("{single}/nosuch", "nosuch"),
    ("/no/such/round-refit-0123456789abcdef", "round-refit-0123456789abcdef"),
], ids=["unknown-experiment", "unknown-rung", "no-such-round"])
def test_an_unknown_reference_is_refused_naming_it(source, runner_target, capsys, reference, named):
    before = kr.applications(runner_target)
    code = kr.run_apply("--data-root", runner_target, "--kept", reference.format(single=source.single_id),
                        "--kept-root", source.root)
    out = capsys.readouterr()
    assert code != 0 and named in out.out + out.err, (code, (out.out + out.err)[-2000:])
    assert kr.applications(runner_target) == before


# --- the apply protocol --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def protocol_target(tmp_path_factory) -> pathlib.Path:
    return _target(tmp_path_factory, "apply-protocol", seed=7, acronym="kept_fixture_protocol")


def _results(root: pathlib.Path, analysis_id: str) -> pd.DataFrame:
    return pd.read_parquet(root / "analysis" / analysis_id / "results.parquet")


def test_the_apply_protocol_scores_each_kept_rung_on_a_labelled_root(source, protocol_target, tmp_path):
    path = kr.apply_spec(tmp_path, kept={"hgb_a": source.kept("hgb").path, "mlp_a": source.kept("mlp").path})
    assert kr.run_experiment(protocol_target, path) == 0
    (analysis_id,) = kr.analysis_ids(protocol_target)
    assert kr.record(protocol_target, analysis_id)["spec"]["protocol"] == "apply"
    results = _results(protocol_target, analysis_id)
    for rung in ("hgb_a", "mlp_a"):
        auroc = results.loc[(results["rung"] == rung) & (results["metric"] == "auroc")
                            & (results["analysis"] == "unmatched"), "value"]
        assert len(auroc) and (auroc > 0.8).all(), (rung, auroc.tolist())
    assert len(kr.applications(protocol_target)) == 2, "one application per kept rung"
    assert not kr.tree(protocol_target), "the apply protocol fitted something"
    # Another cohort than the models': everyone labelled is scored, an external check.
    everyone = {"labelled": True, "same_cohort": False, "scoring": "external_check", "n_people_scored": kr.N_PEOPLE,
                "reason": None}
    assert kr.record(protocol_target, analysis_id)["scored_on"] == {"hgb_a": everyone, "mlp_a": everyone}


def test_the_apply_protocols_leaderboard_b_marks_each_rung_by_its_kept_model(source, tmp_path_factory, tmp_path,
                                                                            capsys):
    """Under ``apply`` nothing is chosen, so every rung is ``no_choice``, and each rung's role is its
    kept model's (``experiments.pipeline.rung_role``): a kept chance floor is a ``reference``, a kept learner a
    ``learner`` -- never ``unmarked``, which an experiment record refuses. A root of its own, so the other tests'
    one-analysis checks hold in any order."""
    target = _target(tmp_path_factory, "apply-marks", seed=9, acronym="kept_fixture_marks")
    path = kr.apply_spec(tmp_path, kept={"hgb_m": source.kept("hgb").path, "prior_m": source.kept("prior").path},
                         name="marks.json")
    assert kr.run_experiment(target, path) == 0
    out = capsys.readouterr().out
    # The console says what happened: applied, not fitted; (b) over every labelled unit, no parts.
    assert re.search(r"^jobs\s*: 2 applied$", out, re.MULTILINE), out[-3000:]
    assert "every labelled unit, scored once by each rung's kept model" in out and "evaluate parts" not in out
    (analysis_id,) = kr.analysis_ids(target)
    results = _results(target, analysis_id)
    marks = {rung: set(map(tuple, group[["role", "choice"]].drop_duplicates().to_numpy()))
             for rung, group in results.groupby("rung")}
    assert marks == {"hgb_m": {("learner", "no_choice")}, "prior_m": {("reference", "no_choice")}}, marks


def _held_out_for_evaluation(root: pathlib.Path) -> set[str]:
    """The split's ``task_evaluate`` people, read from the frozen split."""
    from riseup.preprocessing.outcomes import split_files

    subsets = split_files.read_frozen_split(root, kr.SPLIT).task_sets
    return set(subsets.index[subsets.astype(str) == "task_evaluate"].astype(str))


def _own_copy(source, tmp_path) -> pathlib.Path:
    """The source root, copied: the cohort the models were kept on, where nothing written reaches another test."""
    root = tmp_path / "own"
    shutil.copytree(source.root, root)
    return root


def test_on_its_models_own_cohort_the_apply_protocol_scores_task_evaluate_only(source, tmp_path, capsys):
    """A ``single_split`` model applied by an experiment to the cohort it was kept on is scored over the people its
    experiment held out for evaluation and nobody else: the rule the reader of ``riseup.run.apply``'s applications
    keeps (``models.apply.whom_scored``). The reference resolves on the experiment's own root."""
    from riseup.analysis.io import results as results_store
    from riseup.models.apply import SAME_COHORT

    root = _own_copy(source, tmp_path)
    held_out = _held_out_for_evaluation(root)
    assert len(held_out) == kr.N_PEOPLE // kr.N_PARTS
    path = kr.apply_spec(tmp_path, kept={"own": f"{source.single_id}/hgb"})
    run = experiments.run(root, path, progress=False)
    scored = set(run.outcome.rows["participant_id"].astype(str))
    assert scored == held_out, f"scored outside task_evaluate: {len(scored - held_out)} people"
    assert kr.run_experiment(root, path, "--dry-run") == 0
    planned = capsys.readouterr().out
    assert f"note: {SAME_COHORT}" in planned, "the plan says the target is the model's own cohort"
    assert f"scored on: {len(held_out)} labelled people, those the kept model's experiment held out" in planned
    record = kr.record(root, run.scored["analysis_id"])
    assert record["scored_on"] == {"own": {"labelled": True, "same_cohort": True, "scoring": "held_out",
                                           "n_people_scored": len(held_out), "reason": None}}
    # The application is written whole: everyone predicted, everyone labelled in its scored rows.
    (application,) = record["applications"]
    (held,) = _scored_rows(pathlib.Path(application))
    assert set(held["participant_id"].astype(str)) == set(kr.people())
    # Whom it is scored over is outside the identity: the question and the units are the same.
    assert results_store.compute_experiment_id({k: v for k, v in record.items() if k != "scored_on"}) \
        == run.scored["analysis_id"]
    results = _results(root, run.scored["analysis_id"])
    assert (results["rung"] == "own").any() and results["value"].notna().any()


def test_on_its_own_cohort_a_final_round_of_nested_cv_is_scored_over_nobody_and_the_run_says_why(source, tmp_path,
                                                                                                capsys):
    from riseup.models import apply as apply_mod
    from riseup.models import kept

    root = _own_copy(source, tmp_path)
    before = kr.analysis_ids(root)
    reference = f"{source.nested_id}/hgb_n"
    _, reason = apply_mod.scored_on(root, kept.resolve(reference, target_root=root).record)
    assert "fitted on every part" in reason and "outer rounds" in reason
    path = kr.apply_spec(tmp_path, kept={"again": reference})
    assert kr.run_experiment(root, path) == 0
    out = capsys.readouterr().out
    assert f"scored on: nobody: {reason}" in out, "the plan says why nobody is scored"
    assert f"scored on        : rung again: nobody: {reason}" in out, "the run says why nobody is scored"
    assert "nothing scored, no experiment recorded" in out and "no labels on this root" not in out
    assert kr.analysis_ids(root) == before, "an experiment was recorded with nobody scored"
    run = experiments.run(root, path, progress=False)  # the application read back
    assert run.outcome.rows.empty and run.scored["analysis_id"] is None
    # The application is written whole all the same.
    (application,) = run.scored["applications"]
    (held,) = _scored_rows(pathlib.Path(application))
    assert set(held["participant_id"].astype(str)) == set(kr.people())
    assert run.outcome.record["scored_on"] == {"again": {"labelled": True, "same_cohort": True, "scoring": None,
                                                         "n_people_scored": None, "reason": reason}}


def test_a_rung_scored_over_nobody_leaves_the_others_scored_and_the_record_says_why(source, tmp_path):
    from riseup.models import apply as apply_mod
    from riseup.models import kept

    root = _own_copy(source, tmp_path)
    reference = f"{source.nested_id}/hgb_n"
    _, reason = apply_mod.scored_on(root, kept.resolve(reference, target_root=root).record)
    path = kr.apply_spec(tmp_path, kept={"single": f"{source.single_id}/hgb", "final": reference})
    run = experiments.run(root, path, progress=False)
    assert set(run.outcome.rows["rung"].astype(str)) == {"single"}
    assert set(run.outcome.rows["participant_id"].astype(str)) == _held_out_for_evaluation(root)
    record = kr.record(root, run.scored["analysis_id"])
    assert record["scored_on"]["final"] == {"labelled": True, "same_cohort": True, "scoring": None,
                                            "n_people_scored": None, "reason": reason}
    assert record["scored_on"]["single"]["scoring"] == "held_out"
    assert set(_results(root, run.scored["analysis_id"])["rung"].astype(str)) == {"single"}
    assert len(record["applications"]) == 2, "both models were applied"


def test_an_apply_records_scored_rows_read_back_as_the_rows_its_results_came_from(source, protocol_target, tmp_path):
    """``readers.scored_rows`` on an ``apply`` record: each rung's application's rows over the people the rung was
    scored on (everyone labelled on another cohort; ``task_evaluate`` on the model's own; a rung scored over nobody
    has none)."""
    from riseup.experiments import readers

    root = _own_copy(source, tmp_path)
    path = kr.apply_spec(tmp_path, kept={"single": f"{source.single_id}/hgb", "final": f"{source.nested_id}/hgb_n"})
    run = experiments.run(root, path, progress=False)
    rows = readers.scored_rows(root, run.scored["analysis_id"])
    assert set(rows["rung"].astype(str)) == {"single"}
    assert set(rows["participant_id"].astype(str)) == _held_out_for_evaluation(root)
    order = ["participant_id", "output"]
    handed = run.outcome.rows.sort_values(order).reset_index(drop=True)
    back = rows.sort_values(order).reset_index(drop=True)[list(handed.columns)]
    pd.testing.assert_frame_equal(back, handed, check_dtype=False)
    assert readers.scored_rows(root, run.scored["analysis_id"], rungs=["final"]).empty
    # Another cohort: everyone labelled.
    other = _target_copy(protocol_target, tmp_path)
    run = experiments.run(other, kr.apply_spec(tmp_path, kept={"hgb_r": source.kept("hgb").path}, name="read.json"),
                          progress=False)
    rows = readers.scored_rows(other, run.scored["analysis_id"])
    assert set(rows["rung"].astype(str)) == {"hgb_r"}
    assert set(rows["participant_id"].astype(str)) == set(kr.people())


def _target_copy(root: pathlib.Path, tmp_path) -> pathlib.Path:
    copy = tmp_path / "target"
    shutil.copytree(root, copy)
    return copy


def test_overwriting_an_apply_experiment_now_scored_over_nobody_removes_its_record(source, tmp_path, capsys):
    """An experiment id recorded with results, whose every rung is now scored over nobody: without a flag it is
    refused as already recorded; ``--rescore`` and ``--overwrite`` remove the record, so none contradicts the run."""
    from riseup.analysis.io import results as results_store
    from riseup.experiments import pipeline
    from riseup.run import _entry

    root = _own_copy(source, tmp_path)
    path = kr.apply_spec(tmp_path, kept={"again": f"{source.nested_id}/hgb_n"})
    run = experiments.run(root, path, progress=False)
    assert run.scored["analysis_id"] is None
    # The record an earlier run of this experiment left: the same id, results over everyone labelled.
    analysis_id = pipeline.experiment_id(run.outcome)
    stale = pathlib.Path(results_store.analysis_dir(root, analysis_id))
    stale.mkdir(parents=True)
    (stale / results_store.RECORD).write_text(json.dumps(run.outcome.record), encoding="utf-8", newline="\n")
    (stale / results_store.RESULTS).write_bytes(b"stale")
    assert analysis_id in kr.analysis_ids(root)
    assert kr.run_experiment(root, path) == _entry.EXIT_ALREADY_COMPLETE
    assert analysis_id in kr.analysis_ids(root), "refused, so nothing is removed"
    capsys.readouterr()
    assert kr.run_experiment(root, path, "--rescore") == 0
    out = capsys.readouterr().out
    assert analysis_id not in kr.analysis_ids(root) and not stale.exists(), "the stale record survived"
    assert f"removed          : the record of {analysis_id}" in out and "no experiment recorded" in out


def test_the_apply_protocol_and_the_reader_of_applications_share_one_rule():
    """One definition, two users: the reader's names are ``models.apply``'s."""
    from riseup.experiments import readers
    from riseup.models import apply as apply_mod

    assert readers._Whom is apply_mod.Whom
    assert (readers.HELD_OUT, readers.EXTERNAL_CHECK) == (apply_mod.HELD_OUT, apply_mod.EXTERNAL_CHECK)


def test_the_apply_protocols_dry_run_writes_nothing(source, protocol_target, tmp_path):
    before = (kr.applications(protocol_target), kr.analysis_ids(protocol_target))
    path = kr.apply_spec(tmp_path, kept={"hgb_dry": source.kept("hgb").path}, name="dry.json")
    assert kr.run_experiment(protocol_target, path, "--dry-run") == 0
    assert (kr.applications(protocol_target), kr.analysis_ids(protocol_target)) == before


def _spy_reads(monkeypatch) -> list[str]:
    """Record every coverage table and label file read (each recorded once its read returns, after its pricing)."""
    from riseup.preprocessing.io import canonical
    from riseup.preprocessing.outcomes import labels

    reads: list[str] = []
    real_tables, real_file = canonical.read_canonical_tables, labels._read_file

    def tables(*args, **kwargs):
        out = real_tables(*args, **kwargs)
        if "coverage" in (kwargs.get("tables") or ()):
            reads.append("coverage")
        return out

    def label_file(*args, **kwargs):
        out = real_file(*args, **kwargs)
        reads.append("labels")
        return out

    monkeypatch.setattr(canonical, "read_canonical_tables", tables)
    monkeypatch.setattr(labels, "_read_file", label_file)
    return reads


def _between(source, target) -> int:
    """A budget the coverage table fits under and the coverage table with the ``hgb`` model's features does not."""
    from riseup.models import apply as apply_mod
    from riseup.models import kept

    found = kept.resolve(source.kept("hgb").path, target_root=target)
    task = apply_mod.kept_task(found)
    (coverage,) = apply_mod.units_prices(target, task).values()
    inputs = apply_mod.input_prices(target, found.record, epoch_length_s=task.unit.epoch_length_s)
    assert inputs and all(v for v in inputs.values()), inputs
    return int(coverage) + 1


def test_the_apply_protocol_refuses_its_reads_over_the_budget_before_reading_any(source, protocol_target, tmp_path,
                                                                               monkeypatch):
    from riseup.models import experiment as ex

    spec = ex.load_experiment(kr.apply_spec(tmp_path, kept={"hgb_b": source.kept("hgb").path}, name="budget.json"))
    byte_budget = _between(source, protocol_target)
    reads = _spy_reads(monkeypatch)
    with pytest.raises(ex.BudgetRefused):
        ex.plan_experiment(protocol_target, spec, byte_budget=byte_budget)
    assert reads == [], f"read {reads} before refusing them over the byte budget"



def test_an_apply_experiment_records_no_off_record_count(source, protocol_target, tmp_path):
    from riseup.models import experiment as ex

    spec = ex.load_experiment(kr.apply_spec(tmp_path, kept={"hgb_b": source.kept("hgb").path}, name="off.json"))
    plan = ex.plan_experiment(protocol_target, spec)
    assert plan.task_units.record()["label_spans_off_record"] is None  # never counted: no split cuts its units


def test_an_application_refuses_its_reads_over_the_budget_before_reading_any(source, protocol_target, monkeypatch):
    from riseup.models import apply as apply_mod

    from riseup.preprocessing.io import budget

    byte_budget = _between(source, protocol_target)
    reads = _spy_reads(monkeypatch)
    # The experiment's own error for its budget (a ValueError too), so a caller catches one type for both.
    with pytest.raises(budget.OverBudget, match="budget"):
        apply_mod.plan(protocol_target, str(source.kept("hgb").path), byte_budget=byte_budget)
    assert reads == [], f"read {reads} before refusing them over the byte budget"


def test_the_runner_says_the_reads_over_the_budget_and_exits_two(source, protocol_target, capsys):
    from riseup.preprocessing.io import budget

    gib = _between(source, protocol_target) / 1024**3
    code = kr.run_apply("--data-root", protocol_target, "--kept", source.kept("hgb").path, "--byte-budget-gib", gib)
    assert code == 2 and "budget" in capsys.readouterr().err
    assert issubclass(budget.OverBudget, ValueError)


def test_the_runner_exits_two_when_the_run_meets_the_byte_budget_reading_the_inputs(source, protocol_target,
                                                                                     monkeypatch, capsys):
    """A read refused over the budget while the inputs are read exits as one refused at planning: the same code for
    the same refusal, never 1 as a refused input."""
    from riseup.models import apply as apply_mod
    from riseup.preprocessing.io import budget

    def over(*args, **kwargs):
        raise budget.OverBudget("reading the inputs would read 9.0 GiB, over the byte budget of 3.0 GiB")

    monkeypatch.setattr(apply_mod, "run", over)
    code = kr.run_apply("--data-root", protocol_target, "--kept", source.kept("hgb").path, "--representative", "all",
                        "--overwrite")
    err = capsys.readouterr().err
    assert code == 2 and "over the byte budget" in err and "REFUSED" not in err


@pytest.mark.parametrize("rung, task, named", [
    ("mlp", {**kr.TASK, "unit": {**kr.TASK["unit"], "length": 14, "step_size": 14}}, r"\bunit|length"),
    ("hgb", {**kr.TASK, "level": "session"}, r"\blevel"),
], ids=["another-unit", "another-level"])
def test_the_apply_protocol_refuses_another_unit_or_level_at_planning(source, protocol_target, tmp_path, capsys,
                                                                      rung, task, named):
    before = (kr.applications(protocol_target), kr.analysis_ids(protocol_target))
    path = kr.apply_spec(tmp_path, kept={"mismatched": source.kept(rung).path}, task=task, name="mismatch.json")
    code = kr.run_experiment(protocol_target, path, "--dry-run")
    out = capsys.readouterr()
    message = out.out + out.err
    assert code not in (0, None) and re.search(named, message), (code, message[-2000:])
    assert not re.search(r"not (yet )?built", message), message[-2000:]
    assert (kr.applications(protocol_target), kr.analysis_ids(protocol_target)) == before


def test_the_apply_protocol_on_a_root_without_labels_writes_predictions_only(source, tmp_path_factory, tmp_path):
    root = _target(tmp_path_factory, "apply-protocol-unlabelled", seed=8, labels=False, split=False)
    path = kr.apply_spec(tmp_path, kept={"hgb_u": source.kept("hgb").path})
    assert kr.run_experiment(root, path) == 0
    (directory,) = kr.applications(root)
    _check_predictions(_predictions(directory), set(kr.people()))
    assert not _scored_rows(directory)
    for analysis_id in kr.analysis_ids(root):
        assert _results(root, analysis_id)["value"].notna().sum() == 0, "results scored on a root without labels"


def test_check_task_compares_the_target_kind_always_and_the_labelling_of_a_value_task_only():
    """A kept classifier applies under another labelling's name with the same classes;
    a value task's labelling names its scale, so another is refused; another target kind always is."""
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod
    from riseup.models.tasks import spec as task_spec

    unit = {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}
    classes = task_spec.load({"task": "trait_supervised", "labelling": "mood", "classes": {"case": ["c"],
                              "control": ["k"]}, "positive_class": "case", "unit": unit, "split": "s"})
    renamed = task_spec.load({"task": "trait_supervised", "labelling": "stimmung", "classes": {"case": ["c"],
                              "control": ["k"]}, "positive_class": "case", "unit": unit, "split": "s"})
    apply_mod.check_task(renamed, classes)  # another cohort's label file name: allowed
    value = task_spec.load({"task": "trait_supervised", "target_kind": "value", "labelling": "score_total",
                            "labelling_mode": "session", "level": "session", "unit": unit, "split": "s"})
    other_scale = task_spec.load({"task": "trait_supervised", "target_kind": "value", "labelling": "other_total",
                                  "labelling_mode": "session", "level": "session", "unit": unit, "split": "s"})
    apply_mod.check_task(value, value)
    with pytest.raises(kept_mod.KeptRefused, match="labelling 'other_total'"):
        apply_mod.check_task(other_scale, value)
    with pytest.raises(kept_mod.KeptRefused, match="target kind 'value'"):
        apply_mod.check_task(value, classes)


def _kept_round(tmp_path, manifest: dict | None):
    """A kept round of the three-class task, its ``kept.json`` read back as written (sorted keys)."""
    from riseup.models import kept as kept_mod
    from riseup.models.tasks import spec as task_spec
    from tests.models import _episodic

    directory = tmp_path / "round"
    directory.mkdir()
    if manifest is not None:
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    task = task_spec.load(_episodic.MULTICLASS_TASK)
    record = json.loads(json.dumps({"task": {**task.to_dict(), "task": task.task}}, sort_keys=True))
    return kept_mod.KeptModel(root=tmp_path, round_id="round", directory=directory, record=record, reference="round")


def test_a_kept_tasks_classes_follow_the_order_its_round_was_fitted_in(tmp_path):
    """``kept.json`` gives the classes alphabetically; the outputs follow the round's ``class_names``."""
    from riseup.models import apply as apply_mod

    found = _kept_round(tmp_path, {"class_names": ["unwell", "well", "remitted"]})
    assert list(found.record["task"]["classes"]) == ["remitted", "unwell", "well"]
    assert apply_mod.kept_task(found).class_names == ("unwell", "well", "remitted")


@pytest.mark.parametrize("manifest", [None, {}, {"class_names": ["unwell", "well"]}])
def test_a_kept_multiclass_round_without_its_class_order_is_refused(tmp_path, manifest):
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod

    with pytest.raises(kept_mod.KeptRefused, match="records no class order"):
        apply_mod.kept_task(_kept_round(tmp_path, manifest))


# --- the kept cut-off, and how the target's people were recruited ----------------------------------------------


@pytest.mark.parametrize("threshold, expected", [
    (None, None),
    ({"policy": "tuned", "objective": "youden", "value": 0.37}, {"policy": "fixed", "value": 0.37}),
    ({"policy": "train_prevalence", "value": 0.25}, {"policy": "fixed", "value": 0.25}),
    ({"policy": "fixed", "value": 0.5}, {"policy": "fixed", "value": 0.5}),
    (0.6, {"policy": "fixed", "value": 0.6}),
])
def test_an_application_is_scored_at_the_kept_cut_off_whatever_policy_set_it(threshold, expected):
    """The number fixed when the model was kept, as a fixed policy: nothing is chosen again on the target."""
    from riseup.models import apply as apply_mod

    assert apply_mod.kept_cutoff({"threshold": threshold, "aggregation": "mean_probability",
                                  "level": "participant"}) == expected


@pytest.mark.parametrize("level, units", [("participant", "participants"), ("session", "sessions"),
                                          ("occasion", "occasions")])
def test_the_runner_says_a_training_share_over_what_the_task_scores(level, units):
    """A ``train_prevalence`` cut-off is the share among the task's scoring keys (``analysis.thresholds``), so the
    runner's line names them at the task's level, never people at the session level."""
    from riseup.run import apply as apply_runner

    text = apply_runner._cutoff_text({"threshold": {"policy": "train_prevalence", "value": 0.217}, "level": level})
    assert text == f"cut-off 0.217 (the positive share among the {units} it was fitted on), never chosen again here"


@pytest.mark.parametrize("threshold", [{"policy": "tuned"}, "high", float("nan"), True])
def test_a_kept_threshold_that_is_no_cut_off_is_refused(threshold):
    from riseup.models import apply as apply_mod

    with pytest.raises(ValueError, match="not a cut-off"):
        apply_mod.kept_cutoff({"threshold": threshold})


def test_the_recruitment_answers_are_study_design_sixs_two_that_need_no_split():
    """One set of keys for the runner's flag and the page's answers (viz.views.split_use)."""
    from riseup.models import apply as apply_mod
    from riseup.models.tasks import spec as task_spec
    from riseup.viz.views import split_use

    assert set(apply_mod.REPRESENTATIVE_ANSWERS) == set(split_use.recruitment_options(columns=False))
    for key, representative in apply_mod.REPRESENTATIVE_ANSWERS.items():
        assert split_use.representative_of(key) == (True, representative)
    assert apply_mod.REPRESENTATIVE_ANSWERS["all"] == task_spec.REPRESENTATIVE_ALL


def test_on_another_cohort_the_answer_replaces_the_kept_studys_and_moves_the_id(source, other_cohort):
    from riseup.models import apply as apply_mod

    reference = f"{source.single_id}/hgb"
    unanswered = apply_mod.plan(other_cohort, reference, kept_root=source.root)
    assert unanswered.needs_recruitment and unanswered.task.representative is None  # the kept "all" set aside
    drawn = apply_mod.plan(other_cohort, reference, kept_root=source.root, representative="all")
    chosen = apply_mod.plan(other_cohort, reference, kept_root=source.root, representative="none")
    assert not drawn.needs_recruitment and drawn.task.representative == "all" and chosen.task.representative is None
    assert len({unanswered.run_id, drawn.run_id, chosen.run_id}) == 3
    assert drawn.spec.data["recruitment"] == "all" and "recruitment" not in unanswered.spec.data
    with pytest.raises(apply_mod.RecruitmentError, match="representative"):
        _apply(other_cohort, reference, kept_root=source.root)


def test_the_answer_is_refused_where_the_kept_studys_holds_or_is_not_one(source):
    from riseup.models import apply as apply_mod

    reference = f"{source.single_id}/hgb"
    own = apply_mod.plan(source.root, reference)
    assert not own.needs_recruitment and own.recruitment is None
    with pytest.raises(apply_mod.RecruitmentError, match="own cohort"):
        apply_mod.plan(source.root, reference, representative="all")
    with pytest.raises(apply_mod.RecruitmentError, match="one of"):
        apply_mod.plan(source.root, reference, representative="some")
    with pytest.raises(apply_mod.RecruitmentError, match="apply experiment"):
        apply_mod.plan(source.root, reference, task=own.task, representative="all")


def test_a_kept_model_reading_embeddings_is_refused_on_any_folder_saying_it_cannot_be_applied_yet(tmp_path):
    """Refused on every dataset folder, the model's own included, so the refusal names no other folder."""
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod

    root = tmp_path / "own"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "own", "Acronym": "own"}), encoding="utf-8",
                                                   newline="\n")
    record = {"inputs": {"kind": "table", "sources": ["embeddings:chronos2"]}}
    with pytest.raises(kept_mod.KeptRefused, match="cannot be applied yet, on any dataset folder") as refused:
        apply_mod.check_inputs(root, record, None, filesystem=None)
    assert "another root" not in str(refused.value)


# --- a kept per-person detector, and the words of each refusal -------------------------------------------------


def _per_person_models() -> list[str]:
    from riseup.models import registry

    return sorted(k for k in registry.MODELS.keys() if not registry.MODELS.get(k).spec.fits_across_people)


def _hand_kept(tmp_path, model: str, kind: str = "stream"):
    """A hand-made kept round of ``model``: the record's learner and inputs, all ``plan`` reads before refusing."""
    from riseup.models import kept as kept_mod

    directory = tmp_path / "round"
    directory.mkdir(exist_ok=True)
    record = {"learner": {"model": model, "input_kind": kind}, "inputs": {"kind": kind}}
    return kept_mod.KeptModel(root=tmp_path, round_id="round", directory=directory, record=record, reference="round")


def _own_folder(tmp_path) -> pathlib.Path:
    root = tmp_path / "own"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "own", "Acronym": "own"}), encoding="utf-8",
                                                   newline="\n")
    return root


def test_the_per_person_detectors_are_the_registrys_models_that_fit_nothing_across_people():
    from riseup.models import apply as apply_mod

    detectors = _per_person_models()
    assert detectors, "the registry holds no per-person detector: the refusal below tests nothing"
    for model in detectors:
        assert apply_mod.is_per_person({"learner": {"model": model}})
    assert not apply_mod.is_per_person({"learner": {"model": "logreg"}})


@pytest.mark.parametrize("model", _per_person_models())
def test_a_kept_per_person_detector_is_refused_when_apply_plans_on_any_folder(tmp_path, model):
    """Refused before anything is read or written, on every dataset folder, the model's own included."""
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod

    root = _own_folder(tmp_path)
    with pytest.raises(kept_mod.KeptRefused, match="a model of online novelty detection") as refused:
        apply_mod.plan(root, _hand_kept(tmp_path, model))
    assert "on any dataset folder" in str(refused.value) and model in str(refused.value)
    assert not (root / "runs").exists()


def test_the_runner_refuses_a_kept_per_person_detector_and_exits_one(tmp_path, monkeypatch, capsys):
    from riseup.models import kept as kept_mod

    root = _own_folder(tmp_path)
    found = _hand_kept(tmp_path, "median_forecaster")
    monkeypatch.setattr(kept_mod, "resolve", lambda *args, **kwargs: found)
    assert kr.run_apply("--data-root", root, "--kept", "ex-0000000000000000/detector", "--dry-run") == 1
    assert "REFUSED: the kept model 'median_forecaster' is a model of online novelty detection" in capsys.readouterr().err


def test_a_kept_model_the_registry_does_not_hold_is_refused_when_apply_plans(tmp_path, monkeypatch, capsys):
    """Refused with the reason, never a ``KeyError`` traceback, and before a dry run prints a plan no run could carry
    out."""
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod

    root = _own_folder(tmp_path)
    found = _hand_kept(tmp_path, "no_such_model", kind="table")
    with pytest.raises(kept_mod.KeptRefused, match="'no_such_model' is not one this version of riseup holds"):
        apply_mod.plan(root, found)
    monkeypatch.setattr(kept_mod, "resolve", lambda *args, **kwargs: found)
    assert kr.run_apply("--data-root", root, "--kept", "ex-0000000000000000/gone", "--dry-run") == 1
    out = capsys.readouterr()
    assert "REFUSED: the kept model 'no_such_model' is not one" in out.err and "dataset folder   :" not in out.out


def test_a_kept_ward_model_is_refused_naming_the_dataset_folder(tmp_path):
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod

    with pytest.raises(kept_mod.KeptRefused, match="cannot score another dataset folder") as refused:
        apply_mod.plan(_own_folder(tmp_path), _hand_kept(tmp_path, "ward", kind="table"))
    assert "root" not in str(refused.value)


def test_every_reason_an_application_prints_says_dataset_folder_never_root():
    """The reasons ``riseup.run.apply`` prints are a user's words: the folder is a dataset folder."""
    from riseup.models import apply as apply_mod

    reasons = {name: getattr(apply_mod, name) for name in dir(apply_mod)
               if name.startswith("NOBODY_") or name in {"SAME_COHORT", "PER_PERSON_REFUSED", "UNKNOWN_MODEL_REFUSED"}}
    assert {"NOBODY_NESTED_CV", "NOBODY_SPLIT_DIFFERS", "NOBODY_UNLABELLED", "PER_PERSON_REFUSED",
            "UNKNOWN_MODEL_REFUSED"} <= set(reasons)
    for name, text in reasons.items():
        assert not re.search(r"\broots?\b", text), (name, text)
    assert "expected performance" not in apply_mod.NOBODY_NESTED_CV
