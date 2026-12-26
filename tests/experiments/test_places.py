"""``riseup.experiments.places``: where an experiment's files are, from the writers' own functions.

- Every path is its writer's: the record's folder and files (``analysis.io.results``), each training's folder
  (``models.io.runs``), the kept model's ``model/``, ``kept.json`` and pointer (``models.kept``), the spec folder
  (``experiments.specs``), an application's and an explanation's folders; each one named exists.
- The files holding rows about individual people are those whose contract has ``participant_id``: the trainings'
  predictions, an application's scored rows, an explanation's attributions and effects (its ICE lines are one
  unit's each), never its importance; the record only where it lists the
  people holding more than one label. The record's score tables hold none.
- The trainings counted are what planning counts (``plan_summary``'s ``n_fits``), under hold-out with a grid search,
  nested cross-validation with an inner hold-out and with a permutation control's draws, and with inner
  cross-validation; a Bayesian search trying one setting twice reuses its folder, so Results counts the folders and
  Models ⑤ says "up to" the plan's count.
- Each model's tables are found in its trainings' folders: a final training's pooled selection scores, no
  predictions of its own.
- An application or explanation whose record names no kept model matches none of the experiment's.
- An unfinished explanation's pieces each list their attributions among the files about people.
- The kept model's training is said by its role, with the people it was trained on: under nested
  cross-validation the final training, on everyone in the folds.
- A bucket root's paths are its own (gs://), built with no I/O by :func:`places.launch_places`.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from riseup import experiments
from riseup.analysis.io import results as results_io
from riseup.experiments import compose
from riseup.experiments import places
from riseup.experiments import specs as specs_mod
from riseup.models import kept as kept_mod
from riseup.models import schema
from riseup.models.explain import tables as explain_tables
from riseup.models.io import runs
from riseup.preprocessing.io import paths
from riseup.viz.views import experiment_files as files_view
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

LOGREG = {"model": "logreg", "sources": [kr.FEATURES]}
PRIOR = {"model": "dummy_prior", "sources": []}
SEARCHED = {**LOGREG, "search": {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.1, 1.0]}}}}
CONTROL = {**LOGREG, "permute_targets": "persons", "seeds": [0, 1]}
#: A Bayesian search of five tries over two values: it must try a setting more than once.
BAYES = {**LOGREG, "search": {"method": "bayes", "seed": 0, "n_trials": 5, "parameters": {"C": {"values": [0.1, 1.0]}}}}


@dataclasses.dataclass(frozen=True)
class Made:
    root: pathlib.Path
    ids: dict[str, str]
    n_fits: dict[str, int]
    plans: dict[str, dict]
    specs: dict[str, pathlib.Path]


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> Made:
    base = tmp_path_factory.mktemp("places")
    root = kr.write_root(base / "root")
    kr.build_features(root)
    designs: dict[str, dict] = {
        "hold_out_searched": dict(rungs={"logreg": SEARCHED, "prior": PRIOR}),
        "nested_holdout": dict(protocol="nested_cv", inner="holdout",
                               rungs={"logreg": LOGREG, "prior": PRIOR, "logreg_shuffled": CONTROL}),
        "nested_cv": dict(protocol="nested_cv", inner="cv", rungs={"logreg": LOGREG}),
    }
    try:
        import optuna  # noqa: F401  (riseup[search]: the Bayesian search)

        designs["bayes"] = dict(rungs={"logreg": BAYES})
    except ImportError:
        pass
    ids, n_fits = {}, {}
    plans, spec_paths = {}, {}
    for name, design in designs.items():
        path = spec_paths[name] = kr.spec(base / "specs", name=f"{name}.json", **design)
        plans[name] = compose.plan_summary(experiments.prepare(root, experiments.load(path)))
        n_fits[name] = plans[name]["n_fits"]
        ids[name] = experiments.run(root, path, progress=False).scored["analysis_id"]
    return Made(root, ids, n_fits, plans, spec_paths)


@pytest.mark.parametrize("name", ["hold_out_searched", "nested_holdout", "nested_cv"])
def test_the_trainings_counted_are_the_plans_so_both_tabs_say_one_number(made, name):
    found = places.experiment_places(made.root, made.ids[name])
    assert len(found.trainings) == made.n_fits[name]
    assert len({tr.run_id for tr in found.trainings}) == len(found.trainings)
    assert all(paths.exists(tr.path, None) for tr in found.trainings)
    assert not any(line.startswith("**The trained models**: up to")
                   for line in files_view.launch_lines(made.plans[name], places.launch_places(made.root, "x")))


@pytest.mark.parametrize("name", ["nested_holdout", "nested_cv"])
def test_a_nested_experiment_planned_again_once_recorded_is_not_said_as_part_on_disk(made, name):
    """The E4 demo (nested cross-validation), planned again once recorded with every one of its model rounds reused,
    is not said to be "Part of this plan is already on disk". Its final trainings are chosen as the run goes, so
    the plan gives them the planner's ``unresolved``, never ``complete``: Models ⑤ says every training the plan can
    name is on disk, and that the others are read back too where an earlier experiment trained them."""
    again = compose.plan_summary(experiments.prepare(made.root, experiments.load(made.specs[name])))
    states = again["states"]
    assert set(states) == {"complete", files_view.KNOWN_AS_IT_RUNS} and states["complete"], states
    lines = files_view.launch_lines(again, places.launch_places(made.root, "x"))
    assert files_view.NAMED_ON_DISK in lines
    assert files_view.PART_ON_DISK not in lines and files_view.ALL_ON_DISK not in lines


def test_a_bayesian_search_trying_a_setting_twice_trains_fewer_folders_and_models_five_says_up_to(made):
    if "bayes" not in made.ids:
        pytest.skip("needs optuna (riseup[search])")
    found = places.experiment_places(made.root, made.ids["bayes"])
    record = results_io.read_record(made.root, made.ids["bayes"])
    tried = [t["round"] for entry in record["runs"]["logreg"] for t in entry.get("trials") or []]
    assert len(tried) == 5 and len(set(tried)) < 5  # five tries over two values: a setting tried again
    assert len(found.trainings) == len({tr.run_id for tr in found.trainings}) < made.n_fits["bayes"]
    lines = files_view.launch_lines(made.plans["bayes"], places.launch_places(made.root, "x"))
    assert f"**The trained models**: up to {made.n_fits['bayes']} trainings, each in a folder of its own" in "\n".join(
        lines)
    shown = "\n".join(files_view.results_lines(found))
    assert f"**The trained models**: {len(found.trainings)} trainings, one folder each" in shown


def test_every_path_is_its_writers_and_every_file_named_is_there(made):
    analysis_id = made.ids["nested_holdout"]
    found = places.experiment_places(made.root, analysis_id)
    record = results_io.read_record(made.root, analysis_id)
    assert found.record == results_io.analysis_dir(made.root, analysis_id)
    assert found.records_folder == paths.join(made.root, results_io.ANALYSIS_DIR)
    assert found.specs == paths.join(made.root, specs_mod.SPECS_DIRNAME)
    assert found.runs == runs.runs_dir(made.root)
    names = [f.name for f in found.record_files]
    assert names[0] == results_io.RECORD and {results_io.RESULTS, results_io.PAIRED} <= set(names)
    assert all(f.exists and paths.exists(f.path, None) for f in found.record_files)
    for training in found.trainings:
        assert training.path == runs.run_dir(made.root, training.run_id)
        assert found.questions[0] == runs.level_dirs(made.root, training.run_id)["task"]
    assert [k.model for k in found.kept] == list(record["kept"])
    for kept in found.kept:
        entry = record["kept"][kept.model]
        assert kept.training == runs.run_dir(made.root, entry["round"])
        assert kept.files[0].path == kept_mod.model_dir(made.root, entry["round"])
        assert kept.pointer == kept_mod.pointer_path(made.root, entry["round"], analysis_id)
        assert all(paths.exists(p, None) for p in (kept.training, kept.files[0].path, kept.files[1].path, kept.pointer))
    assert found.controls == ("logreg_shuffled",)
    assert "logreg_shuffled" not in {k.model for k in found.kept}  # a permutation control keeps nothing


def test_the_kept_model_of_nested_cross_validation_is_the_final_training_on_everyone_in_the_folds(made):
    found = places.experiment_places(made.root, made.ids["nested_holdout"])
    assert found.protocol == "nested_cv" and found.n_folds == kr.N_PARTS
    assert {k.role for k in found.kept} == {"final"}
    assert {k.n_people for k in found.kept} == {kr.N_PEOPLE}
    held_out = places.experiment_places(made.root, made.ids["hold_out_searched"])
    assert {k.role for k in held_out.kept} == {"refit"}
    assert all(k.n_people < kr.N_PEOPLE for k in held_out.kept)  # the evaluation set is never trained on


def test_rows_about_individual_people_are_the_files_whose_contract_has_participant_id(made):
    found = places.experiment_places(made.root, made.ids["hold_out_searched"])
    assert {f.name: f.per_person for f in found.training_files["logreg"]} == {
        runs.SELECT_PREDICTIONS_NAME: True, runs.PREDICTIONS_NAME: True}
    assert not any(f.per_person for f in found.record_files)  # nobody holds two labels here: the record lists nobody
    assert places.per_person(schema.SCORED_ROW_COLUMNS) and places.per_person(explain_tables.ATTRIBUTION_COLUMNS)
    assert places.per_person(explain_tables.EFFECT_COLUMNS)
    for columns in (schema.EXPERIMENT_RESULT_COLUMNS, schema.PAIRED_COLUMNS, schema.BALANCE_COLUMNS,
                    schema.EXPERIMENT_TRIALS_COLUMNS, explain_tables.IMPORTANCE_COLUMNS):
        assert not places.per_person(columns)
    assert found.searches and all(paths.exists(p, None) for p in found.searches)


def test_the_record_is_marked_where_it_lists_the_people_holding_more_than_one_label(made, monkeypatch):
    analysis_id = made.ids["hold_out_searched"]
    record = results_io.read_record(made.root, analysis_id)
    assert "several_states" not in record
    several = {**record, "several_states": {"n_people": 36, "n_in_several_states": 1,
                                            "people": [{"participant_id": "p1", "n_keys": 2, "held": ["a", "b"]}]}}
    monkeypatch.setattr(results_io, "read_record", lambda *a, **k: several)
    found = places.experiment_places(made.root, analysis_id)
    assert {f.name: f.per_person for f in found.record_files}[results_io.RECORD] is True


def test_a_bucket_roots_launch_places_are_its_own_and_save_no_spec():
    found = places.launch_places("gs://bucket/AoU", "demo")
    assert found.specs is None
    assert str(found.runs) == "gs://bucket/AoU/runs" and str(found.records) == "gs://bucket/AoU/analysis"


def test_a_local_roots_launch_places_name_the_two_spec_files(tmp_path):
    found = places.launch_places(tmp_path, "demo")
    assert found.specs == tuple(specs_mod.spec_path(tmp_path, kind, "demo") for kind in specs_mod.KINDS)
    assert found.runs == runs.runs_dir(tmp_path)


def test_each_models_tables_are_found_in_its_trainings_so_a_final_training_adds_no_predictions(made):
    """Under nested cross-validation the final training writes its pooled selection scores and no predictions of its
    own (it is scored on nobody): the files are those found, never a role's assumed ones."""
    found = places.experiment_places(made.root, made.ids["nested_holdout"])
    finals = [tr for tr in found.trainings if tr.role == "final" and tr.model == "logreg"]
    assert finals and not paths.exists(paths.join(finals[0].path, runs.PREDICTIONS_NAME), None)
    assert paths.exists(paths.join(finals[0].path, runs.SELECT_PREDICTIONS_NAME), None)
    assert [f.name for f in found.training_files["logreg"]] == [runs.SELECT_PREDICTIONS_NAME, runs.PREDICTIONS_NAME]


def test_an_application_or_explanation_naming_no_kept_model_matches_none(made, monkeypatch):
    analysis_id = made.ids["hold_out_searched"]
    stray = runs.run_dir(made.root, "apply-" + "e" * 16)
    runs.write_manifest(stray, {"run_id": "apply-" + "e" * 16, "status": "complete", "source": {"kept": "elsewhere"}})
    try:
        assert not places.experiment_places(made.root, analysis_id).applications
        record = results_io.read_record(made.root, analysis_id)
        bare = {**record, "kept": {name: {k: v for k, v in entry.items() if k != "kept_id"}
                                   for name, entry in record["kept"].items()}}
        monkeypatch.setattr(results_io, "read_record", lambda *a, **k: bare)
        found = places.experiment_places(made.root, analysis_id)
        assert not found.applications and not found.explanations and found.kept
    finally:
        import shutil

        shutil.rmtree(stray)


def test_a_bucket_roots_places_are_its_own_paths_read_through_its_filesystem(made, tmp_path):
    """The repository's bucket pattern (``tests/models/io/test_round_records.py``): a gs:// root read through a
    ``SubTreeFileSystem`` over a local folder."""
    import shutil

    from pyarrow import fs

    shutil.copytree(made.root, tmp_path / "bucket" / "root", symlinks=True)
    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    analysis_id = made.ids["nested_holdout"]
    found = places.experiment_places("gs://bucket/root", analysis_id, filesystem=bucket)
    local = places.experiment_places(made.root, analysis_id)
    assert str(found.record) == f"gs://bucket/root/analysis/{analysis_id}"
    assert all(str(tr.path).startswith("gs://bucket/root/runs/") for tr in found.trainings)
    assert len(found.trainings) == len(local.trainings)
    assert [(f.name, f.exists) for f in found.record_files] == [(f.name, f.exists) for f in local.record_files]
    assert found.training_files == local.training_files and [k.n_people for k in found.kept] == [
        k.n_people for k in local.kept]
    assert files_view.results_table(found)["folder or file"].tolist() == files_view.results_table(local)[
        "folder or file"].tolist()


def test_an_explanations_files_are_its_three_tables_and_two_of_them_are_about_people(made):
    """An explanation of a kept model lists its attributions and effects (rows about one unit each) and its
    importance (rows over everyone), each in the explanation's folder."""
    import types

    from riseup.experiments import readers

    analysis_id = made.ids["hold_out_searched"]
    kept_id = readers.kept_records(made.root, analysis_id)["logreg"]["kept_id"]
    run = types.SimpleNamespace(run_id="explain-0123456789abcdef", kept_id=kept_id)  # what places reads of a run
    [explained] = places.experiment_places(made.root, analysis_id, explanations=[run]).explanations
    folder = runs.run_dir(made.root, run.run_id)
    assert {f.name: (f.path, f.per_person) for f in explained.files} == {
        runs.ATTRIBUTIONS_NAME: (paths.join(folder, runs.ATTRIBUTIONS_NAME), True),
        runs.EFFECTS_NAME: (paths.join(folder, runs.EFFECTS_NAME), True),
        runs.IMPORTANCE_NAME: (paths.join(folder, runs.IMPORTANCE_NAME), False)}


def test_an_unfinished_explanations_pieces_are_listed_with_the_files_about_people(made):
    """An unfinished explanation keeps each round's attributions in its pieces (``pieces/<round>/``) until it
    completes: each piece's ``attributions.parquet`` there, finished or not, is listed as rows about people, said
    with the attributions' own words; a piece without one adds nothing."""
    import shutil
    import types

    from riseup.experiments import readers

    analysis_id = made.ids["hold_out_searched"]
    kept_id = readers.kept_records(made.root, analysis_id)["logreg"]["kept_id"]
    run = types.SimpleNamespace(run_id="explain-00000000000000f1", kept_id=kept_id)
    folder = runs.run_dir(made.root, run.run_id)
    try:
        for label in ("0", "1"):
            runs.explain_piece_dir(made.root, run.run_id, label).mkdir(parents=True)
            (runs.explain_piece_dir(made.root, run.run_id, label) / runs.ATTRIBUTIONS_NAME).write_bytes(b"rows")
        runs.explain_piece_dir(made.root, run.run_id, "2").mkdir(parents=True)  # died before its rows
        found = places.experiment_places(made.root, analysis_id, explanations=[run])
        [explained] = found.explanations
        pieces = {f.name: (f.path, f.per_person, f.exists) for f in explained.files if f.name.startswith("pieces/")}
        assert pieces == {f"pieces/{label}/{runs.ATTRIBUTIONS_NAME}": (
            runs.explain_piece_dir(made.root, run.run_id, label) / runs.ATTRIBUTIONS_NAME, True, True)
            for label in ("0", "1")}
        table = files_view.results_table(found)
        [cell] = table.loc[table["place"] == "An explanation", "rows about individual people"]
        words = files_view.PER_PERSON_ROWS[runs.ATTRIBUTIONS_NAME]
        assert (f"`{runs.ATTRIBUTIONS_NAME}`, `pieces/0/{runs.ATTRIBUTIONS_NAME}` and "
                f"`pieces/1/{runs.ATTRIBUTIONS_NAME}`, {words}") in cell
    finally:
        shutil.rmtree(folder, ignore_errors=True)
