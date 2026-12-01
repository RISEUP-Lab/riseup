"""``riseup.viz.views.experiment_files``: where an experiment's files are, and what launching writes, in words.

- The main lines say the places plainly: no folder name of the run tree, none of the words the page avoids, no em
  dash; the codes and the real names are in the table under :data:`CODES_LABEL`, after what a code is and what it
  does not cover (the software, the computer, a dataset whose tables record no build); "hash" is said once.
- The kept model is said by its training: under nested cross-validation, the final training on everyone in the
  folds, which this experiment scores on nobody.
- The files holding rows about individual people are marked from ``places``' flag, with what a row is.
- The words' keys are the writers' names: the training roles ``models.io.runs.ROLES``, the record's files
  ``analysis.io.results``', the per-person tables ``models.io.runs``'.
- Models ⑤ says the plan's count of trainings, the trainings already on disk read back, and, on a bucket root with
  nothing planned, the same places without a count.
"""

from __future__ import annotations

import re

import pytest

from riseup.experiments import places
from riseup.viz.views import experiment_files as view

_ROOT = "/data/E4"
_CODE = "0123456789abcdef"
_AVOIDED = r"\b(tasks?|learners?|setting|rounds?|rungs?|outcomes?|states?|targets?|class|classes|predict\w*)\b"


def _avoided(text: str) -> list[str]:
    """The words the page avoids, in ``text`` outside its backticked paths (a real file name is not a page word)."""
    return re.findall(_AVOIDED, re.sub(r"`[^`]*`", "", text), flags=re.IGNORECASE)


def _training(model: str, name: str, role: str, fold: int | None, code: str) -> places.Training:
    folders = {"task": f"task-mood-{_CODE}", "learner": f"learner-{model}-{_CODE}", "setting": f"setting-{_CODE}",
               "round": f"round-{'' if fold is None else f'o{fold}-'}{role}-{code}"}
    run_id = "/".join(folders.values())
    return places.Training(model=model, name=name, run_id=run_id, path=f"{_ROOT}/runs/{run_id}", folders=folders,
                           fold=fold, role=role)


def _places(*, root: str = _ROOT, several: bool = False, applied: bool = False) -> places.ExperimentPlaces:
    trainings = []
    for model in ("logreg", "prior"):
        for k in range(3):
            trainings += [_training(model, model, "select", k, f"{k}" * 16), _training(model, model, "refit", k,
                                                                                      f"{k + 3}" * 16)]
        trainings.append(_training(model, model, "final", None, "9" * 16))
    for seed in range(2):
        trainings.append(_training("logreg_shuffled", f"logreg_shuffled@seed{seed}", "refit", 0, f"{seed + 6}" * 16))
    record = f"{root}/analysis/ex-{_CODE}"
    kept = tuple(places.KeptModel(
        model=m, role="final", n_people=36, training=f"{root}/runs/{t.run_id}",
        files=(places.File("model", f"{root}/runs/{t.run_id}/model", False),
               places.File("kept.json", f"{root}/runs/{t.run_id}/kept.json", False)),
        pointer=f"{root}/runs/task-mood-{_CODE}/learner-{m}-{_CODE}/kept/ex-{_CODE}.json")
        for m, t in (("logreg", trainings[6]), ("prior", trainings[13])))
    applications = (places.Run(f"apply-{_CODE}", f"{root}/runs/apply-{_CODE}", (
        places.File("predictions.parquet", None, True), places.File("scored_rows.parquet", None, True))),) \
        if applied else ()
    return places.ExperimentPlaces(
        root=root, analysis_id=f"ex-{_CODE}", protocol="nested_cv", n_folds=3, controls=("logreg_shuffled",),
        specs=f"{root}/specs", records_folder=f"{root}/analysis", record=record,
        record_files=(places.File("record.json", f"{record}/record.json", several, True),
                      places.File("results.parquet", f"{record}/results.parquet", False, True)),
        runs=f"{root}/runs", questions=(f"{root}/runs/task-mood-{_CODE}",), trainings=tuple(trainings),
        training_files={m: (places.File("select_predictions.parquet", None, True),
                            places.File("predictions.parquet", None, True)) for m in ("logreg", "prior",
                                                                                       "logreg_shuffled")},
        searches=(), kept=kept, applications=applications, explanations=())


def test_the_main_lines_say_the_places_plainly_with_no_folder_name_of_the_run_tree():
    lines = view.results_lines(_places())
    text = "\n".join(lines)
    assert lines[0].startswith(view.NOT_ONE_FOLDER) and f"`{_ROOT}`" in lines[0]
    assert ("**The trained models**: 16 trainings, one folder each under `runs/` (logreg 7, prior 7, "
            "logreg_shuffled 2 in 2 draws)") in text
    assert ("**Its record**: a folder of its own under `analysis/`: its scores, its choices and which model was "
            "kept.") in text
    # The codes, and so every real folder name with one, only under CODES_LABEL.
    assert not re.search(r"[0-9a-f]{16}", text) and not re.search(r"\b(task|learner|setting|round|ex)-", text)
    assert not _avoided(text), _avoided(text)
    assert "—" not in text and "hash" not in text


def test_the_kept_model_of_nested_cross_validation_is_said_by_its_final_training():
    text = "\n".join(view.results_lines(_places()))
    assert ("**The kept models**: logreg and prior, each trained once more on everyone in the split's 3 folds "
            "(36 people), its settings chosen the same way on those folds.") in text
    assert ("The folds' held-out results estimate how well a model made this way does; this experiment scores these "
            "on nobody, since everyone in the folds helped train them.") in text
    assert "A permutation control keeps none." in text
    assert set(view.KEPT_WORDS) == {"refit", "select", "final", "describe"}


def test_rows_about_individual_people_are_marked_from_places_flag():
    plain = "\n".join(view.results_lines(_places()))
    assert "each training that scores people keeps those scores, one row per person and window." in plain
    assert "Its record and its score tables hold none." in plain
    several = "\n".join(view.results_lines(_places(several=True, applied=True)))
    assert "Its record also lists the people who hold more than one label." in several
    assert "and so do its applications' and explanations'" in several
    table = view.results_table(_places(several=True, applied=True))
    people = dict(zip(table["folder or file"], table["rows about individual people"]))
    assert people[f"analysis/ex-{_CODE}/record.json"] == "yes: the people who hold more than one label"
    assert people[f"analysis/ex-{_CODE}/results.parquet"] == "no"
    assert people[f"runs/task-mood-{_CODE}/learner-logreg-{_CODE}/"] == (
        "yes: `select_predictions.parquet` and `predictions.parquet`, one row per person, window and output")
    assert people[f"runs/apply-{_CODE}/"].startswith("yes: `predictions.parquet`, one row per person, window and")
    assert view.MODEL_HOLDS in set(table["what it holds"])


def test_the_codes_are_explained_once_with_what_they_do_not_cover():
    said = view.CODE_WORDS + " " + view.CODE_CAVEAT
    assert said.count("hash") == 1 and "—" not in said
    assert "fingerprint of the recipe" in said and "writes no second record" in said
    assert "not the software that ran it or the computer it ran on" in said
    # As the code has it: an update usually moves no code; a rebuild by RISE UP does (a new build id); tables replaced
    # by hand only where they change the units (identity.md).
    assert "usually finds its old trainings" in said and "a model's default settings" in said
    assert "Rebuilding the tables with RISE UP changes them too" in said
    assert "Replacing the tables by hand does not, unless it changes which people or windows there are" in said
    assert not _avoided(said)


def test_the_table_holds_the_real_names_and_every_training_with_its_held_out_fold():
    table = view.results_table(_places())
    assert list(table.columns) == list(view.TABLE_COLUMNS)
    assert table.iloc[0].tolist()[:2] == ["The recipe", "specs/"]
    trainings = view.trainings_table(_places())
    assert len(trainings) == 16 and list(trainings.columns) == list(view.TRAININGS_COLUMNS)
    assert view.trainings_label(_places()) == "Every training folder (16)"
    assert f"analysis/ex-{_CODE}/record.json" in set(table["folder or file"])  # the record's real name, here
    final = trainings.loc[trainings["what it is"] == view.TRAINING_ROLE_WORDS["final"]]
    assert set(final["fold held out"]) == {""}
    assert set(trainings.loc[trainings["what it is"] == view.TRAINING_ROLE_WORDS["refit"], "fold held out"]) >= {"0",
                                                                                                             "1"}
    for text in [*table["what it holds"], *trainings["what it is"]]:
        assert "—" not in text and not _avoided(text), text


def test_a_bucket_root_reads_the_same_relative_to_its_folder():
    table = view.results_table(_places(root="gs://bucket/E4"))
    assert table["folder or file"].iloc[0] == "specs/"
    assert f"analysis/ex-{_CODE}/record.json" in set(table["folder or file"])
    assert "`gs://bucket/E4`" in view.results_lines(_places(root="gs://bucket/E4"))[0]


def test_the_words_keys_are_the_writers_names():
    from riseup.analysis.io import results
    from riseup.models.io import runs

    assert set(view.TRAINING_ROLE_WORDS) == set(runs.ROLES)
    assert set(view.RECORD_FILE_WORDS) == {results.RECORD, results.RESULTS, results.PAIRED, results.BALANCE,
                                           results.TRIALS}
    assert set(view.PER_PERSON_ROWS) == {runs.SELECT_PREDICTIONS_NAME, runs.PREDICTIONS_NAME, runs.SCORED_ROWS_NAME,
                                         runs.ATTRIBUTIONS_NAME, *(f"{t}/" for t in runs.SCORE_TABLES)}
    from riseup.models import search

    assert set(view.REPEATING_SEARCHES) <= set(search.METHODS) and "grid" not in view.REPEATING_SEARCHES


@pytest.mark.parametrize("complete, absent", [(0, 4), (3, 4), (7, 0)])
def test_models_five_says_the_plans_count_of_trainings_and_those_already_on_disk(tmp_path, complete, absent):
    """Part of the plan on disk is said as part; all of it as all, with where an experiment with this recipe that
    finished before has its results (never "Part of this plan" over a plan wholly on disk, whose launch is refused
    as already recorded)."""
    plan = {"n_fits": 150, "states": {"complete": complete, "absent": absent}}
    lines = view.launch_lines(plan, places.launch_places(tmp_path, "my_study"))
    text = "\n".join(lines)
    assert lines[0] == view.LAUNCH_HEADING
    assert "**The recipe**: `specs/tasks/my_study.json` and `specs/experiments/my_study.json`." in text
    assert "**The trained models**: 150 trainings, each in a folder of its own under `runs/`" in text
    assert (view.PART_ON_DISK in lines) is bool(complete and absent)
    assert (view.ALL_ON_DISK in lines) is bool(complete and not absent)
    assert "Part of this plan" not in view.ALL_ON_DISK and "**Results**" in view.ALL_ON_DISK
    assert "**The record**: a new folder under `analysis/`, named when the experiment finishes" in text
    assert "code" not in text  # the code is said on Results, under "Folder names and their codes"
    assert lines[-1] == view.NOT_ONE_FOLDER
    assert not _avoided(text) and "—" not in text


@pytest.mark.parametrize("states, said", [
    ({"complete": 10, "unresolved": 2}, "named"),          # nested cross-validation wholly on disk: its final trainings
    ({"complete": 3, "unresolved": 0, "absent": 0}, "all"),  # a count of nought is no training
    ({"complete": 9, "absent": 1, "unresolved": 2}, "part"),
    ({"complete": 9, "resumable": 1}, "part"),
    ({"unresolved": 2}, None),                               # nothing named on disk: nothing said
    ({"absent": 4}, None),
])
def test_trainings_known_only_as_the_run_goes_are_not_said_as_missing_from_disk(tmp_path, states, said):
    """A nested cross-validation's final trainings, and a search's tries, are known only as the run goes: the plan
    gives them the planner's ``unresolved`` (:data:`view.KNOWN_AS_IT_RUNS`), never ``complete``. With every other
    training on disk the plan is not "part" on disk, nor "every training" (it cannot know those are there): every
    training it can name is, and the others are read back too where an earlier experiment trained them (so the E4
    demo under nested cross-validation, every model round reused, is never "Part of this plan")."""
    lines = view.launch_lines({"n_fits": 62, "states": states}, places.launch_places(tmp_path, "demo"))
    sentences = {"part": view.PART_ON_DISK, "all": view.ALL_ON_DISK, "named": view.NAMED_ON_DISK}
    assert [k for k, v in sentences.items() if v in lines] == ([said] if said else [])
    assert not _avoided(view.NAMED_ON_DISK) and "—" not in view.NAMED_ON_DISK and "**Results**" in view.NAMED_ON_DISK
    assert "Part of this plan" not in view.NAMED_ON_DISK and "launching trains nothing" not in view.NAMED_ON_DISK


def test_the_plans_word_for_a_training_known_only_as_the_run_goes_is_the_planners():
    from riseup.models import experiment as ex

    assert view.KNOWN_AS_IT_RUNS == ex.UNRESOLVED


def test_a_bucket_root_with_nothing_planned_says_the_places_without_a_count():
    text = "\n".join(view.launch_lines(None, places.launch_places("gs://bucket/E4", None)))
    assert "**The recipe**: the two files you save, wherever you start the run from." in text
    assert "**The trained models**: each training in a folder of its own under `runs/`" in text
    assert not re.search(r"\d+ trainings", text)


def test_an_explanation_says_its_own_folder_with_no_code():
    """Codes appear only under CODES_LABEL, so these say the folder holding theirs."""
    words = [view.explanation_words(_ROOT, f"{_ROOT}/runs/explain-{_CODE}", f"explain-{_CODE}"),
             view.run_written_words(_ROOT, f"{_ROOT}/runs/explain-{_CODE}")]
    assert words[0] == ("Saved in the dataset in a folder of its own under `runs/`; its saved figures in a folder of "
                        "their own under `figures/explain/`.")
    assert words[1] == "Written in a folder of its own under `runs/`: read it on the **Results** tab."
    assert not any(_CODE in w for w in words)
    gs = view.run_written_words("gs://bucket/E4", f"gs://bucket/E4/runs/explain-{_CODE}")
    assert "a folder of its own under `runs/`" in gs
    assert not hasattr(view, "application_folder_words")  # Apply left the dashboard


def test_models_five_says_up_to_where_a_model_has_a_search_that_may_repeat_a_setting(tmp_path):
    """A random search over a range or a Bayesian search may try one setting twice, reusing its folder: the plan's
    count is then said as "up to" it; a grid search tries each setting once."""
    for method, up_to in (("bayes", True), ("random", True), ("grid", False), (None, False)):
        plan = {"n_fits": 6, "states": {}, "rungs": [{"rung": "logreg", "search": method}, {"rung": "prior"}]}
        text = "\n".join(view.launch_lines(plan, places.launch_places(tmp_path, "demo")))
        assert ("**The trained models**: up to 6 trainings" in text) is up_to, method
        assert "**The trained models**: " + ("up to " if up_to else "") + "6 trainings, each in a folder" in text
