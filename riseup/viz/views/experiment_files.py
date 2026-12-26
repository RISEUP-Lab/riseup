"""Where an experiment's files are, and what launching one writes, in a reader's words. **Pure.**

Results (at the foot of an experiment) and Models ⑤ (once the experiment is planned) say where its
files go: an experiment is not one folder, so deleting or moving folders by
hand can break another experiment. The places are ``riseup.experiments.places``', built from each
writer's own functions and handed over by the dashboard (``viz`` imports neither ``models`` nor
``analysis`` nor ``experiments``: ``tests/dashboard/test_import_purity.py``,
``tests/experiments/test_layering.py``), so this module only words them: it takes their
attributes and returns sentences and frames.

What it decides, and why here:

- **the main lines are the plain description** (:func:`results_lines`, :func:`launch_lines`), naming folders without
  their codes; the real folder names, with their codes, appear only under :data:`CODES_LABEL`, after what a code is
  (:data:`CODE_WORDS`, :data:`CODE_CAVEAT`): every place in :func:`results_table`, and every training in
  :func:`trainings_table`, collapsed under its own label with the count (:func:`trainings_label`), since a large
  experiment holds hundreds;
- **each file holding rows about individual people is marked as a fact about it** (:data:`PER_PERSON_ROWS`), from
  ``places``' derived flag, never as advice about exporting;
- **paths are shown relative to the dataset folder** (``viz.figures.relative_to_root``), so a bucket root (gs://)
  reads the same as a local one, and an explanation's figures folder is ``viz.figures.figure_dir``'s.
"""

from __future__ import annotations

import typing as t

import pandas as pd

from riseup.viz import figures

__all__ = [
    "ALL_ON_DISK",
    "CODES_LABEL",
    "CODE_CAVEAT",
    "CODE_WORDS",
    "FILES_HEADING",
    "KEPT_WORDS",
    "KNOWN_AS_IT_RUNS",
    "LAUNCH_HEADING",
    "MODEL_HOLDS",
    "NAMED_ON_DISK",
    "NOT_ONE_FOLDER",
    "NOVELTY_TABLE_WORDS",
    "PART_ON_DISK",
    "PER_PERSON_ROWS",
    "REPEATING_SEARCHES",
    "RECORD_FILE_WORDS",
    "TABLE_COLUMNS",
    "TRAININGS_COLUMNS",
    "TRAINING_ROLE_WORDS",
    "explanation_words",
    "launch_lines",
    "results_lines",
    "results_table",
    "run_written_words",
    "trainings_label",
    "trainings_table",
]

#: The section's heading on Results, and the label of what holds the folder names.
FILES_HEADING: str = "Where this experiment's files are"
CODES_LABEL: str = "Folder names and their codes"

#: Said first, on Results and on Models ⑤.
NOT_ONE_FOLDER: str = ("An experiment is not one folder: some of its files are shared with other experiments, so "
                       "deleting or moving folders by hand can break another experiment.")

#: What a folder's code is (checked against ``docs/developer/models/developer-guide/identity.md``:
#: ``runs.h16``, the levels' fields, ``results.IDENTITY_FIELDS``, the "already recorded" refusal).
CODE_WORDS: str = (
    "Each folder's name ends in a short code, such as `3f9a1c0b2e7d4a16`. RISE UP works it out from everything that "
    "decides what is in the folder: the data (the build of its tables, the label file and the split), the people, "
    "the model and its settings. The same ingredients always give the same code; change any of them and the code "
    "changes. It works like a fingerprint of the recipe (a hash). So two experiments that train exactly the same "
    "model on the same people share one folder instead of training it twice, and an experiment run again with "
    "nothing changed trains nothing and writes no second record. Renaming a model changes the record's code, not "
    "the trainings'.")

#: What the code does not cover (identity.md: the code and the libraries are recorded, never hashed, while a model's
#: settings are hashed with its defaults filled in, ``fit.resolve_params``; a round's id omits the device; a rebuild by
#: RISE UP writes a new build id, ``canonical.start_build``, which the codes hash, while tables replaced by hand leave
#: the recorded build as it was, so only the units' hash, which people and windows there are, can move).
CODE_CAVEAT: str = (
    "The code covers the recipe, not the software that ran it or the computer it ran on. Run again after updating "
    "RISE UP, an experiment usually finds its old trainings and its old record and keeps them; the run's output says "
    "which versions differ. Only an update changing something the recipe records, such as a model's default settings, "
    "changes the codes. Rebuilding the tables with RISE UP changes them too. Replacing the tables by hand does not, "
    "unless it changes which people or windows there are.")

#: What one training is for, by its role (``models.schema.ROUND_ROLES``, the last word before a training folder's
#: code); a test holds the keys to ``models.io.runs.ROLES``.
TRAINING_ROLE_WORDS: dict[str, str] = {
    "select": "judged on the model-selection set",
    "inner": "one training of the inner cross-validation",
    "refit": "trained on everyone but the held-out people",
    "final": "trained on everyone in the folds",
    "describe": "fitted on everyone, nobody held out",
    "stream": "a detector reading each person's own past",
}

#: What a kept model was trained on, by its training's role, ``{n}`` its people and ``{k}`` the split's folds
#: (under nested cross-validation the folds' results estimate the procedure, never this model).
KEPT_WORDS: dict[str, str] = {
    "refit": "trained once more on the training and model-selection sets together ({n})",
    "select": "the training on the training set alone ({n}), the one chosen on the model-selection set",
    "final": "trained once more on everyone in the split's {k} folds ({n}), its settings chosen the same way on "
             "those folds",
    "describe": "fitted on everyone ({n}), nobody held out",
}
_FINAL_SCORED: str = ("The folds' held-out results estimate how well a model made this way does; this experiment "
                      "scores {which} on nobody, since everyone in the folds helped train {them}.")

#: What each file of the record holds, by its name (``analysis.io.results``' file names; a test holds the keys).
RECORD_FILE_WORDS: dict[str, str] = {
    "record.json": "what was asked, the choice, the cut-offs and the kept models, with a full copy of the recipe",
    "results.parquet": "each model's scores with their intervals",
    "paired.parquet": "the differences between two models' scores",
    "balance.parquet": "how the two groups compare on each input",
    "trials.parquet": "every try of a search, with its score",
}

#: What a novelty experiment's own tables in its record hold (``analysis.io.results.NOVELTY_TABLES``, each
#: ``novelty_<name>.parquet``).
NOVELTY_TABLE_WORDS: str = "what the detectors found, read across the people"

#: The rows a table holding rows about individual people has, by its name (``models.io.runs``' file names; a test holds
#: the keys to the tables ``places`` marks).
PER_PERSON_ROWS: dict[str, str] = {
    "select_predictions.parquet": "one row per person, window and output",
    "predictions.parquet": "one row per person, window and output",
    "scores/": "one row per person, day and output",
    "feature_scores/": "one row per person, day and output",
    "scored_rows.parquet": "one row per person or recording scored",
    "attributions.parquet": "one row per person, window and input, with that person's input value",
}

#: What a kept model's ``model/`` folder is, for every model: the models named are those
#: checked to store their training rows (scikit-learn's ``_fit_X``, ``X_train_``, ``support_vectors_``).
MODEL_HOLDS: str = ("the trained model itself; some models store the rows they learned from inside it (nearest "
                    "neighbours, Gaussian processes and support-vector machines, for example)")

#: The table's columns.
TABLE_COLUMNS: tuple[str, ...] = ("place", "folder or file", "what it holds", "rows about individual people")

#: The searches that may try one setting twice (``models.search.METHODS``: a random one over a range samples with
#: replacement; a Bayesian one may propose a setting again), so a model searching so may train fewer folders than its
#: tries: Models ⑤ says "up to" its count. A test holds them to the search methods.
REPEATING_SEARCHES: tuple[str, ...] = ("random", "bayes")

#: Models ⑤'s heading.
LAUNCH_HEADING: str = "**What launching will write**"

#: Said on Models ⑤ when some of the plan's trainings are already on disk (the plan's ``states``' ``complete``).
PART_ON_DISK: str = ("Part of this plan is already on disk from an earlier experiment: those trainings are read back, "
                     "not trained again.")

#: Said instead when every one of them is. The trainings alone do not say whether this experiment was recorded: two
#: experiments that differ only in how they are scored (a metric, the bootstrap) share every training, and a run
#: stopped after its trainings recorded nothing. The experiment's code is worked out from its record when it
#: finishes, so the plan says where its results are if it was, and what launching it again does.
ALL_ON_DISK: str = ("Every training of this plan is already on disk from an earlier experiment: launching trains "
                    "nothing, it reads them back and scores them. If an experiment with this recipe has finished "
                    "before on these tables, its results are already on the **Results** tab, and launching it again "
                    "writes nothing new.")

#: The plan's state for work it can name only as the run goes (``models.experiment.UNRESOLVED``, which a test holds it
#: to; ``viz`` does not import ``models``): a nested cross-validation's final trainings, whose settings are chosen once
#: its folds are trained, and a search's tries, drawn as it runs. Never ``complete`` in a plan, even when every one is
#: on disk.
KNOWN_AS_IT_RUNS: str = "unresolved"

#: Said instead when every training the plan can name is on disk and the rest are known only as the run goes
#: (:data:`KNOWN_AS_IT_RUNS`): the plan cannot say those are on disk, so not :data:`ALL_ON_DISK`; nor are any known to
#: be missing, so not :data:`PART_ON_DISK`. A nested cross-validation planned again once recorded reads so.
NAMED_ON_DISK: str = ("Every training this plan can name before it runs is already on disk from an earlier experiment: "
                      "those are read back, not trained again. The others are known only as it runs (the final "
                      "trainings on everyone in the folds, and a search's tries), and are read back too where an "
                      "earlier experiment trained them. If an experiment with this recipe has finished before on "
                      "these tables, its results are already on the **Results** tab, and launching it again writes "
                      "nothing new.")


def _rel(root: t.Any, path: t.Any, *, folder: bool = False) -> str:
    text = figures.relative_to_root(root, path)
    return f"{text}/" if folder else text


def _and(items: t.Sequence[str]) -> str:
    items = list(items)
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def _people(n: t.Any) -> str:
    return "people unrecorded" if n is None else f"{int(n):,} {'person' if int(n) == 1 else 'people'}"


def _counts(places: t.Any) -> str:
    """Each model's trainings, in the record's order, a permutation control's draws or a model's seeds counted."""
    by_model: dict[str, list] = {}
    for training in places.trainings:
        by_model.setdefault(training.model, []).append(training)
    parts = []
    for model, mine in by_model.items():
        names = {tr.name for tr in mine}
        extra = ""
        if len(names) > 1:
            extra = f" in {len(names)} {'draws' if model in set(places.controls) else 'seeds'}"
        parts.append(f"{model} {len(mine):,}{extra}")
    return ", ".join(parts)


def _kept_lines(places: t.Any) -> list[str]:
    kept = list(places.kept)
    if not kept:
        return ["**The kept models**: none; this experiment keeps no trained model."]
    lines = []
    roles = {k.role for k in kept}
    k = places.n_folds if places.n_folds is not None else "?"
    if len(roles) == 1 and len({k_.n_people for k_ in kept}) == 1:
        words = KEPT_WORDS.get(kept[0].role, "kept from its training")
        each = "" if len(kept) == 1 else "each "
        lines.append(f"**The kept models**: {_and([m.model for m in kept])}, {each}"
                     f"{words.format(n=_people(kept[0].n_people), k=k)}.")
    else:
        lines.append("**The kept models**: " + "; ".join(
            f"{m.model}, {KEPT_WORDS.get(m.role, 'kept from its training').format(n=_people(m.n_people), k=k)}"
            for m in kept) + ".")
    if "final" in roles:
        one = len(kept) == 1
        lines.append(_FINAL_SCORED.format(which="this one" if one else "these", them="it" if one else "them"))
    tail = "It stays in its training folder under `runs/`, and the record points to it." if len(kept) == 1 else \
        "Each stays in its training folder under `runs/`, and the record points to it."
    lines[0] = f"{lines[0]} {tail}"
    if places.controls:
        lines[0] += " A permutation control keeps none."
    return lines


def results_lines(places: t.Any) -> list[str]:
    """The section's main lines on Results, in order: the warning, then the recipe, the trainings, the record, the
    kept models, their applications and explanations here (where any), and the files holding rows about individual
    people. The folder names stay in :func:`results_table`. **Pure.**"""
    root = places.root
    lines = [f"{NOT_ONE_FOLDER} The dataset folder: `{root}`.",
             "**The recipe** is copied into the record. Saved on the Models tab, its two files are in "
             f"`{_rel(root, places.specs, folder=True)}`.",
             f"**The trained models**: {len(places.trainings):,} trainings, one folder each under "
             f"`{_rel(root, places.runs, folder=True)}` ({_counts(places)}). Another experiment asking the same "
             "question of the same people, with the same model and settings, reads these folders instead of "
             "training again.",
             f"**Its record**: a folder of its own under `{_rel(root, places.records_folder, folder=True)}`: its "
             "scores, its choices and which model was kept."]
    lines.extend(_kept_lines(places))
    if places.applications or places.explanations:
        said = []
        if places.applications:
            n = len(places.applications)
            said.append(f"applied to this dataset {n:,} time{'s' if n != 1 else ''}")
        if places.explanations:
            n = len(places.explanations)
            said.append(f"explained {n:,} time{'s' if n != 1 else ''}")
        lines.append(f"**Applied and explained**: its kept models were {_and(said)}, each in a folder of its own "
                     "under `runs/`.")
    record = next((f for f in places.record_files if f.name == "record.json"), None)
    beside = ", and so do its applications' and explanations'" if places.applications or places.explanations else ""
    if record is not None and record.per_person:
        held = "Its record also lists the people who hold more than one label."
    else:
        held = "Its record and its score tables hold none."
    found = {f.name for files in places.training_files.values() for f in files if f.per_person}
    units = _and(([] if found <= {"scores/", "feature_scores/"} else ["window"])
                 + (["day"] if found & {"scores/", "feature_scores/"} else []))
    lines.append(f"**Rows about individual people**: each training that scores people keeps those scores, one row per "
                 f"person and {units}{beside}. {held} The table below marks each file.")
    return lines


def _people_cell(files: t.Iterable[t.Any]) -> str:
    """``yes`` with the files holding rows about individual people and what a row is, those with the same rows said
    together; ``no`` where none does. A file below the place's folder (an unfinished explanation's
    ``pieces/<round>/attributions.parquet``) holds the rows its own name's file holds."""
    rows: dict[str, list[str]] = {}
    for f in files:
        if f.per_person:
            rows.setdefault(PER_PERSON_ROWS.get(f.name.rsplit("/", 1)[-1], "rows about individual people"),
                            []).append(f"`{f.name}`")
    return "yes: " + "; ".join(f"{_and(names)}, {what}" for what, names in rows.items()) if rows else "no"


def results_table(places: t.Any) -> pd.DataFrame:
    """Every place with its real folder or file name, what it holds and whether it holds rows about individual people
    (:data:`TABLE_COLUMNS`): the recipe, the record's files, each model's trainings, the search records, each kept
    model, and the applications and explanations here. **Pure.**"""
    root = places.root
    rows = [("The recipe", _rel(root, places.specs, folder=True),
             "the study and the models, under the name given on the Models tab", "no")]
    for f in places.record_files:
        people = "yes: the people who hold more than one label" if f.per_person else "no"
        words = RECORD_FILE_WORDS.get(f.name) or (NOVELTY_TABLE_WORDS if f.name.startswith("novelty_") else "")
        rows.append(("Its record", _rel(root, f.path), words, people))
    by_model: dict[str, list] = {}
    for training in places.trainings:
        by_model.setdefault(training.model, []).append(training)
    for model, mine in by_model.items():
        first = mine[0]
        learner = "/".join([first.folders["task"], first.folders["learner"]])
        rows.append((f"Trainings of {model}", f"{_rel(root, places.runs, folder=True)}{learner}/",
                     f"{len(mine):,} trainings, one folder each, such as `{first.folders['setting']}/"
                     f"{first.folders['round']}/`", _people_cell(places.training_files.get(model, ()))))
    for path in places.searches:
        rows.append(("A search", _rel(root, path), "the tries of a search and their scores", "no"))
    for kept in places.kept:
        model_dir, kept_json = kept.files
        rows.append((f"The kept {kept.model}", _rel(root, model_dir.path, folder=True), MODEL_HOLDS,
                     "only inside such a model"))
        rows.append((f"The kept {kept.model}", _rel(root, kept_json.path),
                     "what the kept model is for: what it read, how it decides, where it was trained", "no"))
        rows.append((f"The kept {kept.model}", _rel(root, kept.pointer), "which training this experiment keeps", "no"))
    for run in places.applications:
        rows.append(("An application", _rel(root, run.path, folder=True), "a kept model applied to this dataset",
                     _people_cell(run.files)))
    for run in places.explanations:
        saved = _rel(root, figures.figure_dir(root, figures.TAB_EXPLAIN, run_id=run.run_id), folder=True)
        rows.append(("An explanation", _rel(root, run.path, folder=True),
                     f"what a kept model relies on; its saved figures in `{saved}`", _people_cell(run.files)))
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def trainings_label(places: t.Any) -> str:
    """The label :func:`trainings_table` is folded under, with how many trainings it lists. **Pure.**"""
    return f"Every training folder ({len(places.trainings):,})"


#: :func:`trainings_table`'s columns.
TRAININGS_COLUMNS: tuple[str, ...] = ("model", "folder", "what it is", "fold held out")


def trainings_table(places: t.Any) -> pd.DataFrame:
    """Every training folder the record names, one row each: the model, the folder (below its model's), what the
    training is for and, under nested cross-validation, the fold it holds out to be evaluated on (empty for the
    final training, which holds out nobody, and under hold-out, whose evaluation set is always the same). **Pure.**"""
    nested = places.protocol == "nested_cv"
    rows = []
    for training in places.trainings:
        held = str(training.fold) if nested and training.fold is not None else ""
        rows.append((training.name, f"{training.folders['setting']}/{training.folders['round']}/",
                     TRAINING_ROLE_WORDS.get(training.role, training.role), held))
    return pd.DataFrame(rows, columns=list(TRAININGS_COLUMNS))


def launch_lines(plan: t.Mapping[str, t.Any] | None, places: t.Any) -> list[str]:
    """What launching a saved experiment will write, said on Models ⑤ once it is planned (``plan``: the runner's plan,
    ``experiments.compose.plan_summary``; ``None`` on a governed root, where nothing is saved or planned here).
    **Pure.**

    The trainings are the plan's ``n_fits``: every training it runs, every try of a search included. Where a model
    has a random or a Bayesian search (:data:`REPEATING_SEARCHES`), a setting tried twice reuses one folder, so the
    count is said as "up to" it, Results stating the folders it finds (``experiments.places``). Those already on disk
    (the plan's ``states``' ``complete``) are said to be read back, without a count: ``states`` counts work per model
    and fold, another unit than ``n_fits``. When every one is (:data:`ALL_ON_DISK`), that launching trains nothing,
    and where an experiment with this recipe that finished before has its results. Work the plan can name only as the
    run goes (:data:`KNOWN_AS_IT_RUNS`) is neither on disk nor missing: when it is all that is not complete, every
    training the plan can name is said to be on disk (:data:`NAMED_ON_DISK`).
    """
    root = places.root
    lines = [LAUNCH_HEADING]
    if places.specs:
        task, experiment = (_rel(root, p) for p in places.specs)
        lines.append(f"**The recipe**: `{task}` and `{experiment}`.")
    else:
        lines.append("**The recipe**: the two files you save, wherever you start the run from.")
    runs_folder = _rel(root, places.runs, folder=True)
    if plan and plan.get("n_fits") is not None:
        repeats = any((r or {}).get("search") in REPEATING_SEARCHES for r in plan.get("rungs") or [])
        count = f"{'up to ' if repeats else ''}{int(plan['n_fits']):,} trainings, each in a folder of its own"
    else:
        count = "each training in a folder of its own"
    lines.append(f"**The trained models**: {count} under `{runs_folder}`, which later experiments may read instead "
                 "of training again. Each keeps the scores it gave each person, one row per person and window.")
    states = (plan or {}).get("states") or {}
    if states.get("complete", 0):
        others = {state for state, n in states.items() if n and state != "complete"}
        lines.append(ALL_ON_DISK if not others else NAMED_ON_DISK if others == {KNOWN_AS_IT_RUNS} else PART_ON_DISK)
    lines.append(f"**The record**: a new folder under `{_rel(root, places.records, folder=True)}`, named when the "
                 "experiment finishes: its scores, its choices and which model was kept. The kept models stay in "
                 "their training folders, and the record points to them.")
    lines.append(NOT_ONE_FOLDER)
    return lines


def _under(root: t.Any, folder: t.Any) -> str:
    """The folder holding ``folder``, relative to the dataset folder: a folder's name carries its code, which is said
    only under :data:`CODES_LABEL`."""
    text = _rel(root, folder)
    return (text.rsplit("/", 1)[0] if "/" in text else text) + "/"


def run_written_words(root: t.Any, folder: t.Any) -> str:
    """Where an explanation was written, said once it finished. **Pure.**"""
    return f"Written in a folder of its own under `{_under(root, folder)}`: read it on the **Results** tab."


def explanation_words(root: t.Any, folder: t.Any, run_id: str) -> str:
    """Where an explanation is saved in the dataset, with its figures' folder (``viz.figures.figure_dir``). **Pure.**"""
    saved = _under(root, figures.figure_dir(root, figures.TAB_EXPLAIN, run_id=run_id))
    return (f"Saved in the dataset in a folder of its own under `{_under(root, folder)}`; its saved figures in a "
            f"folder of their own under `{saved}`.")
