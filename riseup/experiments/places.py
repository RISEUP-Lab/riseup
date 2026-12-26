"""Where an experiment's files are on a dataset root, as plain data for a reader who does not code. Writes nothing.

An experiment is not one folder. Its recipe is in ``specs/`` (when saved on the Models tab), each
training it read is a folder of the run tree under ``runs/`` (shared with every experiment
reaching the same training: ``docs/developer/models/developer-guide/run-tree.md``), its record is
``analysis/<analysis_id>/``, and each kept model stays in its training's folder, the record
pointing at it. Applications and explanations of a kept model are flat folders under ``runs/``.

Every path here comes from its writer's own function (``models.io.runs``, ``models.kept``,
``analysis.io.results``, ``experiments.specs``), so what the page shows cannot drift from where the
files go; ``riseup.viz.views.experiment_files`` words it, and the dashboard hands it over, since
``viz`` may import neither ``models`` nor ``analysis`` (``tests/dashboard/test_import_purity.py``).

**Which files hold rows about individual people** is derived, never listed by hand: a table holds
them when its contract has a ``participant_id`` column (:func:`per_person`), and the experiment's
record when it lists the people holding more than one label (its ``several_states``). Which tables
a training holds is looked for in one training of each model and role (a final training of nested
cross-validation writes no predictions of its own; a detector's training writes score parts), so
nothing here says which role writes what.

**What is counted.** :attr:`ExperimentPlaces.trainings` is every training folder the record names:
each model's scoring trainings, the chosen settings' trainings, and every try of a search with the
folder holding it (its entries' ``run_id``, ``rounds`` and ``trials``' ``round``), each counted
once. Planning counts ``n_fits`` (``experiments.compose.plan_summary``), every try a fit: the two
agree unless a search tried one setting twice (a random search over a range, sampled with
replacement, or a Bayesian search), which reuses one folder, or a training failed and wrote none
(a final training with nothing to choose). So the Models tab says "up to" its count where a model
has a random or Bayesian search, and Results states the folders it found.
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.preprocessing.io import paths

__all__ = ["ExperimentPlaces", "File", "KeptModel", "LaunchPlaces", "Run", "Training", "experiment_places",
           "launch_places", "long_path_refusal", "per_person", "run_folder", "training_ids"]


@dataclasses.dataclass(frozen=True)
class File:
    """One file of a place: its name, where it is (``None`` where it is named, not located), whether it holds rows
    about individual people (:func:`per_person`), and whether it is there (``None``: not looked for)."""

    name: str
    path: paths.StorePath | None
    per_person: bool
    exists: bool | None = None


@dataclasses.dataclass(frozen=True)
class Training:
    """One training folder of the run tree the record names (``runs.round_id``'s four levels).

    ``model`` is the model's name in the experiment, a seed's or a permutation draw's ``@`` suffix dropped; ``name``
    the name the record gives it; ``folders`` the four directory names, by level (``runs.split_round_id``); ``fold``
    the held-out fold of a nested cross-validation's training (``o<k>``), ``None`` otherwise; ``role`` what the
    training is for (``models.schema.ROUND_ROLES``).
    """

    model: str
    name: str
    run_id: str
    path: paths.StorePath
    folders: dict[str, str]
    fold: int | None
    role: str


@dataclasses.dataclass(frozen=True)
class KeptModel:
    """A model the experiment keeps (the record's ``kept``): its training's folder, the model and its record of
    purpose inside it, the pointer saying it is kept, the training's role, and how many people it was trained on
    (the training's manifest's ``n_fit_participants``; ``None`` where unrecorded)."""

    model: str
    role: str
    n_people: int | None
    training: paths.StorePath
    files: tuple[File, ...]
    pointer: paths.StorePath


@dataclasses.dataclass(frozen=True)
class Run:
    """An application or an explanation of one of the experiment's kept models: its folder and its tables."""

    run_id: str
    path: paths.StorePath
    files: tuple[File, ...]


@dataclasses.dataclass(frozen=True)
class ExperimentPlaces:
    """Where one recorded experiment's files are (module docstring). Paths are the writers'; nothing is created.

    ``protocol`` and ``n_folds`` are the record's (its spec's protocol, its units' folds); ``controls`` the models
    that are permutation controls (a spec rung with ``permute_targets``), whose draws are named ``<model>@seed<k>``,
    and which keep nothing; ``searches`` the search records its models' tries are listed in; ``training_files``, by
    model, the tables its trainings hold, found in one training of each of its roles (named, not located: a score
    table's folder ends in ``/``); ``records_folder`` the folder every experiment's record is in, ``record`` this
    one's.
    """

    root: paths.StorePath
    analysis_id: str
    protocol: str | None
    n_folds: int | None
    controls: tuple[str, ...]
    specs: paths.StorePath
    records_folder: paths.StorePath
    record: paths.StorePath
    record_files: tuple[File, ...]
    runs: paths.StorePath
    questions: tuple[paths.StorePath, ...]
    trainings: tuple[Training, ...]
    training_files: dict[str, tuple[File, ...]]
    searches: tuple[paths.StorePath, ...]
    kept: tuple[KeptModel, ...]
    applications: tuple[Run, ...]
    explanations: tuple[Run, ...]


@dataclasses.dataclass(frozen=True)
class LaunchPlaces:
    """Where launching a saved experiment writes, before it runs: its two spec files (``None`` on a bucket root,
    where the app saves no spec), the run tree, and the folder its record goes into (its name is known only once it
    finishes: the experiment's id hashes what it read, ``analysis.io.results.compute_experiment_id``)."""

    root: paths.StorePath
    specs: tuple[paths.StorePath, ...] | None
    runs: paths.StorePath
    records: paths.StorePath


def per_person(columns: t.Iterable[str]) -> bool:
    """Whether a table on the contract ``columns`` holds rows about individual people: it has ``participant_id``.
    **Pure.**"""
    return "participant_id" in set(columns)


def _base(name: str) -> str:
    return str(name).split("@", 1)[0]


def training_ids(record: t.Mapping[str, t.Any]) -> dict[str, list[str]]:
    """Every training folder the record names, by the name the record gives each model, each counted once
    (module docstring). **Pure.**"""
    seen: set[str] = set()
    out: dict[str, list[str]] = {}
    for name, entries in (record.get("runs") or {}).items():
        mine = out.setdefault(str(name), [])
        for entry in entries or []:
            found = [entry.get("run_id")]
            for value in (entry.get("rounds") or {}).values():
                found.extend(value if isinstance(value, (list, tuple)) else [value])
            found.extend(trial.get("round") for trial in entry.get("trials") or [])
            for run_id in found:
                if isinstance(run_id, str) and run_id and run_id not in seen:
                    seen.add(run_id)
                    mine.append(run_id)
    return out


def _exists(path: paths.StorePath, filesystem) -> bool:
    return bool(paths.exists(path, filesystem))


def _training(root: paths.StorePath, name: str, run_id: str) -> Training:
    from riseup.models.io import runs

    folders = runs.split_round_id(run_id)
    label = folders["round"].split("-")
    fold = int(label[1][1:]) if len(label) > 3 and label[1].startswith("o") and label[1][1:].isdigit() else None
    return Training(model=_base(name), name=str(name), run_id=run_id, path=runs.run_dir(root, run_id),
                    folders=folders, fold=fold, role=label[-2])


def _training_files(trainings: t.Sequence[Training], *, filesystem) -> dict[str, tuple[File, ...]]:
    """The tables each model's trainings hold, by model: those found in one training of each of its roles, from the
    writers' names (``runs.PREDICTIONS_NAME``, ``runs.SELECT_PREDICTIONS_NAME``, a stream training's score parts,
    ``runs.SCORE_TABLES``), each marked by its contract (``schema.PREDICTION_COLUMNS``, ``schema.SCORE_COLUMNS``)."""
    from riseup.models import schema
    from riseup.models.io import runs

    candidates = [(runs.SELECT_PREDICTIONS_NAME, runs.SELECT_PREDICTIONS_NAME, schema.PREDICTION_COLUMNS),
                  (runs.PREDICTIONS_NAME, runs.PREDICTIONS_NAME, schema.PREDICTION_COLUMNS),
                  *[(table, f"{table}/", schema.SCORE_COLUMNS) for table in runs.SCORE_TABLES]]
    examples: dict[tuple[str, str], Training] = {}
    for training in trainings:
        examples.setdefault((training.model, training.role), training)
    found: dict[str, dict[str, File]] = {}
    for (model, _), training in examples.items():
        mine = found.setdefault(model, {})
        for on_disk, shown, columns in candidates:
            if shown not in mine and _exists(paths.join(training.path, on_disk), filesystem):
                mine[shown] = File(shown, None, per_person(columns))
    order = [shown for _, shown, _ in candidates]
    return {model: tuple(sorted(files.values(), key=lambda f: order.index(f.name))) for model, files in found.items()}


def experiment_places(root: paths.StorePath, analysis_id: str, *, filesystem=None,
                      explanations: t.Sequence[t.Any] | None = None) -> ExperimentPlaces:
    """Where the experiment ``analysis_id`` on ``root`` keeps its files (module docstring). Reads its record, its
    kept trainings' manifests and the flat runs' manifests; looks for the record's files, for the tables of one
    training per model and role, and for the attributions an explanation's pieces hold
    (``models.io.runs.explain_piece_attributions``: rows about people, kept until it completes); opens no table.

    ``explanations``: every explanation run on the root (``readers.explanations`` with no ``kept_id``), when the
    caller has read them already; read once here otherwise, and filtered to the experiment's kept models.
    """
    from riseup.analysis.io import results
    from riseup.experiments import readers
    from riseup.experiments import specs
    from riseup.models import kept as kept_mod
    from riseup.models import schema
    from riseup.models.explain import tables as explain_tables
    from riseup.models.io import runs

    record = results.read_record(root, analysis_id, filesystem=filesystem)
    record_dir = results.analysis_dir(root, analysis_id)
    tables = [(results.RECORD, bool(record.get("several_states"))),
              (results.RESULTS, per_person(schema.EXPERIMENT_RESULT_COLUMNS)),
              (results.PAIRED, per_person(schema.PAIRED_COLUMNS)),
              (results.BALANCE, per_person(schema.BALANCE_COLUMNS)),
              (results.TRIALS, per_person(schema.EXPERIMENT_TRIALS_COLUMNS)),
              # A novelty record's tables, named as results.write_experiment names them.
              *[(f"novelty_{name}.parquet", per_person(results.novelty_columns(name)))
                for name in results.NOVELTY_TABLES]]
    record_files = []
    for name, people in tables:
        path = paths.join(record_dir, name)
        there = _exists(path, filesystem)
        if there or name == results.RECORD:
            record_files.append(File(name, path, people, there))

    trainings = tuple(_training(root, name, run_id)
                      for name, ids in training_ids(record).items() for run_id in ids)
    questions = tuple(dict.fromkeys(runs.level_dirs(root, tr.run_id)["task"] for tr in trainings))
    predictions = per_person(schema.PREDICTION_COLUMNS)
    training_files = _training_files(trainings, filesystem=filesystem)
    searches = tuple(dict.fromkeys(
        runs.search_path(root, entry["search"])
        for entries in (record.get("runs") or {}).values() for entry in entries or []
        if isinstance(entry.get("search"), str) and entry["search"]))

    kept = []
    kept_ids = set()
    for name, entry in (record.get("kept") or {}).items():
        training = runs.run_dir(root, entry["round"])
        manifest = runs.read_manifest(training, filesystem=filesystem) or {}
        n_people = manifest.get("n_fit_participants")
        if entry.get("kept_id"):  # an older entry without one matches no application or explanation
            kept_ids.add(str(entry["kept_id"]))
        kept.append(KeptModel(
            model=str(name), role=str(entry.get("role") or _training(root, name, entry["round"]).role),
            n_people=None if n_people is None else int(n_people), training=training,
            files=(File(runs.MODEL_DIRNAME, kept_mod.model_dir(root, entry["round"]), False),
                   File(runs.KEPT_NAME, paths.join(training, runs.KEPT_NAME), False)),
            pointer=kept_mod.pointer_path(root, entry["round"], analysis_id)))

    applications = []
    for run_id in runs.list_runs(root, filesystem=filesystem):
        if not run_id.startswith("apply-"):
            continue
        manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem) or {}
        if (manifest.get("source") or {}).get("kept_id") in kept_ids:
            folder = runs.run_dir(root, run_id)
            files = [File(runs.PREDICTIONS_NAME, paths.join(folder, runs.PREDICTIONS_NAME), predictions)]
            scored = paths.join(folder, runs.SCORED_ROWS_NAME)
            if _exists(scored, filesystem):
                files.append(File(runs.SCORED_ROWS_NAME, scored, per_person(schema.SCORED_ROW_COLUMNS), True))
            applications.append(Run(run_id, folder, tuple(files)))
    explained = []
    listed = readers.explanations(root, filesystem=filesystem) if explanations is None else explanations
    attributed = per_person(explain_tables.ATTRIBUTION_COLUMNS)
    for run in listed:
        if run.kept_id in kept_ids:
            folder = runs.run_dir(root, run.run_id)
            # An unfinished explanation keeps each round's attributions in its pieces until it completes.
            pieces = [File(f"{runs.EXPLAIN_PIECES_DIRNAME}/{label}/{runs.ATTRIBUTIONS_NAME}", path, attributed, True)
                      for label, path in runs.explain_piece_attributions(root, run.run_id,
                                                                         filesystem=filesystem).items()]
            explained.append(Run(run.run_id, folder, (
                File(runs.ATTRIBUTIONS_NAME, paths.join(folder, runs.ATTRIBUTIONS_NAME), attributed),
                File(runs.EFFECTS_NAME, paths.join(folder, runs.EFFECTS_NAME),
                     per_person(explain_tables.EFFECT_COLUMNS)),
                File(runs.IMPORTANCE_NAME, paths.join(folder, runs.IMPORTANCE_NAME),
                     per_person(explain_tables.IMPORTANCE_COLUMNS)),
                *pieces)))

    units = record.get("units") or {}
    spec = record.get("spec") or {}
    controls = tuple(str(name) for name, body in (spec.get("rungs") or {}).items()
                     if isinstance(body, dict) and body.get("permute_targets"))
    return ExperimentPlaces(
        root=root, analysis_id=analysis_id, protocol=spec.get("protocol"),
        n_folds=None if units.get("n_folds") is None else int(units["n_folds"]), controls=controls,
        specs=paths.join(root, specs.SPECS_DIRNAME), records_folder=paths.join(root, results.ANALYSIS_DIR),
        record=record_dir, record_files=tuple(record_files),
        runs=runs.runs_dir(root), questions=questions, trainings=trainings, training_files=training_files,
        searches=searches, kept=tuple(kept), applications=tuple(applications), explanations=tuple(explained))


def launch_places(root: paths.StorePath, name: str | None) -> LaunchPlaces:
    """Where launching the experiment saved as ``name`` writes (:class:`LaunchPlaces`). Writes and reads nothing."""
    from riseup.analysis.io import results
    from riseup.experiments import specs
    from riseup.models.io import runs

    saved = None
    if name and not paths.is_remote(str(paths.as_location(root))):
        saved = tuple(specs.spec_path(root, kind, name) for kind in specs.KINDS)
    return LaunchPlaces(root=root, specs=saved, runs=runs.runs_dir(root),
                        records=paths.join(root, results.ANALYSIS_DIR))


def run_folder(root: paths.StorePath, run_id: str) -> paths.StorePath:
    """The folder of an application or an explanation (``runs/apply-<h16>/``, ``runs/explain-<h16>/``), as its writer
    places it (``models.io.runs.run_dir``). Writes and reads nothing."""
    from riseup.models.io import runs

    return runs.run_dir(root, run_id)


def long_path_refusal(plan: t.Any, *, limit: int | None) -> str | None:
    """Why an experiment's results would not fit under this machine's path limit, in plain words; else ``None``.

    ``plan`` is the experiment's (``experiments.prepare``), which writes nothing; ``limit``
    ``paths.path_length_limit()``, a number only on a Windows with long paths off. The longest path its rounds
    write (``models.io.runs.longest_round_path`` over ``models.experiment.round_shapes``: the roles and files its
    protocol writes, its label file's name and its models') against the limit, worded by
    ``viz.views.dataset.run_path_notice``, the shorter dataset folder first. Reads and writes nothing, so a
    launcher asks it before anything is written: ``riseup.run.experiment`` refuses on it (exit 1), its dry run
    included. An ``apply`` experiment writes flat runs (``runs/apply-<h16>/``), whose paths hold no name of the
    user's: ``None``.
    """
    from riseup.models import experiment as ex
    from riseup.models.io import runs
    from riseup.viz.views import dataset as dataset_view

    root, spec = plan.root, plan.spec
    if limit is None or spec.protocol == "apply" or paths.is_remote(str(paths.as_location(root))):
        return None
    longest = runs.longest_round_path(root, labelling=spec.task.labelling, question=spec.task.question,
                                      rounds=ex.round_shapes(plan))
    return dataset_view.run_path_notice(root, longest, limit, labelling=spec.task.labelling,
                                        model_keys=[rung.model for rung in spec.rungs])
