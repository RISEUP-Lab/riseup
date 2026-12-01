"""Specs composed on a dataset root: ``<root>/specs/tasks/<name>.json`` and ``<root>/specs/experiments/<name>.json``.

A task spec and an experiment spec are files a user writes by hand.
The
dashboard's Study design and Models tabs compose the same two files, and this module
is where they go: one
writer, :func:`write_specs`, with the places defined once (:func:`spec_path`).
A spec written here is an ordinary file: a user can open it, edit it and run
it from the command line, and it gives the same ``analysis_id`` there as from
the page (the identity is the question, never the path:
``models.experiment``'s module docstring).

**Every value is checked by the existing loaders before anything is written**:
the task by ``models.tasks.spec.load``, the experiment by
``riseup.experiments.load`` (``models.experiment.load_experiment``, then the
metric half of the gate), with the task inline -- the same question the files
will ask. A refusal raises :class:`SpecsRefused` with the loader's own message,
and nothing is written. This module holds no rule of its own about what a spec
may say.

**How the experiment names its task.** ``load_experiment`` reads a relative
``task`` path from the working directory when it exists there, else beside the
experiment file. The experiment written here names its task as
``../tasks/<name>.json`` (:func:`task_reference`), which the loader resolves
beside the experiment file wherever the root is moved; once written, both are
read back through the loader and refused (and removed) if they do not ask the
question that was checked.

**Local roots only.** ``load_experiment`` reads its spec with ``pathlib``, so a
spec in a bucket could not be run; on a ``gs://`` root the page shows the two
specs and the command instead, to be saved and run where the run is started
(an experiment on a governed root is launched from a terminal).

Specs are configuration, never data: they hold names, settings and states,
never a participant's value.
"""

from __future__ import annotations

import json
import pathlib
import typing as t

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths

__all__ = [
    "EXPERIMENTS",
    "KINDS",
    "SPECS_DIRNAME",
    "SpecsRefused",
    "TASKS",
    "check_specs",
    "list_specs",
    "read_experiment",
    "spec_path",
    "task_reference",
    "write_specs",
]

#: The directory under a dataset root holding composed specs.
SPECS_DIRNAME: str = paths.SPECS_DIRNAME
#: Its two kinds of spec, one directory each.
TASKS: str = "tasks"
EXPERIMENTS: str = "experiments"
KINDS: tuple[str, ...] = (TASKS, EXPERIMENTS)


class SpecsRefused(ValueError):
    """A spec the loaders refuse: the message is the loader's own, and nothing was written."""


def _local(root: paths.StorePath) -> pathlib.Path:
    location = paths.as_location(root)
    if isinstance(location, str):
        raise ValueError(f"specs are written on a local dataset root, and {root!r} is a bucket: the experiment "
                         "runner reads its spec from a local file, so save the specs where the run is started")
    return pathlib.Path(location)


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"{name!r} is not a spec name: it becomes a file name (letters, digits, '.', '_' or '-')")
    return name


def spec_path(root: paths.StorePath, kind: str, name: str) -> pathlib.Path:
    """Where a composed spec of ``kind`` (:data:`TASKS` or :data:`EXPERIMENTS`) named ``name`` lives.

    Raises
    ------
    ValueError
        An unknown kind, a name that cannot be a file name, or a bucket root.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown spec kind {kind!r}; known: {list(KINDS)}")
    return _local(root) / SPECS_DIRNAME / kind / f"{_check_name(name)}.json"


def task_reference(name: str) -> str:
    """How an experiment written here names its task: the task file beside it, relative to it."""
    return f"../{TASKS}/{_check_name(name)}.json"


def list_specs(root: paths.StorePath, kind: str) -> list[str]:
    """The names of the specs of ``kind`` on ``root``, sorted; none on a root without any, or a bucket."""
    if kind not in KINDS:
        raise ValueError(f"unknown spec kind {kind!r}; known: {list(KINDS)}")
    if isinstance(paths.as_location(root), str):
        return []
    folder = pathlib.Path(paths.as_location(root)) / SPECS_DIRNAME / kind
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.json") if schema.ID_PATTERN.fullmatch(p.stem))


def read_experiment(root: paths.StorePath, name: str) -> tuple[dict, dict]:
    """An experiment spec on the root and the task it names, as the loader reads them: ``(experiment, task)``.

    The experiment as written, and the content of the task it names: inline,
    or the file its ``task`` path names, found as the loader finds it
    (``models.experiment.resolve_task_path``). Both are checked by
    ``riseup.experiments.load`` first, so a spec opened here and saved again
    asks the same question.

    Raises
    ------
    FileNotFoundError
        No such spec.
    SpecsRefused
        A spec the loader refuses, with its message.
    """
    from riseup import experiments

    path = spec_path(root, EXPERIMENTS, name)
    if not path.exists():
        raise FileNotFoundError(f"no experiment spec {name!r} at {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SpecsRefused(f"{path} is not valid JSON: {error}") from None
    _load_torch_if_needed(raw)
    try:
        experiments.load(path)
    except experiments.SpecRefused as error:
        raise SpecsRefused(str(error)) from error
    from riseup.models import experiment as ex

    task = raw["task"]
    if isinstance(task, str):
        task = json.loads(ex.resolve_task_path(task, path.resolve().parent).read_text(encoding="utf-8"))
    return raw, dict(task)


def _load_torch_if_needed(experiment: t.Mapping[str, t.Any]) -> None:
    """Load torch through ``models.openmp`` before a spec that may run a model on it is checked
    (``models.registry.needs_torch``: an array rung, or an ``apply`` rung's kept model).

    Checking such a rung resolves its builder, which imports torch; where
    ``riseup.preprocessing`` is already loaded (a dashboard), ``openmp`` pins
    torch to one thread first, the safe order on macOS. Nothing is fitted
    here, so one thread costs nothing.
    """
    from riseup.models import openmp, registry

    if registry.needs_torch(experiment):
        openmp.load_torch_first()


def check_specs(task: t.Mapping[str, t.Any], experiment: t.Mapping[str, t.Any]):
    """Check a task spec and an experiment spec with the loaders, the task inline; write nothing.

    Parameters
    ----------
    task : mapping
        The task spec's content.
    experiment : mapping
        The experiment spec's content; its ``task`` field is replaced by
        ``task`` for the check (whatever it says).

    Returns
    -------
    models.experiment.ExperimentSpec
        The experiment as the loader reads it.

    Raises
    ------
    SpecsRefused
        With the loader's message: the task's (``task_spec.load``) prefixed
        ``task:``, as ``load_experiment`` words it, or the experiment's.
    """
    from riseup import experiments
    from riseup.models.tasks import spec as task_spec

    try:
        task_spec.load(dict(task))
    except task_spec.TaskSpecError as error:
        raise SpecsRefused(f"task: {error}") from error
    inline = {**dict(experiment), "task": dict(task)}
    _load_torch_if_needed(inline)
    try:
        return experiments.load(inline)
    except experiments.SpecRefused as error:
        raise SpecsRefused(str(error)) from error


def write_specs(
    root: paths.StorePath,
    name: str,
    task: t.Mapping[str, t.Any],
    experiment: t.Mapping[str, t.Any],
    *,
    overwrite: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Check, then write ``specs/tasks/<name>.json`` and ``specs/experiments/<name>.json``: the one writer.

    The experiment is written naming the task by :func:`task_reference`.

    Parameters
    ----------
    root : Path or str
        A local dataset root.
    name : str
        Both files' name (``[A-Za-z0-9._-]``).
    task, experiment : mapping
        The two specs' content; the experiment's ``task`` field is set here.
    overwrite : bool
        Replace specs of this name.

    Returns
    -------
    tuple of Path
        The task file and the experiment file.

    Raises
    ------
    SpecsRefused
        A spec the loaders refuse (:func:`check_specs`): nothing is written.
    FileExistsError
        A spec of this name exists and ``overwrite`` is not set: nothing is written.
    ValueError
        A bad name, or a bucket root.
    """
    from riseup import experiments

    task_path = spec_path(root, TASKS, name)
    experiment_path = spec_path(root, EXPERIMENTS, name)
    checked = check_specs(task, experiment)
    present = [p for p in (task_path, experiment_path) if p.exists()]
    if present and not overwrite:
        raise FileExistsError(f"specs named {name!r} exist ({', '.join(str(p) for p in present)}): choose another "
                              "name, or replace them")
    written = {**dict(experiment), "task": task_reference(name)}
    previous = {p: p.read_bytes() for p in present}
    task_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    task_path.write_text(json.dumps(dict(task), indent=2) + "\n", encoding="utf-8", newline="\n")
    experiment_path.write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8", newline="\n")
    # Read back as the runner will read them: the same question, or nothing stays written.
    try:
        reread = experiments.load(experiment_path)
        same = reread.raw == checked.raw
    except experiments.SpecRefused as error:
        same, reason = False, str(error)
    else:
        reason = "the files written do not ask the question that was checked"
    if not same:
        for path in (task_path, experiment_path):
            if path in previous:
                path.write_bytes(previous[path])
            else:
                path.unlink(missing_ok=True)
        raise SpecsRefused(f"the specs read back from {experiment_path} are refused: {reason}")
    return task_path, experiment_path
