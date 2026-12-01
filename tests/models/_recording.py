"""Shared pieces for the tests of records and tracking: an invented root, a fake ``wandb``, readers of the run tree.

Nothing here writes outside a test's temporary directory and
nothing touches the network: :func:`install_fake_wandb` puts a fake ``wandb`` module in
``sys.modules``, so the one module allowed to import ``wandb`` (``wandb_sink.py``)
imports the fake, and a real import of the package cannot happen in the same process.

The root (:func:`write_root`) is invented: 36 people ``rc000``..., one class each
(alternately ``unwell`` and ``well``), two 21-day sessions in 2031 with fewer steps
while ``unwell``, all in ``pretrain_held_out``, dealt in pairs (one of each class) into three
parts with the default task sets: part 0 evaluates, part 1 selects, part 2 fits.
So a ``single_split`` select round is fitted on 12 people and chosen on 12, and its
refit is fitted on 24: one count at or under the floor of 20, one between 21 and
30, which the floor tests read.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import types
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic

ACRONYM = "records_fixture"
LABELLING = "mood"
SPLIT = "records_v1"
N_PARTS = 3
#: The default task sets over three parts.
SUBSET_OF_PART = {0: "task_evaluate", 1: "task_select", 2: "task_fit"}

TASK = {
    "task": "trait_supervised",
    "labelling": LABELLING,
    "level": "participant",
    "classes": {"unwell": ["unwell"], "well": ["well"]},
    "positive_class": "unwell",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": SPLIT,
    "representative": "all",
}

#: The experiment's tracked metrics (``metrics.report``): score metrics only, so every one is
#: recorded per epoch on the selection data (no threshold metric without a threshold).
TRACKED = ("auroc", "brier")

#: A toy network: patience above the epoch budget, so a select round runs every epoch, and a
#: small batch, so an epoch is several optimiser steps (12 people x 6 weekly units / 8).
MLP = {"max_epochs": 3, "batch_size": 8, "patience": 10}
MLP_RUNG = {"model": "mlp", "params": MLP, "channels": ["steps", "hr_avg"]}

#: A boosting setting that stops early on the round's validation loss: it has a curve.
HGB_STOPPING = {"max_iter": 40, "early_stopping": True, "n_iter_no_change": 3, "min_samples_leaf": 5}
BOOST_RUNG = {"model": "hgb", "params": HGB_STOPPING, "sources": ["calendar"]}
XGB_RUNG = {"model": "xgboost", "params": {"n_estimators": 30, "early_stopping_rounds": 3, "n_jobs": 1},
            "sources": ["calendar"]}
LINEAR_RUNG = {"model": "logreg", "sources": ["calendar"]}
PRIOR_RUNG = {"model": "dummy_prior", "sources": []}

#: ``history.parquet``'s columns and dtypes, in order.
HISTORY_DTYPES = {
    "step": "int64",
    "epoch": "Int64",
    "set": "string",
    "name": "string",
    "value": "float64",
    "n_participants": "Int64",
    "seconds": "float64",
}
HISTORY = "history.parquet"
TENSORBOARD = "tensorboard"
WANDB_DIR = "wandb"
PLOTS = "plots"


# --- the root --------------------------------------------------------------------------------


def _part(i: int) -> int:
    """Person ``i``'s part: dealt in pairs, one of each class, so every part holds both classes equally."""
    return (i // 2) % N_PARTS


def write_root(directory: pathlib.Path, *, n_people: int = 36, seed: int = 0,
               disclosure_floor: int | None = None) -> pathlib.Path:
    """Write the invented root (module docstring) and return it; ``disclosure_floor`` declares ``DisclosureFloor``."""
    from riseup.preprocessing.outcomes import split_files

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    description = {"Name": "Records fixture", "Acronym": ACRONYM, "RISEUPVersion": "0.1.0",
                   "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}
    if disclosure_floor is not None:
        description["DisclosureFloor"] = disclosure_floor
    (directory / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people = [], [], []
    for i in range(n_people):
        pid = f"rc{i:03d}"
        state = ("unwell", "well")[i % 2]
        first = pd.Timestamp("2031-02-03") + pd.Timedelta(int(rng.integers(0, 60)), "D")
        second = first + pd.Timedelta(21 + int(rng.integers(20, 50)), "D")
        sessions = [("ses-1", first, state), ("ses-2", second, state)]
        epochs.append(_episodic._epochs(pid, sessions, rng))
        for _, start, session_state in sessions:
            labels.append({"participant_id": pid, "label_start": start,
                           "label_end": start + pd.Timedelta(20, "D"), "label_state": session_state})
        people.append({"participant_id": pid, "age": float(30 + i % 25), "sex": "F" if i % 2 else "M"})
    canonical.write_canonical_tables(
        {"epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)}, directory)
    (directory / "labels").mkdir()
    pd.DataFrame(labels).astype({"participant_id": "string", "label_state": "string",
                                 "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"}).to_parquet(
        directory / "labels" / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(people).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    ids = [p["participant_id"] for p in people]
    parts = [_part(i) for i in range(n_people)]
    frame = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * n_people, dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * n_people, dtype="string"),
        "task_fold": pd.array(parts, dtype="Int64"),
        "task_set": pd.array([SUBSET_OF_PART[p] for p in parts], dtype="string"),
        "n_valid_days": pd.array([42] * n_people, dtype="Int64"),
    })
    split_files.freeze_split(directory, SPLIT, frame, provenance={})
    return directory


def spec(directory: pathlib.Path, rungs: dict, *, name: str = "experiment.json", **fields) -> pathlib.Path:
    """A ``single_split`` experiment spec over :data:`TASK`, tracking :data:`TRACKED`, written to ``directory``."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return _episodic.experiment_spec(directory, rungs=rungs, protocol="single_split", task=dict(TASK),
                                     metrics=TRACKED, name=name, **fields)


def options(**fields):
    """``models.experiment.ExperimentOptions``, imported here so a test fails on its own while it is missing."""
    from riseup.models import experiment as ex

    return ex.ExperimentOptions(**fields)


# --- reading the run tree ----------------------------------------------------------------------

H16 = "[0-9a-f]{16}"
ROUND_NAME = re.compile(rf"round-(?:o(?P<outer>\d+)-)?(?P<role>select|inner|refit|final)-(?P<hash>{H16})")
LEVEL_HASH = re.compile(rf"-(?P<hash>{H16})$")


def round_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    """Every round directory under ``<root>/runs/task-*/learner-*/setting-*/``."""
    return sorted(p for p in (pathlib.Path(root) / "runs").glob("task-*/learner-*/setting-*/round-*") if p.is_dir())


def fitted_rounds(root: pathlib.Path) -> list[pathlib.Path]:
    """The rounds a fit wrote predictions into."""
    return [d for d in round_dirs(root)
            if (d / "predictions.parquet").exists() or (d / "select_predictions.parquet").exists()]


def role_of(round_dir: pathlib.Path) -> str:
    match = ROUND_NAME.fullmatch(pathlib.Path(round_dir).name)
    assert match, f"{pathlib.Path(round_dir).name} is not a round directory's name (round-[o<k>-]<role>-<h16>)"
    return match["role"]


def model_of(round_dir: pathlib.Path, keys: t.Iterable[str]) -> str:
    """Which of ``keys`` (registered model keys) a round's learner is, from its ``learner-<model>-<h16>`` name."""
    learner = pathlib.Path(round_dir).parents[1].name
    flat = learner.replace("_", "").replace("-", "").lower()
    found = [k for k in keys if k.replace("_", "").lower() in flat]
    assert len(found) == 1, (learner, list(keys))
    return found[0]


def level_hash(directory: pathlib.Path) -> str:
    """The 16-hex hash at the end of a level directory's name (task, learner, setting or round)."""
    match = LEVEL_HASH.search(pathlib.Path(directory).name)
    assert match, pathlib.Path(directory).name
    return match["hash"]


def rounds_of(root: pathlib.Path, model: str, keys: t.Iterable[str]) -> dict[str, pathlib.Path]:
    """``{role: round directory}`` of one model's fitted rounds (one rung per model in these specs)."""
    rounds: dict[str, pathlib.Path] = {}
    for round_dir in fitted_rounds(root):
        if model_of(round_dir, keys) == model:
            role = role_of(round_dir)
            assert role not in rounds, f"two {role} rounds of {model}: {rounds[role].name}, {round_dir.name}"
            rounds[role] = round_dir
    return rounds


# --- reading the records ------------------------------------------------------------------------


def read_history(round_dir: pathlib.Path) -> pd.DataFrame:
    path = pathlib.Path(round_dir) / HISTORY
    assert path.exists(), f"{pathlib.Path(round_dir).name} holds no {HISTORY}"
    return pd.read_parquet(path)


def event_files(round_dir: pathlib.Path) -> list[pathlib.Path]:
    directory = pathlib.Path(round_dir) / TENSORBOARD
    return sorted(directory.rglob("events.out.tfevents.*")) if directory.exists() else []


def tensorboard_scalars(round_dir: pathlib.Path) -> dict[str, set[int]]:
    """``{tag: {steps}}`` of every scalar in a round's TensorBoard event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tags: dict[str, set[int]] = {}
    for parent in sorted({f.parent for f in event_files(round_dir)}):
        accumulator = EventAccumulator(str(parent), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            tags.setdefault(tag, set()).update(int(e.step) for e in accumulator.Scalars(tag))
    return tags


def predictions_of(round_dir: pathlib.Path) -> dict[str, pd.DataFrame]:
    """A round's prediction files, each sorted on its key, without the provenance column that names the run."""
    out = {}
    for name in ("predictions.parquet", "select_predictions.parquet"):
        path = pathlib.Path(round_dir) / name
        if path.exists():
            frame = pd.read_parquet(path)
            frame = frame.drop(columns=[c for c in ("run_id",) if c in frame.columns])
            key = [c for c in ("participant_id", "window_start", "window_end", "output") if c in frame.columns]
            out[name] = frame.sort_values(key).reset_index(drop=True)
    return out


# --- a fake wandb ---------------------------------------------------------------------------------

#: What the sink must never reach for: weights, files, code, and anything but a scalar.
FORBIDDEN = frozenset({
    "watch", "unwatch", "save", "restore", "log_artifact", "use_artifact", "log_model", "use_model", "link_model",
    "link_artifact", "Artifact", "log_code", "upload_file", "Table", "Image", "Histogram", "Html", "Video", "Audio",
    "Object3D", "Molecule", "plot", "plot_table",
})

#: The file the fake writes where a real W&B run keeps its offline record.
RUN_FILE_SUFFIX = ".wandb"


class _Config(dict):
    """``run.config``: a dict that also takes ``update(..., allow_val_change=...)``."""

    def update(self, *args, allow_val_change=None, **kwargs):
        super().update(*args, **kwargs)


class FakeRun:
    """One ``wandb.init`` call: what it was given, what it was sent, and the file a real run would write."""

    def __init__(self, module: FakeWandb, number: int, kwargs: dict, env: dict) -> None:
        object.__setattr__(self, "_module", module)
        self.kwargs = kwargs
        self.env = env
        self.id = kwargs.get("id") or f"fake{number:04d}"
        self.name = kwargs.get("name")
        self.logged: list[tuple[t.Any, dict]] = []
        self.finished: t.Any = None
        self.finish_calls = 0
        self.summary: dict = {}
        self.config = _Config(kwargs.get("config") or {})
        directory = kwargs.get("dir") or env.get("WANDB_DIR")
        self.directory = None if directory is None else pathlib.Path(str(directory))
        self.text = "init\n"
        self.file: pathlib.Path | None = None
        if self.directory is not None:
            self.file = self.directory / "wandb" / f"{self.mode or 'run'}-run-{self.id}" / f"run-{self.id}{RUN_FILE_SUFFIX}"
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(self.text, encoding="utf-8", newline="\n")

    @property
    def mode(self) -> str | None:
        """The mode asked for: ``init(mode=)``, ``Settings(mode=)``, or ``WANDB_MODE`` at ``init``."""
        if self.kwargs.get("mode") is not None:
            return self.kwargs["mode"]
        settings = self.kwargs.get("settings")
        if isinstance(settings, dict) and settings.get("mode") is not None:
            return settings["mode"]
        return self.env.get("WANDB_MODE")

    def _append(self, line: str) -> None:
        self.text += line + "\n"
        if self.file is not None and self.file.parent.exists():
            with open(self.file, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")

    def log(self, data, step=None, commit=None, sync=None):
        self.logged.append((step, dict(data)))
        self._append(f"log {step} {json.dumps(sorted(data))}")

    def finish(self, exit_code=None, quiet=None):
        self.finish_calls += 1
        self.finished = 0 if exit_code is None else exit_code
        self._append(f"finished {self.finished}")

    def define_metric(self, *args, **kwargs):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish(exit_code=0 if exc[0] is None else 1)
        return False

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        module = object.__getattribute__(self, "_module")
        if name in FORBIDDEN:
            module.forbidden.append(f"run.{name}")
            raise AttributeError(f"the fake run refuses {name!r}: the W&B sink may not reach for it")

        def call(*args, **kwargs):
            module.other_calls.append((f"run.{name}", args, kwargs))

        return call


class FakeWandb(types.ModuleType):
    """A ``wandb`` module that records every run and never touches the network."""

    def __init__(self) -> None:
        super().__init__("wandb")
        self.__version__ = "0.0.0-fake"
        self.runs: list[FakeRun] = []
        self.forbidden: list[str] = []
        self.other_calls: list[tuple] = []
        self.logins: list[tuple] = []
        self.run: FakeRun | None = None

    def init(self, *args, **kwargs) -> FakeRun:
        assert not args, f"wandb.init takes keywords; got positional {args!r}"
        env = {k: v for k, v in os.environ.items() if k.startswith("WANDB_")}
        run = FakeRun(self, len(self.runs), dict(kwargs), env)
        self.runs.append(run)
        self.run = run
        return run

    @staticmethod
    def Settings(**kwargs) -> dict:
        return dict(kwargs)

    def finish(self, exit_code=None, quiet=None):
        if self.run is not None and self.run.finished is None:
            self.run.finish(exit_code=exit_code)

    def login(self, *args, **kwargs):
        self.logins.append((args, kwargs))
        return True

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in FORBIDDEN:
            self.forbidden.append(name)
            raise AttributeError(f"the fake wandb refuses {name!r}: the W&B sink may not reach for it")

        def call(*args, **kwargs):
            self.other_calls.append((name, args, kwargs))

        return call


def install_fake_wandb(monkeypatch) -> FakeWandb:
    """Put a fresh :class:`FakeWandb` in ``sys.modules`` and clear every ``WANDB_*`` setting of the environment."""
    import sys

    for key in [k for k in os.environ if k.startswith("WANDB_")]:
        monkeypatch.delenv(key)
    module = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


def sent(run: FakeRun) -> list[tuple[str, float]]:
    """``(name, value)`` of every ``<set>/<name>`` scalar a run was sent; a key without a slash is an axis, not data."""
    out = []
    for _, values in run.logged:
        for name, value in values.items():
            if "/" in str(name):
                out.append((str(name), value))
    return out


def finite_number(value) -> bool:
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)))


def flatten(mapping: t.Mapping, prefix: str = "") -> dict[str, t.Any]:
    """``{"a.b": leaf}`` of a nested mapping."""
    out: dict[str, t.Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, t.Mapping):
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out
