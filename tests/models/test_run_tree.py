"""The run tree, on a root: where every fit lives, what each level holds, which rounds experiments share.

``runs.FIELD_LEVELS`` is pinned in ``tests/models/io/test_run_tree_levels.py``;
everything here is behaviour: the directories and JSON files ``python -m
riseup.run.experiment`` writes under ``<root>/runs/``.

- **the tree**: every fit round at
  ``runs/task-<labelling>-<h16>/learner-<model>-<h16>/setting-<h16>/round-[o<k>-]<role>-<h16>/``,
  16 lowercase hex characters at each level, and no ``runs/fit-*``;
- **each level's file** (``task.json``, ``learner.json``, ``setting.json``) holds the content its
  directory's hash is taken over (BLAKE2b, ``digest_size=8``, over ``runs._canonical_json``),
  plus readable labels, and only its level's content: the task names the cohort, the label
  file, the split and the units, and no model; the learner its model, its inputs, its
  weighting and its permutation, and no hyperparameter and no data; the setting its
  hyperparameters and no data;
- **a change moves its own level and what lies below, never a level above**:
  two settings of one learner share its directory, three learners of one task (other inputs,
  a permutation) share the task's, replicate seeds share their setting;
- **names in specs move nothing**: rung names, the description, the spec file's path,
  a task given by path; **the split's name does** (two identical draws frozen under two names
  are two task nodes);
- **the round's record**: ``manifest.json`` with its fields; ``predictions.parquet`` for
  the part it is evaluated on, ``select_predictions.parquet`` for the part it is chosen on;
  the scored parts listed in ``parts["scored"]``; with no refit, the select round scores
  ``task_evaluate`` too;
- **two protocols reaching one round share it**: a fixed learner's refit rounds under
  ``nested_cv`` with ``inner: "holdout"`` and with ``inner: "cv"`` are one directory per outer
  part, and the second experiment fits none of them;
- **a fixed learner reads no target**: changing the experiment's selection metric moves
  none of its rounds;
- **run states**: a round holds ``_RUNNING.json`` while it is
  fitted; a second runner refuses a round a live marker holds (exit 4); a crashed round (a
  stale marker, a ``failed`` or ``stopped`` manifest, an experiment that died mid-way) resumes
  and completes; a complete round is skipped;
- **the flat runs**: ``runs/pretrain-*`` and ``runs/predict-*`` stay flat beside the tree;
- **the experiment record** keeps its ``analysis_id`` from ``spec``, ``units`` and ``cohort``,
  never from a round, and points at the rounds it read.

``nested_cv``'s final round is left out of every count here: these tests pin the outer
rounds' tree, and ``tests/models/test_nested_cv_final.py`` the final round's. Where no form is
pinned (a directory's readable label, how ``parts`` encodes a part, which key of a level's
file holds the hashed content), the tests read the substance, not the text.

The root is invented (:func:`write_root`): 24 people ``rt000``..., one class each, two
sessions in 2031, three parts with the default task sets (part 0 evaluates, 1 selects, 2
fits).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import pathlib
import re
import socket
import typing as t

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.io import results
from riseup.models.data import split_files
from riseup.models.io import runs
from riseup.models.tabular import models as table_models
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, run_marker
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")

ACRONYM = "runtree_fixture"
LABELLING = "mood_trait"
SPLIT = "tree_v1"
#: The same draw frozen under a second name.
SPLIT_TWIN = "tree_twin_v1"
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

#: Fixed learners: nothing searched, no early stopping, so no fit reads the selection data.
HGB = {"max_iter": 10, "early_stopping": False, "min_samples_leaf": 5}
DEMOGRAPHICS = "demographics[age=age,sex=sex]"
PRIOR = {"model": "dummy_prior", "sources": []}
FIXED = {"model": "hgb", "params": HGB, "sources": ["calendar"]}
#: One more boosting iteration: another setting of FIXED's learner.
LONGER = {"model": "hgb", "params": {**HGB, "max_iter": 11}, "sources": ["calendar"]}
#: Other inputs: another learner.
BY_DEMOGRAPHICS = {"model": "hgb", "params": HGB, "sources": [DEMOGRAPHICS]}
#: FIXED's permutation control: another learner (permute_targets is hashed at the learner).
CONTROL = {"model": "hgb", "params": HGB, "sources": ["calendar"], "permute_targets": "persons"}
#: Two replicates of one setting.
DUMMY = {"model": "dummy_random", "seeds": [0, 1], "sources": []}
LADDER = {"prior": PRIOR, "fixed": FIXED, "longer": LONGER, "demographics": BY_DEMOGRAPHICS,
          "control": CONTROL, "dummy": DUMMY}
MODEL_KEYS = ("dummy_prior", "dummy_random", "hgb")

TUNED = {"policy": "tuned", "objective": "youden"}

#: The fields a round manifest must hold.
MANIFEST_FIELDS = ("role", "outer", "inner", "parts", "seed", "status", "stop_reason", "chosen_iteration", "seconds",
                   "peak_rss_bytes", "peak_device_bytes", "code_version", "packages")
PREDICTIONS = "predictions.parquet"
SELECT_PREDICTIONS = "select_predictions.parquet"

H16 = "[0-9a-f]{16}"
TASK_DIR = re.compile(rf"task-(?P<label>.+)-(?P<hash>{H16})")
LEARNER_DIR = re.compile(rf"learner-(?P<label>.+)-(?P<hash>{H16})")
SETTING_DIR = re.compile(rf"setting-(?P<hash>{H16})")
ROUND_DIR = re.compile(rf"round-(?:o(?P<outer>\d+)-)?(?P<role>select|inner|refit|final)-(?P<hash>{H16})")
FLAT_RUN = re.compile(rf"(?:pretrain|predict)-{H16}")


# --- the root --------------------------------------------------------------------------------


def _part(i: int) -> int:
    """Person ``i``'s part: dealt in pairs, one of each class, so every part holds both classes."""
    return (i // 2) % N_PARTS


def write_root(directory: pathlib.Path, *, n_people: int = 24, seed: int = 0,
               subset_of_part: dict | None = None) -> pathlib.Path:
    """An invented root: epochs, a span-mode label file, participants, and one draw frozen as two splits.

    Each person is ``unwell`` or ``well`` (alternately) in both of two 21-day sessions,
    weeks apart, with fewer steps while ``unwell``. The split puts everyone in ``pretrain_held_out``,
    in :data:`N_PARTS` parts with the default task sets, frozen as :data:`SPLIT` and,
    identically, as :data:`SPLIT_TWIN`.
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Run tree fixture", "Acronym": ACRONYM, "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people = [], [], []
    for i in range(n_people):
        pid = f"rt{i:03d}"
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
    mapping = SUBSET_OF_PART if subset_of_part is None else subset_of_part
    frame = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * n_people, dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * n_people, dtype="string"),
        "task_fold": pd.array(parts, dtype="Int64"),
        "task_set": pd.array([mapping[p] for p in parts], dtype="string"),
        "n_valid_days": pd.array([42] * n_people, dtype="Int64"),
    })
    for name in (SPLIT, SPLIT_TWIN):
        split_files.freeze_split(directory, name, frame, provenance={})
    return directory


def people_of_part(part: int, n_people: int = 24) -> set[str]:
    return {f"rt{i:03d}" for i in range(n_people) if _part(i) == part}


def people_of_subset(name: str) -> set[str]:
    (part,) = [p for p, s in SUBSET_OF_PART.items() if s == name]
    return people_of_part(part)


# --- running an experiment --------------------------------------------------------------------


def _spec(directory: pathlib.Path, protocol: str = "single_split", inner: str | None = None, *, rungs: dict,
          name: str = "experiment.json", **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK` (``tests/models/_episodic.experiment_spec``), written to ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    if inner is not None:
        fields["inner"] = inner
    return _episodic.experiment_spec(directory, rungs=rungs, protocol=protocol, task=dict(TASK), name=name,
                                     **fields)


def _run(root: pathlib.Path, spec: pathlib.Path, *extra: str) -> int:
    return runner.main(["--data-root", str(root), "--experiment", str(spec), *extra])


def _renamed(rungs: dict, suffix: str) -> dict:
    """The same rungs under other names: names move no hash, and the experiment is another record."""
    return {f"{name}_{suffix}": body for name, body in rungs.items()}


# --- reading the tree -------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Round:
    """One round directory and the three levels above it."""

    path: pathlib.Path

    @property
    def setting(self) -> pathlib.Path:
        return self.path.parent

    @property
    def learner(self) -> pathlib.Path:
        return self.path.parent.parent

    @property
    def task(self) -> pathlib.Path:
        return self.path.parent.parent.parent

    @property
    def role(self) -> str:
        return ROUND_DIR.fullmatch(self.path.name)["role"]

    @property
    def outer(self) -> int | None:
        outer = ROUND_DIR.fullmatch(self.path.name)["outer"]
        return None if outer is None else int(outer)

    @property
    def model(self) -> str:
        return _model_of(self.learner)

    @property
    def rel(self) -> str:
        """The round's path relative to ``runs/``."""
        return self.path.relative_to(self.task.parent).as_posix()

    def manifest(self) -> dict:
        return json.loads((self.path / runs.MANIFEST_NAME).read_text(encoding="utf-8"))

    def people(self, name: str) -> set[str]:
        return set(pd.read_parquet(self.path / name)["participant_id"].astype(str))


def _model_of(learner: pathlib.Path) -> str:
    """The registered model a learner directory's readable label names."""
    label = LEARNER_DIR.fullmatch(learner.name)["label"]
    named = [key for key in MODEL_KEYS if key in label]
    assert len(named) == 1, f"learner {learner.name!r} names no single model of {MODEL_KEYS}"
    return named[0]


def _children(directory: pathlib.Path, pattern: re.Pattern) -> list[pathlib.Path]:
    return sorted(p for p in directory.iterdir() if p.is_dir() and pattern.fullmatch(p.name))


def tree(root: pathlib.Path) -> list[Round]:
    """Every round under ``<root>/runs/``, walked down the four levels."""
    found = []
    base = root / runs.RUNS_DIRNAME
    if not base.exists():
        return found
    for task in _children(base, TASK_DIR):
        for learner in _children(task, LEARNER_DIR):
            for setting in _children(learner, SETTING_DIR):
                found += [Round(path) for path in _children(setting, ROUND_DIR)]
    return found


def fits(root: pathlib.Path) -> list[Round]:
    """The rounds pinned here: the outer rounds' (each labelled ``o<k>``). ``nested_cv``'s final round and the
    inner rounds its own scheme fits over every part (no ``o<k>`` label) are pinned elsewhere."""
    return [r for r in tree(root) if r.role != "final" and r.outer is not None]


def _stamps(rounds: t.Iterable[Round]) -> dict[str, int]:
    """Each round's prediction files, by path relative to ``runs/``, and their modification times (ns)."""
    out = {}
    for r in rounds:
        for name in (PREDICTIONS, SELECT_PREDICTIONS):
            path = r.path / name
            if path.exists():
                out[f"{r.rel}/{name}"] = path.stat().st_mtime_ns
    return out


def _all_dirs(root: pathlib.Path) -> set[str]:
    """Every directory under ``runs/`` but a kept model's (a round keeping its model holds ``model/``, a
    learner its ``kept/`` pointers), which an experiment adds inside rounds that exist: no round is added by them."""
    base = root / runs.RUNS_DIRNAME
    kept = {runs.MODEL_DIRNAME, runs.KEPT_DIRNAME}
    return {p.relative_to(base).as_posix() for p in base.rglob("*")
            if p.is_dir() and not kept & set(p.relative_to(base).parts)}


def _parts(value: t.Any) -> set:
    """A manifest's part list as a set: part numbers as ints, subset names as strings."""
    if value is None:
        return set()
    if isinstance(value, (str, int)):
        value = [value]
    out = set()
    for item in value:
        out.add(int(item) if isinstance(item, str) and item.isdigit() else item)
    return out


def _markers(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted((root / runs.RUNS_DIRNAME).rglob(run_marker.MARKER))


# --- the levels' files ------------------------------------------------------------------------


def _h16(value: t.Any) -> str:
    return hashlib.blake2b(runs._canonical_json(value).encode("utf-8"), digest_size=8).hexdigest()


def _candidates(doc: t.Any) -> t.Iterator[t.Any]:
    """What a level's file might hash: the file less up to three readable labels, or one of its values."""
    yield doc
    if not isinstance(doc, dict):
        return
    keys = list(doc)
    for n in range(1, min(3, len(keys)) + 1):
        for dropped in itertools.combinations(keys, n):
            yield {k: v for k, v in doc.items() if k not in dropped}
    for value in doc.values():
        if isinstance(value, dict):
            inner = list(value)
            yield value
            for n in range(1, min(2, len(inner)) + 1):
                for dropped in itertools.combinations(inner, n):
                    yield {k: v for k, v in value.items() if k not in dropped}
        elif isinstance(value, list):
            yield value


def hashed_content(directory: pathlib.Path, filename: str, pattern: re.Pattern) -> t.Any:
    """The part of ``directory/filename`` whose BLAKE2b hash is the directory's: the level's hashed content.

    The file holds exactly the hashed content plus readable labels, so the hash
    is reproducible from the file alone. Fails the test when nothing in it reproduces it.
    """
    path = directory / filename
    assert path.is_file(), f"{directory.name} holds no {filename}"
    doc = json.loads(path.read_text(encoding="utf-8"))
    wanted = pattern.fullmatch(directory.name)["hash"]
    for candidate in _candidates(doc):
        for form in (candidate, _without_nulls(candidate)):
            if _h16(form) == wanted:
                return form
    raise AssertionError(f"nothing in {directory.name}/{filename} hashes to {wanted} "
                         "(BLAKE2b, digest_size=8, over runs._canonical_json): the file must hold the hashed content")


def _without_nulls(value: t.Any) -> t.Any:
    return {k: v for k, v in value.items() if v is not None} if isinstance(value, dict) else value


def _text(value: t.Any) -> str:
    return runs._canonical_json(value)


def _values_of(value: t.Any, key: str) -> list:
    """Every value held under ``key`` anywhere in ``value``."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                found.append(v)
            found += _values_of(v, key)
    elif isinstance(value, list):
        for v in value:
            found += _values_of(v, key)
    return found


# --- one single_split experiment over the whole ladder, read by several tests ------------------


@dataclasses.dataclass(frozen=True)
class Ran:
    root: pathlib.Path
    analysis_id: str

    def record(self) -> dict:
        return json.loads((self.root / "analysis" / self.analysis_id / "record.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def single(tmp_path_factory) -> Ran:
    directory = tmp_path_factory.mktemp("tree-single")
    root = write_root(directory / "root")
    assert _run(root, _spec(directory / "specs", rungs=LADDER)) == 0
    (analysis_id,) = [p.name for p in (root / "analysis").iterdir() if p.is_dir()]
    return Ran(root, analysis_id)


def test_every_fit_round_lives_in_the_tree_and_no_fit_run_is_flat(single):
    base = single.root / runs.RUNS_DIRNAME
    directories = [p for p in base.iterdir() if p.is_dir()]
    assert not [p.name for p in directories if p.name.startswith("fit-")], "runs/fit-* is replaced by the tree"
    strays = [p.name for p in directories if not TASK_DIR.fullmatch(p.name) and not FLAT_RUN.fullmatch(p.name)]
    assert strays == [], strays
    rounds = fits(single.root)
    # One task (one question, one split); five learners: dummy_prior, dummy_random, and hgb on the
    # calendar, on demographics, and permuted; six settings (FIXED's learner holds LONGER's too).
    assert len({r.task for r in rounds}) == 1
    assert sorted(r.model for r in {r.learner: r for r in rounds}.values()) == [
        "dummy_prior", "dummy_random", "hgb", "hgb", "hgb"]
    assert len({r.setting for r in rounds}) == 6
    # single_split: a select and a refit round per setting and seed; dummy_random has two seeds.
    assert {r.role for r in rounds} == {"select", "refit"}
    assert len(rounds) == 14


def test_each_level_holds_its_hashed_content_and_its_readable_label(single):
    record = single.record()
    rounds = fits(single.root)
    assert len(rounds) == 14
    for task in {r.task for r in rounds}:
        assert LABELLING in TASK_DIR.fullmatch(task.name)["label"], task.name
        content = _text(hashed_content(task, "task.json", TASK_DIR))
        for named in (ACRONYM, LABELLING, SPLIT):
            assert named in content, (named, content)
        assert record["units"]["units_hash"] in content, "the units hash is the task's"
        if record["units"].get("label_source_version"):
            assert record["units"]["label_source_version"] in content, "the label file's version is the task's"
        if record.get("split_id"):
            assert record["split_id"] in content, "the split's frozen id is the task's"
        # (The task spec's unit names its "calendar" anchor, so the calendar source is not looked for here.)
        for other in (*MODEL_KEYS, "max_iter", "min_samples_leaf", "per_person", "persons"):
            assert other not in content, f"{other!r} belongs below the task"
    for learner in {r.learner for r in rounds}:
        model = _model_of(learner)
        content = _text(hashed_content(learner, "learner.json", LEARNER_DIR))
        assert model in content and "per_person" in content, content  # the model's key and the weighting
        for other in ("max_iter", "min_samples_leaf", ACRONYM, LABELLING, SPLIT):
            assert other not in content, f"{other!r} is not the learner's ({learner.name})"
    for setting in {r.setting for r in rounds}:
        content = hashed_content(setting, "setting.json", SETTING_DIR)
        for other in (ACRONYM, LABELLING, SPLIT, "calendar", "demographics", "persons", "per_person"):
            assert other not in _text(content), f"{other!r} is not the setting's ({setting.name})"
        if _model_of(setting.parent) == "hgb":
            assert set(_values_of(content, "max_iter")) <= {10, 11} and _values_of(content, "max_iter")
            assert set(_values_of(content, "min_samples_leaf")) == {5}


def test_a_change_moves_its_own_level_and_below_never_above(single):
    rounds = fits(single.root)
    learners = {r.learner for r in rounds}
    hgb = {learner: _text(hashed_content(learner, "learner.json", LEARNER_DIR))
           for learner in learners if _model_of(learner) == "hgb"}
    control = [learner for learner, content in hgb.items() if "persons" in content]
    by_demographics = [learner for learner, content in hgb.items() if "demographics" in content]
    by_calendar = [learner for learner, content in hgb.items()
                   if "calendar" in content and "persons" not in content]
    # Other inputs, or a permutation: other learners of the same task.
    assert len(control) == len(by_demographics) == len(by_calendar) == 1, sorted(p.name for p in hgb)
    assert len({learner.parent for learner in learners}) == 1

    def settings_of(learner):
        return {r.setting for r in rounds if r.learner == learner}

    # Another max_iter: another setting of the same learner.
    (calendar,) = by_calendar
    iterations = {setting: _values_of(hashed_content(setting, "setting.json", SETTING_DIR), "max_iter")
                  for setting in settings_of(calendar)}
    assert sorted(v for values in iterations.values() for v in set(values)) == [10, 11], iterations
    assert len(settings_of(control[0])) == len(settings_of(by_demographics[0])) == 1
    # Another seed: another round of the same setting.
    (dummy,) = [learner for learner in learners if _model_of(learner) == "dummy_random"]
    (setting,) = settings_of(dummy)
    replicates = [r for r in rounds if r.setting == setting]
    for role in ("select", "refit"):
        seeds = sorted(r.manifest()["seed"] for r in replicates if r.role == role)
        assert seeds == [0, 1], (role, seeds)


def test_each_round_records_its_fit_and_holds_the_predictions_of_what_it_scored(single):
    rounds = fits(single.root)
    assert len(rounds) == 14
    for r in rounds:
        manifest = r.manifest()
        missing = [k for k in MANIFEST_FIELDS if k not in manifest]
        assert not missing, (r.rel, missing)
        assert manifest["role"] == r.role and manifest["status"] == "complete"
        assert set(manifest["parts"]) == {"fit", "select", "scored"}, manifest["parts"]
        assert isinstance(manifest["seed"], int)
        if r.model != "hgb":
            assert manifest["chosen_iteration"] is None, "a dummy chooses no iteration count"
        assert isinstance(manifest["seconds"], (int, float)) and manifest["seconds"] >= 0
        for key in ("peak_rss_bytes", "peak_device_bytes"):
            assert manifest[key] is None or (isinstance(manifest[key], int) and manifest[key] >= 0), key
        assert manifest["packages"], "the versions of the packages the fit ran on"
        parts = {k: _parts(v) for k, v in manifest["parts"].items()}
        names = {p.name for p in r.path.iterdir()}
        assert "tune_predictions.parquet" not in names, "renamed select_predictions.parquet"
        if r.role == "select":
            # Fitted on task_fit, chosen on task_select; with the refit on, it scores nothing else.
            assert parts["fit"] == {"task_fit"}, (r.rel, manifest["parts"])
            assert "task_select" in parts["select"] | parts["scored"], (r.rel, manifest["parts"])
            assert SELECT_PREDICTIONS in names and PREDICTIONS not in names, (r.rel, sorted(names))
            assert r.people(SELECT_PREDICTIONS) == people_of_subset("task_select")
        else:
            # The chosen setting on task_fit and task_select, scoring task_evaluate.
            assert parts["fit"] == {"task_fit", "task_select"}, (r.rel, manifest["parts"])
            assert parts["scored"] == {"task_evaluate"}, (r.rel, manifest["parts"])
            assert PREDICTIONS in names and SELECT_PREDICTIONS not in names, (r.rel, sorted(names))
            assert r.people(PREDICTIONS) == people_of_subset("task_evaluate")


def test_the_record_keeps_its_identity_and_points_at_the_rounds_it_read(single):
    """An experiment is a record under analysis/, never a level; its id hashes no round."""
    record = single.record()
    assert results.IDENTITY_FIELDS == ("spec", "units", "cohort")
    assert results.compute_experiment_id(record) == single.analysis_id
    # Whatever else the record holds -- the rounds it read above all -- moves not the id.
    identity = set(results.IDENTITY_FIELDS) | set(results.OPTIONAL_IDENTITY_FIELDS)
    moved = {k: (v if k in identity else "elsewhere") for k, v in record.items()}
    assert results.compute_experiment_id(moved) == single.analysis_id
    hashed = json.dumps({k: record[k] for k in results.IDENTITY_FIELDS}, default=str)
    text = (single.root / "analysis" / single.analysis_id / "record.json").read_text(encoding="utf-8")
    rounds = fits(single.root)
    assert len(rounds) == 14
    for r in rounds:
        for level in (r.task, r.learner, r.setting, r.path):
            assert level.name not in hashed, f"{level.name} in the identity"
        assert ROUND_DIR.fullmatch(r.path.name)["hash"] not in hashed, f"{r.rel}'s hash in the identity"
        # It points at the round: its path below runs/, or each of the four directories naming it.
        assert r.rel in text or all(part in text for part in r.rel.split("/")), f"{r.rel} not in the record"


# --- what moves a path, and what does not -----------------------------------------------------


def test_rung_names_the_description_and_the_spec_path_move_no_path(tmp_path):
    root = write_root(tmp_path / "root")
    rungs = {"alpha": FIXED, "beta": PRIOR}
    assert _run(root, _spec(tmp_path / "a", rungs=rungs, description="first")) == 0
    before, stamps = _all_dirs(root), _stamps(fits(root))
    assert len(fits(root)) == 4
    # Renamed rungs, another description, another file, the task given by path: the same fits.
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "task.json").write_text(json.dumps(TASK), encoding="utf-8", newline="\n")
    renamed = _spec(tmp_path / "b", rungs={"gamma": FIXED, "delta": PRIOR}, description="second",
                    name="renamed.json")
    raw = json.loads(renamed.read_text(encoding="utf-8"))
    raw["task"] = str(tmp_path / "b" / "task.json")
    renamed.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    assert _run(root, renamed) == 0
    assert _all_dirs(root) == before
    assert len(stamps) == 4 and _stamps(fits(root)) == stamps, "a complete round is skipped, never refitted"
    assert len(list((root / "analysis").iterdir())) == 2, "two records (rung names are in the spec), one tree"


def test_the_splits_name_moves_the_task_node(tmp_path):
    """The frozen split's id hashes its name, so one draw under two names is two task nodes."""
    root = write_root(tmp_path / "root")
    rungs = {"fixed": FIXED, "prior": PRIOR}
    spec = _spec(tmp_path / "specs", rungs=rungs)
    assert _run(root, spec) == 0
    assert _run(root, spec, "--set", f"task.split={SPLIT_TWIN}") == 0
    rounds = fits(root)
    tasks = sorted({r.task for r in rounds})
    assert len(tasks) == 2
    contents = {}
    for task in tasks:
        assert LABELLING in TASK_DIR.fullmatch(task.name)["label"]
        contents[task] = _text(hashed_content(task, "task.json", TASK_DIR))
    assert sorted(SPLIT_TWIN in c for c in contents.values()) == [False, True]
    # Below each task node, the same learners, settings and rounds.
    for task in tasks:
        mine = [r for r in rounds if r.task == task]
        assert len(mine) == 4 and sorted(r.model for r in {r.learner: r for r in mine}.values()) == [
            "dummy_prior", "hgb"]


def test_a_fixed_learners_rounds_read_no_selection_target(tmp_path):
    """A round hashes the target and the selection people only when its fit reads them; a fixed learner's
    does not, so another selection metric reaches the same rounds and fits none of them."""
    root = write_root(tmp_path / "root")
    rungs = {"fixed": FIXED, "prior": PRIOR, "dummy": DUMMY}
    assert _run(root, _spec(tmp_path / "a", rungs=rungs)) == 0
    assert len(fits(root)) == 8 and len(_stamps(fits(root))) == 8
    before, stamps = _all_dirs(root), _stamps(fits(root))
    other = _spec(tmp_path / "b", rungs=rungs, selection={"metric": "auprc", "level": "participant"})
    assert _run(root, other) == 0
    assert _all_dirs(root) == before
    assert _stamps(fits(root)) == stamps


def test_without_a_refit_the_select_round_scores_test_evaluate_too(tmp_path):
    """Refit false (a tuned threshold under single_split): no refit round; the chosen select round
    writes task_evaluate's predictions into that same round, its scored parts listed in the manifest."""
    root = write_root(tmp_path / "root")
    assert _run(root, _spec(tmp_path / "specs", rungs={"fixed": FIXED, "prior": PRIOR},
                            threshold_policy=TUNED)) == 0
    rounds = fits(root)
    assert sorted(r.role for r in rounds) == ["select", "select"]
    for r in rounds:
        parts = {k: _parts(v) for k, v in r.manifest()["parts"].items()}
        assert parts["fit"] == {"task_fit"}
        assert "task_evaluate" in parts["scored"], r.manifest()["parts"]
        assert r.people(SELECT_PREDICTIONS) == people_of_subset("task_select")
        assert r.people(PREDICTIONS) == people_of_subset("task_evaluate")


# --- a no-refit experiment reaching a complete select round scores it in place ----------------

ARRAY = {"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps", "hr_avg"]}


def _held_during_writes(monkeypatch, root: pathlib.Path) -> list[bool]:
    """Whether the round's marker was held at each ``runs.write_predictions`` call."""
    held = []
    real = runs.write_predictions

    def watching(base, run_id, df, **kwargs):
        held.append((pathlib.Path(runs.run_dir(base, run_id)) / run_marker.MARKER).exists())
        return real(base, run_id, df, **kwargs)

    monkeypatch.setattr(runs, "write_predictions", watching)
    return held


@pytest.mark.parametrize("rung", ["table", "array"])
def test_a_no_refit_experiment_reaching_a_round_completed_with_a_refit_scores_it_under_its_marker(
        tmp_path, monkeypatch, rung):
    """The select round is complete (fitted by a refit experiment, holding no evaluate predictions); the
    no-refit experiment fits its model again (same seed) and writes task_evaluate's predictions into it under
    runs.amend_round, for a table and for an array rung; no round is added."""
    body = FIXED if rung == "table" else ARRAY
    if rung == "array":
        pytest.importorskip("torch")
    root = write_root(tmp_path / "root")
    extra = ["--device", "cpu"] if rung == "array" else []
    assert _run(root, _spec(tmp_path / "a", rungs={"one": body}), *extra) == 0
    select = [r for r in fits(root) if r.role == "select"]
    assert len(select) == 1 and PREDICTIONS not in {p.name for p in select[0].path.iterdir()}
    before = _all_dirs(root)
    held = _held_during_writes(monkeypatch, root)
    assert _run(root, _spec(tmp_path / "b", rungs={"one_again": body}, threshold_policy=TUNED), *extra) == 0
    assert _all_dirs(root) == before, "the no-refit experiment reaches the refit experiment's select round"
    (target,) = select
    assert PREDICTIONS in {p.name for p in target.path.iterdir()}
    assert target.people(PREDICTIONS) == people_of_subset("task_evaluate")
    assert "task_evaluate" in _parts(target.manifest()["parts"]["scored"])
    assert held == [True], "written under the round's marker, once"
    assert _markers(root) == []


def test_a_crash_between_the_predictions_and_the_manifest_is_repaired_on_the_next_run(tmp_path):
    """The predictions landed, the manifest's parts["scored"] did not: the next run lists the part under the
    marker and refits nothing."""
    root = write_root(tmp_path / "root")
    assert _run(root, _spec(tmp_path / "a", rungs={"one": FIXED}, threshold_policy=TUNED)) == 0
    (target,) = fits(root)
    manifest = target.manifest()
    manifest["parts"]["scored"] = []
    (target.path / runs.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    stamp = (target.path / PREDICTIONS).stat().st_mtime_ns
    assert _run(root, _spec(tmp_path / "b", rungs={"one_again": FIXED}, threshold_policy=TUNED)) == 0
    assert "task_evaluate" in _parts(target.manifest()["parts"]["scored"])
    assert (target.path / PREDICTIONS).stat().st_mtime_ns == stamp and _markers(root) == []


# --- a round is found by its hash, whatever its outer label -----------------------------------


@pytest.mark.parametrize("first", ["nested_cv", "single_split"])
def test_a_round_reached_under_another_outer_label_is_found_and_reused(tmp_path, first):
    """With subsets that are the parts and task_evaluate = part 2, single_split's round (label o0) is the fit
    of nested_cv's outer round 2 (label o2): whichever runs first writes the directory, the other finds it by
    its <role>-<h16> and fits nothing; the record points at the directory that exists."""
    shifted = {2: "task_evaluate", 0: "task_select", 1: "task_fit"}
    root = write_root(tmp_path / "root", subset_of_part=shifted)
    rungs = {"fixed": FIXED, "prior": PRIOR}
    order = [first, "single_split" if first == "nested_cv" else "nested_cv"]
    specs = {"nested_cv": _spec(tmp_path / "n", "nested_cv", "holdout", rungs=rungs),
             "single_split": _spec(tmp_path / "s", rungs=rungs)}
    assert _run(root, specs[order[0]]) == 0
    before, stamps = _all_dirs(root), _stamps(fits(root))
    assert _run(root, specs[order[1]]) == 0
    second = fits(root)
    # nested_cv writes 2 rungs x 3 outer rounds x 2 roles = 12 rounds; single_split's are among them.
    assert len(second) == 12
    if first == "nested_cv":
        assert _all_dirs(root) == before, "single_split added no round"
    assert {k: v for k, v in _stamps(second).items() if k in stamps} == stamps, "the first run's rounds were kept"
    # The shared rounds carry the label of whichever experiment wrote them first, and that label only.
    shared = [r for r in second if r.role == "refit" and r.people(PREDICTIONS) == people_of_part(2)]
    assert len(shared) == 2 and {r.outer for r in shared} == {2 if first == "nested_cv" else 0}
    for analysis in (root / "analysis").iterdir():
        text = (analysis / "record.json").read_text(encoding="utf-8")
        for r in shared:
            assert r.rel in text, f"{analysis.name} does not point at {r.rel}"


# --- the plan names every round a job's spec determines ---------------------------------------

STOPPING = {"model": "hgb", "params": {"max_iter": 50, "early_stopping": True, "min_samples_leaf": 5},
            "sources": ["calendar"]}


def test_the_plan_names_every_determined_round_and_a_jobs_state_is_its_least_complete_one(tmp_path):
    """m3: an unsearched job's select and refit rounds are named at planning (the refit once its count is
    known: at once for a learner that stops nowhere, after the select round for one that stops early); the
    job's state is the least complete of them, which --rescore reads."""
    from riseup.experiments import pipeline
    from riseup.models import experiment as ex

    root = write_root(tmp_path / "root")
    spec = _spec(tmp_path / "specs", rungs={"fixed": FIXED, "stopping": STOPPING})
    plan = ex.plan_experiment(root, ex.load_experiment(spec))
    by_rung = {row["rung"]: row for _, row in plan.jobs.iterrows()}
    assert by_rung["fixed"]["rounds"]["refit"] is not None and by_rung["fixed"]["state"] == "absent"
    assert by_rung["stopping"]["rounds"]["refit"] is None and by_rung["stopping"]["state"] == "absent"
    assert all(len(row["rounds"]["select"]) == 1 for row in by_rung.values())
    with pytest.raises(pipeline.RescoreRefused):
        pipeline.check_rescore(plan)
    assert _run(root, spec) == 0
    plan = ex.plan_experiment(root, ex.load_experiment(spec))
    by_rung = {row["rung"]: row for _, row in plan.jobs.iterrows()}
    rounds = {r.rel: r for r in fits(root)}
    for name, row in by_rung.items():
        assert row["state"] == "complete" and row["rounds"]["refit"] in rounds, name
        assert rounds[row["rounds"]["refit"]].role == "refit" and rounds[row["rounds"]["select"][0]].role == "select"
    pipeline.check_rescore(plan)
    # The refit of one rung fails: the job is as complete as its least complete round, and a rescore refuses.
    _set_status(rounds[by_rung["stopping"]["rounds"]["refit"]], "failed")
    plan = ex.plan_experiment(root, ex.load_experiment(spec))
    states = dict(zip(plan.jobs["rung"], plan.jobs["state"]))
    assert states == {"fixed": "complete", "stopping": "resumable"}
    with pytest.raises(pipeline.RescoreRefused):
        pipeline.check_rescore(plan)
    assert _run(root, spec, "--rescore") == 1


# --- two protocols, one round -----------------------------------------------------------------


def test_two_protocols_reaching_one_round_share_it(tmp_path):
    """The protocol is in no level. A fixed learner's refit round for outer part k is fitted on every
    part but k under both inners, so the two experiments hold one directory for it, fitted once."""
    root = write_root(tmp_path / "root")
    rungs = {"fixed": FIXED, "prior": PRIOR}
    assert _run(root, _spec(tmp_path / "specs", "nested_cv", "holdout", rungs=rungs, name="holdout.json")) == 0
    first = fits(root)
    refits = {(r.learner, r.outer): r for r in first if r.role == "refit"}
    assert sorted({k for _, k in refits}) == list(range(N_PARTS)) and len(refits) == 2 * N_PARTS
    for r in first:
        manifest = r.manifest()
        assert r.outer is not None and _parts(manifest["outer"]) == {r.outer}, (r.rel, manifest["outer"])
        k = r.outer
        parts = {name: _parts(v) for name, v in manifest["parts"].items()}
        if r.role == "refit":
            assert parts["fit"] == set(range(N_PARTS)) - {k}, (r.rel, manifest["parts"])
            assert parts["scored"] == {k}, (r.rel, manifest["parts"])
            assert r.people(PREDICTIONS) == people_of_part(k)
        else:
            assert r.role == "select"
            select = (k + 1) % N_PARTS
            assert parts["fit"] == set(range(N_PARTS)) - {k, select}, (r.rel, manifest["parts"])
            assert select in parts["select"] | parts["scored"], (r.rel, manifest["parts"])
            assert r.people(SELECT_PREDICTIONS) == people_of_part(select)
    stamps = _stamps(refits.values())

    assert _run(root, _spec(tmp_path / "specs", "nested_cv", "cv", rungs=rungs, name="cv.json")) == 0
    second = fits(root)
    shared = {(r.learner, r.outer): r for r in second if r.role == "refit"}
    assert shared == refits, "the inner cv's refit rounds are the inner holdout's"
    assert _stamps(shared.values()) == stamps, "and the second experiment fitted none of them"
    assert len({r.task for r in second}) == 1 and len({r.learner for r in second}) == 2
    # The inner cv adds its inner rounds: K - 1 per outer part, each fitted on K - 2 parts, chosen on one.
    inner = [r for r in second if r.role == "inner"]
    assert len(inner) == 2 * N_PARTS * (N_PARTS - 1)
    for r in inner:
        k = r.outer
        parts = {name: _parts(v) for name, v in r.manifest()["parts"].items()}
        (chosen_on,) = (parts["select"] | parts["scored"]) - {k}
        assert parts["fit"] == set(range(N_PARTS)) - {k, chosen_on}, (r.rel, r.manifest()["parts"])
        assert r.people(SELECT_PREDICTIONS) == people_of_part(chosen_on)


# --- run states and markers -------------------------------------------------------------------

#: A process that does not exist on this machine: a stale marker's (``tests/models/io/test_runs.py``).
DEAD_PID = 999_999_999


def _marker(pid: int) -> str:
    return json.dumps({"host": socket.gethostname(), "pid": pid, "command": "another runner",
                       "started_utc": "2031-01-01T00:00:00Z", "build_id": None})


def _set_status(r: Round, status: str) -> None:
    manifest = r.manifest()
    manifest["status"] = status
    (r.path / runs.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8", newline="\n")


def _the_fixed_refit(root: pathlib.Path) -> Round:
    """The one refit round of the ``hgb`` learner (an experiment over FIXED and PRIOR under single_split)."""
    targets = [r for r in fits(root) if r.model == "hgb" and r.role == "refit"]
    assert len(targets) == 1, f"expected one hgb refit round in the tree, found {[r.rel for r in targets]}"
    return targets[0]


def _sorted_values(r: Round) -> pd.DataFrame:
    table = pd.read_parquet(r.path / PREDICTIONS)
    key = ["participant_id", "window_start", "window_end", "output"]
    return table[[*key, "value"]].astype({"participant_id": str}).sort_values(key).reset_index(drop=True)


def test_a_round_holds_its_marker_while_it_is_fitted_and_none_after(tmp_path, monkeypatch):
    root = write_root(tmp_path / "root")
    seen = []
    real = table_models.TableModel.fit

    def watching(self, *args, **kwargs):
        markers = _markers(root)
        statuses = [json.loads((m.parent / runs.MANIFEST_NAME).read_text(encoding="utf-8")).get("status")
                    for m in markers if (m.parent / runs.MANIFEST_NAME).exists()]
        seen.append((markers, statuses))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", watching)
    assert _run(root, _spec(tmp_path / "specs", rungs={"fixed": FIXED, "prior": PRIOR})) == 0
    assert seen, "no table model was fitted"
    for markers, statuses in seen:
        assert len(markers) == 1, [m.relative_to(root).as_posix() for m in markers]
        assert ROUND_DIR.fullmatch(markers[0].parent.name), "the marker is the round's"
        assert set(statuses) <= {"running"}, statuses
    held = {markers[0].parent for markers, _ in seen}
    assert held == {r.path for r in fits(root)}, "every round fitted under its own marker"
    assert _markers(root) == [] and not (root / run_marker.MARKER).exists()


def test_a_second_runner_refuses_a_round_a_live_marker_holds(tmp_path):
    root = write_root(tmp_path / "root")
    rungs = {"fixed": FIXED, "prior": PRIOR}
    spec = _spec(tmp_path / "specs", rungs=rungs)
    assert _run(root, spec) == 0
    target = _the_fixed_refit(root)
    # Another live process is fitting it: a marker naming this machine and a live process (this one).
    _set_status(target, "failed")
    marker = _marker(os.getpid())
    (target.path / run_marker.MARKER).write_text(marker, encoding="utf-8", newline="\n")
    assert _run(root, _spec(tmp_path / "again", rungs=_renamed(rungs, "again"))) == 4
    assert (target.path / run_marker.MARKER).read_text(encoding="utf-8") == marker, "the refusing runner leaves the marker"
    assert target.manifest()["status"] == "failed"
    # Once that process is done, the round resumes.
    (target.path / run_marker.MARKER).unlink()
    assert _run(root, _spec(tmp_path / "later", rungs=_renamed(rungs, "later"))) == 0
    assert target.manifest()["status"] == "complete" and _markers(root) == []


@pytest.mark.parametrize("crash", ["killed", "failed", "stopped"])
def test_a_crashed_round_resumes_and_completes_and_the_others_are_skipped(tmp_path, crash):
    """A stale marker over a ``running`` manifest (a process killed mid-fit), or a ``failed`` or ``stopped``
    manifest: the round is refitted on the next run, to the same predictions; complete rounds are skipped."""
    root = write_root(tmp_path / "root")
    rungs = {"fixed": FIXED, "prior": PRIOR}
    assert _run(root, _spec(tmp_path / "specs", rungs=rungs)) == 0
    target = _the_fixed_refit(root)
    expected = _sorted_values(target)
    others = _stamps(r for r in fits(root) if r.path != target.path)
    if crash == "killed":
        _set_status(target, "running")
        (target.path / run_marker.MARKER).write_text(_marker(DEAD_PID), encoding="utf-8", newline="\n")
    else:
        _set_status(target, crash)
    (target.path / PREDICTIONS).unlink()
    assert _run(root, _spec(tmp_path / "again", rungs=_renamed(rungs, "again"))) == 0
    assert target.manifest()["status"] == "complete"
    pd.testing.assert_frame_equal(_sorted_values(target), expected)
    assert _markers(root) == []
    assert _stamps(r for r in fits(root) if r.path != target.path) == others
    assert len(fits(root)) == 4


class Crash(RuntimeError):
    """A failure no runner maps to a refusal: the process dies mid-experiment."""


def test_an_experiment_that_died_mid_way_resumes_at_the_round_it_died_on(tmp_path, monkeypatch):
    root = write_root(tmp_path / "root")
    spec = _spec(tmp_path / "specs", rungs={"fixed": FIXED, "prior": PRIOR})
    calls = {"n": 0}
    real = table_models.TableModel.fit

    def dying(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise Crash("the third fit dies")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", dying)
    try:
        code = _run(root, spec)
    except Crash:
        code = None
    assert code != 0
    monkeypatch.setattr(table_models.TableModel, "fit", real)
    finished = [r for r in fits(root) if (r.path / runs.MANIFEST_NAME).exists()
                and r.manifest()["status"] == "complete"]
    assert 0 < len(finished) < 4, [r.rel for r in finished]
    assert _markers(root) == [], "a failure releases its round's marker"
    stamps = _stamps(finished)
    assert _run(root, spec) == 0
    rounds = fits(root)
    assert len(rounds) == 4 and {r.manifest()["status"] for r in rounds} == {"complete"}
    assert _stamps(finished) == stamps, "the rounds finished before the crash are skipped"


# --- the flat runs, beside the tree ------------------------------------------------------------


def test_pretraining_and_prediction_runs_stay_flat_beside_the_tree(tmp_path):
    root = write_root(tmp_path / "root")
    flat = {}
    for verb in ("pretrain", "predict"):
        spec = runs.RunSpec(verb=verb, model={"key": "dummy"}, seed=1, split_id="0123456789abcdef",
                            cohort=ACRONYM, source={"split": "pretrain_held_out"} if verb == "predict" else {})
        run_id = runs.compute_run_id(spec)
        directory = runs.run_dir(root, run_id)
        runs.write_manifest(directory, runs.finish_manifest(runs.start_manifest(spec=spec, command="t"),
                                                            status="complete"))
        flat[run_id] = directory
    assert _run(root, _spec(tmp_path / "specs", rungs={"prior": PRIOR})) == 0
    assert fits(root), "the experiment's rounds are in the tree"
    listed = runs.list_runs(root)
    for run_id, directory in flat.items():
        assert str(runs.run_dir(root, run_id)) == str(root / "runs" / run_id) == str(directory)
        assert run_id in listed
        assert runs.run_state(runs.run_dir(root, run_id)) == "complete"
        assert runs.read_manifest(runs.run_dir(root, run_id))["status"] == "complete"
