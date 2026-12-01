"""A small root with a signal a model can learn, and readers of the kept models it gets.

Every invented person is ``unwell`` (one in three) or ``well`` in both of two
21-day recording sessions, weeks apart; ``unwell`` people walk less
(``tests/models/_episodic._epochs``: their steps at 0.45 of the others'), so a feature
store swept over ``steps`` (:func:`build_features`) gives a table rung a strong signal,
and ``steps`` gives an array rung the same. The split puts everyone in ``pretrain_held_out``, in
:data:`N_PARTS` parts dealt within each class (every part holds both classes, one in
three ``unwell``), with the default task sets (part 0 evaluates, 1 selects, 2 fits).

``seed`` draws the start dates and the step counts, so two roots drawn with two seeds
share every configuration and differ in their signals: the second root a kept model is
applied to. The people's ids are the same on both
(``kp000``...); ``acronym`` names another cohort.

Everything is invented: ids ``kp000``..., dates in 2031, no real participant. The run
tree is laid out as::

    <root>/runs/task-<labelling>-<h16>/learner-<model>-<h16>/
        kept/<analysis_id>.json               the pointer
        setting-<h16>/round-[o<k>-]<role>-<h16>/
            manifest.json  kept.json  model/  checkpoints/ ...
    <root>/runs/apply-<h16>/                  an application
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import provenance, schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic

ACRONYM = "kept_fixture"
LABELLING = "mood"
SPLIT = "kept_v1"
POSITIVE = "unwell"
N_PARTS = 3
N_PEOPLE = 36
SESSION_DAYS = 21

#: The default task sets over three parts.
SUBSET_OF_PART = {0: "task_evaluate", 1: "task_select", 2: "task_fit"}

#: The feature store :func:`build_features` sweeps: hourly steps, one-week windows, one-week steps.
STORE = "E3600_L7_S7_steps"
#: A table rung's source: the store's descriptive family (its circadian families need longer windows).
FEATURES = f"features:{STORE}[descriptive]"

#: One class per person, at level participant: one scoring key per person.
TASK = {
    "task": "trait_supervised",
    "labelling": LABELLING,
    "level": "participant",
    "classes": {"unwell": ["unwell"], "well": ["well"]},
    "positive_class": POSITIVE,
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": SPLIT,
    "representative": "all",
}

#: Fixed learners: nothing searched, no early stopping.
HGB = {"max_iter": 15, "early_stopping": False, "min_samples_leaf": 5}
#: A boosting setting that stops early on its round's selection data.
HGB_STOPPING = {"max_iter": 60, "early_stopping": True, "n_iter_no_change": 3, "min_samples_leaf": 5}
#: A small network, cheap on this root.
MLP = {"max_epochs": 2, "batch_size": 16}

H16 = "[0-9a-f]{16}"
TASK_DIR = re.compile(rf"task-(?P<label>.+)-(?P<hash>{H16})")
LEARNER_DIR = re.compile(rf"learner-(?P<label>.+)-(?P<hash>{H16})")
SETTING_DIR = re.compile(rf"setting-(?P<hash>{H16})")
ROUND_DIR = re.compile(rf"round-(?:o(?P<outer>\d+)-)?(?P<role>select|inner|refit|final)-(?P<hash>{H16})")
APPLY_DIR = re.compile(rf"apply-{H16}")

#: Where a kept model's record of purpose and its weights live in a round.
KEPT_JSON = "kept.json"
MODEL_DIR = "model"
KEPT_DIRNAME = "kept"
CHECKPOINTS = "checkpoints"


def _is_unwell(i: int) -> bool:
    return i % 3 == 0


def part_of(i: int) -> int:
    """Person ``i``'s part: dealt within their class, so every part holds both classes in the same proportion."""
    rank = sum(1 for j in range(i) if _is_unwell(j) == _is_unwell(i))
    return rank % N_PARTS


def people(n_people: int = N_PEOPLE) -> list[str]:
    return [f"kp{i:03d}" for i in range(n_people)]


def classes_of(n_people: int = N_PEOPLE, *, all_well: bool = False) -> dict[str, str]:
    """Each person's class, as :func:`write_root` writes it."""
    return {pid: ("well" if all_well or not _is_unwell(i) else POSITIVE) for i, pid in enumerate(people(n_people))}


def write_root(directory: pathlib.Path, *, seed: int = 0, n_people: int = N_PEOPLE, acronym: str = ACRONYM,
               labels: bool = True, all_well: bool = False, split: bool = True, nights: bool = False,
               description: dict | None = None, device: str | None = None) -> pathlib.Path:
    """Write the root (module docstring) and return it.

    ``labels=False`` writes no label file (a root a model is applied to for its predictions
    only); ``all_well`` writes every person ``well`` (a root lacking the positive class);
    ``split=False`` writes no split; ``nights=True`` writes an ``intervals`` table too
    (``_episodic.night_rows``, from its own generator); ``description`` adds fields to
    ``dataset_description.json`` (another ``DeploymentRegime``, ``UnusableColumns``);
    ``device`` writes a ``daily`` table too (:func:`daily_rows`), every row's ``source``
    naming that device model (``provenance.compose_source``).
    """
    from riseup.preprocessing.outcomes import split_files

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Kept-models fixture", "Acronym": acronym, "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic", **(description or {})}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    night_rng = np.random.default_rng(seed + 1000)
    epochs, label_rows, participants, intervals, daily = [], [], [], [], []
    for i, pid in enumerate(people(n_people)):
        # The signal follows the person's true class; ``all_well`` relabels without changing it.
        signal_state = POSITIVE if _is_unwell(i) else "well"
        state = "well" if all_well else signal_state
        first = pd.Timestamp("2031-01-06") + pd.Timedelta(int(rng.integers(0, 120)), "D")
        second = first + pd.Timedelta(SESSION_DAYS + int(rng.integers(20, 50)), "D")
        sessions = [("ses-1", first, signal_state, SESSION_DAYS), ("ses-2", second, signal_state, SESSION_DAYS)]
        epochs.append(_episodic._epochs(pid, sessions, rng))
        if nights:
            intervals.append(_episodic.night_rows(pid, sessions, night_rng, source=acronym))
        if device is not None:
            daily.append(daily_rows(pid, sessions, source=provenance.compose_source(acronym, device)))
        for _, start, _, days in sessions:
            label_rows.append({"participant_id": pid, "label_start": start,
                               "label_end": start + pd.Timedelta(days - 1, "D"), "label_state": state})
        participants.append({"participant_id": pid, "age": float(30 + i % 25), "sex": "F" if i % 2 else "M"})
    tables = {"epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)}
    if nights:
        tables["intervals"] = pd.concat(intervals, ignore_index=True)
    if device is not None:
        tables["daily"] = pd.concat(daily, ignore_index=True)
    canonical.write_canonical_tables(tables, directory)
    if labels:
        (directory / "labels").mkdir()
        pd.DataFrame(label_rows).astype({"participant_id": "string", "label_state": "string",
                                         "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"}).to_parquet(
            directory / "labels" / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(participants).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    if split:
        ids = people(n_people)
        parts = [part_of(i) for i in range(n_people)]
        frame = pd.DataFrame({
            "participant_id": pd.array(ids, dtype="string"),
            "status": pd.array(["included"] * n_people, dtype="string"),
            "pretrain_set": pd.array(["pretrain_held_out"] * n_people, dtype="string"),
            "task_fold": pd.array(parts, dtype="Int64"),
            "task_set": pd.array([SUBSET_OF_PART[p] for p in parts], dtype="string"),
            "n_valid_days": pd.array([2 * SESSION_DAYS] * n_people, dtype="Int64"),
        })
        split_files.freeze_split(directory, SPLIT, frame, provenance={})
    return directory


def daily_rows(pid: str, sessions: list[tuple], *, source: str) -> pd.DataFrame:
    """Conformant ``daily`` rows, one per recorded day of ``sessions``, every one worn and valid."""
    frames = []
    for session_id, start, _, days in sessions:
        frames.append(pd.DataFrame({
            "participant_id": pid, "session_id": session_id, "date": pd.date_range(start, periods=days, freq="D"),
            "steps_total": np.nan, "wear_minutes": 1380.0, "resting_hr": np.nan, "n_valid_hours": 24,
            "is_valid_day": True, "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16, "source": source}))
    return pd.concat(frames, ignore_index=True)[schema.DAILY_COLUMNS].astype(schema.DAILY_DTYPES)


def build_features(root: pathlib.Path, *, max_signal_value: int = 15000, overwrite: bool = False) -> str:
    """Sweep :data:`STORE` over the whole root with ``python -m riseup.run.windowing``; return its name.

    ``max_signal_value`` is one of the store's ``CONFIG_KEYS``: another value is another
    configuration under the same name, which a kept model reading this store must refuse.
    ``overwrite`` sweeps it again from scratch (``--overwrite``).
    """
    from riseup.run import windowing

    code = windowing.main([
        "--data-root", str(root), "--epoch-length-s", "3600", "--signal-column", "steps",
        "--window-length", "7", "--window-step-size", "7", "--max-gap-days", "1",
        "--descriptive-gate", "observed", "--hourly-wear-rule", "flag_or_signal",
        "--max-signal-value", str(max_signal_value), "--cosinor-transform", "log1p",
        *(["--overwrite"] if overwrite else []),
    ])
    assert code in (0, None), f"the windowing sweep failed on {root} (exit {code})"
    return STORE


# --- experiment specs -----------------------------------------------------------------------------


def spec(directory: pathlib.Path, protocol: str = "single_split", inner: str | None = None, *, rungs: dict,
         task: dict | None = None, name: str = "experiment.json", metrics: tuple[str, ...] = ("auroc", "brier"),
         threshold_policy: t.Any = None, **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK` (``_episodic.experiment_spec``), written into ``directory``."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if inner is not None:
        fields["inner"] = inner
    return _episodic.experiment_spec(directory, rungs=rungs, protocol=protocol, task=dict(task or TASK),
                                     metrics=metrics, threshold_policy=threshold_policy, name=name, **fields)


def apply_spec(directory: pathlib.Path, *, kept: t.Mapping[str, str], task: dict | None = None,
               name: str = "apply.json", metrics: tuple[str, ...] = ("auroc", "brier"),
               threshold_policy: t.Any = None) -> pathlib.Path:
    """An ``apply`` experiment spec: each rung ``{"kept": <reference>}`` and nothing else; no
    ``selection``, ``inner`` or ``refit`` (``apply`` chooses and fits nothing)."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    body = {
        "task": dict(task or TASK), "protocol": "apply", "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {name_: {"kept": str(reference)} for name_, reference in kept.items()},
        "metrics": {"report": list(metrics), "threshold_policy": threshold_policy},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0,
    }
    path = directory / name
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def set_build(root: pathlib.Path, build_id: str | None) -> None:
    """Record ``build_id`` as the root's complete canonical build, as a rebuild would (``None``: no record)."""
    from riseup.preprocessing.io import canonical

    path = canonical.build_record_path(root)
    if build_id is None:
        path.unlink(missing_ok=True)
        return
    path.write_text(json.dumps({"build_id": build_id, "started_utc": "2031-06-01T00:00:00+00:00",
                                "finished_utc": "2031-06-01T00:01:00+00:00", "complete": True,
                                "command": "rebuild"}), encoding="utf-8", newline="\n")


def unpin_weights(root: pathlib.Path, kept: "Round") -> None:
    """Make a kept round look kept before its weights' checksum was recorded: no ``model/written.json``, and no
    ``weights_sha256`` in its ``kept.json`` or in any pointer naming it. Its checksum is then unknown, so loading
    it checks nothing but the trust list (``artifacts.load_model``)."""
    (kept.model_dir / "written.json").unlink(missing_ok=True)
    path = kept.path / KEPT_JSON
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("weights_sha256", None)
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    for pointer in (root / "runs").glob(f"task-*/learner-*/{KEPT_DIRNAME}/ex-*.json"):
        body = json.loads(pointer.read_text(encoding="utf-8"))
        named = [e for e in body["rungs"].values() if e["round"] == kept.rel]
        for entry in named:
            entry.pop("weights_sha256", None)
        if named:
            pointer.write_text(json.dumps(body), encoding="utf-8", newline="\n")


def run_experiment(root: pathlib.Path, spec_path: pathlib.Path, *extra: t.Any) -> int:
    """``python -m riseup.run.experiment --data-root <root> --experiment <spec> ...``; its exit code."""
    from riseup.run import experiment as runner

    try:
        return runner.main(["--data-root", str(root), "--experiment", str(spec_path), *[str(e) for e in extra]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def run_apply(*argv: t.Any) -> int:
    """``python -m riseup.run.apply ...``; its exit code."""
    from riseup.run import apply as runner

    try:
        code = runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


def analysis_ids(root: pathlib.Path) -> set[str]:
    base = pathlib.Path(root) / "analysis"
    return {p.name for p in base.iterdir() if (p / "record.json").is_file()} if base.is_dir() else set()


def record(root: pathlib.Path, analysis_id: str) -> dict:
    return json.loads((pathlib.Path(root) / "analysis" / analysis_id / "record.json").read_text(encoding="utf-8"))


# --- the run tree -----------------------------------------------------------------------------------


def _children(directory: pathlib.Path, pattern: re.Pattern) -> list[pathlib.Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_dir() and pattern.fullmatch(p.name))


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
    def runs(self) -> pathlib.Path:
        return self.path.parent.parent.parent.parent

    @property
    def role(self) -> str:
        return ROUND_DIR.fullmatch(self.path.name)["role"]

    @property
    def outer(self) -> int | None:
        outer = ROUND_DIR.fullmatch(self.path.name)["outer"]
        return None if outer is None else int(outer)

    @property
    def setting_hash(self) -> str:
        return SETTING_DIR.fullmatch(self.setting.name)["hash"]

    @property
    def rel(self) -> str:
        """The round's path relative to ``runs/``."""
        return self.path.relative_to(self.runs).as_posix()

    @property
    def model_dir(self) -> pathlib.Path:
        return self.path / MODEL_DIR

    def holds_model(self) -> bool:
        """Whether the round keeps weights: a ``model/`` directory holding at least one file."""
        return self.model_dir.is_dir() and any(p.is_file() for p in self.model_dir.rglob("*"))

    def kept(self) -> dict | None:
        path = self.path / KEPT_JSON
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def manifest(self) -> dict:
        return json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))

    def model_of(self, keys: t.Iterable[str]) -> str:
        return learner_model(self.learner, keys)


def learner_model(learner: pathlib.Path, keys: t.Iterable[str]) -> str:
    """Which of ``keys`` (registered model keys) a ``learner-<model>-<h16>`` directory names.

    The longest key the label holds wins (``dummy_prior`` over ``dummy``)."""
    label = LEARNER_DIR.fullmatch(learner.name)["label"].replace("-", "_")
    found = sorted((k for k in keys if k in label), key=len, reverse=True)
    assert found, f"learner {learner.name!r} names none of {sorted(keys)}"
    return found[0]


def tree(root: pathlib.Path) -> list[Round]:
    """Every round under ``<root>/runs/``, walked down the four levels."""
    found = []
    base = pathlib.Path(root) / "runs"
    for task in _children(base, TASK_DIR):
        for learner in _children(task, LEARNER_DIR):
            for setting in _children(learner, SETTING_DIR):
                found += [Round(path) for path in _children(setting, ROUND_DIR)]
    return found


def learners(root: pathlib.Path) -> list[pathlib.Path]:
    base = pathlib.Path(root) / "runs"
    return [learner for task in _children(base, TASK_DIR) for learner in _children(task, LEARNER_DIR)]


def pointers(root: pathlib.Path, analysis_id: str) -> dict[pathlib.Path, dict]:
    """Every learner's pointer for one experiment, ``learner-*/kept/<analysis_id>.json``."""
    out = {}
    for learner in learners(root):
        path = learner / KEPT_DIRNAME / f"{analysis_id}.json"
        if path.is_file():
            out[path] = json.loads(path.read_text(encoding="utf-8"))
    return out


def kept_by_rung(root: pathlib.Path, analysis_id: str) -> dict[str, dict]:
    """Rung -> its pointer entry (``{"round", "kept_id"}``), over every learner's pointer."""
    out: dict[str, dict] = {}
    for body in pointers(root, analysis_id).values():
        for rung, entry in body["rungs"].items():
            assert rung not in out, f"rung {rung!r} is pointed at by two learners"
            out[rung] = entry
    return out


def kept_round(root: pathlib.Path, analysis_id: str, rung: str) -> Round:
    """The round holding ``rung``'s kept model, through its pointer."""
    pointed = kept_by_rung(root, analysis_id)
    assert rung in pointed, f"no kept pointer names rung {rung!r} of {analysis_id}: {sorted(pointed)}"
    return Round(pathlib.Path(root) / "runs" / pointed[rung]["round"])


def holding(root: pathlib.Path) -> list[Round]:
    """Every round that keeps weights."""
    return [r for r in tree(root) if r.holds_model()]


def applications(root: pathlib.Path) -> list[pathlib.Path]:
    """Every ``<root>/runs/apply-<h16>/`` directory."""
    base = pathlib.Path(root) / "runs"
    return sorted(p for p in base.iterdir() if p.is_dir() and APPLY_DIR.fullmatch(p.name)) if base.is_dir() else []


def json_documents(directory: pathlib.Path) -> t.Iterator[tuple[pathlib.Path, t.Any]]:
    """Every JSON file under ``directory``, parsed."""
    for path in sorted(pathlib.Path(directory).rglob("*.json")):
        try:
            yield path, json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue


def values_under(value: t.Any, key_pattern: str) -> list[t.Any]:
    """Every value held under a key matching ``key_pattern`` (a regex), anywhere in ``value``."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if re.search(key_pattern, str(k)):
                found.append(v)
            found += values_under(v, key_pattern)
    elif isinstance(value, list):
        for v in value:
            found += values_under(v, key_pattern)
    return found


def metric_target(round_path: pathlib.Path) -> float:
    """A select or inner round's target value on its selection data (``metrics.json``).

    With one experiment over a round, ``metrics.json`` holds one scoring configuration;
    either form (``{"entries": [...]}`` or a single payload) is read."""
    doc = json.loads((pathlib.Path(round_path) / "metrics.json").read_text(encoding="utf-8"))
    entries = doc["entries"] if isinstance(doc, dict) and "entries" in doc else [doc]
    values = {float(e["target"]["value"]) for e in entries if e.get("status", "ok") == "ok"}
    assert len(values) == 1, f"{round_path} holds {len(values)} target values: {values}"
    return values.pop()


def searches(learner: pathlib.Path) -> list[dict]:
    """A learner's search records, ``searches/search-<h16>.json``."""
    directory = pathlib.Path(learner) / "searches"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("search-*.json"))] if directory.is_dir() else []


#: File names and suffixes a pickle hides behind: never in ``model/``. ``torch.save``'s ``.pt`` is a pickle too.
PICKLE_SUFFIXES = (".pkl", ".pickle", ".joblib", ".pt", ".pth", ".dill", ".cloudpickle")


def pickles_in(directory: pathlib.Path) -> list[str]:
    """What under ``directory`` is, or holds, a pickle: by name, by a zip member's name, or by its first bytes."""
    import zipfile

    found = []
    for path in sorted(pathlib.Path(directory).rglob("*")):
        if not path.is_file():
            continue
        name = path.name.lower()
        if name.endswith(PICKLE_SUFFIXES) or "joblib" in name or "pickle" in name:
            found.append(f"{path.name} (by its name)")
            continue
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                members = [m for m in archive.namelist() if m.lower().endswith((".pkl", ".pickle")) or
                           "joblib" in m.lower()]
            if members:
                found.append(f"{path.name} (holds {members})")
            continue
        head = path.read_bytes()[:2]
        pickled = len(head) == 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5)
        if path.suffix not in (".safetensors", ".json") and pickled:
            found.append(f"{path.name} (a pickle's first bytes)")
    return found
