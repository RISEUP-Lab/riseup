"""An invented root for the search tests, and readers of the search records.

**The root** (:func:`write_root`): 30 invented people ``ss000``..., each ``unwell``
(one in three) or ``well`` in both of two recording sessions of 7 to 39 days,
months apart, in 2031; fewer steps while ``unwell`` (``_episodic._epochs``), so an
array rung finds the signal (a table rung reading ``calendar`` mostly does not,
which keeps its trials' scores apart). The split deals each class round-robin over
three parts, so the parts are **unequal**: part 0 holds 4 ``unwell`` and 7 ``well``,
part 1 3 and 7, part 2 3 and 6, and every round of a protocol is chosen on a
different count of people per class (what the dry run's 2.9 counts are checked
against). Its task sets are the default mapping over the parts (part 0
evaluates, part 1 selects, part 2 fits). Task level ``participant``: one scoring
key per person. The root declares no disclosure floor, so every count printed for
it is exact.

**The records**: a search is recorded at
``runs/task-*/learner-*/searches/search-<h16>.json``, one file per search and outer
round; :func:`search_records` reads them as JSON, without the package's reader, so
a test reads what is on disk.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd

from riseup.models.data import split_files
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic
from tests.preprocessing.outcomes.test_split_files import write_split

LABELLING = "mood"
SPLIT = "search_v1"
POSITIVE = "unwell"
N_PARTS = 3

#: One class per person, task level participant.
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

#: The selection block every spec here carries, unless a test gives another.
SELECTION = {"metric": "auroc", "level": "participant"}

#: A fixed boosting setting: no early stopping, so its fit reads no selection data.
HGB = {"max_iter": 10, "early_stopping": False, "min_samples_leaf": 3}

#: A small supervised array network: early stopping on the select part (its patience counts epochs).
MLP = {"max_epochs": 4, "patience": 1, "batch_size": 16}

#: 16 lowercase hexadecimal characters: a hash as the tree writes it (BLAKE2b with digest_size=8).
H16 = re.compile(r"^[0-9a-f]{16}$")


def write_root(directory: pathlib.Path, *, n_people: int = 30, n_parts: int = N_PARTS, seed: int = 0
               ) -> pathlib.Path:
    """Write the root (module docstring) and return it. The same arguments write the same root."""
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Search fixture", "Acronym": "search_fixture", "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people = [], [], []
    for i in range(n_people):
        pid = f"ss{i:03d}"
        state = POSITIVE if i % 3 == 0 else "well"
        first = pd.Timestamp("2031-01-05") + pd.Timedelta(int(rng.integers(0, 300)), "D")
        days_1, days_2 = (int(d) for d in rng.integers(7, 40, size=2))
        second = first + pd.Timedelta(days_1 + int(rng.integers(20, 60)), "D")
        sessions = [("ses-1", first, state, days_1), ("ses-2", second, state, days_2)]
        epochs.append(_episodic._epochs(pid, sessions, rng))
        for _, start, session_state, days in sessions:
            labels.append({"participant_id": pid, "label_start": start,
                           "label_end": start + pd.Timedelta(days - 1, "D"), "label_state": session_state})
        people.append({"participant_id": pid, "age": float(30 + i % 25), "sex": "F" if i % 2 else "M"})
    canonical.write_canonical_tables({"epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)},
                                     directory)
    (directory / "labels").mkdir()
    pd.DataFrame(labels).astype({"participant_id": "string", "label_state": "string",
                                 "label_start": "datetime64[ns]", "label_end": "datetime64[ns]"}).to_parquet(
        directory / "labels" / f"{LABELLING}.parquet", index=False)
    pd.DataFrame(people).astype({"participant_id": "string", "sex": "string"}).to_parquet(
        directory / "participants.parquet", index=False)
    ids = [p["participant_id"] for p in people]
    # Each class dealt round-robin over the parts, in its own order: unequal parts (module docstring).
    rank = {i: sum(1 for j in range(i) if (j % 3 == 0) == (i % 3 == 0)) for i in range(n_people)}
    split = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * n_people, dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * n_people, dtype="string"),
        "task_fold": pd.array([rank[i] % n_parts for i in range(n_people)], dtype="Int64"),
        "n_valid_days": pd.array([40] * n_people, dtype="Int64"),
    })
    write_split(directory, split, name=SPLIT)
    split_files.add_subsets(directory, SPLIT)
    return directory


def spec(directory: pathlib.Path, protocol: str, inner: str | None = None, *, rungs: dict,
         metrics: tuple[str, ...] = ("auroc", "brier"), threshold_policy=None, name: str = "experiment.json",
         task: dict | None = None, **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK` (or ``task``), written into ``directory``; ``fields`` override."""
    if inner is not None:
        fields["inner"] = inner
    fields.setdefault("selection", dict(SELECTION))
    return _episodic.experiment_spec(pathlib.Path(directory), rungs=rungs, protocol=protocol,
                                     task=dict(TASK if task is None else task), metrics=metrics,
                                     threshold_policy=threshold_policy, name=name, **fields)


def record_paths(root: pathlib.Path, model: str | None = None) -> list[pathlib.Path]:
    """Every search record under the root's run tree; ``model`` keeps those of learners whose directory names it."""
    found = sorted((pathlib.Path(root) / "runs").glob("task-*/learner-*/searches/search-*.json"))
    if model is not None:
        found = [p for p in found if model.replace("_", "") in p.parents[1].name.replace("_", "")]
    return found


def search_records(root: pathlib.Path, model: str | None = None) -> list[dict]:
    """The search records as JSON (:func:`record_paths`), sorted by outer round (``"final"`` last)."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in record_paths(root, model)]
    return sorted(records, key=lambda r: (isinstance(r.get("outer_round"), str), str(r.get("outer_round"))))


def comparable(record: dict) -> dict:
    """A record without what a clock decides (each visit's ``seconds``): what two runs of one search share."""
    out = dict(record)
    out["visits"] = [{k: v for k, v in visit.items() if k != "seconds"} for visit in record["visits"]]
    return out


def refit_predictions(root: pathlib.Path, model: str) -> pd.DataFrame:
    """The predictions of every refit round of ``model``'s learners, keyed and sorted, without their ids."""
    learners = [p for p in sorted((pathlib.Path(root) / "runs").glob("task-*/learner-*"))
                if model.replace("_", "") in p.name.replace("_", "")]
    files = [f for learner in learners for f in sorted(learner.glob("setting-*/round-*refit-*/predictions.parquet"))]
    assert files, f"no refit round of {model} holds predictions under {root}/runs"
    frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    keep = [c for c in frame.columns if c != "run_id"]
    return frame[keep].sort_values(["participant_id", "window_start", "output"]).reset_index(drop=True)


def analysis_records(root: pathlib.Path) -> list[pathlib.Path]:
    """The experiment records written under ``<root>/analysis/``."""
    folder = pathlib.Path(root) / "analysis"
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.exists() else []
