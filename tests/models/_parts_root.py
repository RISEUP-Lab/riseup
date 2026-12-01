"""A small root in *K* equal parts with task sets.

Every invented person is ``unwell`` (one in three) or ``well`` in both of two
recording sessions of 7 to 39 days, months apart; the split deals the people to
the parts within their class, so every part holds both classes in the same
proportion (a positive share of 1/3, so a ``train_prevalence`` threshold is not
0.5), and its task sets are the default mapping over the parts (part 0
evaluates, part 1 selects, the rest fit). ``unwell`` people walk less (``_episodic._epochs``), so
a table or array rung finds the signal. Task level ``participant``: one scoring
key per person, so a count of scoring keys is a count of people.

Everything is invented: ids ``pa000``..., dates in 2031. Written through the
package's own store writer; the split as the split tests write one (the helper
``_episodic`` imports).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from tests.models import _episodic

LABELLING = "mood"
SPLIT = "parts_v1"
POSITIVE = "unwell"
CLASSES = ("unwell", "well")

#: One class per person, so every level and a permutation control can run.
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

#: The selection block every spec here carries (``_episodic.experiment_spec``'s).
SELECTION = {"metric": "auroc", "level": "participant"}

#: A fixed boosting setting: no early stopping, so nothing to choose.
HGB_FIXED = {"max_iter": 15, "early_stopping": False, "min_samples_leaf": 5}

#: A boosting setting that stops early on the round's selection part (its own validation loss).
HGB_STOPPING = {"max_iter": 40, "early_stopping": True, "n_iter_no_change": 3, "min_samples_leaf": 5}


def write_parts_root(directory: pathlib.Path, *, n_parts: int = 3, n_people: int = 36, seed: int = 0
                     ) -> pathlib.Path:
    """Write the root (module docstring) and return it."""
    from riseup.models.data import split_files

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True)
    (directory / "dataset_description.json").write_text(json.dumps({
        "Name": "Parts fixture", "Acronym": "parts_fixture", "RISEUPVersion": "0.1.0",
        "TabularFileFormat": "parquet", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    rng = np.random.default_rng(seed)
    epochs, labels, people = [], [], []
    for i in range(n_people):
        pid = f"pa{i:03d}"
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
    # Dealt within each class, so every part holds every class, in the same proportion.
    rank = {i: sum(1 for j in range(i) if (j % 3 == 0) == (i % 3 == 0)) for i in range(len(ids))}
    split = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * len(ids), dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * len(ids), dtype="string"),
        "task_fold": pd.array([rank[i] % n_parts for i in range(len(ids))], dtype="Int64"),
        "n_valid_days": pd.array([40] * len(ids), dtype="Int64"),
    })
    _episodic.write_split(directory, split, name=SPLIT)
    split_files.add_subsets(directory, SPLIT)
    return directory


def spec(directory: pathlib.Path, protocol: str, inner: str | None = None, *, rungs: dict,
         metrics: tuple[str, ...] = ("auroc", "brier"), threshold_policy=None, name: str = "experiment.json",
         **fields) -> pathlib.Path:
    """An experiment spec over :data:`TASK`, written into ``directory``; ``fields`` override."""
    if inner is not None:
        fields["inner"] = inner
    return _episodic.experiment_spec(directory, rungs=rungs, protocol=protocol, task=dict(TASK), metrics=metrics,
                                     threshold_policy=threshold_policy, name=name, **fields)


# --- reading the run tree -----------------------------------------------------------------

#: ``round-[o<k>-]<role>-<h16>``.
ROUND_NAME = r"^round-(?:o(?P<outer>\d+)-)?(?P<role>select|inner|refit|final)-[0-9a-f]{16}$"


def round_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    """Every round directory under ``<root>/runs/task-*/learner-*/setting-*/``."""
    return sorted(p for p in (pathlib.Path(root) / "runs").glob("task-*/learner-*/setting-*/round-*") if p.is_dir())


def role_of(round_dir: pathlib.Path) -> tuple[str, int | None]:
    """A round directory's role and outer round, read from its name."""
    import re

    match = re.match(ROUND_NAME, pathlib.Path(round_dir).name)
    assert match, f"{round_dir.name} is not a round directory's name (round-[o<k>-]<role>-<h16>)"
    outer = match.group("outer")
    return match.group("role"), None if outer is None else int(outer)


def model_of(round_dir: pathlib.Path, keys) -> str:
    """Which of ``keys`` (registered model keys) a round's learner is, from its ``learner-<model>-<h16>`` name."""
    learner = pathlib.Path(round_dir).parents[1].name
    flat = learner.replace("_", "").replace("-", "").lower()
    found = [k for k in keys if k.replace("_", "").lower() in flat]
    assert len(found) == 1, (learner, list(keys))
    return found[0]


def same_dir(a, b) -> bool:
    return pathlib.Path(str(a)).resolve() == pathlib.Path(str(b)).resolve()
