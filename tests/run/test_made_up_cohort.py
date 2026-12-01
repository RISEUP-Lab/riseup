"""A made-up cohort from its participants file to a task, through generic commands only.

A fixture with its own coded column and a
supplied split goes through ``riseup.run.labels``, ``riseup.run.split --from-file`` and a
task, with no E4 or EP name anywhere. The root is the stranger outcome root
(``tests/viz/_fixtures.write_outcome_root``: German column names, three sessions per
person, a per-visit state coded as floats), with its label file removed: the label file
is written by the command, from the coded column ``participants.json`` describes.

A second made-up cohort is **keyed by visit**: a participants file keyed by visit
(the study's visit code and its date) beside a store whose sessions are not its rows,
as a deployment-based store's are, a supplied sessions table (``wearables/sessions.parquet``) mapping each
store session to its visit row, so the label file carries occasions (one visit recorded
as two store sessions is one occasion); a feature store swept by
``riseup.run.windowing``; a split drawn by ``riseup.run.split`` balanced on the
labelling; and an experiment scored at ``level: "occasion"`` with a feature-store rung.

"No E4 or EP name anywhere", stated precisely and tested below:

- the commands run in a subprocess whose import system refuses the E4 and
  EmbracePlus pathways and their runners (:data:`BLOCKED`) and anything under ``scripts``,
  and **records every attempt**, so no study code is on the route, and an attempt a
  ``try: ... except ImportError`` swallowed fails the test all the same; and
- no name of those pathways or their device (:data:`STUDY_NAMES`, an explicit list) appears
  as a token (case-insensitive, bounded by anything but a letter or digit, so ``ep_e4`` holds
  two and a hash holding ``e4`` none) anywhere in the label catalogue, the split's freeze
  record, the experiment record or any fit run's manifest, keys included, nor in the
  commands' console output, stdout and stderr (where warnings and refusals go).
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tests.viz import _fixtures

pytest.importorskip("sklearn")

REPO = pathlib.Path(__file__).resolve().parents[2]
LABELLING = "befund"
SPLIT = "nk_geliefert"

#: The study's own words for its codes, as its participants.json describes them.
LEVELS = {_fixtures.CODE_STABLE: "Stabil", _fixtures.CODE_DEPRESSIVE: "Depressiv",
          _fixtures.CODE_MANIC: "Manisch", _fixtures.CODE_UNKNOWN: "Unbekannt"}

TASK = {
    "task": "trait_supervised", "labelling": LABELLING, "labelling_mode": "session", "level": "session",
    "classes": {"episode": [_fixtures.CODE_DEPRESSIVE, _fixtures.CODE_MANIC], "stabil": [_fixtures.CODE_STABLE]},
    "positive_class": "episode",
    "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 1},
    "split": SPLIT, "representative": "all",
}

#: The pathways' and the device's names, written out: none may appear in what a made-up cohort's route writes or
#: prints. Read when the check runs, so a test may widen it.
STUDY_NAMES = frozenset({"e4", "eplus", "ep", "empatica", "embraceplus"})


#: The modules a made-up cohort must never need: the E4 and EmbracePlus pathways, their runners, any script.
BLOCKED = ("riseup.preprocessing.datasets.e4", "riseup.preprocessing.datasets.eplus", "riseup.run.e4",
           "riseup.run.eplus", "riseup.run.eplus_materialize", "scripts")

#: Run the commands (``[runner, argv]`` pairs of ``riseup.run``) with :data:`BLOCKED` unimportable, in order,
#: each to exit 0, recording every attempt to import a blocked module.
_BLOCKED_RUN = r"""
import importlib, importlib.abc, json, sys

attempts_file, commands = sys.argv[1], json.loads(sys.argv[2])
BLOCKED = tuple(sys.argv[3:])
attempts = []

class _NoStudy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED or name.startswith(tuple(b + "." for b in BLOCKED)):
            attempts.append(name)
            raise ImportError(f"blocked for this test: {name}")
        return None

sys.meta_path.insert(0, _NoStudy())
try:
    for runner, argv in commands:
        code = importlib.import_module(f"riseup.run.{runner}").main(argv)
        assert code == 0, (runner, code)
    assert not [m for m in sys.modules if m.startswith(BLOCKED)]
finally:
    with open(attempts_file, "w") as handle:
        json.dump(attempts, handle)
"""


def _run_blocked(commands: list, tmp_path: pathlib.Path) -> subprocess.CompletedProcess:
    """The commands in a subprocess with the study's modules blocked; no blocked import may even be attempted."""
    attempts = tmp_path / "blocked_imports.json"
    done = subprocess.run([sys.executable, "-c", _BLOCKED_RUN, str(attempts), json.dumps(commands), *BLOCKED],
                          cwd=REPO, capture_output=True, text=True, timeout=900, encoding="utf-8")
    assert done.returncode == 0, done.stderr[-2000:]
    # No study module was even asked for, whether or not something caught the refusal.
    assert json.loads(attempts.read_text(encoding="utf-8")) == []
    return done


def _assert_no_study_name(root: pathlib.Path, done: subprocess.CompletedProcess) -> None:
    """No study name in anything the commands wrote that describes the run, nor in what they printed."""
    written = [root / "labels" / "_CATALOGUE.json", *root.glob("splits/*.frozen.json"),
               *root.glob("analysis/*/record.json"), *root.rglob("runs/**/manifest.json")]
    assert len(written) > 3
    names = STUDY_NAMES
    for path in written:
        borrowed = _tokens_found(path.read_text(encoding="utf-8"), names)
        assert not borrowed, (path.relative_to(root), sorted(borrowed))
    for stream, text in (("stdout", done.stdout), ("stderr", done.stderr)):
        printed = _tokens_found(text, names)
        assert not printed, (stream, sorted(printed))


def _made_up_root(directory: pathlib.Path) -> pathlib.Path:
    """The stranger outcome root, its label file removed and its coded column described."""
    root = _fixtures.write_outcome_root(directory)
    shutil.rmtree(root / "labels")
    participants = pd.read_parquet(root / "participants.parquet")
    sidecar = {column: {"Description": f"Spalte {column}"} for column in participants.columns}
    sidecar[_fixtures.CODE_COLUMN] = {"Description": "Befund je Besuch", "Levels": LEVELS}
    (root / "participants.json").write_text(json.dumps(sidecar), encoding="utf-8", newline="\n")
    return root


def _supplied_split(root: pathlib.Path, directory: pathlib.Path) -> pathlib.Path:
    """The study's own assignment, as a spreadsheet: everyone held out from pre-training, three folds by their order."""
    people = sorted(pd.read_parquet(root / "participants.parquet")["participant_id"].unique())
    path = directory / "zuteilung.csv"
    pd.DataFrame({"participant_id": people, "pretrain_set": "pretrain_held_out",
                  "task_fold": [i % 3 for i in range(len(people))]}).to_csv(path, index=False, lineterminator="\n")
    return path


def _experiment(directory: pathlib.Path) -> pathlib.Path:
    spec = {"task": TASK, "protocol": "nested_cv", "inner": "holdout", "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
            "rungs": {"dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
                      "demographics": {"model": "hgb", "params": {"max_iter": 10, "early_stopping": False},
                                       "sources": ["demographics[age=alter_jahre,sex=geschlecht]"]}},
            "selection": {"metric": "auroc", "level": "participant"},
            "metrics": {"report": ["auroc"], "threshold_policy": None},
            "bootstrap": {"n": 10, "seed": 0}, "seed": 0}
    path = directory / "experiment.json"
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    return path



def _tokens_found(text: str, words: set[str]) -> set[str]:
    """The words that appear in ``text`` as tokens, case-insensitive, bounded by anything but a letter or digit."""
    lowered = text.lower()
    return {w for w in words if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", lowered)}


def test_a_made_up_cohort_reaches_its_results_through_generic_commands_only(tmp_path):
    root = _made_up_root(tmp_path / "root")
    supplied, spec = _supplied_split(root, tmp_path), _experiment(tmp_path)
    done = _run_blocked([
        ["labels", ["--data-root", str(root), "--labelling", LABELLING, "--column", _fixtures.CODE_COLUMN,
                    "--mode", "session"]],
        ["split", ["--data-root", str(root), "--name", SPLIT, "--from-file", str(supplied)]],
        ["experiment", ["--data-root", str(root), "--experiment", str(spec)]],
    ], tmp_path)

    # The label file: the coded column's values as text, a missing assessment no row, placed by session_id.
    rows = pd.read_parquet(root / "labels" / f"{LABELLING}.parquet")
    assert set(rows["label_state"]) == set(LEVELS)
    catalogue = json.loads((root / "labels" / "_CATALOGUE.json").read_text(encoding="utf-8"))
    assert catalogue["files"][f"{LABELLING}.parquet"]["state_descriptions"] == LEVELS
    # The split: the study's assignment, as supplied.
    frozen = json.loads((root / "splits" / f"{SPLIT}.frozen.json").read_text(encoding="utf-8"))
    assert frozen["provenance"]["strategy"] == "supplied"
    split = pd.read_parquet(root / "splits" / f"{SPLIT}.parquet")
    assert set(split["pretrain_set"]) == {"pretrain_held_out"} and set(split["task_fold"].astype(int)) == {0, 1, 2}
    _assert_no_study_name(root, done)


#: The visit-keyed cohort's labelling, split, feature store and visit timestamps.
VISIT_LABELLING = "befund_je_besuch"
VISIT_SPLIT = "nk_gezogen"
FEATURE_STORE = "E60_L1_S1_hr_avg"
VISIT_TASK = {
    "task": "trait_supervised", "labelling": VISIT_LABELLING, "labelling_mode": "session", "level": "occasion",
    "classes": {"episode": [_fixtures.CODE_DEPRESSIVE, _fixtures.CODE_MANIC], "stabil": [_fixtures.CODE_STABLE]},
    "positive_class": "episode",
    "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0},
    "split": VISIT_SPLIT, "representative": "all",
}


def _made_up_root_by_visit(directory: pathlib.Path) -> pathlib.Path:
    """The stranger outcome root as a study keyed by visit, with a sessions table.

    The store's sessions (``ses-01`` .. ``ses-03``) stand for deployments cut from the data. The participants
    file holds one row per **visit**: ``session_id`` is the study's visit code (``B1`` .. ``B3``) and
    ``timestamp`` the visit's start, so the file's rows are not the store's sessions. The sessions table,
    supplied as a user who brings a store may supply it, maps each store session to its visit row:
    :data:`_fixtures.SPANNING_VISIT_ID`'s second visit spans two store sessions, one occasion.
    """
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import canonical

    root = _made_up_root(directory)
    per_session = pd.read_parquet(root / "participants.parquet")
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60,
                                               progress=False)["coverage"]
    started = coverage.groupby(["participant_id", "session_id"], observed=True)["first_epoch"].min().rename(
        "timestamp").reset_index()
    sessions = per_session[["participant_id", "session_id", _fixtures.VISIT_COLUMN]].merge(
        started, on=["participant_id", "session_id"], validate="one_to_one")
    visit_start = sessions.groupby(["participant_id", _fixtures.VISIT_COLUMN])["timestamp"].transform("min")
    sessions = sessions.assign(timestamp=visit_start + np.timedelta64(10, "h"))
    by_visit = (per_session.merge(sessions, on=["participant_id", "session_id", _fixtures.VISIT_COLUMN])
                .drop_duplicates(["participant_id", _fixtures.VISIT_COLUMN])
                .drop(columns="session_id").rename(columns={_fixtures.VISIT_COLUMN: "session_id"}))
    by_visit = by_visit.astype({"participant_id": schema.ID_DTYPE, "session_id": schema.ID_DTYPE})
    by_visit.to_parquet(root / "participants.parquet", index=False)
    mapping = pd.DataFrame({
        "participant_id": sessions["participant_id"].to_numpy(),
        "session_id": sessions["session_id"].to_numpy(),
        "participants_session_id": sessions[_fixtures.VISIT_COLUMN].to_numpy(),
        "participants_timestamp": sessions["timestamp"].to_numpy(),
    }).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapping}, root)
    return root


def _visit_experiment(directory: pathlib.Path) -> pathlib.Path:
    spec = {"task": VISIT_TASK, "protocol": "nested_cv", "inner": "holdout", "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
            "rungs": {"dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
                      "merkmale": {"model": "hgb", "params": {"max_iter": 10, "early_stopping": False},
                                   "sources": [f"features:{FEATURE_STORE}[descriptive]"]}},
            "selection": {"metric": "auroc", "level": "person"},
            "metrics": {"report": ["auroc"], "threshold_policy": None},
            "bootstrap": {"n": 10, "seed": 0}, "seed": 0}
    path = directory / "experiment_besuch.json"
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    return path


def test_a_made_up_cohort_keyed_by_visit_reaches_its_results_through_generic_commands_only(tmp_path):
    """A sessions table, occasions, a swept feature store and a drawn split, through generic commands only."""
    root = _made_up_root_by_visit(tmp_path / "root")
    spec = _visit_experiment(tmp_path)
    done = _run_blocked([
        ["labels", ["--data-root", str(root), "--labelling", VISIT_LABELLING, "--column", _fixtures.CODE_COLUMN,
                    "--mode", "session"]],
        ["windowing", ["--data-root", str(root), "--epoch-length-s", "60", "--signal-column", "hr_avg",
                       "--window-length", "1", "--window-step-size", "1", "--max-gap-days", "0",
                       "--descriptive-gate", "observed", "--hourly-wear-rule", "flag",
                       "--max-signal-value", "none", "--cosinor-transform", "raw"]],
        ["split", ["--data-root", str(root), "--name", VISIT_SPLIT, "--n-folds", "3",
                   "--stratify-labelling", VISIT_LABELLING]],
        ["experiment", ["--data-root", str(root), "--experiment", str(spec)]],
    ], tmp_path)

    # The label file was placed through the sessions table: occasions, one visit over two sessions one occasion.
    catalogue = json.loads((root / "labels" / "_CATALOGUE.json").read_text(encoding="utf-8"))
    assert catalogue["files"][f"{VISIT_LABELLING}.parquet"]["built_from"]["placed_by"] == "sessions_table"
    rows = pd.read_parquet(root / "labels" / f"{VISIT_LABELLING}.parquet")
    spanning = rows[rows["participant_id"] == _fixtures.SPANNING_VISIT_ID]
    assert spanning.groupby("occasion_id")["session_id"].nunique().max() == 2
    # The feature store the rung read, every unit's features found, and the task scored per occasion.
    assert (root / "features" / FEATURE_STORE).is_dir()
    (record,) = [json.loads(path.read_text(encoding="utf-8")) for path in root.glob("analysis/*/record.json")]
    assert record["units"]["task_spec"]["level"] == "occasion"
    assert {row["n_missing"] for row in record["missing_inputs"]} == {0}
    (results,) = [pd.read_parquet(path) for path in root.glob("analysis/*/results.parquet")]
    assert results.loc[(results["rung"] == "merkmale") & (results["metric"] == "auroc"), "value"].notna().any()
    _assert_no_study_name(root, done)
