"""The stranger outcome root, end to end.

A cohort deliberately unlike AoU (``tests/viz/_fixtures.write_outcome_root``: German column names,
no accelerometer, one-minute epochs, three recording sessions per person, a per-visit state coded
as floats) asks its question through the public runners only:

1. ``riseup.run.split`` draws and freezes a split with everyone in ``pretrain_held_out`` (``--pretrain-held-out-fraction 1``),
   folds stratified on the label file;
2. ``riseup.run.experiment`` runs, dry and real, a binary and a multiclass task at
   ``level: "session"`` with ``representative: "all"``, a dummy rung and a table rung reading the
   cohort's own per-visit demographics columns, under ``nested_cv`` with either inner; and the binary task
   at ``level: "occasion"`` (each visit once: one visit spans two sessions).

Nothing is written by hand: no label file, no freeze record, no participants file derived for the
task, no ``representative`` column. Everything is invented; no real participant, id or date.

**"Nothing generic needed an AoU value"**, stated precisely and tested below:

- the run succeeds with every module under ``riseup.preprocessing.datasets.aou`` made unimportable
  (a subprocess whose import system refuses them), so no AoU adapter code, constant or default is
  on the path from a stranger's root to its results; and
- no value of AoU's task and experiment specs
  (their labelling stems, split names, state and class names,
  representative column and values, demographics columns, covariate sets), nor AoU's identifiers
  ``aou``, ``person_id``, ``year_of_birth`` and ``sex_at_birth``, appears as a value in the
  experiment record or any fit run's manifest. Values the preset fills in (``trait_supervised``,
  ``whole_unit_in_one_state``) are generic and excluded.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

from riseup.preprocessing import labeling
from riseup.preprocessing.outcomes import labels, split_files
from tests._requires import require_path
from tests.viz import _fixtures

pytest.importorskip("sklearn")

REPO = pathlib.Path(__file__).resolve().parents[3]
SPLIT = "nk_v1"
DEMOGRAPHICS = "demographics[age=alter_jahre,sex=geschlecht]"
UNIT = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 1}

BINARY = {
    "task": "trait_supervised", "labelling": _fixtures.OUTCOME_LABELLING, "labelling_mode": "session",
    "level": "session",
    "classes": {"episode": [_fixtures.CODE_DEPRESSIVE, _fixtures.CODE_MANIC], "stabil": [_fixtures.CODE_STABLE]},
    "positive_class": "episode", "unit": UNIT, "split": SPLIT, "representative": "all",
}
MULTICLASS = {
    **{k: v for k, v in BINARY.items() if k != "positive_class"},
    "classes": {"depressiv": [_fixtures.CODE_DEPRESSIVE], "manisch": [_fixtures.CODE_MANIC],
                "stabil": [_fixtures.CODE_STABLE]},
}
#: (task, the metrics reported, the selection metric). AUPRC and Brier are binary metrics; the
#: multiclass task reports a prevalence-dependent one (log loss) to show "all" carries it.
TASKS = {
    "binary": (BINARY, ("auroc", "auprc", "brier"), "auroc"),
    "multiclass": (MULTICLASS, ("auroc_ovr_macro", "log_loss"), "auroc_ovr_macro"),
}


def _rungs() -> dict:
    return {"dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
            "demographics": {"model": "hgb", "params": {"max_iter": 10, "early_stopping": False},
                             "sources": [DEMOGRAPHICS]}}


def _experiment(directory: pathlib.Path, kind: str, inner: str = "holdout") -> pathlib.Path:
    """The experiment under ``nested_cv`` with ``inner``."""
    task, metrics, selection = TASKS[kind]
    spec = {"task": task, "protocol": "nested_cv", "inner": inner, "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
            "rungs": _rungs(), "selection": {"metric": selection, "level": "participant"},
            "metrics": {"report": list(metrics), "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    path = directory / f"{kind}__{inner}.json"
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    return path


def _split_args(root: pathlib.Path) -> list[str]:
    return ["--data-root", str(root), "--name", SPLIT, "--n-folds", "3", "--seed", "20261014",
            "--pretrain-held-out-fraction", "1", "--pretrain-select-fraction", "0", "--stratify-labelling", _fixtures.OUTCOME_LABELLING]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The outcome root, its split drawn and frozen by ``riseup.run.split``."""
    from riseup.run import split

    root = _fixtures.write_outcome_root(tmp_path_factory.mktemp("stranger") / "root")
    assert split.main(_split_args(root)) == 0
    return root


# --- the root holds what a stranger's study holds --------------------------------------------------


def test_the_outcome_layer_is_a_session_mode_file_with_the_awkward_shapes(root):
    labelling = labels.read_labelling(root, _fixtures.OUTCOME_LABELLING)
    assert labelling.mode == "session"
    rows = labelling.rows
    # Codes as text, never "2.0"; the unknown code is kept in the file and held by no class below.
    assert set(rows["label_state"]) == {"1", "2", "3", "9"}
    assert _fixtures.CODE_UNKNOWN not in {s for c in BINARY["classes"].values() for s in c}
    # A missing assessment is no row.
    codes = _fixtures.outcome_codes(30)
    assert len(rows) == codes[_fixtures.CODE_COLUMN].notna().sum() < len(codes)
    # People change state between visits.
    assert (rows.groupby("participant_id")["label_state"].nunique() > 1).any()
    # One visit spans two sessions: two rows, one state, one occasion (the visit code).
    spanning = codes[(codes["participant_id"] == _fixtures.SPANNING_VISIT_ID)
                     & (codes[_fixtures.VISIT_COLUMN] == "B2")]
    assert list(spanning["session_id"]) == ["ses-02", "ses-03"]
    both = rows.merge(spanning[["participant_id", "session_id"]])
    assert both["label_state"].nunique() == 1 and list(both["occasion_id"]) == ["B2", "B2"]
    assert tuple(rows.columns) == labeling.LABEL_FILE_OCCASION_COLUMNS
    # The participants file is per visit, keyed by session, in the cohort's own words.
    participants = pd.read_parquet(root / "participants.parquet")
    assert {"session_id", "alter_jahre", "geschlecht"} <= set(participants.columns)
    assert not ({"year_of_birth", "sex_at_birth", "age", "sex"} & set(participants.columns))


def test_the_split_runner_froze_everyone_in_test_with_every_class_in_every_fold(root):
    frozen = split_files.read_frozen_split(root, SPLIT)
    assert frozen.folds_frozen and set(frozen.frame["pretrain_set"]) == {"pretrain_held_out"}
    assert frozen.record["provenance"]["stratified_on"]["labelling"] == _fixtures.OUTCOME_LABELLING
    states = labels.read_labelling(root, _fixtures.OUTCOME_LABELLING).rows.merge(
        frozen.frame[["participant_id", "task_fold"]])
    for fold, held in states.groupby("task_fold")["label_state"]:
        assert {"1", "2", "3"} <= set(held), fold
    # An identical re-run writes nothing and succeeds.
    from riseup.run import split

    before = sorted(p.name for p in (root / "splits").iterdir())
    assert split.main(_split_args(root)) == 0
    assert sorted(p.name for p in (root / "splits").iterdir()) == before


# --- end to end: binary and multiclass, nested_cv with inner holdout and inner cv ---------------------


@pytest.mark.parametrize("inner", ["holdout", "cv"])
@pytest.mark.parametrize("kind", sorted(TASKS))
def test_the_experiment_runs_end_to_end_at_session_level(root, tmp_path, kind, inner):
    from riseup.run import experiment as runner

    path = _experiment(tmp_path, kind, inner)
    before = set((root / "analysis").glob("*")) if (root / "analysis").exists() else set()
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
    assert (set((root / "analysis").glob("*")) if (root / "analysis").exists() else set()) == before
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    (record_dir,) = set((root / "analysis").glob("*")) - before
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    assert record["units"]["task_spec"]["level"] == "session"
    assert record["units"]["task_spec"]["representative"] == "all"
    results = pd.read_parquet(record_dir / "results.parquet")
    _, metrics, _ = TASKS[kind]
    headline = results[(results["stratum"] == "all") & (results["fold"] == "all")]
    for rung in ("dummy@seed0", "demographics"):
        assert set(metrics) <= set(headline.loc[headline["rung"] == rung, "metric"]), rung
    # "all": no representative stratum, and the prevalence-dependent metrics sit in "all" only.
    assert "representative" not in set(results["stratum"])
    if kind == "binary":
        for metric in ("auprc", "brier"):
            assert set(results.loc[results["metric"] == metric, "stratum"]) == {"all"}
        # People who change state are counted on both sides; nothing is subtracted.
        auroc = headline[headline["metric"] == "auroc"]
        assert (auroc["n_positive"] + auroc["n_negative"] > auroc["n_participants"]).all()


def test_the_binary_task_at_occasion_level_scores_each_visit_once(root, tmp_path, monkeypatch):
    """The visit held as two sessions is one scored row per rung at level occasion, two at session."""
    from riseup.experiments import pipeline
    from riseup.run import experiment as runner

    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen.setdefault("rows", []).append(outcome.rows)
        return real(plan, outcome, **kw)

    monkeypatch.setattr(pipeline, "score_and_record", keep)
    path = _experiment(tmp_path, "binary")
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["bootstrap"]["n"] = 21  # not the session-level experiment another test recorded on this root
    for level in ("occasion", "session"):
        spec["task"]["level"] = level
        path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
        assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
        assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    at_occasion, at_session = seen["rows"]
    assert at_occasion["occasion_id"].notna().all() and at_occasion["session_id"].isna().all()
    for rows, n in ((at_occasion, 1), (at_session, 2)):
        visit = rows[(rows["participant_id"] == _fixtures.SPANNING_VISIT_ID) & (rows["occasion_id"] == "B2")]
        assert not visit.empty and visit.groupby("rung").size().eq(n).all(), n
    # Every other visit is one session: the levels differ by that one row per rung.
    assert len(at_session) - len(at_occasion) == at_session["rung"].nunique()


def test_the_same_question_at_participant_level_is_refused_before_fitting(root, tmp_path, capsys):
    from riseup.run import experiment as runner

    path = _experiment(tmp_path, "binary")
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["task"]["level"] = "participant"
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert '"level": "session"' in err and '"level": "occasion"' in err


# --- nothing generic needed an AoU value ------------------------------------------------------------


#: Run the split and one experiment with the AoU adapter package unimportable.
_BLOCKED_RUN = r"""
import importlib.abc, sys

class _NoAoU(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "riseup.preprocessing.datasets.aou" or name.startswith("riseup.preprocessing.datasets.aou."):
            raise ImportError(f"blocked for this test: {name}")
        return None

sys.meta_path.insert(0, _NoAoU())
from riseup.run import experiment, split

root, spec, *split_args = sys.argv[1:]
assert split.main(split_args) == 0
assert experiment.main(["--data-root", root, "--experiment", spec]) == 0
assert not [m for m in sys.modules if m.startswith("riseup.preprocessing.datasets.aou")]
"""


#: AoU's task and experiment specs, where present (the public package has none).
AOU_TASKS = REPO / "notebooks/aou/tasks"
AOU_EXPERIMENTS = REPO / "notebooks/aou/experiments"


def _aou_values() -> set[str]:
    """Every value AoU's task and experiment specs hold that a generic module could have borrowed."""
    found = {"aou", "person_id", "year_of_birth", "sex_at_birth"}
    tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(AOU_TASKS.glob("*.json"))]
    experiments = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(AOU_EXPERIMENTS.glob("*.json"))]
    assert tasks and experiments
    for task in tasks:
        found |= {task["labelling"], task["split"], *task["classes"]}
        found |= {state for states in task["classes"].values() for state in states}
        representative = task.get("representative")
        if isinstance(representative, dict):
            found |= {representative["column"], *representative["values"]}
    for experiment in experiments:
        for rung in experiment["rungs"].values():
            for source in rung.get("sources", []):
                # "kind:name[...]": the name (a covariate set, a feature store), and a column a
                # "role=column" pair names.
                head, _, options = source.partition("[")
                found.add(head.split(":", 1)[-1])
                found |= {pair.split("=", 1)[1] for pair in options.rstrip("]").split(",") if "=" in pair}
    return found - {"demographics", "calendar"}


def _string_values(node) -> set[str]:
    if isinstance(node, dict):
        return set().union(*(_string_values(v) for v in node.values())) if node else set()
    if isinstance(node, list):
        return set().union(*(_string_values(v) for v in node)) if node else set()
    return {node} if isinstance(node, str) else set()


def test_nothing_generic_needed_an_aou_value(tmp_path):
    root = _fixtures.write_outcome_root(tmp_path / "root")
    spec = _experiment(tmp_path, "binary")
    done = subprocess.run([sys.executable, "-c", _BLOCKED_RUN, str(root), str(spec), *_split_args(root)],
                          cwd=REPO, capture_output=True, text=True, timeout=600, encoding="utf-8")
    assert done.returncode == 0, done.stderr[-2000:]
    written = [*root.glob("analysis/*/record.json"), *root.rglob("runs/**/manifest.json")]
    assert len(written) > 1
    # The label file's columns are the generic contract's, nothing more.
    rows = pd.read_parquet(root / "labels" / f"{_fixtures.OUTCOME_LABELLING}.parquet")
    assert tuple(rows.columns) == labeling.LABEL_FILE_OCCASION_COLUMNS
    # And no value of AoU's own specs is written, checked where those specs are present.
    require_path(AOU_TASKS, AOU_EXPERIMENTS, what="All of Us's private task and experiment specs")
    aou = _aou_values()
    for path in written:
        borrowed = _string_values(json.loads(path.read_text(encoding="utf-8"))) & aou
        assert not borrowed, (path.relative_to(root), sorted(borrowed))
