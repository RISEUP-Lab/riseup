"""The episodic demo root goes through the route a user takes, at its default size, and the planted effects are found.

On the default root (seed 0, 80 people; ``conftest.py``, shared with the planted-effect test), written by the demo
writer, each step by its own runner, as the dashboard launches them: ``check_tables`` passes with no warning; the
three one-day feature sets are swept; label files and a split balanced on ``mood_state`` and ``group`` are made; the
root offers classification, regression and clustering; and four experiments, composed by the functions the Study
design and Models tabs call, find what was planted, each model above its floor by a stated margin and each floor at
chance. The within-person effects hold on the same root.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from riseup.demo import cohort, episodic
from tests.demo import _effects

pytest.importorskip("sklearn")

#: Each model's least result and its least margin over its floor (``logreg`` AUROC on ``group`` and on
#: ``mood_state``, ``ridge`` R², ``kmeans`` ARI).
EXPECTED: dict[str, tuple[float, float]] = {"classification": (0.60, 0.10), "mood": (0.65, 0.15),
                                            "regression": (0.08, 0.08), "clustering": (0.45, 0.30)}


def test_check_tables_passes_with_no_warning(episodic_root):
    result = _effects.runner("check_tables", "--data-root", str(episodic_root))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "passes" in result.stdout
    assert not re.search(r"\[(fail|warn)", result.stdout, flags=re.IGNORECASE), result.stdout


def test_the_users_files_go_to_a_copy_and_the_written_root_keeps_only_the_writers(episodic_root,
                                                                                    episodic_prepared_root):
    """So a test reading the written root sees what the demo writer wrote, whichever test ran first."""
    made = {"features", "labels", "splits"}
    assert episodic_prepared_root != episodic_root and made <= {p.name for p in episodic_prepared_root.iterdir()}
    assert not made & {p.name for p in episodic_root.iterdir()}


def test_the_feature_sets_label_files_and_split_are_made(episodic_prepared_root, episodic_demo):
    for signal in episodic.FEATURE_SIGNALS:
        store = episodic_prepared_root / "features" / f"E60_L1_S1_{signal}"
        assert (store / "_COMPLETE").is_file(), signal
    for name in (*_effects.EPISODIC_STATE_LABELS, "symptom_score"):
        assert (episodic_prepared_root / "labels" / f"{name}.parquet").is_file(), name
    assert (episodic_prepared_root / "splits" / f"{_effects.FOLDS}.parquet").is_file()


def test_every_fold_holds_a_visit_in_an_episode(episodic_prepared_root, episodic_demo):
    """Balanced on ``mood_state`` as well as ``group``, every outer fold holds people with a visit in an episode, so
    ``nested_cv`` can score the per-visit classification in every round."""
    folds = pd.read_parquet(episodic_prepared_root / "splits" / f"{_effects.FOLDS}.parquet")
    participants = episodic_demo.participants
    in_episode = set(participants.loc[participants["mood_state"] == "episode", "participant_id"].astype(str))
    held = folds[folds["task_fold"].notna()]
    assert held["task_fold"].nunique() == 5
    for fold, rows in held.groupby("task_fold"):
        assert set(rows["participant_id"].astype(str)) & in_episode, fold


def test_the_root_offers_the_three_analyses(episodic_prepared_root):
    from riseup.experiments import compose

    offered = compose.analyses_for(episodic_prepared_root)
    supported = offered[offered["supported"].astype(bool)]
    by_analysis = {name: set(rows["labelling"].dropna()) for name, rows in supported.groupby("analysis")}
    assert {"group", cohort.SUBTYPE_COLUMN, "mood_state"} <= by_analysis["classification"]
    assert "symptom_score" in by_analysis["regression"]
    assert cohort.SUBTYPE_COLUMN in by_analysis["clustering"]


@pytest.mark.parametrize("kind, model", [("classification", "logreg"), ("mood", "logreg"), ("regression", "ridge")])
def test_each_supervised_model_finds_what_was_planted_and_its_floor_is_at_chance(episodic_prepared_root, kind, model):
    results = _effects.experiment(episodic_prepared_root, kind, compose_specs=_effects.episodic_specs_for)
    least, margin = EXPECTED[kind]
    if kind == "regression":
        assert results["dummy"] <= 0.02
    else:
        assert results["dummy"] == pytest.approx(0.5, abs=0.02)
    assert results[model] >= least and results[model] >= results["dummy"] + margin, results


def test_clustering_finds_the_subtype_not_the_group_and_its_floor_is_at_chance(episodic_prepared_root):
    """``kmeans``, k = 2, per person, on the movement set alone, read against the hidden subtype."""
    results = _effects.experiment(episodic_prepared_root, "clustering", compose_specs=_effects.episodic_specs_for,
                                  groupings=True)
    least, margin = EXPECTED["clustering"]
    assert abs(results["dummy"]) <= 0.06
    assert results["kmeans"] >= least and results["kmeans"] >= results["dummy"] + margin, results
    assert abs(results["model_vs_group"]) <= 0.10, results


def test_the_within_person_effects_hold_on_the_same_root(episodic_prepared_root):
    found = _effects.episodic_effects(episodic_prepared_root, seed=0)
    for name in ("W1", "W2", "W3"):
        low, high = _effects.EPISODIC_ACCEPT[name]
        assert low <= found[name] <= high, (name, found[name])
