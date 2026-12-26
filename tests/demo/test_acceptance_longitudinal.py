"""The longitudinal demo root goes through the route a user takes, at its default size, and the planted effects are
found.

On the default root (seed 0, 120 people, 168 days; ``conftest.py``, shared with the planted-effect test), written
by the demo writer, each step by its own runner, as the dashboard launches them: ``check_tables`` passes with no
warning; the two feature stores are swept; label files and two splits are made; the root offers classification,
regression and clustering; and three experiments, composed by the functions the Study design and Models tabs call,
find what was planted, each model above its floor by a stated margin and each floor at chance (the specification's
expectations for the default seed). Measured at this commit: ``logreg`` AUROC 0.747 against ``dummy_prior``'s
0.500; ``ridge`` R² 0.329 against ``dummy_mean``'s -0.004; ``kmeans`` ARI against the subtype 0.687 against
``dummy_cluster``'s 0.016.
"""

from __future__ import annotations

import re

import pytest

from riseup.demo import cohort
from tests.demo import _effects

pytest.importorskip("sklearn")

#: Each model's least result and its least margin over its floor (``logreg`` AUROC, ``ridge`` R², ``kmeans`` ARI).
EXPECTED: dict[str, tuple[float, float]] = {"classification": (0.60, 0.10), "regression": (0.10, 0.10),
                                            "clustering": (0.55, 0.30)}


def test_check_tables_passes_with_no_warning(default_root):
    result = _effects.runner("check_tables", "--data-root", str(default_root))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "passes" in result.stdout
    assert not re.search(r"\[(fail|warn)", result.stdout, flags=re.IGNORECASE), result.stdout


def test_the_users_files_go_to_a_copy_and_the_written_root_keeps_only_the_writers(default_root, prepared_root):
    """So a test reading the written root sees what the demo writer wrote, whichever test ran first."""
    made = {"features", "labels", "splits"}
    assert prepared_root != default_root and made <= {p.name for p in prepared_root.iterdir()}
    assert not made & {p.name for p in default_root.iterdir()}


def test_the_feature_stores_label_files_and_splits_are_made(prepared_root):
    for store in _effects.STORES:
        assert (prepared_root / "features" / store.split(":", 1)[1] / "_COMPLETE").is_file(), store
    for name in ("group", cohort.SUBTYPE_COLUMN, "mood_state", "symptom_score"):
        assert (prepared_root / "labels" / f"{name}.parquet").is_file(), name
    for name in (_effects.FOLDS, _effects.HOLDOUT):
        assert (prepared_root / "splits" / f"{name}.parquet").is_file(), name


def test_the_root_offers_the_three_analyses(prepared_root):
    from riseup.experiments import compose

    offered = compose.analyses_for(prepared_root)
    supported = offered[offered["supported"].astype(bool)]
    by_analysis = {name: set(rows["labelling"].dropna()) for name, rows in supported.groupby("analysis")}
    assert {"group", cohort.SUBTYPE_COLUMN, "mood_state"} <= by_analysis["classification"]
    assert "symptom_score" in by_analysis["regression"]
    assert cohort.SUBTYPE_COLUMN in by_analysis["clustering"]


def test_classification_finds_the_group_and_its_floor_is_at_chance(prepared_root):
    results = _effects.experiment(prepared_root, "classification")
    least, margin = EXPECTED["classification"]
    assert results["dummy"] == pytest.approx(0.5, abs=0.02)
    assert results["logreg"] >= least and results["logreg"] >= results["dummy"] + margin, results


def test_regression_finds_the_score_and_its_floor_is_at_chance(prepared_root):
    results = _effects.experiment(prepared_root, "regression")
    least, margin = EXPECTED["regression"]
    assert results["dummy"] <= 0.02
    assert results["ridge"] > least and results["ridge"] >= results["dummy"] + margin, results


def test_clustering_finds_the_subtype_and_its_floor_is_at_chance(prepared_root):
    """The platform's own kmeans, k = 2, per person, read against the hidden subtype."""
    results = _effects.experiment(prepared_root, "clustering")
    least, margin = EXPECTED["clustering"]
    assert abs(results["dummy"]) <= 0.05
    assert results["kmeans"] >= least and results["kmeans"] >= results["dummy"] + margin, results
