"""A recorded clustering read after the fact.

The Results tab reads a finished clustering against any label file, refitting nothing. These
functions are the numbers it shows, each the computation the experiment record makes:

- ``cluster_sizes``: each rung's keys and people per cluster and fold, exact, unassigned keys counted;
- ``grouping_readings``: per rung and fold the overlap, and AMI and ARI with their intervals, **equal to the
  rows ``evaluate`` writes for a grouping an experiment names**;
- ``contingency_table``: a cluster per row, a state per column, mixed and unlabelled last, exact;
- ``representative_flag``: the one reading of a task's ``representative`` for ``overlap``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import clustering
from riseup.models import schema


def _scored(assignment: dict[str, int | None], target: dict[str, str], *, rung: str = "km", fold: int = 0,
            representative: dict[str, bool] | None = None) -> pd.DataFrame:
    """Clustering scored rows at level participant: one key per person, its assignment and two cluster scores
    (a key the rung did not assign has missing values)."""
    rows = []
    for pid, cluster in assignment.items():
        for output, kind, value in (("assignment", "assignment", np.nan if cluster is None else float(cluster)),
                                    ("cluster_0", "score", np.nan if cluster is None else float(cluster == 0)),
                                    ("cluster_1", "score", np.nan if cluster is None else float(cluster == 1))):
            rows.append({"rung": rung, "analysis": "unmatched", "fold": fold, "participant_id": pid,
                         "session_id": pd.NA, "occasion_id": pd.NA, "window_start": pd.Timestamp("2031-01-01"),
                         "window_end": pd.Timestamp("2031-02-01"), "set_id": pd.NA, "role": pd.NA,
                         "representative": True if representative is None else representative[pid],
                         "label_state": target[pid], "target": target[pid], "output": output, "output_kind": kind,
                         "value": value})
    return pd.DataFrame(rows).astype(schema.scored_row_dtypes("classes"))[schema.scored_row_columns("classes")]


def _states(states: dict[str, list[str | None]]) -> pd.DataFrame:
    rows = [(pid, s) for pid, unit_states in states.items() for s in unit_states]
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "state": pd.array([r[1] for r in rows], dtype="string")})


def _two_rungs_two_folds(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two rungs over two folds of 30 people each, their clusters partly following a made-up grouping."""
    rng = np.random.default_rng(seed)
    parts, grouping = [], {}
    for fold in (0, 1):
        ids = [f"f{fold}p{i:02d}" for i in range(30)]
        truth = {p: ("x" if i % 3 else "y") for i, p in enumerate(ids)}
        grouping.update({p: [s] for p, s in truth.items()})
        target = {p: ("case" if i % 2 else "control") for i, p in enumerate(ids)}
        for rung, noise in (("km", 0.1), ("gmm", 0.4)):
            assigned = {p: (int(truth[p] == "x") if rng.random() > noise else int(truth[p] != "x")) for p in ids}
            parts.append(_scored(assigned, target, rung=rung, fold=fold))
    return pd.concat(parts, ignore_index=True), _states(grouping)


def test_cluster_sizes_counts_keys_and_people_per_rung_fold_and_cluster_exactly():
    ids = [f"p{i}" for i in range(7)]
    target = {p: "a" for p in ids}
    rows = pd.concat([
        _scored({"p0": 0, "p1": 0, "p2": 1, "p3": 1, "p4": 1, "p5": None, "p6": 0}, target, rung="km"),
        _scored({p: 0 for p in ids}, target, rung="dummy"),
        _scored({"p0": 1, "p1": 1}, target, rung="km", fold=1),
    ], ignore_index=True)
    sizes = clustering.cluster_sizes(rows, level="participant")
    assert list(sizes.columns) == clustering.CLUSTER_SIZE_COLUMNS
    got = {(r.rung, r.fold, None if pd.isna(r.cluster) else int(r.cluster)): (r.n_keys, r.n_participants)
           for r in sizes.itertuples(index=False)}
    assert got == {("km", 0, 0): (3, 3), ("km", 0, 1): (3, 3), ("km", 0, None): (1, 1), ("km", 1, 1): (2, 2),
                   ("dummy", 0, 0): (7, 7)}
    # The rows' rung order is kept; a fold a rung has no rows in gives it no row.
    assert list(dict.fromkeys(sizes["rung"])) == ["km", "dummy"]


def test_grouping_readings_equal_what_evaluate_records_for_a_named_grouping():
    rows, states = _two_rungs_two_folds()
    recorded, _ = clustering.evaluate(
        rows, target_kind="classes", level="participant", representative="all", positive_class="case",
        metrics=[], bootstrap_n=40, seed=5, alpha=0.05, aggregation="key_value", analysis_id=None,
        task_set=None, marks=None, groupings={"made_up": states})
    recorded = recorded.loc[recorded["stratum"] == clustering.grouping_stratum("made_up")]
    reading = clustering.grouping_readings(rows, states, labelling="made_up", level="participant",
                                           representative="all", target_kind="classes", bootstrap_n=40, seed=5)
    assert list(reading.scores.columns) == clustering.GROUPING_SCORE_COLUMNS
    assert len(reading.scores) == len(recorded) == 2 * 2 * 3  # two rungs, two metrics, two folds and their mean
    mine = reading.scores.set_index(["rung", "fold", "metric"]).sort_index()
    theirs = recorded.set_index(["rung", "fold", "metric"]).sort_index()
    for column in ("value", "ci_low", "ci_high", "n_participants"):
        np.testing.assert_allclose(mine[column].to_numpy(dtype=float), theirs[column].to_numpy(dtype=float),
                                   rtol=0, atol=1e-12)
    # One overlap per rung and fold, its table exact, its draws behind the per-fold interval.
    assert set(reading.overlaps) == {(r, f) for r in ("km", "gmm") for f in (0, 1)}
    overlap = reading.overlaps[("km", 0)]
    assert sum(cell["n"] for cell in overlap.contingency) == 30 and overlap.n_read == 30
    assert "ami" in overlap.draws


def test_grouping_readings_without_a_representative_sample_give_tables_and_no_scores():
    rows, states = _two_rungs_two_folds()
    reading = clustering.grouping_readings(rows, states, labelling="made_up", level="participant",
                                           representative=None, target_kind="classes", bootstrap_n=10)
    assert reading.scores.empty and list(reading.scores.columns) == clustering.GROUPING_SCORE_COLUMNS
    overlap = reading.overlaps[("gmm", 1)]
    assert overlap.ami is None and overlap.note == clustering.NO_REPRESENTATIVE_GROUPING
    assert sum(cell["n"] for cell in overlap.contingency) == 30


def test_contingency_table_is_laid_out_cluster_by_state_exactly():
    reading = clustering.Overlap(
        contingency=[{"cluster": 1, "state": "b", "n": 3}, {"cluster": 0, "state": clustering.UNLABELLED, "n": 2},
                     {"cluster": 0, "state": "a", "n": 5}, {"cluster": 1, "state": clustering.MIXED, "n": 1}],
        class_mix={"a": 5, "b": 3}, ami=None, ari=None, ami_interval=(np.nan, np.nan),
        ari_interval=(np.nan, np.nan), enrichment=[], n_keys=11, n_mixed=1, n_unlabelled=2, n_read=8,
        n_participants=8)
    table = clustering.contingency_table(reading)
    assert list(table.columns) == ["a", "b", clustering.MIXED, clustering.UNLABELLED]
    assert list(table.index) == [0, 1]
    assert table.to_numpy().tolist() == [[5, 0, 0, 2], [0, 3, 1, 0]]
    assert table.dtypes.eq("int64").all()
    empty = clustering.Overlap(contingency=[], class_mix={}, ami=None, ari=None, ami_interval=(np.nan, np.nan),
                               ari_interval=(np.nan, np.nan), enrichment=[], n_keys=0, n_mixed=0, n_unlabelled=0,
                               n_read=0, n_participants=0)
    assert clustering.contingency_table(empty).empty


@pytest.mark.parametrize("representative,flag", [(None, None), ("all", False),
                                                  ({"column": "subsample", "values": ["random"]}, True)])
def test_representative_flag_is_the_one_reading_of_the_tasks_field(representative, flag):
    assert clustering.representative_flag(representative) is flag
