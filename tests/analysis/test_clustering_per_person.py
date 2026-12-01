"""Clustering agreement read once per person (``analysis.clustering`` module docstring).

- ``person_clusters``: a person's cluster is the one most of their keys fall in; a tie splits them.
- ``overlap`` at level session counts **people**: one split across clusters is a row of its own, one
  whose sessions carry two states is mixed, and neither is read by AMI and ARI.
- ``evaluate`` reads the classes' AMI and ARI per person too, so the permutation control's reading
  has its chance level of 0 again.
- The bias it removes, reproduced: person-coherent clusters, person-level labels permuted person by
  person. Read per session the mean AMI is clearly positive; read per person it is 0.
- A task scored per person reads as before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skmetrics

from riseup.analysis import clustering
from riseup.models import schema


def _session_rows(assignment: dict[tuple[str, str], int], target: dict[str, str], *, rung: str = "km",
                  fold: int = 0) -> pd.DataFrame:
    """Clustering scored rows at level session: one key per (person, session), its assignment and two scores."""
    rows = []
    for (pid, ses), cluster in assignment.items():
        for output, kind, value in (("assignment", "assignment", float(cluster)),
                                    ("cluster_0", "score", float(cluster == 0)),
                                    ("cluster_1", "score", float(cluster == 1))):
            rows.append({"rung": rung, "analysis": "unmatched", "fold": fold, "participant_id": pid,
                         "session_id": ses, "occasion_id": pd.NA, "window_start": pd.Timestamp("2031-01-01"),
                         "window_end": pd.Timestamp("2031-01-02"), "set_id": pd.NA, "role": pd.NA,
                         "representative": True, "label_state": target[pid], "target": target[pid],
                         "output": output, "output_kind": kind, "value": value})
    return pd.DataFrame(rows).astype(schema.scored_row_dtypes("classes"))[schema.scored_row_columns("classes")]


def _states(states: dict[tuple[str, str], str | None]) -> pd.DataFrame:
    return pd.DataFrame({"participant_id": pd.array([k[0] for k in states], dtype="string"),
                         "session_id": pd.array([k[1] for k in states], dtype="string"),
                         "state": pd.array(list(states.values()), dtype="string")})


def test_a_persons_cluster_is_the_one_most_of_their_keys_fall_in_and_a_tie_splits_them():
    people = clustering.person_clusters(["a", "a", "a", "b", "b", "c"], [1, 1, 0, 0, 1, 2])
    assert people["participant_id"].tolist() == ["a", "b", "c"]
    assert people["cluster"].tolist()[0] == 1 and pd.isna(people["cluster"].tolist()[1])
    assert people["cluster"].tolist()[2] == 2 and people["n_keys"].tolist() == [3, 2, 1]
    assert clustering.person_states(["a", "a", "b"], ["x", "y", "x"]).to_dict() == {"a": clustering.MIXED, "b": "x"}


def test_a_session_level_overlap_counts_people_with_split_and_mixed_ones_unread():
    assignment = {("p1", "s1"): 0, ("p1", "s2"): 0, ("p2", "s1"): 0, ("p2", "s2"): 1, ("p3", "s1"): 1,
                  ("p4", "s1"): 1, ("p4", "s2"): 1, ("p5", "s1"): 0, ("p5", "s2"): 0}
    rows = _session_rows(assignment, {p: "c" for p in ("p1", "p2", "p3", "p4", "p5")})
    states = _states({("p1", "s1"): "x", ("p1", "s2"): "x", ("p2", "s1"): "x", ("p2", "s2"): "y",
                      ("p3", "s1"): "y", ("p4", "s1"): "y", ("p4", "s2"): "y", ("p5", "s1"): "x",
                      ("p5", "s2"): "y"})
    reading = clustering.overlap(rows, states, level="session", representative=False)
    assert (reading.n_keys, reading.n_people, reading.n_split, reading.n_mixed) == (9, 5, 1, 1)
    assert reading.read_per == clustering.AGREEMENT_LEVEL == "participant"
    # p1 and p4 in one cluster and one state each, p3 too; p2 split; p5 in two states.
    assert reading.n_read == 3 and reading.class_mix == {"x": 1, "y": 2}
    table = clustering.contingency_table(reading)
    assert list(table.index) == [0, 1, clustering.SPLIT]
    assert table.loc[0].to_dict() == {"x": 1, "y": 0, clustering.MIXED: 1}
    assert table.loc[1].to_dict() == {"x": 0, "y": 2, clustering.MIXED: 0}
    assert table.loc[clustering.SPLIT].to_dict() == {"x": 0, "y": 0, clustering.MIXED: 1}
    assert int(table.to_numpy().sum()) == 5
    assert [clustering.row_label(r) for r in table.index] == ["cluster 0", "cluster 1", clustering.SPLIT]
    # Read per person: p1 (0, x), p3 (1, y), p4 (1, y).
    assert reading.ami == pytest.approx(skmetrics.adjusted_mutual_info_score(["x", "y", "y"], [0, 1, 1]))


def test_the_classes_ami_and_ari_are_read_per_person_at_level_session():
    rng = np.random.default_rng(4)
    assignment, target, persons = {}, {}, {}
    for i in range(24):
        pid = f"p{i:02d}"
        target[pid] = "case" if i % 2 else "control"
        cluster = int(rng.integers(0, 2))
        n = 3 if i % 3 == 0 else 1
        for j in range(n):
            # Every third person holds three sessions, one of them in the other cluster: the majority wins.
            assignment[(pid, f"s{j}")] = cluster if j < 2 else 1 - cluster
        persons[pid] = cluster
    rows = _session_rows(assignment, target)
    results, _ = clustering.evaluate(
        rows, target_kind="classes", level="session", representative="all", positive_class="case",
        metrics=["ami", "ari"], bootstrap_n=0, seed=0, alpha=0.05, aggregation="key_value", analysis_id=None,
        task_set=None, marks=None)
    got = results.loc[(results["fold"] == "0") & (results["stratum"] == "all")].set_index("metric")
    labels = [target[p] for p in sorted(persons)]
    clusters = [persons[p] for p in sorted(persons)]
    assert got.loc["ami", "value"] == pytest.approx(skmetrics.adjusted_mutual_info_score(labels, clusters))
    assert got.loc["ari", "value"] == pytest.approx(skmetrics.adjusted_rand_score(labels, clusters))
    assert int(got.loc["ami", "n_participants"]) == 24


def test_read_per_person_a_permutation_by_person_has_its_chance_level_of_zero_again():
    """The bias the per-person rule removes, reproduced on a made-up layout."""
    rng = np.random.default_rng(0)
    n_people = 36
    people = [f"p{i:02d}" for i in range(n_people)]
    two = rng.random(n_people) < 0.45
    cluster_of = dict(zip(people, rng.integers(0, 3, n_people).tolist()))  # each person's sessions share a cluster
    keys = [(p, f"s{j}") for p, double in zip(people, two) for j in range(2 if double else 1)]
    assigned = np.array([cluster_of[p] for p, _ in keys])
    rows = pd.DataFrame({"participant_id": pd.array([p for p, _ in keys], dtype="string"),
                         "session_id": pd.array([s for _, s in keys], dtype="string"),
                         "output": "assignment", "value": assigned.astype(float)})
    base = np.array(["a"] * (n_people // 2) + ["b"] * (n_people - n_people // 2))
    per_session, per_person = [], []
    for seed in range(1000):
        held = dict(zip(people, np.random.default_rng(seed).permutation(base)))  # permuted person by person
        unit = np.array([held[p] for p, _ in keys])
        per_session.append(skmetrics.adjusted_mutual_info_score(unit, assigned))
        states = rows[["participant_id", "session_id"]].assign(state=pd.array(unit, dtype="string"))
        per_person.append(clustering.overlap(rows, states, level="session", representative=False).ami)
    assert np.mean(per_session) > 0.008  # the old per-session reading: above its chance level
    assert abs(np.mean(per_person)) < 0.004  # read per person: chance again


def test_a_task_scored_per_person_reads_as_before():
    from tests.analysis.test_clustering_readings import _scored, _states as person_states

    rows = _scored({"p0": 0, "p1": 0, "p2": 1, "p3": 1}, {p: "c" for p in ("p0", "p1", "p2", "p3")})
    states = person_states({"p0": ["x"], "p1": ["x"], "p2": ["y"], "p3": ["x", "y"]})
    reading = clustering.overlap(rows, states, level="participant", representative=False)
    assert (reading.n_keys, reading.n_people, reading.n_split, reading.n_mixed, reading.n_read) == (4, 4, 0, 1, 3)
    assert list(clustering.contingency_table(reading).index) == [0, 1]
