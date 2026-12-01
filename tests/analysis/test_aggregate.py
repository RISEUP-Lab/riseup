"""Aggregation: rows to one score per person, and the people who are not scored."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import aggregate
from riseup.models import schema
from tests.analysis._rows import scored_rows


def _two_people():
    return scored_rows([
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.9},
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.5},
        {"fold": 0, "participant_id": "a", "target": "case", "value": np.nan},
        {"fold": 0, "participant_id": "b", "target": "control", "value": 0.2},
    ])


def test_mean_probability_is_the_mean_of_the_scorable_rows():
    people = aggregate.aggregate(_two_people(), level="participant")
    a = people[people["participant_id"] == "a"].iloc[0]
    assert a["value"] == pytest.approx(0.7) and a["n_rows"] == 2
    assert a["target"] == "case"


def test_aggregating_rows_already_one_per_person_is_the_identity():
    once = aggregate.aggregate(_two_people(), level="participant")
    again_rows = scored_rows([
        {"fold": int(r.fold), "participant_id": r.participant_id, "target": r.target, "value": r.value}
        for r in once.itertuples()])
    twice = aggregate.aggregate(again_rows, level="participant")
    assert twice["value"].tolist() == once["value"].tolist()


def test_majority_vote_is_the_share_of_rows_at_or_above_the_threshold():
    people = aggregate.aggregate(_two_people(), level="participant", method="majority_vote", threshold=0.5)
    assert people.set_index("participant_id").loc["a", "value"] == 1.0  # 0.9 and 0.5 are both >= 0.5
    people = aggregate.aggregate(_two_people(), level="participant", method="majority_vote", threshold=0.6)
    assert people.set_index("participant_id").loc["a", "value"] == 0.5


def test_majority_vote_is_refused_without_a_threshold():
    with pytest.raises(schema.SchemaError, match="needs a threshold"):
        aggregate.aggregate(_two_people(), level="participant", method="majority_vote")


def test_majority_vote_takes_a_threshold_per_rung_and_fold():
    people = aggregate.aggregate(_two_people(), level="participant", method="majority_vote", threshold={("model", 0): 0.95})
    assert people.set_index("participant_id").loc["a", "value"] == 0.0


def test_a_person_with_no_scorable_row_is_counted_not_scored():
    rows = pd.concat([_two_people(), scored_rows([
        {"fold": 0, "participant_id": "c", "target": "control", "value": np.nan}])], ignore_index=True)
    assert "c" not in set(aggregate.aggregate(rows, level="participant")["participant_id"])
    lost = aggregate.unscored(rows, level="participant")
    assert lost["participant_id"].tolist() == ["c"]
    assert lost["target"].tolist() == ["control"]


def test_a_matched_member_is_scored_once_per_set():
    rows = scored_rows([
        {"analysis": "matched", "fold": 0, "participant_id": "k", "set_id": 1, "role": "control",
         "target": "control", "value": 0.4},
        {"analysis": "matched", "fold": 0, "participant_id": "k", "set_id": 2, "role": "control",
         "target": "control", "value": 0.6},
    ])
    people = aggregate.aggregate(rows, level="participant")
    assert people["value"].tolist() == [0.4, 0.6]


def test_a_carried_column_that_varies_within_a_person_is_refused():
    rows = _two_people()
    rows.loc[0, "representative"] = True
    with pytest.raises(schema.SchemaError, match="vary within"):
        aggregate.aggregate(rows, level="participant")


def test_an_unknown_aggregation_is_refused():
    with pytest.raises(schema.SchemaError, match="unknown aggregation"):
        aggregate.aggregate(_two_people(), level="participant", method="median")
    with pytest.raises(schema.SchemaError, match="applies to"):
        aggregate.get_aggregator("majority_vote", schema.MULTICLASS)
