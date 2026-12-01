"""``models.novelty.peers``: whom a common-mode term or a population comparator is measured on, and their days.

The pure rules (the sets, the bands) on invented values; the covariates on a scratch root holding a participants file
written here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models.novelty import peers
from riseup.preprocessing import schema


# --- the sets and the bands ----------------------------------------------------------------------------------------


def test_the_peer_sets_are_every_set_of_a_split_a_state_task_never_scores():
    assert peers.PEER_SETS == ("pretrain_fit", "pretrain_select")
    assert peers.check_sets(["pretrain_select", "pretrain_fit"]) == ["pretrain_fit", "pretrain_select"]
    assert peers.check_sets(("pretrain_fit",)) == ["pretrain_fit"]
    for bad, message in (("pretrain_fit", "non-empty list"), ([], "non-empty list"), (["pretrain_held_out"], "never scores"),
                         (["pretrain_fit", "pretrain_fit"], "distinct"), ([1], "non-empty list")):
        with pytest.raises(ValueError, match=message):
            peers.check_sets(bad)


def test_a_band_is_the_quantile_band_a_cut_point_going_to_the_upper_one_and_nan_to_none():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan])
    cuts = peers.cut_points(values, 3)
    assert cuts == pytest.approx(np.quantile(values[:-1], [1 / 3, 2 / 3]))
    assert peers.band_of(np.array([cuts[0] - 1e-9, cuts[0], cuts[1], 100.0, np.nan]), cuts).tolist() == [0, 1, 2, 2, -1]
    tied = peers.cut_points(np.array([1.0, 1.0, 1.0, 1.0, 2.0]), 3)
    assert tied[0] == tied[1] == 1.0
    assert set(peers.band_of(np.array([1.0, 1.0, 2.0]), tied).tolist()) == {2}        # tied cuts: bands 0, 1 empty
    with pytest.raises(ValueError, match="at least 2"):
        peers.cut_points(values, 1)
    with pytest.raises(ValueError, match="no value"):
        peers.cut_points(np.array([np.nan]), 3)


# --- the covariates ------------------------------------------------------------------------------------------------


@pytest.fixture()
def participants_root(tmp_path):
    frame = pd.DataFrame({
        "participant_id": pd.array(["a", "b", "b", "c", "d", "e", "e"], dtype="string"),
        "session_id": pd.array(["s1", "s1", "s2", "s1", "s1", "s1", "s2"], dtype="string"),
        "height": [1.5, 1.7, 1.7, np.nan, 1.6, 1.8, 1.9],          # e holds two distinct heights
        "born": [1950, 1960, 1960, 1970, 1980, 1990, 1990],
        "group": pd.array(["x", "y", pd.NA, "z", "x", "y", "y"], dtype="string"),
        "visit": pd.to_datetime(["2020-01-01"] * 7),
        schema.LABEL_STATE_COLUMN: pd.array([pd.NA] * 7, dtype="string"),
    })
    frame.to_parquet(tmp_path / "participants.parquet", index=False)
    return tmp_path


def test_covariates_are_one_value_a_person_in_the_peoples_order_missing_where_none(participants_root):
    got = peers.covariates(participants_root, ["d", "b", "c", "zz"], ["born", "group", "height"], numeric=["born"])
    assert got["participant_id"].tolist() == ["d", "b", "c", "zz"] and str(got["participant_id"].dtype) == "string"
    assert got["born"].tolist()[:3] == [1980, 1960, 1970] and pd.isna(got["born"].iloc[3])
    assert str(got["born"].dtype) == "Int64"                       # an integer column holds a missing person as <NA>
    assert got["group"].tolist()[:3] == ["x", "y", "z"] and pd.isna(got["group"].iloc[3])   # b's null row ignored
    assert got["height"].iloc[0] == 1.6 and np.isnan(got["height"].iloc[2]) and np.isnan(got["height"].iloc[3])


def test_covariates_refuse_two_values_for_a_person_a_missing_column_a_label_and_a_date_read_as_a_number(
        participants_root):
    """A stratum or a cell is a property of the person, so a person whose rows disagree is refused, with the count;
    a label column is refused by name, so no label of a peer is read through a covariate."""
    with pytest.raises(ValueError, match="height.*1 people"):
        peers.covariates(participants_root, ["a", "e"], ["height"])
    assert peers.covariates(participants_root, ["a", "b"], ["height"])["height"].tolist() == [1.5, 1.7]
    with pytest.raises(ValueError, match="no column 'weight'"):
        peers.covariates(participants_root, ["a"], ["weight"])
    for column in (schema.LABEL_STATE_COLUMN, *schema.LABEL_SPAN_COLUMNS):
        with pytest.raises(ValueError, match="read no label"):
            peers.covariates(participants_root, ["a"], [column])
    with pytest.raises(ValueError, match="'visit' is read for a number"):
        peers.covariates(participants_root, ["a"], ["visit"], numeric=["visit"])
    with pytest.raises(ValueError, match="'group' is read for a number"):
        peers.covariates(participants_root, ["a"], ["group"], numeric=["group"])


def test_the_covariates_fingerprint_moves_with_a_value_of_its_columns_only(participants_root):
    before = peers.covariates_fingerprint(participants_root, ["born"])
    frame = pd.read_parquet(participants_root / "participants.parquet")
    frame.assign(group="w").to_parquet(participants_root / "participants.parquet", index=False)
    assert peers.covariates_fingerprint(participants_root, ["born"]) == before
    frame.assign(born=frame["born"] + 1).to_parquet(participants_root / "participants.parquet", index=False)
    assert peers.covariates_fingerprint(participants_root, ["born"]) != before
