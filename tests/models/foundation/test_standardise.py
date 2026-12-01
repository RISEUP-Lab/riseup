"""The input statistics fitted on people: the published per-position z-score, each person counted once.

- one fully observed window per person is ``StandardScaler.fit`` on the (people, positions) matrix;
- a person's several windows count once at each position; unobserved slots are never read;
- a person's sums carry across calls (a part boundary); one seen again after another is refused;
- a standard deviation of zero is used as one; a channel never observed is refused by name, a position nobody was
  observed at by count (never ``nan_to_num``);
- the table a run stores round-trips through its gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.foundation import base, standardise


def _windows(values: np.ndarray, observed: np.ndarray | None = None):
    values = np.asarray(values, dtype=np.float64)
    return values, np.ones(values.shape, dtype=bool) if observed is None else observed


def test_one_window_per_person_is_standard_scaler():
    sklearn = pytest.importorskip("sklearn.preprocessing")
    rng = np.random.default_rng(0)
    matrix = rng.gamma(2.0, 30.0, size=(9, 2, 40))  # 9 people, 2 channels, 40 positions
    moments = standardise.PersonMoments(2, 40)
    moments.update([f"p{i}" for i in range(9)], *_windows(matrix))
    statistics, people = moments.finalise(["enmo", "steps"])
    for channel in range(2):
        scaler = sklearn.StandardScaler().fit(matrix[:, channel, :])
        np.testing.assert_allclose(statistics.mean[channel], scaler.mean_, rtol=1e-12)
        np.testing.assert_allclose(statistics.scale[channel], scaler.scale_, rtol=1e-9)
    assert (people == 9).all()


def test_a_person_counts_once_whatever_their_number_of_windows():
    a = np.array([[[1.0, 10.0]], [[3.0, 10.0]], [[5.0, 10.0]]])  # three windows of one person
    b = np.array([[[7.0, 0.0]]])
    moments = standardise.PersonMoments(1, 2)
    moments.update(["a", "a", "a", "b"], *_windows(np.concatenate([a, b])))
    statistics, people = moments.finalise(["enmo"])
    # position 0: a's mean is 3 (its own three values weigh 1/3 each), b's 7 -> 5; position 1: 10 and 0 -> 5
    np.testing.assert_allclose(statistics.mean, [[5.0, 5.0]])
    # var = mean over people of each person's mean square, minus the mean squared
    expected0 = ((1 + 9 + 25) / 3 + 49) / 2 - 25
    np.testing.assert_allclose(statistics.sd, [[np.sqrt(expected0), 5.0]])
    assert people.tolist() == [[2, 2]]


def test_an_unobserved_slot_is_never_read():
    values = np.array([[[1.0, 1e9]], [[3.0, 2.0]]])
    observed = np.array([[[True, False]], [[True, True]]])
    moments = standardise.PersonMoments(1, 2)
    moments.update(["a", "b"], values, observed)
    statistics, people = moments.finalise(["enmo"])
    np.testing.assert_allclose(statistics.mean, [[2.0, 2.0]])
    assert people.tolist() == [[2, 1]]
    assert statistics.sd[0, 1] == 0.0 and statistics.scale[0, 1] == 1.0  # one person: no spread, used as one


def test_a_persons_sums_carry_across_a_part_boundary_and_a_person_seen_again_is_refused():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(6, 1, 5))
    ids = ["a", "a", "a", "b", "b", "c"]
    whole = standardise.PersonMoments(1, 5)
    whole.update(ids, *_windows(values))
    split = standardise.PersonMoments(1, 5)
    split.update(ids[:2], *_windows(values[:2]))  # a part ends inside a's windows
    split.update(ids[2:4], *_windows(values[2:4]))
    split.update(ids[4:], *_windows(values[4:]))
    one, two = whole.finalise(["enmo"])[0], split.finalise(["enmo"])[0]
    np.testing.assert_array_equal(one.mean, two.mean)
    np.testing.assert_array_equal(one.sd, two.sd)
    again = standardise.PersonMoments(1, 5)
    again.update(["a", "b"], *_windows(values[:2]))
    with pytest.raises(base.EmbedderError, match="participant a's windows are not together"):
        again.update(["a"], *_windows(values[:1]))


def test_a_channel_never_observed_is_refused_by_name_and_an_empty_position_by_count():
    values = np.zeros((2, 2, 3))
    observed = np.ones(values.shape, dtype=bool)
    observed[:, 1, :] = False  # steps never recorded
    moments = standardise.PersonMoments(2, 3)
    moments.update(["a", "b"], values, observed)
    with pytest.raises(base.EmbedderError, match=r"channel\(s\) \['steps'\] were never recorded in the windows of "
                                                 r"the 2 people"):
        moments.finalise(["enmo", "steps"])
    observed = np.ones(values.shape, dtype=bool)
    observed[:, 0, 2] = False  # nobody at enmo's last position
    moments = standardise.PersonMoments(2, 3)
    moments.update(["a", "b"], values, observed)
    with pytest.raises(base.EmbedderError, match=r"none of the 2 people .* was observed, per channel: \{'enmo': 1\} "
                                                 r"\(of 3\)"):
        moments.finalise(["enmo", "steps"])
    with pytest.raises(base.EmbedderError, match="no window"):
        standardise.PersonMoments(1, 3).finalise(["enmo"])


def test_the_stored_table_round_trips_through_its_gate():
    rng = np.random.default_rng(2)
    moments = standardise.PersonMoments(2, 4)
    moments.update(["a", "b", "c"], *_windows(rng.normal(size=(3, 2, 4))))
    statistics, people = moments.finalise(["enmo", "steps"])
    frame = standardise.to_frame(statistics, people, ["enmo", "steps"])
    schema.assert_standardisation(frame)
    assert list(frame.columns) == list(schema.STANDARDISATION_COLUMNS) and len(frame) == 8
    back = standardise.from_frame(frame.sample(frac=1.0, random_state=0), ["enmo", "steps"], 4)
    np.testing.assert_array_equal(back.mean, statistics.mean)
    assert back.digest() == statistics.digest()
    with pytest.raises(base.EmbedderError, match="this run reads"):
        standardise.from_frame(frame, ["enmo"], 4)
    with pytest.raises(schema.SchemaError, match="no person observed"):
        schema.assert_standardisation(frame.assign(n_people=pd.array([0] * 8, dtype="int64")))


def test_the_method_is_one_the_embedders_may_declare():
    assert standardise.METHOD in base.FITTED_INPUTS
