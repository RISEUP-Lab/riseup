"""The one quantile-band rule: ``riseup.preprocessing.tables.bands``, re-exported by ``riseup.models.novelty.peers``."""

from __future__ import annotations

import numpy as np
import pytest

from riseup.preprocessing.tables import bands


def test_tertiles_over_one_to_seven_cut_at_three_and_five_a_cut_point_going_up():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan])
    cuts = bands.cut_points(values, 3)
    assert cuts.tolist() == [3.0, 5.0]                                    # the module docstring's example
    assert bands.band_of(np.array([2.9, 3.0, 4.9, 5.0, 100.0, np.nan]), cuts).tolist() == [0, 1, 1, 2, 2, -1]


def test_recorded_cut_points_band_a_person_alike_wherever_read():
    ages = np.array([23.0, 31.5, 45.2, 52.8, 38.4, 61.0, 29.7])
    recorded = [float(c) for c in bands.cut_points(ages, 3)]            # as a stored record holds them
    assert bands.band_of(ages, np.array(recorded)).tolist() == bands.band_of(ages, bands.cut_points(ages, 3)).tolist()


def test_a_band_needs_two_groups_and_a_value():
    with pytest.raises(ValueError, match="at least 2"):
        bands.cut_points(np.array([1.0, 2.0]), 1)
    with pytest.raises(ValueError, match="no value"):
        bands.cut_points(np.array([np.nan]), 3)


def test_peers_re_exports_the_same_functions():
    from riseup.models.novelty import peers

    assert peers.cut_points is bands.cut_points and peers.band_of is bands.band_of
    assert {"cut_points", "band_of"} <= set(peers.__all__)
