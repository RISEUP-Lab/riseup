"""``models.novelty.forecasters``: F-a, F-b and the circular median."""

from __future__ import annotations

import numpy as np

from riseup.models.novelty import forecasters


def test_the_forecasters_and_the_circular_median():
    periods = np.array([np.nan, 24.0])
    ref = np.array([[10.0, 23.0], [12.0, 1.0], [14.0, 0.0], [30.0, 22.0]])
    weekend = np.array([False, False, False, True])
    # The hours 23, 1, 0, 22: 0 and 23 tie at a summed distance of 4, and the smaller wins.
    assert np.allclose(forecasters.forecast("median", ref, weekend, today_weekend=False, periods=periods), [13.0, 0.0])
    # F-b on a weekend window: median 13 + (30 - 12) = 31; the hour 0 + wrap(22 - 0) = -2, that is 22.
    fb = forecasters.forecast("median_weekend", ref, weekend, today_weekend=True, periods=periods)
    assert np.allclose(fb, [31.0, 22.0])
    assert forecasters.circular_median(np.array([23.0, 1.0, 0.0]), 24.0) == 0.0
    assert np.allclose(forecasters.wrap(np.array([22.0, -22.0, 12.0]), 24.0), [-2.0, 2.0, -12.0])
    # No weekend reference day: F-b is not ready for that feature.
    assert np.isnan(forecasters.forecast("median_weekend", ref[:3], weekend[:3], today_weekend=False,
                                         periods=periods)).all()
