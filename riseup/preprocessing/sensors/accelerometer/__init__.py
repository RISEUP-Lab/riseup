"""Accelerometer pipeline: raw triaxial signal -> canonical-table content.

resample -> calibrate -> non-wear -> epoch (ENMO/MAD inline) -> sleep-window
detection -> epoch-level staging -> per-night sleep episodes.

- ``readers.py``       -- format to reader registry (.cwa read; .gt3x, .bin and
  others known, not read)
- ``cwa_reader.py``    -- the .cwa reader, numpy only, from Open Movement's format
- ``resampling.py``    -- re-grid onto a uniform clock
- ``regrid.py``        -- the nearest-neighbour re-grid itself, numpy only
- ``calibration.py``   -- van Hees autocalibration: skdh's fit, on the still
  windows near 1 g
- ``axis_checks.py``   -- clipped, stuck and flat axes, counted for the quality record
- ``nonwear.py``       -- skdh-wrapped SD/range non-wear, swappable backend
- ``epoching.py``      -- fixed-length aggregation into the epoch table
- ``metrics.py``       -- ENMO, MAD (skdh-wrapped); counts join here when a cohort needs them
- ``sleep_window.py``  -- skdh-wrapped HDCZA + minute-level Cole-Kripke
- ``staging.py``       -- epoch-level sleep/wake labels
- ``sleep_episodes.py``-- per-night aggregation into the interval table

The argument checks the steps share (one row per sample, a number in its range,
a flag, a library's keywords, a range) are ``sensors/checks.py``'s, shared with
the skin conductance and pulse pipelines.

Activity counts fold in here as a metric rather than forming a separate
pipeline; where only pre-computed counts exist the chain forks at exactly two
steps -- non-wear and sleep-window detection.
"""

from riseup.preprocessing.sensors.accelerometer.calibration import calibrate
from riseup.preprocessing.sensors.accelerometer.epoching import epoch_raw_signal
from riseup.preprocessing.sensors.accelerometer.resampling import resample_to_uniform
from riseup.preprocessing.sensors.accelerometer.sleep_episodes import aggregate_sleep_episodes
from riseup.preprocessing.sensors.accelerometer.sleep_window import detect_sleep

#: The steps a user calls on a signal of their own, in the order the pipeline runs them.
__all__ = ["resample_to_uniform", "calibrate", "epoch_raw_signal", "detect_sleep", "aggregate_sleep_episodes"]
