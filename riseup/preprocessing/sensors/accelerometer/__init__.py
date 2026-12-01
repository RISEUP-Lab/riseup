"""Accelerometer pipeline: raw triaxial signal -> canonical-table content.

resample -> calibrate -> non-wear -> epoch (ENMO/MAD inline) -> sleep-window
detection -> epoch-level staging -> per-night sleep episodes.

- ``readers.py``       -- format to reader registry (.cwa read; .gt3x, .bin and
  others known, not read)
- ``cwa_reader.py``    -- the .cwa reader, numpy only, from Open Movement's format
- ``resampling.py``    -- re-grid onto a uniform clock
- ``regrid.py``        -- the nearest-neighbour re-grid itself, numpy only
- ``calibration.py``   -- skdh-wrapped van Hees autocalibration
- ``nonwear.py``       -- skdh-wrapped SD/range non-wear, swappable backend
- ``epoching.py``      -- fixed-length aggregation into the epoch table
- ``metrics.py``       -- ENMO, MAD (skdh-wrapped); counts join here when a cohort needs them
- ``sleep_window.py``  -- skdh-wrapped HDCZA + minute-level Cole-Kripke
- ``staging.py``       -- epoch-level sleep/wake labels
- ``sleep_episodes.py``-- per-night aggregation into the interval table

Activity counts fold in here as a metric rather than forming a separate
pipeline; where only pre-computed counts exist the chain forks at exactly two
steps -- non-wear and sleep-window detection.
"""
