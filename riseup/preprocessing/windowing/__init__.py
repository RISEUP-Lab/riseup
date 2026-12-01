"""Everything downstream of the canonical tables.

A striding window is swept across the canonical tables and, per window,
features are computed and cached. These are **derived** products, not canonical
ones: many per dataset, one set per window configuration.

The criterion: a feature whose natural support is an analysis window the user
chose belongs here. That covers cosinor, IS/IV/RA/L5/M10, and mean/sd/cv alike
-- and any future ``skdh.features`` bank.

``classical.py`` returns two linked tables sharing one key,
``(participant_id, window_start, window_end)``: the windowed feature table, and a
window QC table recording the thresholds used and the measured validity that
determined ``qc_pass``. The window configuration is not on the row:
``io/features.py`` gives each configuration its own ``features/<slug>/``
directory, with the axes that decide what a value is in the slug and the
thresholds in a ``config.json`` compared on every write. A different
configuration is therefore a different directory, and a run whose thresholds
disagree with an existing one is refused rather than blended in.

``classical.py`` computes features over a window; it never defines what a window
*is*. Externally supplied window boundaries (future hot/cold windows) are accepted, not invented here.

Two layers sit beneath it, and they serve a different consumer.
``segments.py`` answers *which spans of time exist* -- contiguous coverage
blocks, and the windows enumerated over them by arithmetic -- and
``dense.py`` turns the sparse canonical epoch table into the rectangular
array a window is a slice of. Neither computes a feature.

The split matters because the two consumers have opposite economics. The
classical path materialises a feature row per window per configuration, so
its cost scales with the sweep. The deep-learning path materialises
**nothing**: a block table is orders of magnitude smaller than a window
table would be, every window is arithmetic over it, and changing the window
length or the forecasting horizon costs no rebuild at all. That is what lets
one segmentation serve masked reconstruction, next-day forecasting and
supervised learning alike.
"""
