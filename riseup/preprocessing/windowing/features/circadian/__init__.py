"""The circadian feature family: ``cosinor`` and ``nonparametric``.

:data:`CIRCADIAN_DEFINITIONS` names the version of the formulas both modules
implement. It is recorded in every feature store's ``config.json`` and compared
on every write (``io/features.CONFIG_KEYS``), so a store whose circadian columns
were computed under other formulas is refused rather than resumed into.
"""

#: The version of the circadian feature definitions -- what a circadian column
#: *means*, not how fast it is computed. **Changed whenever a change to
#: ``cosinor.py`` or ``nonparametric.py`` changes a stored value**, and only
#: then; each value is described below with the change it marks, the current one
#: first.
#:
#: ``"2026-12-26"``: among L5 or M10 spans whose means are equal up to rounding,
#: the earliest start is recorded (``nonparametric.TIE_TOLERANCE``), where a last
#: digit could pass it over for a later one; and an acrophase a rounding error
#: before midnight is recorded as 0, never 24.0 (``cosinor._fit``). Only
#: ``L5_onset``, ``M10_onset`` and the two acrophases can differ from a store of
#: the version before; L5, M10, RA, IS, IV and the rest of the cosinor do not.
#:
#: ``"2026-10-08"``: an hourly bin is fitted at the centre of its hour
#: (``cosinor.BIN_CENTRE_H``), and IS weights each hour of day by its own count
#: of observations (``nonparametric.compute_is``). A store written before
#: this key existed records no version, which equals no version anyone can
#: pass, so it is refused on resume like any other disagreement.
CIRCADIAN_DEFINITIONS = "2026-12-26"
