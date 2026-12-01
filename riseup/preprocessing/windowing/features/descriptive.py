"""Generic descriptive statistics: mean, SD, CV (and entropy, opt-in only).

Works on any epoch series -- ENMO/MAD (accelerometer pipeline), steps, or HR
alike. Generic across every source by
design, as ``windowing/features/circadian/*`` is: the sweep feeds both families
the same single ``signal_column``, and only the cosinor transform is bound to
that column's unit (``cosinor.TRANSFORM_SIGNALS``).

Values are **not** transformed here -- ``mean``/``sd``/``cv`` stay in the
signal's own units (``g`` for ENMO), where they are directly interpretable.
The ``log(mg + 1)`` transform in ``windowing/features/circadian/cosinor.py`` is
cosinor-only, matching GGIR; see that module's docstring.

Thin wrapper around ``skdh.features.core.Bank`` +
``skdh.features.lib.StdDev``. Mean uses plain
``numpy.mean`` directly rather than skdh's ``Mean`` feature class -- the two
are identical (``Mean.compute`` is a thin call to ``numpy.mean`` itself,
confirmed by inspecting the installed package), and computing it directly
avoids a redundant ``Bank`` entry and lets the single-valid-sample case
(where mean is defined but SD is not) share the same code path as the
general case. ``StdDev`` in skdh uses the bias-corrected/``ddof=1``
estimator -- noted since it differs from a naive population-SD formula. CV
(coefficient of variation) has no skdh feature class and is derived as
``sd / mean`` after the ``Bank`` call, since that ratio needs no validation
of its own beyond the two inputs it's built from.

Why ``entropy`` is no longer shipped
-------------------------------------------------
``skdh.features.lib.SignalEntropy`` is still reachable here via
``include_entropy=True``, but it was **removed from the canonical windowed
feature table** (``schema.py``) and is no longer computed by default. Two
properties of the estimator, both confirmed by inspecting the installed
package and then measured directly:

- It **standardises the signal** before histogramming, so the result is
  scale-invariant: multiplying an ENMO series by 1, 10 or 1000 returns
  ``-0.425696`` identically. It therefore carries no information about
  activity *level*, which is not what "entropy of the epoch series" suggests
  to a reader.
- Its histogram is sized ``n_bins = ceil(sqrt(N))`` with an ``N``-dependent
  bias correction ``-(n_bins - 1) / (2N)``. Both terms are functions of the
  sample count. On a *single fixed* lognormal distribution the estimate runs
  from ``0.399`` at ``N = 100`` to ``-0.394`` at ``N = 10080``; subsetting
  one realisation from 100% to 40% moves it from ``-0.426`` to ``-0.505``.

Because :func:`descriptive_stats` drops ``NaN`` and ``windowing/classical.py``
passes only worn epochs, ``N`` *is* the window's wear count. The feature
therefore had a wear-adherence channel inside it -- unacceptable for a study
whose primary contrast is a clinical group against non-clinical controls,
where adherence plausibly differs by group and would masquerade as signal.

Kept reachable rather than deleted so a redesign has something to build on.
Viable paths, none yet chosen:

1. Fix the histogram support (same bin count and same value range) across
   every window, so the estimate is comparable window-to-window.
2. Compute on a fixed-length series with non-wear imputed rather than
   dropped, removing the ``N`` dependence at its source.
3. Replace with an entropy notion whose sample-size behaviour is understood
   for this use -- e.g. permutation entropy on a fixed embedding, or the
   Gini/fragmentation family ``skdh.utility`` already provides.

Called once per (person, window, signal) by ``windowing/classical.py`` on an
already-sliced 1-D array for that window -- this module does no windowing of
its own (window slicing is hand-rolled
calendar-day bucketing in ``windowing/classical.py``).

"""

import numpy as np
from skdh.features.core import Bank
from skdh.features.lib import SignalEntropy, StdDev

#: Keys always present in :func:`descriptive_stats`' return value.
DESCRIPTIVE_KEYS: tuple[str, ...] = ("mean", "sd", "cv")
#: Key added only when ``include_entropy=True``. Not part of any canonical
#: schema -- see this module's docstring.
EXPERIMENTAL_KEYS: tuple[str, ...] = ("entropy",)


def descriptive_stats(
    values: np.ndarray,
    *,
    include_entropy: bool = False,
) -> dict[str, float]:
    """Mean, SD, and CV of a 1-D epoch series (optionally entropy).

    ``NaN`` entries (e.g. epochs excluded upstream for non-wear) are
    dropped before computing -- skdh's feature classes propagate ``NaN``
    through the whole result otherwise, per direct inspection of the
    installed package (a single ``NaN`` input sample makes every stat
    ``NaN``, not just the entries touching it).

    Parameters
    ----------
    values : numpy.ndarray
        1-D array of epoch-level values (e.g. one window's ``enmo``,
        ``steps``, or ``hr_avg`` column), possibly containing ``NaN``.
    include_entropy : bool, optional
        Also compute ``skdh.features.lib.SignalEntropy``. Default ``False``.
        **Experimental / diagnostic only** -- the estimate is scale-invariant
        and depends on the number of valid samples, so it is not comparable
        across windows with different wear time and is deliberately absent
        from ``schema.py``'s windowed feature table. See this module's
        docstring for the measurements and the redesign paths.

    Returns
    -------
    dict[str, float]
        ``{"mean":..., "sd":..., "cv":...}``, plus ``"entropy"`` when
        ``include_entropy`` is set. All ``NaN`` if no valid (non-``NaN``)
        samples remain. ``sd`` (and ``entropy``) are ``NaN`` with exactly
        one valid sample (undefined, matching skdh's own behavior) and
        ``mean`` is that single value. ``cv`` is ``NaN`` wherever
        ``mean == 0`` (undefined ratio).
    """
    values = np.asarray(values, dtype=float)
    valid = values[~np.isnan(values)]

    if valid.size == 0:
        result = {"mean": np.nan, "sd": np.nan, "cv": np.nan}
        if include_entropy:
            result["entropy"] = np.nan
        return result

    mean_val = float(np.mean(valid))
    entropy_val = np.nan

    if valid.size == 1:
        # Short-circuit before calling skdh: StdDev's ddof=1 variance divides
        # by zero here and would emit a numpy runtime warning for a result
        # that is NaN either way.
        sd_val = np.nan
    else:
        bank = Bank()
        features = [StdDev()]
        if include_entropy:
            features.append(SignalEntropy())
        bank.add(features)

        computed = bank.compute(valid, fs=1.0, axis=-1)
        sd_val = float(computed[0])
        if include_entropy:
            entropy_val = float(computed[1])

    result = {
        "mean": mean_val,
        "sd": sd_val,
        "cv": sd_val / mean_val if mean_val != 0 else np.nan,
    }
    if include_entropy:
        result["entropy"] = entropy_val
    return result
