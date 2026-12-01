"""Reductions that must not invent a value -- the ``single_or_none`` rule.

Three producers in this package turn many rows into one:
``tables/epochs.aggregate_epochs`` (finer epochs into a coarser grid),
``tables/daily.build_daily_table`` (epochs into a calendar day) and
``windowing/classical.sweep_windows`` (epochs into an analysis window). Each has to
decide what happens to a *descriptive* column carried along by the rows it is
collapsing -- today that is ``session_id``, tomorrow anything else that
identifies where a row came from rather than measuring something.

The rule, already the convention everywhere else in this package
(``provenance.agreed_value``, ``sensors_extraction._reduce``,
``provenance.compose_source``'s second degradation):

    **the one value every row agrees on, else null.**

``<NA>`` therefore means *the rows disagreed*, never *zero* and never *unknown
by default*. A day straddling two deployments has no
single ``session_id``, and picking the first one -- or the modal one, or the
longest-running one -- would state a fact about that day that is not true.

When the two reasons must be told apart
---------------------------------------
For every column the three producers above reduce, "the rows disagreed" and "no
row said" really are the same answer. Exactly one caller has a *third thing to
say* -- the device model behind ``provenance.compose_source``, which has three
states rather than two -- so :func:`single_or_absent` is a **sibling** rather than a widening of the rule.
See its docstring for why that direction, and not the other.

Why this is not ``provenance.agreed_value``
-------------------------------------------
That one takes a ``list[dict]`` and a key, and returns ``None``: the sidecar
form, which every pure ``adapt()`` may import because ``provenance.py``
imports nothing. These take a ``pandas.Series`` and return ``pd.NA``, which is
what a nullable column needs. Same rule, two shapes, and the shapes do not
convert.
"""

import numpy as np
import pandas as pd

__all__ = ["single_or_none", "single_or_absent", "single_or_none_by_group"]

#: The three reasons :func:`single_or_absent` can give for its value. Spelled
#: out as constants because a caller branches on them, and a typo'd string
#: literal in a branch is a silently-never-taken branch.
AGREED: str = "agreed"
DISAGREED: str = "disagreed"
ABSENT: str = "absent"


def single_or_none(values: pd.Series):
    """The one distinct value in ``values``, or ``pd.NA`` if there is not one.

    Nulls are ignored rather than counted as a distinct value: a column that is
    ``["ses-001", <NA>]`` reduces to ``"ses-001"``, because one row simply did
    not say and the other did. An all-null input reduces to ``pd.NA``, which is
    the same answer for a different reason and deliberately indistinguishable
    -- both mean "this reduced row cannot claim a value".

    Parameters
    ----------
    values : pd.Series
        The column being reduced.

    Returns
    -------
    object
        The agreed value, or ``pd.NA``.

    Examples
    --------
    >>> single_or_none(pd.Series(["ses-001", "ses-001"], dtype="string"))
    'ses-001'
    >>> single_or_none(pd.Series(["ses-001", "ses-002"], dtype="string")) is pd.NA
    True
    """
    distinct = pd.unique(values.dropna())
    return distinct[0] if len(distinct) == 1 else pd.NA


def single_or_absent(values: pd.Series) -> tuple[object, str]:
    """:func:`single_or_none`, but saying *why* it could not claim a value.

    Returns the same value that :func:`single_or_none` does, paired with
    :data:`AGREED`, :data:`DISAGREED` or :data:`ABSENT`. The two functions never
    disagree about the value; this one only adds the reason.

    **Why a sibling and not a flag on the original.** ``single_or_none``'s
    ``<NA>`` is deliberately one answer for two reasons, and that is right for
    every column it reduces today: ``session_id`` on a day, a window or a
    coarser epoch, where "the rows disagreed" and "no row said" are equally
    "this reduced row cannot claim a value". Only a caller that has a *third
    thing to say* needs them apart -- and there is exactly one, the device
    model behind ``provenance.compose_source``, which has three states rather
    than two. Widening
    the common rule for the uncommon caller would have made four call sites
    carry a distinction none of them can use.

    **The vectorised form already computes this and does not expose it.**
    :func:`single_or_none_by_group`'s ``agreed = (hi >= 0) & (lo == hi)`` splits
    the same three ways: ``hi < 0`` is :data:`ABSENT` (the group contributed no
    non-null code), ``lo != hi`` is :data:`DISAGREED`. Same rule, three shapes.

    Parameters
    ----------
    values : pd.Series
        The column being reduced.

    Returns
    -------
    tuple
        ``(value, reason)``. ``value`` is the agreed value when ``reason`` is
        :data:`AGREED`, and ``pd.NA`` otherwise.

    Examples
    --------
    >>> single_or_absent(pd.Series(["ses-001", "ses-001"], dtype="string"))
    ('ses-001', 'agreed')
    >>> single_or_absent(pd.Series(["ses-001", "ses-002"], dtype="string"))
    (<NA>, 'disagreed')
    >>> single_or_absent(pd.Series([pd.NA, pd.NA], dtype="string"))
    (<NA>, 'absent')
    """
    distinct = pd.unique(values.dropna())
    if len(distinct) == 1:
        return distinct[0], AGREED
    return pd.NA, ABSENT if len(distinct) == 0 else DISAGREED


def single_or_none_by_group(
    values: pd.Series, codes: np.ndarray, n_groups: int
) -> pd.Series:
    """Vectorised :func:`single_or_none`, one result per group.

    The groupwise form ``aggregate_epochs`` needs: it already holds integer
    group codes from ``groupby(...).ngroup()``, and re-grouping a frame of tens
    of millions of epoch rows to reduce one string column would cost more than
    every numeric channel put together.

    Parameters
    ----------
    values : pd.Series
        The column being reduced, aligned with ``codes``.
    codes : np.ndarray
        Group code per row, in ``[0, n_groups)`` -- ``ngroup()``'s output.
    n_groups : int
        Number of groups, so a group contributing no non-null value still gets
        a row.

    Returns
    -------
    pd.Series
        One value per group, indexed ``0..n_groups-1``, dtype ``string``.
        ``pd.NA`` wherever the group's rows disagreed or were all null.

    Notes
    -----
    Implemented by factorising the values once and comparing the **minimum and
    maximum** factorised code within each group -- ``nunique`` per group would be
    a Python-level loop over the groups.
    """
    out = pd.array([pd.NA] * n_groups, dtype="string")
    if len(values) == 0 or n_groups == 0:
        return pd.Series(out)

    value_codes, uniques = pd.factorize(values, use_na_sentinel=True)
    present = value_codes >= 0
    if not present.any():
        return pd.Series(out)

    group_codes = np.asarray(codes)[present]
    seen = value_codes[present]
    # min == max over a group <=> every non-null row in it carries the same
    # value.
    #
    # `ufunc.at` is numpy's UNBUFFERED path -- an element-by-element indexed
    # loop, which is what makes it correct under repeated indices and what makes
    # it slow.
    #
    # Left as it is, deliberately: nothing has measured it biting. The vendor
    # path has no `session_id`, so AoU barely exercises this at all, and the
    # accelerometer path's groups are small. If a measurement ever shows it
    # matters, the replacement is a groupwise min/max over sorted codes -- NOT
    # `np.fmin.at`, which is the same unbuffered mechanism.
    lo = np.full(n_groups, np.iinfo(np.int64).max, dtype="int64")
    hi = np.full(n_groups, -1, dtype="int64")
    np.minimum.at(lo, group_codes, seen)
    np.maximum.at(hi, group_codes, seen)

    agreed = (hi >= 0) & (lo == hi)
    out[agreed] = pd.array(uniques, dtype="string")[hi[agreed]]
    return pd.Series(out)
