"""Tests for ``tables/reduce.py`` -- the agree-or-null reduction.

The rule these pin is a scientific one, not a convenience: ``<NA>`` means *the
rows disagreed*, never *zero* and never *unknown by default*.
Everything here is pure -- no disk, no data root.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.tables import reduce as reduce_rules
from riseup.preprocessing.tables.reduce import (
    single_or_absent,
    single_or_none,
    single_or_none_by_group,
)


def _s(values):
    return pd.Series(pd.array(values, dtype="string"))


# --- single_or_none ---------------------------------------------------------


def test_agreeing_rows_reduce_to_their_value():
    assert single_or_none(_s(["ses-001", "ses-001", "ses-001"])) == "ses-001"


def test_disagreeing_rows_reduce_to_na():
    assert single_or_none(_s(["ses-001", "ses-002"])) is pd.NA


def test_a_single_row_reduces_to_its_value():
    assert single_or_none(_s(["ses-001"])) == "ses-001"


def test_nulls_do_not_count_as_a_distinct_value():
    # One row said, the other did not. That is agreement, not conflict --
    # otherwise a single gap-filled row would erase a whole day's session.
    assert single_or_none(_s(["ses-001", pd.NA])) == "ses-001"


def test_all_null_reduces_to_na():
    assert single_or_none(_s([pd.NA, pd.NA])) is pd.NA


def test_an_empty_series_reduces_to_na():
    assert single_or_none(_s([])) is pd.NA


def test_the_first_value_is_never_preferred_over_reporting_disagreement():
    # The failure mode this function exists to prevent: picking whichever came
    # first states a fact about the reduced row that is not true.
    assert single_or_none(_s(["ses-001"] * 99 + ["ses-002"])) is pd.NA


# --- single_or_absent -------------------------------------------------------
#
# The same rule, saying WHY it could not claim a value. Only one caller needs
# the distinction -- the device model behind `provenance.compose_source`,
# which has three states rather than two -- which is why
# this is a sibling and `single_or_none`'s deliberate two-reasons-one-answer
# behaviour is left exactly as it is.


def test_agreeing_rows_are_agreed():
    assert single_or_absent(_s(["ses-001", "ses-001"])) == ("ses-001", reduce_rules.AGREED)


def test_disagreeing_rows_are_disagreed():
    assert single_or_absent(_s(["ses-001", "ses-002"])) == (pd.NA, reduce_rules.DISAGREED)


def test_all_null_rows_are_absent_not_disagreed():
    """The distinction the whole function exists for. `single_or_none` gives
    `<NA>` here and for a disagreement, and is right to."""
    assert single_or_absent(_s([pd.NA, pd.NA])) == (pd.NA, reduce_rules.ABSENT)


def test_an_empty_series_is_absent():
    assert single_or_absent(_s([])) == (pd.NA, reduce_rules.ABSENT)


def test_a_null_beside_a_value_is_still_agreed():
    assert single_or_absent(_s(["ses-001", pd.NA])) == ("ses-001", reduce_rules.AGREED)


@pytest.mark.parametrize(
    "values",
    [
        ["ses-001", "ses-001"],
        ["ses-001", "ses-002"],
        ["ses-001", pd.NA],
        [pd.NA, pd.NA],
        [],
        ["ses-001"] * 99 + ["ses-002"],
    ],
)
def test_the_two_forms_never_disagree_about_the_value(values):
    """`single_or_absent` adds a reason and changes no answer. If these two ever
    diverge, one of them has silently become a different rule."""
    value, _ = single_or_absent(_s(values))
    other = single_or_none(_s(values))
    assert (value is pd.NA and other is pd.NA) or value == other


def test_the_reason_agrees_with_the_vectorised_form():
    """`single_or_none_by_group` computes the same three-way split internally
    as `agreed = (hi >= 0) & (lo == hi)`, and does not expose it. Pin that the
    two stories match: a group the vectorised form calls `<NA>` is one this
    function calls disagreed or absent, never agreed."""
    values = _s(["a", "a", "b", "c", pd.NA, pd.NA])
    codes = np.array([0, 0, 1, 1, 2, 2])
    grouped = single_or_none_by_group(values, codes, 3)
    for group in range(3):
        _, reason = single_or_absent(values[codes == group])
        assert (reason == reduce_rules.AGREED) == (grouped.iloc[group] is not pd.NA)
    # ...and the two <NA> groups reached it for different reasons.
    assert single_or_absent(values[codes == 1])[1] == reduce_rules.DISAGREED
    assert single_or_absent(values[codes == 2])[1] == reduce_rules.ABSENT


# --- single_or_none_by_group ------------------------------------------------


def test_groups_reduce_independently():
    values = _s(["a", "a", "b", "c"])
    out = single_or_none_by_group(values, np.array([0, 0, 1, 1]), 2)
    assert out.iloc[0] == "a"
    assert out.iloc[1] is pd.NA


def test_a_group_with_no_rows_gets_na():
    out = single_or_none_by_group(_s(["a"]), np.array([0]), 3)
    assert list(out.isna()) == [False, True, True]


def test_groups_are_not_confused_by_shared_values():
    # Group 1 and group 2 both hold "a"; neither may leak into group 0.
    values = _s(["x", "y", "a", "a"])
    out = single_or_none_by_group(values, np.array([0, 0, 1, 2]), 3)
    assert out.iloc[0] is pd.NA
    assert out.iloc[1] == "a"
    assert out.iloc[2] == "a"


def test_nulls_are_ignored_per_group_too():
    values = _s(["a", pd.NA, pd.NA, pd.NA])
    out = single_or_none_by_group(values, np.array([0, 0, 1, 1]), 2)
    assert out.iloc[0] == "a"
    assert out.iloc[1] is pd.NA


def test_the_result_is_a_string_column():
    out = single_or_none_by_group(_s(["a", "a"]), np.array([0, 0]), 1)
    assert str(out.dtype) == "string"


def test_empty_input_yields_one_na_per_group():
    out = single_or_none_by_group(_s([]), np.array([], dtype="int64"), 2)
    assert len(out) == 2 and out.isna().all()


@pytest.mark.parametrize("n_groups", [0, 1, 4])
def test_the_output_always_has_one_row_per_group(n_groups):
    values = _s(["a"] * n_groups)
    codes = np.arange(n_groups)
    assert len(single_or_none_by_group(values, codes, n_groups)) == n_groups


def test_it_agrees_with_the_scalar_form_on_random_input():
    # The vectorised path is an optimisation, so it must be indistinguishable
    # from looping the scalar one.
    rng = np.random.default_rng(0)
    labels = np.array(["a", "b", "c", None], dtype=object)
    raw = labels[rng.integers(0, 4, size=200)]
    values = pd.Series(pd.array(list(raw), dtype="string"))
    codes = rng.integers(0, 7, size=200)

    fast = single_or_none_by_group(values, codes, 7)
    for g in range(7):
        slow = single_or_none(values[codes == g].reset_index(drop=True))
        if slow is pd.NA:
            assert fast.iloc[g] is pd.NA
        else:
            assert fast.iloc[g] == slow
