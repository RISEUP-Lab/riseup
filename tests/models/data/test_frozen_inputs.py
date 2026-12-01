"""The inputs a source names are frozen: widening one is forbidden, a larger set is a new name.

A fit run's id hashes a source's **text**
(``models.experiment._store_provenance``), not the columns the text resolves to, so a
family that gained a column would hand a model a new input under its old run id, and a
rerun would skip the round as finished. Rather than hashing every source's resolved
columns (which would move every table model's id once), the vocabularies are frozen
here, as literals: the feature families, the window-QC and calendar columns, and the
night summary's nameable columns (with their kinds) and statistics. A change to any of
them fails this test; the remedy is a new name (a new family, a new statistic), never a
wider old one.
"""

from __future__ import annotations

from riseup.models.data import tabular
from riseup.preprocessing import schema
from riseup.preprocessing.windowing import nights


def test_the_feature_families_are_frozen():
    assert tabular.FEATURE_FAMILIES == {
        "cosinor": ("cosinor_profile_mesor", "cosinor_profile_amplitude", "cosinor_profile_acrophase_h",
                    "cosinor_profile_r2", "cosinor_series_mesor", "cosinor_series_amplitude",
                    "cosinor_series_acrophase_h", "cosinor_series_r2"),
        "nonparametric": ("IS", "IV", "L5", "L5_onset", "M10", "M10_onset", "RA"),
        "descriptive": ("mean", "sd", "cv"),
    }


def test_the_window_qc_and_calendar_columns_are_frozen():
    assert tabular.WINDOW_QC_FEATURES == ("n_valid_hours", "valid_hours_fraction", "n_valid_days",
                                          "n_populated_profile_bins", "qc_pass")
    assert tabular.CALENDAR_COLUMNS == ("month_sin", "month_cos", "year", "days_since_first_day")


def test_the_night_vocabulary_is_frozen():
    assert nights.NIGHT_COLUMNS == {
        "TST": "quantity", "WASO": "quantity", "sleep_efficiency": "quantity", "sleep_latency": "quantity",
        "prv_rmssd_mean": "quantity", "prv_sdnn_mean": "quantity",
        "sleep_onset": "clock", "wake_time": "clock", "midpoint": "clock",
    }
    assert nights.NIGHT_STATISTICS == ("mean", "sd", "n")


def test_families_and_columns_are_two_disjoint_vocabularies():
    """A bracket item is a family or a column, never both, so ``[descriptive]`` and ``[mean]`` cannot be confused."""
    columns = [c for cols in tabular.FEATURE_FAMILIES.values() for c in cols]
    assert len(columns) == len(set(columns))
    assert not set(tabular.FEATURE_FAMILIES) & set(columns)
    assert set(columns) <= set(schema.WINDOWED_FEATURE_COLUMNS)
    assert tabular.FEATURE_FAMILY_OF == {c: f for f, cols in tabular.FEATURE_FAMILIES.items() for c in cols}


def test_every_nameable_night_column_is_an_intervals_column():
    assert set(nights.NIGHT_COLUMNS) <= set(schema.SLEEP_EPISODE_COLUMNS)
    assert set(nights.READ_COLUMNS) <= set(schema.SLEEP_EPISODE_COLUMNS)
    assert {c for c, kind in nights.NIGHT_COLUMNS.items() if kind == nights.CLOCK} == {
        c for c in nights.NIGHT_COLUMNS if schema.SLEEP_EPISODE_DTYPES[c].startswith("datetime64")}
