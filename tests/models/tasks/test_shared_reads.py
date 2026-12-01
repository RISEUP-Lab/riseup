"""A matched task's two builds read the split, the label file and the coverage table once (``support.SharedReads``).

``models.experiment.plan_experiment`` builds a matched task twice, its unmatched units and then its
matched ones, and each build read the same split, label file and coverage table and placed the
same unit grid. A holder passed to both builds hands the second what the first read. These tests
hold that the holder is taken once, by the task it was filled for, and that its key sets ``matched``
aside and nothing else.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd

from riseup.models.tasks import support
from tests.models.tasks.test_support import _spec

#: A root's path, which the key holds; nothing is read from it.
ROOT = Path("root")


def test_a_holder_is_taken_once_and_only_for_its_key():
    holder = support.SharedReads()
    assert holder.take(("a",)) is None
    holder.put(("a",), coverage="held")
    assert holder.take(("b",)) is None  # another task's build reads its own
    assert holder.take(("a",)) == {"coverage": "held"}
    assert holder.take(("a",)) is None  # taken: held no longer


def test_the_key_sets_matched_aside_and_nothing_else():
    one = _spec(matched=True)
    key = support._shared_key(ROOT, one, filesystem=None, byte_budget=None, force_full_read=False)
    assert key == support._shared_key(ROOT, _spec(), filesystem=None, byte_budget=None, force_full_read=False)
    assert key != support._shared_key(ROOT, _spec(split="other"), filesystem=None, byte_budget=None,
                                      force_full_read=False)
    assert key != support._shared_key(ROOT, one, filesystem=None, byte_budget=1, force_full_read=False)


# --- the first-day rows a run's calendar inputs read instead of the coverage table ---------------------------------


def _coverage():
    return pd.DataFrame({
        "participant_id": pd.array(["b", "a", "a", "b", "b", "c", "c"], dtype="string"),
        "session_id": pd.array(["s1", None, None, "s2", "s1", None, None], dtype="string"),
        "date": pd.to_datetime(["2024-03-02", "2024-01-05", "2024-01-04", "2024-03-01", "2024-03-01", None, None]),
        "first_epoch": pd.to_datetime(["2024-03-02 00:00"] * 7),
        "last_epoch_end": pd.to_datetime(["2024-03-03 00:00"] * 7),
        "n_epochs": 24, "epoch_length_s": 3600,
    })


def test_the_first_day_rows_give_every_first_day_the_whole_table_gives():
    from riseup.models.data import tabular

    coverage = _coverage()
    rows = support.first_day_rows(coverage)
    # b's first day is recorded by two sessions; c has no date at all and stays, without a first day.
    assert sorted(rows["participant_id"].tolist()) == ["a", "b", "b", "c", "c"]
    pd.testing.assert_series_equal(tabular.first_days(rows), tabular.first_days(coverage))


def test_first_day_coverage_serves_the_kept_rows_or_reads_the_table(monkeypatch):
    from riseup.models.data import tabular

    coverage = _coverage()
    kept = support.TaskUnits(spec=_spec(), units=pd.DataFrame(), units_hash="", counts=pd.DataFrame(),
                             labelling_id="", label_source_version="", assignment_hash="", fold_assignment_hash="",
                             matching_hash=None, n_folds=0, label_spans_off_record=0,
                             first_day_rows=support.first_day_rows(coverage))
    monkeypatch.setattr(support, "read_coverage", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    served = support.first_day_coverage(kept, "unused", participant_ids=["a", "c"])
    assert set(served["participant_id"]) == {"a", "c"}
    pd.testing.assert_series_equal(tabular.first_days(served),
                                   tabular.first_days(coverage.loc[coverage["participant_id"].isin(["a", "c"])]))

    monkeypatch.setattr(support, "read_coverage", lambda root, length, **k: coverage)
    without = dataclasses.replace(kept, first_day_rows=None)
    assert support.first_day_coverage(without, "root", participant_ids=["a"]) is coverage
