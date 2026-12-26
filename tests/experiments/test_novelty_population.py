"""The study population's cold person-years and scored starts for the burden (``experiments.novelty._population``),
on an invented label file: several starts per person, several runs of hot days in one start.
"""

from __future__ import annotations

import types

import pandas as pd
import pytest

from riseup.experiments import novelty
from riseup.models import schema as models_schema
from riseup.preprocessing.outcomes import labels

HOT_PRE = 90


def _rows(spans) -> pd.DataFrame:
    return pd.DataFrame([{"participant_id": person, "label_state": state, "label_start": pd.Timestamp(start),
                          "label_end": pd.Timestamp(end)} for person, state, start, end in spans])


def _plan():
    task = types.SimpleNamespace(labelling="study", classes=(("hot", ("hot_first", "hot_again")), ("cold", ("cold",))),
                                 positive_class="hot", cold_class="cold")
    state = types.SimpleNamespace(hot_window=(HOT_PRE, 0))
    return types.SimpleNamespace(root="unused", filesystem=None, spec=types.SimpleNamespace(task=task),
                                 task_units=types.SimpleNamespace(state=state))


def _population(monkeypatch, spans):
    monkeypatch.setattr(labels, "read_labelling", lambda *a, **k: types.SimpleNamespace(rows=_rows(spans)))
    return novelty._population(_plan())


def test_the_runs_of_one_start_are_one_start_and_a_person_may_hold_several(monkeypatch):
    spans = [
        # Person P, given out of order: a second start a year on, and a first start in two runs of hot days.
        ("P", "hot_again", "2024-03-01", "2024-05-29"),
        ("P", "hot_first", "2023-02-10", "2023-03-31"),
        ("P", "hot_first", "2023-01-01", "2023-01-20"),
        ("P", "cold", "2022-12-22", "2022-12-31"),                       # 10 cold days
        # Person Q: one start in a single run; R: no start, a whole year cold; S: a state of neither class.
        ("Q", "hot_first", "2023-06-01", "2023-08-29"),
        ("R", "cold", "2023-01-01", "2023-12-31"),                       # 365 cold days
        ("S", "left_out", "2023-01-01", "2023-12-31"),
    ]
    years, starts = _population(monkeypatch, spans)
    assert starts == 3                                                   # P's two, Q's one
    assert years == pytest.approx(375 / models_schema.PERSON_YEAR_DAYS)


@pytest.mark.parametrize("days_apart, starts", [(HOT_PRE - 1, 1), (HOT_PRE, 2)])
def test_a_run_begins_a_new_start_from_one_hot_window_after_the_starts_first_run(monkeypatch, days_apart, starts):
    """A start's runs of hot days lie within its hot window, so two runs beginning less than a window apart are one
    start, and a run beginning a whole window after the first is another start's."""
    first = pd.Timestamp("2023-01-01")
    second = first + pd.Timedelta(days=days_apart)
    spans = [("P", "hot_first", first, first + pd.Timedelta(days=5)),
             ("P", "hot_first", second, second + pd.Timedelta(days=5))]
    assert _population(monkeypatch, spans) == (0.0, starts)


def test_two_people_starting_on_the_same_day_are_two_starts(monkeypatch):
    spans = [(person, "hot_first", "2023-01-01", "2023-01-31") for person in ("P", "Q")]
    assert _population(monkeypatch, spans)[1] == 2


def test_no_label_file_gives_no_population(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("no such label file")

    monkeypatch.setattr(labels, "read_labelling", missing)
    assert novelty._population(_plan()) is None
