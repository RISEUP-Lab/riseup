"""The explanation run's two tables, their gates and their writers (``explain.tables``; ``runs.write_importance``,
``write_attributions``, ``write_explain_metrics``).

What it pins: a conformant row of each table passes and is written and read back unchanged; each rule of a gate
refuses what breaks it (an interval on a row whose statistic has none, half an interval, a statistic on another
method's row, a window on a person's row, a value where nothing was observed); ``metrics.json`` holds exactly its
fields, or ``null``; an explanation's id is a run id (``explain-<h16>``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.explain import tables
from riseup.models.io import runs

RUN = "explain-0123456789abcdef"


def _importance(**changes) -> pd.DataFrame:
    row = {"method": "permutation", "kind": "input", "input": "steps__mean", "output": "case",
           "statistic": "loss_of_score", "scale": "auroc", "value": 0.2, "ci_low": 0.1, "ci_high": 0.3,
           "n_people": 30, "n_units": 90, **changes}
    return pd.DataFrame([row]).astype(tables.IMPORTANCE_DTYPES)[tables.IMPORTANCE_COLUMNS]


def _attribution(**changes) -> pd.DataFrame:
    start = pd.Timestamp("2031-01-05")
    row = {"method": "integrated_gradients", "participant_id": "p001", "window_start": start,
           "window_end": start + pd.Timedelta(7, "D"), "output": "case", "input": "steps", "axis": "hour",
           "position": 3, "value": 0.01, "input_value": np.nan, "n_observed": 7, **changes}
    return pd.DataFrame([row]).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def test_conformant_tables_are_written_and_read_back_unchanged(tmp_path):
    importance, attributions = _importance(), _attribution()
    runs.write_importance(tmp_path, RUN, importance)
    runs.write_attributions(tmp_path, RUN, attributions)
    pd.testing.assert_frame_equal(runs.read_importance(tmp_path, RUN), importance)
    pd.testing.assert_frame_equal(runs.read_attributions(tmp_path, RUN), attributions)
    assert schema.RUN_ID_PATTERN.fullmatch(RUN)


@pytest.mark.parametrize("changes, named", [
    ({"method": "shap", "statistic": "mean_abs", "scale": "log_odds"}, "interval is computed"),
    ({"ci_high": np.nan}, "half an interval"),
    ({"method": "shap"}, "permutation's statistic"),
    ({"value": np.inf}, "not finite"),
    ({"kind": "column"}, "kind holds"),
])
def test_the_importance_gate_refuses_what_breaks_it(changes, named):
    with pytest.raises(schema.SchemaError, match=named):
        tables.assert_importance(_importance(**changes))


@pytest.mark.parametrize("changes, named", [
    ({"value": 0.5, "n_observed": 0}, "no observed slot gets no attribution"),
    ({"value": np.nan}, "not finite"),
    ({"axis": "person_day_hour"}, "carry no window"),
    ({"axis": "input", "method": "integrated_gradients"}, "written by"),
    ({"position": pd.NA}, "position"),
])
def test_the_attributions_gate_refuses_what_breaks_it(changes, named):
    with pytest.raises(schema.SchemaError, match=named):
        tables.assert_attributions(_attribution(**changes))


def test_metrics_json_holds_exactly_its_fields_or_null(tmp_path):
    payload = {"metric": "auroc", "level": "participant", "value": 0.7, "ci_low": 0.6, "ci_high": 0.8,
               "n_people": 30, "n_units": 90}
    runs.write_explain_metrics(tmp_path, RUN, payload)
    assert runs.read_explain_metrics(tmp_path, RUN) == payload
    runs.write_explain_metrics(tmp_path, RUN, None)
    assert runs.read_explain_metrics(tmp_path, RUN) is None
    with pytest.raises(ValueError, match="exactly"):
        runs.write_explain_metrics(tmp_path, RUN, {"metric": "auroc"})
