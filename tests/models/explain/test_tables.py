"""The explanation run's three tables, their gates and their writers (``explain.tables``; ``runs.write_importance``,
``write_attributions``, ``write_effects``, ``write_explain_metrics``).

What it pins: a conformant row of each table passes and is written and read back unchanged; each rule of a gate
refuses what breaks it (an interval on a row whose statistic has none, half an interval, a statistic on another
method's row, a round that is not ``"all"`` or a part, a round's row without its pooled row, an effect method's
row, an occlusion row off its shape, a window on a person's row, a value where nothing was observed; for the
effects, every check of their contract); the empty effects table passes; ``metrics.json`` holds exactly its fields
and optionally each round's score, or ``null``; an explanation's id is a run id (``explain-<h16>``); a piece's own
rows (``assert_piece_importance``) are of one round and each key once, and the attributions gathered from the pieces
(``runs.write_attributions_from_pieces``) refuse a row two pieces hold and read as the frame written whole.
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
           "statistic": "loss_of_score", "round": "all", "scale": "auroc", "value": 0.2, "ci_low": 0.1,
           "ci_high": 0.3, "n_people": 30, "n_units": 90, **changes}
    return pd.DataFrame([row]).astype(tables.IMPORTANCE_DTYPES)[tables.IMPORTANCE_COLUMNS]


def _pooled(*rounds: str) -> pd.DataFrame:
    """A pooled key: its ``"all"`` row and one row per round."""
    return pd.concat([_importance()] + [_importance(round=r) for r in rounds], ignore_index=True)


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
    ({"round": "o1"}, "round holds"),
    ({"round": "01"}, "round holds"),
    ({"round": None}, "null"),
    ({"round": "1"}, "without their pooled row"),
    ({"method": "ale", "statistic": "mean_abs", "scale": "probability", "ci_low": np.nan, "ci_high": np.nan},
     "effects.parquet"),
    ({"method": "occlusion", "statistic": "mean_abs", "scale": "probability", "ci_low": np.nan,
      "ci_high": np.nan}, "occlusion's rows"),
    ({"method": "occlusion", "kind": "group", "statistic": "mean_abs", "scale": "log_odds", "ci_low": np.nan,
      "ci_high": np.nan}, "occlusion's rows"),
])
def test_the_importance_gate_refuses_what_breaks_it(changes, named):
    with pytest.raises(schema.SchemaError, match=named):
        tables.assert_importance(_importance(**changes))


def test_a_pooled_key_holds_its_all_row_and_one_row_per_round():
    tables.assert_importance(_pooled("0", "1", "2"))
    tables.assert_importance(_importance(method="occlusion", kind="group", input="steps", statistic="mean_abs",
                                         scale="probability", ci_low=np.nan, ci_high=np.nan))
    with pytest.raises(schema.SchemaError, match="duplicate"):
        tables.assert_importance(_pooled("0", "0"))
    assert tables.round_label(None) == tables.ROUND_ALL == "all" and tables.round_label(3.0) == "3"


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


def test_occlusion_writes_the_channel_hour_and_day_axes_and_ale_writes_no_attribution():
    for axis, position in (("channel", pd.NA), ("hour", 3), ("day", 1)):
        tables.assert_attributions(_attribution(method="occlusion", axis=axis, position=position))
    with pytest.raises(schema.SchemaError, match="written by"):
        tables.assert_attributions(_attribution(method="occlusion", axis="person_day_hour", window_start=pd.NaT,
                                                window_end=pd.NaT))
    with pytest.raises(schema.SchemaError, match="effects.parquet"):
        tables.assert_attributions(_attribution(method="ale"))


GRID = [1.0, 2.0, 4.0]


def _curve(method: str = "ale", round_: str = "all", *, unit: str | None = None, grid=GRID,
           input_: str = "steps__mean", **changes) -> pd.DataFrame:
    """One curve on ``grid``: an ALE curve (no unit; its bins counted from position 1) or one unit's ICE line."""
    start = pd.Timestamp("2031-01-05")
    rows = []
    for position, x in enumerate(grid):
        ale = method == "ale"
        rows.append({"method": method, "round": round_, "input": input_, "output": "case",
                     "participant_id": None if ale else unit,
                     "window_start": pd.NaT if ale else start, "window_end": pd.NaT if ale else start + pd.Timedelta(7, "D"),
                     "position": position, "x": x, "value": 0.1 * position - 0.1,
                     "spread": 0.05 if ale and position else np.nan, "scale": "probability",
                     "n_units": 4 if ale and position else pd.NA})
    frame = pd.DataFrame(rows)
    for column, value in changes.items():
        frame[column] = value
    return frame.astype(tables.EFFECT_DTYPES)[tables.EFFECT_COLUMNS]


def _effects(*curves: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([_curve(), *curves], ignore_index=True).astype(tables.EFFECT_DTYPES)


def test_conformant_effects_pass_and_are_written_and_read_back_unchanged(tmp_path):
    effects = _effects(_curve(round_="0"), _curve(round_="1"), _curve("ice", "0", unit="p001"),
                       _curve("ice", "1", unit="p002"))
    tables.assert_effects(effects)
    tables.assert_effects(tables.empty_effects())
    runs.write_effects(tmp_path, RUN, effects)
    pd.testing.assert_frame_equal(runs.read_effects(tmp_path, RUN), effects)
    runs.write_effects(tmp_path, RUN, tables.empty_effects())
    assert runs.read_effects(tmp_path, RUN).empty


def _broken_position(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[2, "position"] = 5
    return frame


def _decreasing(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[2, "x"] = 1.5
    return frame


@pytest.mark.parametrize("effects, named", [
    (lambda: _effects().assign(method="pdp").astype(tables.EFFECT_DTYPES), "method holds"),
    (lambda: _effects().assign(scale="log_odds").astype(tables.EFFECT_DTYPES), "scale holds"),
    (lambda: _effects().assign(round="o0").astype(tables.EFFECT_DTYPES), "round holds"),
    (lambda: _effects().assign(output="*").astype(tables.EFFECT_DTYPES), "never"),
    (lambda: _effects().assign(x=np.inf).astype(tables.EFFECT_DTYPES), "x is not finite"),
    (lambda: _effects().assign(value=np.nan).astype(tables.EFFECT_DTYPES), "value"),
    (lambda: _broken_position(_effects()), "grid points are 0, 1"),
    (lambda: _decreasing(_effects()), "strictly increasing"),
    (lambda: _effects(_curve(round_="0", grid=[1.0, 2.0, 5.0])), "one grid"),
    (lambda: _effects(_curve(round_="0", grid=[1.0, 2.0])), "one grid"),
    (lambda: _curve(participant_id="p001").astype(tables.EFFECT_DTYPES), "carries no unit"),
    (lambda: _effects(_curve("ice", "0", unit=None)), "carries its participant"),
    (lambda: _effects(_curve("ice", "0", unit="p 1")), "participant_id"),
    (lambda: _curve(round_="0"), "pooled ALE curve"),
    (lambda: pd.concat([_curve(), _curve(input_="hr__mean", round_="0")], ignore_index=True), "pooled ALE curve"),
    (lambda: _effects().assign(n_units=pd.array([pd.NA, 0, 4], dtype="Int64")), "at least one unit"),
    (lambda: _effects().assign(spread=[np.nan, np.nan, 0.1]), "finite spread"),
    (lambda: _effects().assign(spread=0.1), "NaN and null at position 0"),
    (lambda: _effects(_curve("ice", "0", unit="p001", n_units=2)), "NaN and null at position 0"),
    (lambda: pd.concat([_curve(), _curve()], ignore_index=True), "duplicate"),
])
def test_the_effects_gate_refuses_what_breaks_it(effects, named):
    with pytest.raises(schema.SchemaError, match=named):
        tables.assert_effects(effects())


def test_metrics_json_holds_exactly_its_fields_or_null(tmp_path):
    payload = {"metric": "auroc", "level": "participant", "value": 0.7, "ci_low": 0.6, "ci_high": 0.8,
               "n_people": 30, "n_units": 90}
    runs.write_explain_metrics(tmp_path, RUN, payload)
    assert runs.read_explain_metrics(tmp_path, RUN) == payload
    runs.write_explain_metrics(tmp_path, RUN, None)
    assert runs.read_explain_metrics(tmp_path, RUN) is None
    with pytest.raises(ValueError, match="exactly"):
        runs.write_explain_metrics(tmp_path, RUN, {"metric": "auroc"})


def test_metrics_json_of_a_pooled_explanation_holds_each_rounds_score(tmp_path):
    one = {"value": 0.7, "ci_low": None, "ci_high": None, "n_people": 15, "n_units": 45}
    payload = {"metric": "auroc", "level": "participant", "value": 0.7, "ci_low": 0.6, "ci_high": 0.8,
               "n_people": 30, "n_units": 90, "rounds": {"0": one, "1": one}}
    runs.write_explain_metrics(tmp_path, RUN, payload)
    assert runs.read_explain_metrics(tmp_path, RUN) == payload
    for rounds, named in (({"o0": one}, "str\\(int"), ({"0": {"value": 0.7}}, "exactly"), ({}, "one at least")):
        with pytest.raises(ValueError, match=named):
            runs.write_explain_metrics(tmp_path, RUN, {**payload, "rounds": rounds})
    with pytest.raises(ValueError, match="optionally"):
        runs.write_explain_metrics(tmp_path, RUN, {**payload, "folds": {}})


def test_a_pieces_own_rows_pass_its_gate_and_rows_of_two_rounds_or_a_row_twice_are_refused():
    tables.assert_piece_importance(_importance(round="0"))  # no pooled row: it is written once every piece is read
    with pytest.raises(schema.SchemaError, match="one round"):
        tables.assert_piece_importance(pd.concat([_importance(round="0"), _importance(round="1")], ignore_index=True))
    with pytest.raises(schema.SchemaError):
        tables.assert_piece_importance(pd.concat([_importance(round="0")] * 2, ignore_index=True))


def _piece(tmp_path, label: str, attributions: pd.DataFrame) -> None:
    import pyarrow as pa

    losses = pa.table({"kind": ["input"], "name": ["steps__mean"], "estimate": [0.5], "draws": [[0.4, 0.6]]})
    runs.write_explain_piece(tmp_path, RUN, label, record={"label": label}, importance=_importance(round=label),
                             attributions=attributions, losses=losses)


def test_the_attributions_gathered_from_pieces_read_as_the_table_written_whole(tmp_path):
    first = pd.concat([_attribution(position=h) for h in range(3)], ignore_index=True)
    second = pd.concat([_attribution(participant_id="p002", position=h) for h in range(2)], ignore_index=True)
    _piece(tmp_path, "0", first)
    _piece(tmp_path, "1", second)
    assert runs.explain_pieces_done(tmp_path, RUN) == ["0", "1"]
    assert runs.write_attributions_from_pieces(tmp_path, RUN, ["0", "1"]) == 5
    whole = pd.concat([first, second], ignore_index=True)
    pd.testing.assert_frame_equal(runs.read_attributions(tmp_path, RUN), whole)
    runs.remove_explain_pieces(tmp_path, RUN)
    assert runs.explain_pieces_done(tmp_path, RUN) == []


def test_a_row_two_pieces_hold_is_refused_before_the_attributions_are_written(tmp_path):
    _piece(tmp_path, "0", _attribution())
    _piece(tmp_path, "1", _attribution())
    with pytest.raises(schema.SchemaError, match="attributions"):
        runs.write_attributions_from_pieces(tmp_path, RUN, ["0", "1"])
    assert not (runs.run_dir(tmp_path, RUN) / runs.ATTRIBUTIONS_NAME).exists()
