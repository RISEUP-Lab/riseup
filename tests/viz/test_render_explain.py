"""An explanation's figures (``riseup.viz.render.explain``), and where they are saved.

What it pins, on frames written out by hand in the explanation tables' shape:

- every renderer draws from frames alone and returns a ``Figure``; :func:`explanation_figures` gives one
  importance chart per (method, kind, statistic, output), a beeswarm and a per-person heatmap per method with
  local attributions, and integrated gradients' two heatmaps and a person's map per channel;
- the top *N* inputs are drawn, largest first, and the rest counted;
- a signed scale is the palette's diverging scale, centred on zero; a cell with nothing observed is blank;
- the in-sample mark is on the figure when given;
- ``palette.DIVERGING`` is two arms of matched lightness either side of a grey midpoint;
- ``figures`` saves an explanation's figure under ``figures/explain/<run id>/`` only with its run's id, and
  records it in the sidecar.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from riseup.viz import figures, palette
from riseup.viz.render import explain as render

RUN = "explain-0123456789abcdef"


def _importance() -> pd.DataFrame:
    rows = []
    for i in range(25):
        rows.append({"method": "permutation", "kind": "input", "input": f"x{i:02d}", "output": "case",
                     "statistic": "loss_of_score", "scale": "auroc", "value": 0.3 - 0.01 * i, "ci_low": 0.25 - 0.01 * i,
                     "ci_high": 0.35 - 0.01 * i, "n_people": 40, "n_units": 120})
        rows.append({"method": "shap", "kind": "input", "input": f"x{i:02d}", "output": "case",
                     "statistic": "mean_abs", "scale": "log_odds", "value": 1.0 / (i + 1), "ci_low": np.nan,
                     "ci_high": np.nan, "n_people": 40, "n_units": 120})
    return pd.DataFrame(rows)


def _local() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    start = pd.Timestamp("2031-01-05")
    for unit in range(30):
        for i in range(5):
            rows.append({"method": "shap", "participant_id": f"p{unit % 10:02d}",
                         "window_start": start + pd.Timedelta(7 * unit, "D"),
                         "window_end": start + pd.Timedelta(7 * unit + 7, "D"), "output": "case",
                         "input": f"x{i:02d}", "axis": "input", "position": pd.NA,
                         "value": float(rng.normal(scale=1.0 / (i + 1))),
                         "input_value": np.nan if unit == 0 else float(rng.normal()), "n_observed": pd.NA})
    return pd.DataFrame(rows)


def _gradients() -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2031-01-05")
    for unit in range(4):
        for channel, sign in (("steps", -1.0), ("hr_avg", 0.1)):
            for hour in range(24):
                observed = 0 if (channel == "hr_avg" and hour == 3) else 7
                rows.append({"method": "integrated_gradients", "participant_id": "p00",
                             "window_start": start + pd.Timedelta(7 * unit, "D"),
                             "window_end": start + pd.Timedelta(7 * unit + 7, "D"), "output": "case",
                             "input": channel, "axis": "hour", "position": hour,
                             "value": np.nan if observed == 0 else sign * (hour - 12) / 12, "input_value": np.nan,
                             "n_observed": observed})
            for day in range(7):
                rows.append({"method": "integrated_gradients", "participant_id": "p00",
                             "window_start": start + pd.Timedelta(7 * unit, "D"),
                             "window_end": start + pd.Timedelta(7 * unit + 7, "D"), "output": "case",
                             "input": channel, "axis": "day", "position": day, "value": sign * day,
                             "input_value": np.nan, "n_observed": 24})
    for channel in ("steps", "hr_avg"):
        for position in range(7 * 24):
            rows.append({"method": "integrated_gradients", "participant_id": "p00", "window_start": pd.NaT,
                         "window_end": pd.NaT, "output": "case", "input": channel, "axis": "person_day_hour",
                         "position": position, "value": np.nan if position == 5 else float(position % 24 - 12),
                         "input_value": np.nan, "n_observed": 0 if position == 5 else 4})
    return pd.DataFrame(rows)


def test_every_figure_of_a_run_is_drawn_from_its_frames():
    importance = _importance()
    attributions = pd.concat([_local(), _gradients()], ignore_index=True)
    drawn = render.explanation_figures(importance, attributions, mark=None)
    assert set(drawn) == {
        "importance_permutation_input_loss_of_score_case", "importance_shap_input_mean_abs_case",
        "beeswarm_shap_case", "people_shap_case", "ig_hours_case", "ig_days_case", "ig_person_case_hr_avg",
        "ig_person_case_steps"}
    for figure, about in drawn.values():
        assert isinstance(figure, Figure) and about["renderer"] and isinstance(about["settings"], dict)
        json.dumps(about["settings"])  # a sidecar's plain data


def test_the_top_inputs_are_drawn_largest_first_and_the_rest_counted():
    figure = render.importance_bars(_importance(), method="permutation", kind="input", statistic="loss_of_score",
                                    output="case", top_n=20)
    ax = figure.axes[0]
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[-1] == "x00" and len(labels) == 20  # the largest at the top
    assert any("and 5 more inputs" in t.get_text() for t in ax.texts)


def test_a_signed_scale_is_diverging_and_centred_on_zero_and_a_blank_cell_stays_blank():
    figure = render.hour_channel_heatmap(_gradients(), output="case")
    image = figure.axes[0].images[0]
    assert isinstance(image.norm, TwoSlopeNorm) and image.norm.vcenter == 0.0
    assert image.norm.vmin == -image.norm.vmax
    data = image.get_array()
    assert np.ma.is_masked(data) and data.mask.sum() == 1  # hr_avg at hour 3: nothing observed
    assert image.cmap(0.5)[:3] == pytest.approx(tuple(int(palette.DIVERGING_MIDPOINT[i:i + 2], 16) / 255
                                                      for i in (1, 3, 5)), abs=0.02)
    person = render.person_map(_gradients(), participant_id="p00", channel="steps", output="case")
    assert person.axes[0].images[0].get_array().mask.sum() == 1


def test_the_in_sample_mark_is_on_the_figure():
    mark = "in sample: these people were fitted"
    figure = render.importance_bars(_importance(), method="shap", kind="input", statistic="mean_abs", output="case",
                                    mark=mark)
    assert figure.get_supxlabel() == mark
    assert render.importance_bars(_importance(), method="shap", kind="input", statistic="mean_abs",
                                  output="case").get_supxlabel() == ""


def _lightness(colour: str) -> float:
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_the_diverging_scale_is_two_arms_of_matched_lightness_around_a_grey_midpoint():
    colours = palette.DIVERGING
    assert len(colours) % 2 == 1 and palette.DIVERGING_MIDPOINT == colours[len(colours) // 2]
    half = len(colours) // 2
    blue, red = colours[:half], colours[half + 1:][::-1]
    assert [_lightness(c) for c in blue] == sorted(_lightness(c) for c in blue)  # dark to light toward zero
    for b, r in zip(blue, red):
        assert _lightness(b) == pytest.approx(_lightness(r), rel=0.25)
    assert _lightness(palette.DIVERGING_MIDPOINT) > max(_lightness(c) for c in colours if c != palette.DIVERGING_MIDPOINT)


def test_an_explanations_figure_is_saved_under_its_run_and_names_it(tmp_path):
    figure = render.importance_bars(_importance(), method="shap", kind="input", statistic="mean_abs", output="case")
    targets = figures.save_figure(figure, tmp_path, tab=figures.TAB_EXPLAIN, run_id=RUN, name="importance",
                                  provenance={"figure": "importance_bars"})
    assert targets["png"] == tmp_path / "figures" / "explain" / RUN / "importance.png"
    assert json.loads(targets["json"].read_text(encoding="utf-8"))["run_id"] == RUN
    with pytest.raises(ValueError, match="run's id"):
        figures.figure_dir(tmp_path, figures.TAB_EXPLAIN)
    with pytest.raises(ValueError, match="run_id names"):
        figures.figure_dir(tmp_path, figures.TAB_DATASET, run_id=RUN)
    with pytest.raises(ValueError, match="may not set"):
        figures.save_figure(figure, tmp_path, tab=figures.TAB_EXPLAIN, run_id=RUN, name="x",
                            provenance={"figure": "f", "run_id": "other"})
