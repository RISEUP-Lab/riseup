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
  records it in the sidecar;
- a bar with no interval claims nothing, in a colour that is none of the evidence states'; the legend states the
  whole evidence rule, names both intervals, and draws the interval across the parts where it is given;
- two channel maps given one limit share a colour scale; ALE panels share one vertical scale; the beeswarm's value
  ramp is not blue; the per-person heatmap names its inputs on top and its people in :func:`heatmap_people`'s order;
- the words on a figure are a reader's: a window, a push, "towards <output>", never "unit", "attribution" or
  "pooled"; and no tick reads "−0";
- each figure the Explain tab draws from local attributions is the same image drawn from the slice of the table it
  shows, of the columns it reads alone (``models.io.runs.read_attribution_slice``,
  ``ATTRIBUTION_COLUMNS_READ``), as from the whole table, on a file written whole.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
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


# --- the spread across rounds, feature effects, occlusion ---------------------------------------------------


def test_the_runners_figures_draw_the_pooled_rows_only_and_the_effects_when_given(tmp_path):
    from tests.viz import _explanation_runs as er

    importance, attributions, effects = er.table_importance(), er.table_attributions(), er.table_effects()
    drawn = render.explanation_figures(importance, attributions, effects=effects)
    assert "ale_case" in drawn and drawn["ale_case"][1]["settings"]["inputs"] == list(er.INPUTS[:2])
    bars = drawn[next(n for n in drawn if n.startswith("importance_permutation_input"))][0]
    labels = [t.get_text() for t in bars.axes[0].get_yticklabels()]
    assert len(labels) == len(set(labels)) == len(er.INPUTS)  # one bar per input: the pooled row, never a round's
    assert render.explanation_figures(importance, attributions).keys() == drawn.keys() - {"ale_case"}
    network = render.explanation_figures(er.network_importance(), er.network_attributions())
    assert {"occlusion_hour_case", "occlusion_day_case", "ig_hours_case", "ig_days_case"} <= set(network)


def _rgb(colour: str) -> tuple[float, ...]:
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))


def test_an_importance_chart_draws_each_round_the_evidence_and_the_controls_reading():
    """Each bar in the colour of its evidence state; the legend names the states drawn, each round and the control's
    one draw of chance, and never a chance level."""
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    pooled, rounds, chance = view.importance_view(er.table_importance(), method="permutation", kind="input",
                                                  statistic="loss_of_score", output="*",
                                                  control=er.table_importance(control=True))
    words = view.evidence_words()
    figure = render.importance_rounds(pooled, rounds, chance=chance, axis="drop in AUROC", title="t", subtitle="s",
                                      evidence_words=words)
    ax = figure.axes[0]
    bars = list(ax.patches)
    grey = [b for b in bars if b.get_facecolor()[:3] == pytest.approx(_rgb(palette.AXIS), abs=0.01)]
    full = [b for b in bars if b.get_facecolor()[:3] == pytest.approx(_rgb(palette.CATEGORICAL[0]), abs=0.01)]
    assert len(bars) == len(er.INPUTS) and len(grey) == int((pooled["evidence"] == view.NO_EVIDENCE).sum()) >= 1
    assert len(full) == int((pooled["evidence"] == view.RELIED_ON).sum()) >= 1
    dots = [c for c in ax.collections if len(c.get_offsets()) == len(rounds)]
    assert dots  # each round a dot
    labels = [t.get_text() for t in figure.legends[0].get_texts()]
    assert "the permutation control, with its whisker (one draw of chance)" in labels
    assert words[view.RELIED_ON] in labels and words[view.NO_EVIDENCE] in labels
    assert "each round" in labels and not [label for label in labels if "chance level" in label]


def test_mixed_evidence_is_a_lighter_hatched_shade_of_the_same_colour():
    """Where the interval across the parts is shown and the two intervals disagree, the bar is the lighter shade with
    a hatch, so it does not rest on colour alone; the legend names only the states drawn."""
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    pooled, rounds, _ = view.importance_view(er.table_importance(), method="permutation", kind="input",
                                             statistic="loss_of_score", output="*")
    mixed = pooled.assign(evidence=[view.MIXED] + [view.RELIED_ON] * (len(pooled) - 1))
    words = view.evidence_words(across_rounds=True)
    figure = render.importance_rounds(mixed, rounds, axis="drop in AUROC", title="t", subtitle="s",
                                      evidence_words=words)
    bars = list(figure.axes[0].patches)
    lighter = [b for b in bars if b.get_facecolor()[:3] == pytest.approx(_rgb(palette.SEQUENTIAL[2]), abs=0.01)]
    assert len(lighter) == 1 and lighter[0].get_hatch() == render.STATE_HATCHES[view.MIXED]
    labels = [t.get_text() for t in figure.legends[0].get_texts()]
    assert words[view.MIXED] in labels and words[view.RELIED_ON] in labels
    # The legend is the whole rule: every state, in the rule's order, the one no bar has included.
    assert [label for label in labels if label in words.values()] == list(words.values())
    assert render.STATE_COLOURS[view.MIXED] == palette.SEQUENTIAL[2]
    assert render.STATE_COLOURS[view.RELIED_ON] == palette.CATEGORICAL[0]
    assert render.STATE_COLOURS[view.NO_EVIDENCE] == palette.AXIS


def test_ale_curves_ice_and_dependence_are_drawn_from_their_frames():
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    effects = er.table_effects()
    deciles = {name: view.deciles(effects, input=name, output="case") for name in er.INPUTS[:2]}
    figure = render.ale_curves(effects, inputs=list(er.INPUTS[:2]), output="case",
                               axis="change in the predicted probability", deciles=deciles)
    first = figure.axes[0]
    assert len(first.lines) == 3 + 1 + 1 + 9  # three rounds, the pooled curve, zero, nine decile ticks
    assert max(line.get_linewidth() for line in first.lines) == pytest.approx(2.2)  # the pooled curve, bold
    labels = [t.get_text() for t in figure.legends[0].get_texts()]
    # The band is named for what it is, how much windows differ; the rounds' curves are the curve's uncertainty.
    assert render.ALE_BAND_LABEL in labels and render.ALE_ROUNDS_LABEL in labels
    assert "how much windows differ" in render.ALE_BAND_LABEL and "not how sure the curve is" in render.ALE_BAND_LABEL
    assert render.ALE_POOLED_LABEL in labels and not [label for label in labels if "pooled" in label]
    bare = render.ale_curves(effects.loc[effects["round"] == "all"], inputs=list(er.INPUTS[:2]), output="case",
                             axis="change in the predicted probability")
    labels = [t.get_text() for t in bare.legends[0].get_texts()]
    assert render.ALE_ROUNDS_LABEL not in labels and "ticks: the input's deciles" not in labels  # only marks drawn
    assert render.ALE_BAND_LABEL in labels
    ice = render.ice_panel(effects, input=er.INPUTS[0], output="case", axis="change in the predicted probability")
    assert len(ice.axes[0].lines) == 4 + 1 + 1  # four windows, the pooled ALE curve, zero
    pooled = ice.axes[0].lines[4].get_ydata()
    assert pooled[0] == 0.0  # the pooled curve moved to start where the lines start
    rounds = {pid: pid[1] for pid in er.people()}
    dependence = render.shap_dependence(er.table_attributions(), input=er.INPUTS[0], output="case",
                                        axis="push on the predicted log-odds", rounds=rounds)
    assert len(dependence.axes[0].collections) == 3  # one colour and mark per round
    assert "SHAP value" not in dependence.axes[0].get_ylabel()


def test_an_occlusion_map_names_its_removal_and_blanks_what_was_not_observed():
    from tests.viz import _explanation_runs as er

    figure = render.channel_heatmap(er.network_attributions(), method="occlusion", axis="hour", output="case")
    ax = figure.axes[0]
    assert "marked missing" in ax.get_title(loc="left") and figure.get_suptitle().startswith("Occlusion")
    assert ax.images[0].get_array().mask.sum() == 1  # hr_avg at 3 o'clock
    gradients = render.channel_heatmap(er.network_attributions(), method="integrated_gradients", axis="day",
                                       output="case")
    assert "training mean" in gradients.axes[0].get_title(loc="left")


# --- the review's fixes: colours, both intervals, shared scales, words --------------------------------------


def test_a_bar_with_no_interval_claims_nothing_in_a_colour_of_its_own():
    """SHAP's bars (no interval) are drawn in none of the evidence states' colours, and the legend names the bar,
    not a state."""
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    no_interval = render.STATE_COLOURS[view.NO_INTERVAL]
    assert no_interval not in {render.STATE_COLOURS[s] for s in (view.RELIED_ON, view.MIXED, view.NO_EVIDENCE)}
    assert no_interval == palette.CATEGORICAL[1]
    pooled, rounds, _ = view.importance_view(er.table_importance(), method="shap", kind="input",
                                             statistic="mean_abs", output="case")
    assert set(pooled["evidence"]) == {view.NO_INTERVAL}
    figure = render.importance_rounds(pooled, rounds, axis="mean size of the push", title="t", subtitle="s")
    bars = list(figure.axes[0].patches)
    assert bars and all(b.get_facecolor()[:3] == pytest.approx(_rgb(no_interval), abs=0.01) for b in bars)
    legend = figure.legends[0]
    labels = [t.get_text() for t in legend.get_texts()]
    assert "all rounds (the mean)" in labels and not set(labels) & set(view.evidence_words(across_rounds=True).values())
    patch = legend.legend_handles[labels.index("all rounds (the mean)")]
    assert patch.get_facecolor()[:3] == pytest.approx(_rgb(no_interval), abs=0.01)


def test_both_intervals_are_drawn_and_named_where_the_interval_across_the_parts_is_given():
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    pooled, rounds, _ = view.importance_view(er.table_importance(), method="permutation", kind="input",
                                             statistic="loss_of_score", output="*")
    words = view.evidence_words(across_rounds=True)
    plain = render.importance_rounds(pooled, rounds, axis="drop", title="t", subtitle="s", evidence_words=words)
    labels = [t.get_text() for t in plain.legends[0].get_texts()]
    assert "interval over people" in labels and "interval across the parts" not in labels  # no columns: not drawn
    across = pooled.assign(across_low=pooled["value"] - 0.2, across_high=pooled["value"] + 0.2)
    across.loc[0, ["across_low", "across_high"]] = np.nan  # not shown on this row
    figure = render.importance_rounds(across, rounds, axis="drop", title="t", subtitle="s", evidence_words=words)
    ax = figure.axes[0]
    labels = [t.get_text() for t in figure.legends[0].get_texts()]
    assert "interval over people" in labels and "interval across the parts" in labels
    dashed = [c for c in ax.collections if c.get_linestyle() and c.get_linestyle()[0][1] is not None
              and len(c.get_segments()) == len(across) - 1]
    assert dashed  # one dashed line per row that has the interval
    lows = sorted(min(seg[:, 0]) for seg in dashed[0].get_segments())
    assert lows == pytest.approx(sorted((across["value"] - 0.2).iloc[1:].to_numpy()))


def test_two_channel_maps_given_one_limit_share_a_colour_scale():
    from tests.viz import _explanation_runs as er

    attributions = er.network_attributions()
    occluded = attributions["method"] == "occlusion"
    attributions.loc[occluded, "value"] = attributions.loc[occluded, "value"] / 2  # a smaller grid than the other's
    limits = {m: render.channel_limit(attributions, method=m, axis="day", output="case")
              for m in ("integrated_gradients", "occlusion")}
    assert all(v > 0 for v in limits.values()) and limits["integrated_gradients"] != limits["occlusion"]
    own = render.channel_heatmap(attributions, method="occlusion", axis="day", output="case")
    assert own.axes[0].images[0].norm.vmax == pytest.approx(limits["occlusion"])  # alone: its own largest value
    shared = max(limits.values())
    norms = [render.channel_heatmap(attributions, method=m, axis="day", output="case", limit=shared).axes[0]
             .images[0].norm for m in limits]
    assert [(n.vmin, n.vmax) for n in norms] == [(-shared, shared)] * 2
    assert render.channel_limit(attributions, method="occlusion", axis="day", output="nobody") == 0.0
    small = render.channel_heatmap(attributions, method="occlusion", axis="day", output="case", limit=1e-9)
    assert small.axes[0].images[0].norm.vmax == pytest.approx(limits["occlusion"])  # never clipped below its own


def test_point_ticks_are_drawn_and_named_apart_from_decile_ticks():
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    effects = er.counted(er.table_effects(), er.INPUTS[0])
    deciles, points = view.ale_ticks(effects, inputs=list(er.INPUTS[:2]), output="case")
    figure = render.ale_curves(effects, inputs=list(er.INPUTS[:2]), output="case",
                               axis="change in the predicted probability", deciles=deciles, points=points)
    counted, other = figure.axes[:2]
    ticks = [line for line in counted.lines if line.get_linewidth() == pytest.approx(2.0)]
    assert sorted(line.get_xdata()[0] for line in ticks) == [0.0, 1.0, 2.0, 3.0, 4.0]  # one tick at each point
    assert len(counted.lines) == 3 + 1 + 1 + 5 and len(other.lines) == 3 + 1 + 1 + 9  # points here, deciles there
    labels = [t.get_text() for t in figure.legends[0].get_texts()]
    assert render.ALE_POINTS_LABEL in labels and render.ALE_DECILES_LABEL in labels
    only = render.ale_curves(effects, inputs=[er.INPUTS[0]], output="case", axis="change in the predicted probability",
                             deciles={er.INPUTS[0]: [0.4]}, points={er.INPUTS[0]: points[er.INPUTS[0]]})
    labels = [t.get_text() for t in only.legends[0].get_texts()]
    assert render.ALE_POINTS_LABEL in labels and render.ALE_DECILES_LABEL not in labels  # points replace deciles
    assert len(only.axes[0].lines) == 3 + 1 + 1 + 5


def test_ale_panels_share_one_vertical_scale():
    from tests.viz import _explanation_runs as er

    figure = render.ale_curves(er.table_effects(), inputs=list(er.INPUTS[:2]), output="case",
                               axis="change in the predicted probability")
    first, second = figure.axes[:2]
    assert first.get_ylim() == second.get_ylim()
    assert first.get_ylabel() and not second.get_ylabel()  # labelled once per row
    assert "case" in figure.get_suptitle() and "Feature" not in figure.get_suptitle()


def test_the_beeswarm_colours_values_in_violet_not_the_blue_of_relied_on():
    figure = render.beeswarm(_local(), method="shap", output="case", scale="log_odds")
    ramp = [c for c in figure.axes[0].collections if c.get_array() is not None][0].get_cmap()
    assert ramp(1.0)[:3] == pytest.approx(_rgb(palette.SLEEP_STAGE["asleep"].colour), abs=0.01)
    assert ramp(0.0)[:3] == pytest.approx(_rgb(palette.SLEEP_STAGE["awake_in_spt"].colour), abs=0.01)
    blues = [_rgb(c) for c in palette.SEQUENTIAL]
    assert not any(ramp(0.0)[:3] == pytest.approx(b, abs=0.02) or ramp(1.0)[:3] == pytest.approx(b, abs=0.02)
                   for b in blues)
    assert figure.get_suptitle() == "SHAP: each window's pushes"
    assert figure.axes[0].get_xlabel() == "push towards case (log-odds)"


def test_the_per_person_heatmap_names_its_inputs_on_top_and_draws_heatmap_peoples_order():
    local = _local()
    people = render.heatmap_people(local, method="shap", output="case", max_people=4)
    assert len(people) == 4 and len(set(people)) == 4
    everyone = render.heatmap_people(local, method="shap", output="case")
    assert everyone[:4] == people and len(everyone) == local["participant_id"].nunique()
    figure = render.person_heatmap(local, method="shap", output="case", max_people=4, scale="log_odds")
    ax = figure.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == people  # the picker can open on the first row
    ticks = ax.xaxis.get_major_ticks()
    assert all(tick.label2.get_visible() for tick in ticks)
    assert [tick.label2.get_text() for tick in ticks] == [tick.label1.get_text() for tick in ticks]
    bar = figure.axes[-1]
    assert bar.get_ylabel().startswith("mean push (log-odds)")
    assert "4 of 10 people" in ax.get_title(loc="left")  # the people left out are counted once, in the subtitle
    assert not any("more people" in t.get_text() for t in ax.texts)


def test_the_rounds_of_a_dependence_plot_are_named_in_a_titled_legend():
    from tests.viz import _explanation_runs as er

    rounds = {pid: pid[1] for pid in er.people()}
    figure = render.shap_dependence(er.table_attributions(), input=er.INPUTS[0], output="case",
                                    axis="push towards case (log-odds)", rounds=rounds)
    legend = figure.legends[0]
    assert [t.get_text() for t in legend.get_texts()] == ["round 0", "round 1", "round 2"]
    assert "model predicted it" in legend.get_title().get_text()


def test_the_words_on_every_figure_are_a_readers():
    """No "unit", "attribution" or "pooled" on a figure; a category's output is a direction, "towards case"; one
    number over every output names no direction. The outputs without a direction are the models' own."""
    from riseup.models import schema
    from riseup.models.explain import tables
    from tests.viz import _explanation_runs as er

    assert render._NO_DIRECTION == {tables.ALL_OUTPUTS, schema.REGRESSION_OUTPUT}
    attributions = pd.concat([_local(), _gradients()], ignore_index=True)
    drawn = [figure for figure, _ in render.explanation_figures(_importance(), attributions).values()]
    drawn += [figure for figure, _ in render.explanation_figures(er.table_importance(), er.table_attributions(),
                                                                 effects=er.table_effects()).values()]
    drawn += [render.channel_heatmap(er.network_attributions(), method=m, axis=a, output="case")
              for m in ("integrated_gradients", "occlusion") for a in ("hour", "day")]
    drawn.append(render.ice_panel(er.table_effects(), input=er.INPUTS[0], output="case", axis="change"))
    for figure in drawn:
        texts = [figure.get_suptitle()] + [t.get_text() for leg in figure.legends for t in leg.get_texts()]
        for ax in figure.axes:
            texts += [ax.get_title(loc="left"), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts]
        # "(its own units)" is an input's units of measurement, not the internal "unit" (a window).
        words = " ".join(texts).lower().replace("(its own units)", "")
        for internal in ("unit", "attribution", "pooled", "masked slot", "output case"):
            assert internal not in words, (internal, figure.get_suptitle())
    occlusion = render.channel_heatmap(er.network_attributions(), method="occlusion", axis="hour", output="case")
    assert occlusion.axes[0].get_title(loc="left") == "average push towards case · each hour of a channel marked missing in turn"
    shuffled = render.importance_bars(_importance(), method="permutation", kind="input", statistic="loss_of_score",
                                      output="*")
    assert "towards" not in shuffled.axes[0].get_title(loc="left")


def test_no_tick_on_a_figure_reads_minus_zero():
    """Values that round to zero, on either side of it, are written 0 on every axis and colour bar."""
    from riseup.viz.views import explain as view
    from tests.viz import _explanation_runs as er

    pooled, rounds, _ = view.importance_view(er.table_importance(), method="permutation", kind="input",
                                             statistic="loss_of_score", output="*")
    near_zero = pooled.assign(value=[-1e-17, 0.0, -0.0, 1e-17] + [0.01] * (len(pooled) - 4),
                              ci_low=-0.02, ci_high=0.02)
    figures_ = [render.importance_rounds(near_zero, rounds.iloc[0:0], axis="drop", title="t", subtitle="s"),
                render.hour_channel_heatmap(_gradients(), output="case")]
    for figure in figures_:
        FigureCanvasAgg(figure).draw()
        for ax in figure.axes:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                text = label.get_text().replace("\u2212", "-")
                assert not (text.startswith("-") and text.lstrip("-").replace(".", "").strip("0") == ""), text


def test_a_chart_of_few_rows_keeps_room_for_its_bars_under_a_long_legend():
    """Two sets of inputs under the full evidence legend: the bars' area is no smaller than the floor, so the rows are
    not squeezed into a strip; more rows make the figure taller."""
    from riseup.viz.views import explain as view

    def chart(n: int):
        names = [f"set{i}" for i in range(n)]
        pooled = pd.DataFrame({"input": names, "value": np.linspace(0.4, 0.0, n), "ci_low": np.linspace(0.3, -0.1, n),
                               "ci_high": np.linspace(0.5, 0.1, n), "across_low": np.linspace(0.2, -0.2, n),
                               "across_high": np.linspace(0.6, 0.2, n),
                               "evidence": [view.RELIED_ON] + [view.NO_EVIDENCE] * (n - 1)})
        rounds = pd.DataFrame({"input": names * 2, "round": ["0"] * n + ["1"] * n, "value": [0.1] * (2 * n)})
        chance = pd.DataFrame({"input": names, "value": [0.0] * n, "ci_low": [-0.05] * n, "ci_high": [0.05] * n})
        return render.importance_rounds(pooled, rounds, chance=chance, axis="drop", title="t", subtitle="s",
                                        evidence_words=view.evidence_words(across_rounds=True))

    small, large = chart(2), chart(8)
    FigureCanvasAgg(small).draw()
    (ax,) = small.axes
    assert ax.get_window_extent().height / small.dpi >= 0.8
    assert large.get_size_inches()[1] > small.get_size_inches()[1]


def _pixels(fig: Figure) -> np.ndarray:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def test_each_figure_the_tab_draws_is_the_same_from_the_slice_it_reads_as_from_the_whole_table(tmp_path):
    """Each renderer selects from the whole table the rows a slice read with filters holds, and reads no column but
    those ``render.ATTRIBUTION_COLUMNS_READ`` names for it, so the image drawn from the slice of those columns alone
    is pixel for pixel the one the whole table draws, and the tab may draw from the slices. The files are written
    whole (``runs.write_attributions``), as every explanation already on disk was."""
    from riseup.models.io import runs
    from tests.viz import _explanation_runs as er

    table, network = er.table_run(tmp_path), er.network_run(tmp_path)

    def sliced(run_id: str, figure: str, **equal: str) -> pd.DataFrame:
        return runs.read_attribution_slice(tmp_path, run_id, columns=render.ATTRIBUTION_COLUMNS_READ[figure],
                                           **equal)

    whole = runs.read_attributions(tmp_path, table)
    name, person = er.INPUTS[0], er.people()[0]
    drawn = [
        (render.shap_dependence(whole, input=name, output=er.OUTPUT, axis="push"),
         render.shap_dependence(sliced(table, "shap_dependence", method="shap", axis="input", input=name,
                                       output=er.OUTPUT), input=name, output=er.OUTPUT, axis="push")),
        (render.person_heatmap(whole, method="shap", output=er.OUTPUT),
         render.person_heatmap(sliced(table, "person_heatmap", method="shap", axis="input", output=er.OUTPUT),
                               method="shap", output=er.OUTPUT)),
        (render.beeswarm(whole.loc[whole["participant_id"] == person], method="shap", output=er.OUTPUT),
         render.beeswarm(sliced(table, "beeswarm", participant_id=person, axis="input", output=er.OUTPUT),
                         method="shap", output=er.OUTPUT)),
    ]
    assert render.heatmap_people(whole, method="shap", output=er.OUTPUT) == render.heatmap_people(
        sliced(table, "heatmap_people", method="shap", axis="input", output=er.OUTPUT), method="shap",
        output=er.OUTPUT)
    whole = runs.read_attributions(tmp_path, network)
    for method in ("integrated_gradients", "occlusion"):
        for axis in ("hour", "day"):
            part = sliced(network, "channel_heatmap", method=method, axis=axis, output=er.OUTPUT)
            assert len(part) and render.channel_limit(whole, method=method, axis=axis, output=er.OUTPUT) == \
                render.channel_limit(sliced(network, "channel_limit", method=method, axis=axis, output=er.OUTPUT),
                                     method=method, axis=axis, output=er.OUTPUT)
            drawn.append((render.channel_heatmap(whole, method=method, axis=axis, output=er.OUTPUT),
                          render.channel_heatmap(part, method=method, axis=axis, output=er.OUTPUT)))
    drawn.append((render.person_map(whole, participant_id=person, channel="steps", output=er.OUTPUT),
                  render.person_map(sliced(network, "person_map", method="integrated_gradients",
                                           axis="person_day_hour", participant_id=person, input="steps",
                                           output=er.OUTPUT), participant_id=person, channel="steps",
                                    output=er.OUTPUT)))
    for from_whole, from_slice in drawn:
        np.testing.assert_array_equal(_pixels(from_whole), _pixels(from_slice))
