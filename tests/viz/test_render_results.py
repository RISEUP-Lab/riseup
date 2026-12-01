"""The Results tab's figures (``viz.render.mpl``), drawn from frames, and saved under ``figures/analyse/``
(the folder keeps the tab's old name, so figures saved before the move stay together)."""

from __future__ import annotations

import json

import pandas as pd
from matplotlib.figure import Figure

from riseup.viz import figures
from riseup.viz.render import mpl


def _roc() -> pd.DataFrame:
    return pd.DataFrame({"class": ["case"] * 3, "false_positive_rate": [0.0, 0.5, 1.0],
                         "true_positive_rate": [0.0, 0.8, 1.0], "threshold": [1.0, 0.5, 0.0], "n": 10,
                         "n_positive": 4})


def test_a_roc_figure_says_what_it_is_drawn_from():
    fig = mpl.roc_figure(_roc(), title="logreg: ROC")
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert ax.get_title(loc="left") == "case: 4 of 10"
    assert ax.get_xlim() == (0.0, 1.0)


def test_a_roc_figure_of_nothing_says_so():
    empty = _roc().iloc[0:0]
    assert "one group only" in mpl.roc_figure(empty, title="t").axes[0].get_title(loc="left")


def test_a_calibration_and_a_predicted_observed_figure_draw():
    calibration = pd.DataFrame({"mean_predicted": [0.1, 0.5, 0.9], "observed": [0.2, 0.4, 0.8], "n": 30})
    assert "30 recording sessions in 3 bins" in mpl.calibration_figure(
        calibration, title="t", units="recording sessions").axes[0].get_title(loc="left")
    pairs = pd.DataFrame({"observed": [1.0, 2.0, 3.0], "predicted": [1.5, 2.0, 2.5]})
    assert "3 visits scored" in mpl.predicted_observed_figure(
        pairs, title="t", units="visits").axes[0].get_title(loc="left")


def test_a_results_figure_is_saved_under_its_own_folder_with_its_record(tmp_path):
    fig = mpl.roc_figure(_roc(), title="logreg: ROC")
    written = figures.save_figure(fig, tmp_path, tab=figures.TAB_ANALYSE, name="ex-0123456789abcdef_logreg_roc",
                                  provenance={"figure": "roc_figure", "inputs": {"analysis_id": "ex-0123456789abcdef",
                                                                                 "rung": "logreg"}})
    assert (tmp_path / "figures" / "analyse" / "ex-0123456789abcdef_logreg_roc.png").exists()
    sidecar = json.loads((tmp_path / "figures" / "analyse" / "ex-0123456789abcdef_logreg_roc.json").read_text(encoding="utf-8"))
    assert "png" in written
    assert (sidecar["tab"], sidecar["figure"], sidecar["inputs"]["rung"]) == ("analyse", "roc_figure", "logreg")
