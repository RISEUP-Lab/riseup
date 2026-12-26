"""Draw each model's AUROC of the models demo's nested cross-validation, with its two intervals.

Makes ``docs/user-guide/img/results-intervals.svg``, the figure of the page *Reading the results*,
from the experiment record the models demo writes, so the figure is invented data and can be
rebuilt by anyone. The commands that make the record are the models demo's, run in one folder
with ``group-nested.json`` (``docs/user-guide/examples/``) copied into it::

    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 \\
        --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag \\
        --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python docs/scripts/results_figure.py riseup-demo-models

Each row is one line of the experiment's results table at its pooled fold: the mean of the five
held-out folds' AUROCs, with the interval over people the record holds. Beside it is the corrected
interval across the rounds, which no file holds: it is computed here from the five folds' rows, by
the function the dashboard's Results tab calls, at the record's own level, so the figure shows the
two intervals as the tab does.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Text stays text, and the file is the same each time it is drawn.
matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "riseup-docs"})
import matplotlib.pyplot as plt  # noqa: E402

from riseup import experiments  # noqa: E402
from riseup.experiments import results as experiment_results  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "user-guide" / "img" / "results-intervals.svg"
METRIC = "auroc"
#: The columns naming one pooled row of a results table: the Results tab's key for the corrected interval.
POOLED_KEY = ["rung", "task_set", "stratum", "analysis", "metric"]
#: The procedure row, as the Results tab names it.
PROCEDURE = "overall_choice@rounds"

PEOPLE = "#4C72B0"
ROUNDS = "#C44E52"
INK = "#333333"
MUTED = "#999999"
RULE = "#BBBBBB"


def _tidy(axis) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(RULE)
    axis.tick_params(color=RULE, labelcolor=INK)
    axis.tick_params(axis="y", length=0)


def _label(rung: str, role: str, choice: str) -> str:
    """A row's name as the page writes it: the rung, and what it is where that matters."""
    if rung == PROCEDURE:
        return "the procedure: choose, then test"
    if role == "reference":
        return f"{rung} (trivial baseline)"
    if choice == "chosen_on_its_evaluation_parts":
        return f"{rung} (chosen on the rounds' average)"
    return rung


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_root", help="the models demo folder")
    args = parser.parse_args()

    # The nested cross-validation experiment on the question of `group`, found by its protocol.
    nodes = experiments.recorded_task_nodes(args.data_root)
    node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    view = experiments.experiments_view(args.data_root, node)
    analysis_id = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
    found = experiments.read_experiment(args.data_root, analysis_id)

    _, rows = experiments.headline(found.results, metric=METRIC)
    corrected = experiment_results.corrected_intervals(
        found.results, by=POOLED_KEY, round_column="fold", pooled="all",
        alpha=experiment_results.record_level(found.record))
    corrected = corrected[corrected["metric"] == METRIC].set_index("rung")
    rows = rows.assign(t_low=rows["rung"].map(corrected[experiment_results.CORRECTED_LOW]),
                       t_high=rows["rung"].map(corrected[experiment_results.CORRECTED_HIGH]))

    fig, axis = plt.subplots(figsize=(9, 3.6))
    positions = list(range(len(rows)))[::-1]
    for y, row in zip(positions, rows.itertuples(index=False)):
        axis.plot([row.ci_low, row.ci_high], [y + 0.12] * 2, color=PEOPLE, lw=2.5, solid_capstyle="round")
        axis.plot([row.t_low, row.t_high], [y - 0.12] * 2, color=ROUNDS, lw=2.5, solid_capstyle="round")
        axis.plot([row.value], [y], marker="o", markersize=8, color=INK, markeredgecolor="white",
                  markeredgewidth=1.5, linestyle="none", zorder=3)
        axis.text(1.02, y, f"{row.value:.2f}", ha="left", va="center", fontsize=9, color=INK,
                  transform=axis.get_yaxis_transform())
    axis.axvline(0.5, color=MUTED, lw=1, linestyle=(0, (4, 3)), zorder=0)
    axis.text(0.505, len(rows) - 0.45, "chance", ha="left", va="bottom", fontsize=9, color=MUTED)
    axis.text(1.02, len(rows) - 0.45, "AUROC", ha="left", va="bottom", fontsize=9, color=INK,
              transform=axis.get_yaxis_transform())
    axis.set_yticks(positions)
    axis.set_yticklabels([_label(r.rung, r.role, r.choice) for r in rows.itertuples(index=False)])
    axis.set_ylim(-0.6, len(rows) - 0.1)
    axis.set_xlim(0.4, 0.9)
    axis.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    axis.set_xlabel("AUROC on the held-out folds, the mean of the five folds")
    axis.plot([], [], color=PEOPLE, lw=2.5, label="interval over people")
    axis.plot([], [], color=ROUNDS, lw=2.5, label="corrected interval across the rounds")
    axis.legend(loc="lower center", frameon=False, ncols=2, fontsize=9, bbox_to_anchor=(0.5, -0.36))
    _tidy(axis)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Date": None}, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
