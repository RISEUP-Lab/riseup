"""The sketch above Study design ⑤'s question: dealt by the library's own draw, never a second one.

``riseup.viz.views.split_example`` deals made-up people into folds with ``splits.draw_split`` and the draw form's
unasked settings (``riseup.run.split.DRAW_DEFAULTS``), makes the hold-out sets with ``splits.default_subset_mapping``,
and restates the nested rounds' rule, which ``viz`` may not import from ``models``. These tests hold each to the
library, and the figure to what it must show.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import splits
from riseup.viz import palette
from riseup.viz.render import mpl
from riseup.viz.views import split_example as example
from riseup.viz.views import split_use


def _drawn() -> pd.DataFrame:
    """The runner's own draw of the made-up people, with its recorded defaults."""
    from riseup.run import split as split_runner

    defaults = split_runner.DRAW_DEFAULTS
    return splits.draw_split(example.example_ids(), pretrain_held_out_fraction=defaults["pretrain_held_out_fraction"],
                             pretrain_select_fraction=defaults["pretrain_select_fraction"], seed=defaults["seed"],
                             n_folds=example.EXAMPLE_FOLDS, fold_rule=defaults["fold_rule"], fractions=None,
                             subset_mapping=splits.default_subset_mapping(example.EXAMPLE_FOLDS))


def test_the_draw_settings_are_the_runners_recorded_defaults():
    from riseup.run import split as split_runner

    assert example.DRAW_SETTINGS == split_runner.DRAW_DEFAULTS


def test_the_people_are_dealt_into_folds_by_the_runners_draw():
    drawn = _drawn().set_index("participant_id")
    sketch = example.split_example(split_use.DESIGNS)
    assert len(sketch.people) == example.EXAMPLE_PEOPLE == 20 and sketch.n_folds == example.EXAMPLE_FOLDS == 5
    assert set(sketch.people) == set(example.example_ids())
    assert [int(drawn.at[p, splits.TASK_FOLD_COLUMN]) for p in sketch.people] == list(sketch.folds)
    assert list(sketch.folds) == sorted(sketch.folds)  # grouped by fold
    assert pd.Series(sketch.folds).value_counts().tolist() == [4] * 5  # dealt: folds differ by one at most
    assert set(drawn["pretrain_set"]) == {"pretrain_held_out"}  # nobody reserved for pre-training


def test_hold_out_is_the_three_sets_made_from_whole_folds():
    sketch = example.split_example([split_use.HOLD_OUT])
    ((design, (row,)),) = sketch.panels
    folds = pd.Series(sketch.folds, index=pd.Index(sketch.people, name="participant_id"))
    made = splits.subsets_from_folds(folds, splits.default_subset_mapping(example.EXAMPLE_FOLDS))
    assert design == split_use.HOLD_OUT and row.roles == tuple(made.astype(str))
    by_fold = {f: r for f, r in zip(sketch.folds, row.roles)}
    assert by_fold == {0: "task_evaluate", 1: "task_select", 2: "task_fit", 3: "task_fit", 4: "task_fit"}


@pytest.mark.parametrize("n_folds", [3, 4, 5, 7])
def test_the_nested_rounds_are_the_libraries(n_folds):
    """``nested_round`` restates ``models.experiment.rounds_for`` under ``inner: "holdout"``."""
    from riseup.models import experiment

    rounds = experiment.rounds_for("nested_cv", n_folds, inner="holdout")
    for k, spec in enumerate(rounds[:-1]):
        mine = example.nested_round(k, n_folds)
        assert mine == {"task_fit": spec.fit_parts, "task_select": (spec.select_part,),
                        "task_evaluate": (spec.evaluate_part,)}
    final = rounds[-1]
    assert final.outer == experiment.FINAL_ROUND and final.fit_parts == tuple(range(n_folds))


def test_nested_cross_validation_rotates_the_evaluation_set_then_keeps_a_model_fitted_on_everyone():
    sketch = example.split_example([split_use.NESTED])
    ((_, rows),) = sketch.panels
    assert [r.label for r in rows] == ["Round 1", "Round 2", "Round 3", "Round 4", "Round 5", "Kept model"]
    evaluated = [p for row in rows[:-1] for p, role in zip(sketch.people, row.roles) if role == "task_evaluate"]
    assert sorted(evaluated) == sorted(sketch.people)  # everyone evaluated once
    for k, row in enumerate(rows[:-1]):
        assert {f for f, role in zip(sketch.folds, row.roles) if role == "task_select"} == {(k + 1) % 5}
    assert set(rows[-1].roles) == {"task_fit"}


def test_describe_puts_everyone_in_clusters_and_panels_follow_the_designs_offered():
    sketch = example.split_example(split_use.DESIGNS)
    assert [d for d, _ in sketch.panels] == list(split_use.DESIGNS)
    (everyone,) = dict(sketch.panels)[split_use.DESCRIBE]
    assert everyone.label == example.EVERYONE_ROW == "Everyone" and set(everyone.roles) == {example.CLUSTERED}
    assert [example.by_fold(d) for d in split_use.DESIGNS] == [True, True, False]
    offered = split_use.designs_offered(["single_split", "nested_cv"])
    assert [d for d, _ in example.split_example(offered).panels] == [split_use.HOLD_OUT, split_use.NESTED]


def test_every_role_has_a_colour_and_a_name_in_the_pages_words():
    assert set(palette.SPLIT_USE) == set(example.ROLES) == set(example.ROLE_WORDS)
    assert [example.ROLE_WORDS[s] for s in splits.TASK_SETS] == ["Training set", "Model-selection set",
                                                               "Evaluation set"]
    assert len(set(palette.SPLIT_USE.values())) == len(palette.SPLIT_USE)
    assert set(palette.SPLIT_USE.values()) <= set(palette.CATEGORICAL)


def test_the_figure_draws_a_panel_per_design_titled_by_its_name_with_its_folds_and_rows():
    fig = mpl.split_example_figure(example.split_example(split_use.DESIGNS))
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == ["Hold-out", "Nested cross-validation", "Describe"]
    nested = fig.axes[1]
    assert [t.get_text() for t in nested.get_yticklabels()] == ["Round 1", "Round 2", "Round 3", "Round 4", "Round 5",
                                                                "Kept model"]
    assert [t.get_text() for t in nested.texts] == ["Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4"]
    assert len(nested.patches) == 6 * 20
    # Describe deals nobody into folds: one row, everyone, evenly spaced, with no fold named
    describe = fig.axes[2]
    assert [t.get_text() for t in describe.get_yticklabels()] == ["Everyone"] and len(describe.texts) == 0
    steps = {round(b.get_x() - a.get_x(), 6) for a, b in zip(describe.patches, describe.patches[1:])}
    assert len(describe.patches) == 20 and len(steps) == 1
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == ["Training set", "Model-selection set", "Evaluation set",
                                                         "Put in clusters"]
    two = mpl.split_example_figure(example.split_example([split_use.HOLD_OUT, split_use.NESTED]))
    assert [t.get_text() for t in two.legends[0].get_texts()] == ["Training set", "Model-selection set",
                                                                 "Evaluation set"]


def test_the_figure_is_narrow_enough_for_a_phone_and_its_panels_line_up():
    fig = mpl.split_example_figure(example.split_example(split_use.DESIGNS))
    assert fig.get_size_inches()[0] <= 5.0
    fig.canvas.draw()
    lefts = {round(ax.get_position().x0, 3) for ax in fig.axes}
    widths = {round(ax.get_position().width, 3) for ax in fig.axes}
    assert len(lefts) == 1 and len(widths) == 1


def test_the_caption_says_it_is_made_up_and_how_the_nested_rounds_are_drawn():
    caption = split_use.sketch_caption(n_people=example.EXAMPLE_PEOPLE, n_folds=example.EXAMPLE_FOLDS, nested=True)
    assert caption == (
        "A made-up dataset of 20 people, not your data, dealt into 5 folds by the same code that deals a real split. "
        "Under nested cross-validation each round's model-selection set is drawn as the next fold; the other way, "
        "cross-validation over the remaining folds, is chosen on the Models tab. The kept model learns from every "
        "fold; how well it does is what the rounds measured on people they had not seen.")
    assert "nested" not in split_use.sketch_caption(n_people=20, n_folds=5, nested=False)
