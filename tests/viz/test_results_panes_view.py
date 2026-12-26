"""What ``riseup.viz`` adds for the Results tab's later panes.

- An explanation's figures are listed without being drawn (``figure_choices``), each drawn alone
  (``draw_figure``) exactly as ``explanation_figures`` draws it, and named in a reader's words;
  ``map_people`` lists whom a person's map can be drawn for.
- A clustering's contingency table is drawn with every count written in its cell.
- The explain command is the one the runner parses; the words the panes use exist for every explanation
  method and subset, and for every label-free criterion of a clustering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from riseup.analysis.metrics import clustering as clustering_metrics
from riseup.models.explain import explanations
from riseup.models.explain import tables
from riseup.run import explain as explain_runner
from riseup.viz.render import explain as render
from riseup.viz.render import mpl
from riseup.viz.views import model as mv
from tests.viz import test_render_explain as fx


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    return fx._importance(), pd.concat([fx._local(), fx._gradients()], ignore_index=True)


def test_the_figures_are_listed_without_drawing_and_each_drawn_as_the_run_draws_it():
    importance, attributions = _frames()
    choices = render.figure_choices(importance, attributions)
    drawn = render.explanation_figures(importance, attributions, mark="m")
    assert list(choices) == list(drawn)
    for name, about in choices.items():
        assert about == drawn[name][1]
        figure = render.draw_figure(importance, attributions, about, mark="m")
        assert isinstance(figure, Figure) and figure.get_supxlabel() == "m"
        assert len(figure.axes) == len(drawn[name][0].axes)
        assert render.figure_words(about) and "_" not in render.figure_words(about).split(":")[0]


def test_each_figure_is_named_in_a_readers_words():
    importance, attributions = _frames()
    words = {name: render.figure_words(about) for name, about in render.figure_choices(importance,
                                                                                       attributions).items()}
    assert words["importance_permutation_input_loss_of_score_case"] == (
        "Permutation importance: each input, over everyone (score lost when shuffled), for case")
    assert words["beeswarm_shap_case"].startswith("SHAP: each window's push")
    assert words["ig_person_case_steps"] == "Integrated gradients: one person's days and hours, steps, for case"


def test_whom_a_persons_map_can_be_drawn_for():
    _, attributions = _frames()
    assert render.map_people(attributions, output="case") == ["p00"]
    assert render.map_people(attributions, output="control") == []
    assert render.map_people(fx._local(), output="case") == []


def test_a_contingency_figure_writes_every_count_in_its_cell():
    table = pd.DataFrame({"a": [5, 0], "b": [0, 3], "unlabelled": [2, 0]}, index=pd.Index([0, 1], name="cluster"))
    figure = mpl.contingency_figure(table, title="km", subtitle="12 people")
    ax = figure.axes[0]
    assert sorted(t.get_text() for t in ax.texts) == sorted(["5", "0", "2", "0", "3", "0"])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["cluster 0", "cluster 1"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "unlabelled"]
    empty = mpl.contingency_figure(pd.DataFrame(index=pd.Index([], name="cluster", dtype="int64")), title="none")
    assert any("nothing to draw" in t.get_text() for t in empty.axes[0].texts)
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), table.to_numpy())


def test_the_explain_command_is_the_one_the_runner_parses():
    argv = mv.explain_argv("/r", kept="ex-0123456789abcdef/hgb", subset="fit", methods=["permutation", "shap"],
                           dry_run=True)
    args = explain_runner.get_args(argv)
    assert (args.kept, args.subset, args.methods, args.dry_run) == (
        "ex-0123456789abcdef/hgb", "fit", "permutation,shap", True)
    plain = explain_runner.get_args(mv.explain_argv("/r", kept="ex-0123456789abcdef/hgb"))
    assert plain.subset == "evaluate" and plain.methods is None  # the runner's defaults when nothing is chosen
    assert mv.EXPLAIN_RUNNER == "explain"


def test_the_explain_command_asks_for_the_control_and_the_sample_size_only_when_given():
    argv = mv.explain_argv("/r", kept="ex-0123456789abcdef/hgb", subset="all", control=True, max_people=50)
    assert argv == ["--data-root", "/r", "--kept", "ex-0123456789abcdef/hgb", "--subset", "all", "--control",
                    "--max-people", "50"]
    plain = mv.explain_argv("/r", kept="ex-0123456789abcdef/hgb")
    assert "--control" not in plain and "--max-people" not in plain


def test_every_method_subset_and_criterion_has_its_words():
    assert set(mv.EXPLAIN_METHOD_WORDS) == set(tables.METHODS)
    assert set(mv.EXPLAIN_SUBSET_WORDS) == set(explanations.SUBSETS)
    assert set(mv.NESTED_EXPLAIN_SUBSETS) == set(explanations.SUBSETS)
    assert set(clustering_metrics.LABEL_FREE) <= set(mv.CRITERIA_WORDS)


# --- a nested cross-validation's kept model: fitted on everyone ---------------------------------------------------


def _kept(protocol: str, *, role: str = "refit", inner: str | None = None) -> dict:
    return {"provenance": {"protocol": protocol, "role": role, "inner": inner}}


def test_a_nested_kept_models_options_never_say_its_people_were_never_fitted():
    """A nested cross-validation's kept model is fitted on everyone, so no option reads *never
    fitted* or *(recommended)*; each says plainly that the kept model was fitted on them, and what the check will do.
    A hold-out's options are as they were, the evaluation set recommended."""
    nested = {s: (mv.explain_subset_words(s, protocol="nested_cv"), caption) for s, caption in
              zip(explanations.SUBSETS, mv.explain_subset_captions(explanations.SUBSETS, protocol="nested_cv"))}
    for subset, (label, caption) in nested.items():
        assert "never fitted" not in label + caption and "recommended" not in label + caption, subset
        assert "fitted on" in caption, subset
    assert nested["evaluate"] == ("the held-out parts", mv.NESTED_EXPLAIN_SUBSETS["evaluate"][1])
    assert "The kept model was fitted on these people too" in nested["evaluate"][1]
    assert "The check says which." in nested["evaluate"][1]
    assert nested["select"][1].endswith("the check refuses this.") and nested["fit"][1].endswith("refuses this.")
    # A hold-out's kept model never saw its evaluation set: its options keep their words, and need no caption.
    assert mv.explain_subset_words("evaluate", protocol="single_split") == mv.EXPLAIN_SUBSET_WORDS["evaluate"]
    assert mv.EXPLAIN_SUBSET_WORDS["evaluate"].endswith("never fitted (recommended)")
    assert mv.explain_subset_captions(explanations.SUBSETS, protocol="single_split") is None
    assert mv.kept_protocol({"provenance": {"protocol": "nested_cv"}}) == "nested_cv"
    # A finished explanation lists whom it read: the held-out parts read in sample were read by the kept model.
    assert mv.explained_whom_words("evaluate", protocol="nested_cv", in_sample=True) == (
        "the held-out parts, by the kept model (in sample)")
    assert mv.explained_whom_words("evaluate", protocol="nested_cv", in_sample=False) == "the held-out parts"
    assert mv.explained_whom_words("evaluate", protocol="single_split", in_sample=False) == (
        mv.EXPLAIN_SUBSET_WORDS["evaluate"])


def test_why_an_explanation_is_in_sample_is_said_once_and_points_to_no_reading_that_does_not_exist():
    """The run's mark (``models.explain.explanations.IN_SAMPLE``) is said once, by the page before these words, never again
    inside them; a nested kept model's words name no honest reading (it has none), a hold-out's do."""
    mark = explanations.IN_SAMPLE
    unkept = mv.in_sample_words("evaluate", kept=_kept("nested_cv", role="final", inner="holdout"))
    assert unkept.startswith("The kept model was fitted on everyone in the split, and not every round kept its own "
                             "trained model, so the kept model explains every part itself")
    by_cv = mv.in_sample_words("evaluate", kept=_kept("nested_cv", role="final", inner="cv"))
    assert "Each round chose its setting by cross-validation" in by_cv
    everyone = mv.in_sample_words("all", kept=_kept("nested_cv", role="final", inner="holdout"))
    assert everyone.startswith("The kept model was fitted on everyone in the split, these people included.")
    for words in (unkept, by_cv, everyone):
        assert mark not in words and "in sample" not in words.lower()
        assert mv.HONEST_READING not in words and "honest" not in words
    fit = mv.in_sample_words("fit", kept=_kept("single_split"))
    assert fit.startswith("The kept model was fitted on these people, the training set.")
    assert fit.endswith(mv.HONEST_READING) and mark not in fit
    assert mv.in_sample_words("select", kept=_kept("single_split", role="select")).startswith(
        "The kept model was chosen on these people, the model-selection set.")
    # The term under the choice: only where the choice may be in sample, the honest reading only for a hold-out.
    assert mv.in_sample_term("evaluate", protocol="single_split") is None
    assert mv.in_sample_term("fit", protocol="single_split").endswith(mv.HONEST_READING)
    nested_term = mv.in_sample_term("evaluate", protocol="nested_cv")
    assert nested_term == mv.GLOSSARY["in sample"] and "honest" not in nested_term
