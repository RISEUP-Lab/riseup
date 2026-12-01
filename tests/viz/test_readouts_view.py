"""``riseup.viz.views.readouts``: what the Results tab says of a readout of frozen foundation models.

- A readout is named by its foundation models and its learner, in the Models tab's plain words, its rung's name
  beside it in a table cell; every other model keeps its own name in every table and in the choice.
- Under the results, the people it gave no score, why, and that its numbers are over the others, in one sentence
  counted in people as the results tables count them, by the set they were scored on, nothing said where it scored
  everyone; at another level than the person, the sessions (or visits) say so.
- *What this model relies on* is not offered, and the page says why.
"""

from __future__ import annotations

import re

import pandas as pd

from riseup.viz.views import readouts as view
from riseup.viz.views import results as results_view

ONE = {"model_names": ["Chronos-2"], "learner": "logreg", "unscored": {None: 3}}

#: The words the page never says (the page vocabulary).
FORBIDDEN = re.compile(r"\b(outcomes?|targets?|class|classes|predict\w*|states?|rungs?|embeddings?|probes?)\b", re.I)


def test_a_readout_is_named_by_its_models_and_its_learner_in_plain_words():
    assert view.label(ONE) == "Chronos-2 with a logistic regression readout"
    assert view.label({**ONE, "learner": "ridge"}) == "Chronos-2 with a ridge regression readout"
    assert view.label({**ONE, "model_names": ["Chronos-2", "MantisV2"]}) == (
        "Chronos-2 and MantisV2 with a logistic regression readout")
    assert view.label({**ONE, "learner": None}) == "Chronos-2 with a readout"
    assert view.names({"probe": ONE}) == {"probe": "Chronos-2 with a logistic regression readout (probe)"}


def test_results_names_a_readout_with_the_models_tabs_one_definition():
    """Models and Results name a readout alike: ``foundation.readout_label``."""
    from riseup.viz.views import foundation as foundation_view

    assert view.label(ONE) == foundation_view.readout_label("Chronos-2", "logreg")
    two = {**ONE, "model_names": ["Chronos-2", "MantisV2"], "learner": "ridge"}
    assert view.label(two) == foundation_view.readout_label("Chronos-2 and MantisV2", "ridge")


def test_the_spec_sentence_on_the_people_it_gave_no_score():
    assert view.unscored_words("probe", ONE, level="participant") == (
        "**Chronos-2 with a logistic regression readout** (probe): 3 people have no score from this model, because "
        "Chronos-2 could not read their windows; its numbers are over the others.")


def test_each_scored_set_is_counted_in_the_pages_words_the_result_first_each_count_with_its_noun():
    """The sets as the page names them (``split_use.PLACE_WORDS``); the first count with its own noun, the verb
    plural when the total is above one."""
    two_sets = {**ONE, "unscored": {"task_select": 1, "task_evaluate": 2}}
    assert (": 2 people in the evaluation set and 1 in the model-selection set have no score from this model"
            in view.unscored_words("probe", two_sets, level="participant"))
    one_each = {**ONE, "unscored": {"task_select": 1, "task_evaluate": 1}}
    assert (": 1 person in the evaluation set and 1 in the model-selection set have no score from this model"
            in view.unscored_words("probe", one_each, level="participant"))
    alone = {**ONE, "unscored": {"task_evaluate": 1, "task_select": 0}}
    assert ": 1 person in the evaluation set has no score from this model" in view.unscored_words(
        "probe", alone, level="participant")
    selected_only = {**ONE, "unscored": {"task_select": 3}}
    assert ": 3 people in the model-selection set have no score" in view.unscored_words(
        "probe", selected_only, level="participant")
    assert ": 1 person has no score" in view.unscored_words("probe", {**ONE, "unscored": {None: 1}},
                                                           level="participant")
    assert view.unscored_words("probe", {**ONE, "unscored": {"task_evaluate": 0}}, level="participant") is None
    assert view.unscored_words("probe", {**ONE, "unscored": {}}, level="participant") is None


def test_at_another_level_the_sessions_with_no_score_are_said_counted_in_people():
    words = view.unscored_words("probe", ONE, level="session")
    assert ": 3 people have one or more recording sessions with no score from this model" in words
    assert "one or more visits with no score" in view.unscored_words("probe", ONE, level="occasion")


def test_two_models_read_together_are_named_and_either_failing_is_the_reason():
    both = {**ONE, "model_names": ["Chronos-2", "MantisV2"]}
    assert "because Chronos-2 or MantisV2 could not read their windows" in view.unscored_words(
        "probe", both, level="participant")
    assert view.explain_words(both).startswith("This model weighs the numbers Chronos-2 and MantisV2 produces")


def test_what_it_relies_on_is_not_offered_in_the_spec_words():
    assert view.explain_words(ONE) == (
        "This model weighs the numbers Chronos-2 produces for each measure. Those numbers mean nothing one by one, so "
        "RISE UP does not list which of them matter.")


def test_every_sentence_speaks_the_page_vocabulary_with_no_em_dash():
    said = [view.label(ONE), view.unscored_words("probe", ONE, level="participant"),
            view.unscored_words("probe", ONE, level="session"), view.explain_words(ONE)]
    assert not [s for s in said if "\u2014" in s]
    # The rung's own name in brackets is its name in the experiment, as the Models tab shows a key: not a word.
    found = [s for s in said if FORBIDDEN.search(s.replace("(probe)", ""))]
    assert not found, found


def test_every_table_names_a_readout_and_leaves_every_other_model_as_it_was():
    names = view.names({"probe": ONE})
    rows = pd.DataFrame({"rung": ["prior", "probe"], "role": ["reference", "learner"], "choice": ["", "chosen"],
                         "task_set": ["task_evaluate"] * 2, "value": [0.5, 0.7], "ci_low": [0.4, 0.6],
                         "ci_high": [0.6, 0.8], "n_participants": [12, 10]})
    table = results_view.headline_table(rows, "auroc", names=names)
    assert table["model"].tolist() == ["prior", "Chronos-2 with a logistic regression readout (probe)"]
    assert table["people"].tolist() == [12, 10]  # a row of the same table, over the people it scored
    assert results_view.headline_table(rows, "auroc")["model"].tolist() == ["prior", "probe"]
    task = pd.DataFrame({"model": ["dummy_prior", "logreg", "logreg"], "role": ["reference", "learner", "learner"],
                         "protocol": "single_split", "target": "auroc", "score": 0.5, "n_settings": 1,
                         "analysis_id": ["ex-1", "ex-1", "ex-2"], "rung": ["prior", "probe", "probe"],
                         "chosen_overall": [False, True, True]})
    named = results_view.task_table(task, names={("ex-1", "probe"): names["probe"]})["model"].tolist()
    assert named == ["prior", names["probe"], "probe"]  # ex-2's probe reads no set: its own name, as before
    choice = {"chosen": "probe", "among": ["prior", "probe"], "selection_data": "task_select", "score": None,
              "target": {"name": "auroc"}}
    assert results_view.choice_words(choice, names=names) == (
        f"**The choice**: {names['probe']} was chosen, on the model-selection set, among prior, {names['probe']}.")
    trials = pd.DataFrame({"analysis_id": "ex-1", "rung": ["probe", "prior"], "outer_round": "0", "trial": 0,
                           "setting": "0123456789abcdef", "inner_round": pd.NA, "status": "ok", "metric": "auroc",
                           "value": [0.7, 0.5], "is_target": True, "chosen": [True, False], "tied": False,
                           "chosen_iteration": pd.NA, "seconds": 0.1})
    shown = results_view.trials_rows(trials, {"spec": {"selection": {"metric": "auroc"}}}, names=names)
    assert shown["model"].tolist() == [names["probe"], "prior"]
