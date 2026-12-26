"""What the Explain tab shows of an explanation, and in which words. **Pure.**

An **explanation** (a run of ``riseup.run.explain``) says what a kept model relies on. It is read back by
``riseup.experiments.readers`` (its manifest's fields, its tables, and which rows its attributions hold) and handed
here as plain frames and objects; this module decides what the page shows of it and says, and the tab only draws what
it returns. It opens no file itself (a network's hour rows, for the control's agreement, come from the reader it is
handed) and imports neither ``models``, ``analysis`` nor ``experiments`` (``tests/dashboard/test_import_purity.py``),
so the few names of theirs it needs are said again here, each held to its source by a test.

What it decides:

- **which kept models are explained at all** (:func:`not_explained_words`: not a novelty experiment's or a
  clustering's, nor a readout's; the rule Results reads too), and what each command explains where the page shows
  the commands only (:func:`governed_words`, by the kept model's protocol);
- **what the top of the page says of the explanation picked** (:func:`summary_lines`: the task and its label, the
  study design, the model, what is explained and on whom, what the prediction is and which way is up, the score,
  and the sample where a round had more people than its limit; :data:`SCOPE_WORDS` once) and what the expander
  under it holds (:func:`about_lines`);
- **which views apply** (:func:`sections`, each a sub-tab titled by :data:`SECTION_TITLES`), the views over everyone
  first: what the model relies on, which way inputs push the prediction, the hour and the day (a network's), one
  person, and how far to trust it; a view is shown only where its explanation holds rows;
- **each technique in a reader's words** (:data:`TECHNIQUE_WORDS`: why it exists, what is drawn, how to read it, no
  formula), with what a careful reader may want behind an expander (:func:`interval_details`,
  :func:`technique_details`); the units of every axis (:func:`axis_words`, never "SHAP value" alone); a chart's
  answer in one line (:func:`reading_line`) and a set of inputs' short name (:func:`set_labels`); which inputs
  the feature effects drew (:func:`effects_count_words`, :func:`effects_words`); what a dry run will do and how
  long its scoring should take (:func:`plan_words`, the work counted in :func:`plan_details`); whether the models
  read are the ones the experiment scored (:func:`reproduction_words`), and each check's verdict;
- **the order of the inputs**: a loss of score by its signed value, so a loss below zero comes after every loss
  above it, whatever its size; any other statistic by its size;
- **the spread across rounds**: each round's value beside the pooled one (:func:`importance_view`), in numbers with
  the people interval and the interval across the parts beside it (:func:`importance_numbers`: Nadeau and Bengio's
  corrected interval, the Results tab's, which the tab has ``experiments.results`` compute from the rounds' values
  when the explanation is read, for the scoring rounds only: :func:`shows_across_rounds`), each round's score and
  the pooled mean (:func:`round_scores`) and each round's rank of the inputs relied on (:func:`round_ranks`,
  :func:`ranked_inputs`);
- **the evidence an input is relied on**, in three states (:func:`evidence`, named by :func:`evidence_words`):
  relied on where every interval shown has its lower end above zero (the people interval, the whiskers, and, where
  the tab shows it, the interval across the parts), mixed where two are shown and exactly one does, no evidence
  where none does;
- **a control's pairing** (:func:`pair_control`: the same kept model, people and settings) and **how far its
  attributions agree with the model's** (:func:`control_agreement`: the Spearman rank correlation of their pooled
  mean absolute attributions, with the items it is over and, beside it, how far the model's own rounds agree with
  one another on the same items, which the control's agreement should fall below; none under
  :data:`MIN_AGREEMENT_ITEMS` items, or for a pooled network explanation whose people's rounds cannot be read back,
  :func:`agreement_unread`).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.viz.views import build_estimate
from riseup.viz.views import models_view
from riseup.viz.views import readouts as readouts_view
from riseup.viz.views import results as results_view
from riseup.viz.views import study_design as study_design_view
from riseup.viz.words import plural

__all__ = [
    "ABOUT_LABEL",
    "ACROSS_PARTS_WORDS",
    "AGREEMENT_COLUMNS",
    "AGREEMENT_LOWER",
    "AGREEMENT_NOT_LOWER",
    "ALE_POINTS_WORDS",
    "ALE_TICK_COLUMNS",
    "ALL_OUTPUTS",
    "ATTRIBUTION_WORDS",
    "AgreementReading",
    "BUTTON_WORDS",
    "CHECKS_WORDS",
    "CONTROL_AGREEMENT_WORDS",
    "CONTROL_CHANCE_WORDS",
    "CONTROL_OWN_WORDS",
    "DAY_WEEK_WORDS",
    "DETAILS_LABEL",
    "ATTRIBUTION_HEADING",
    "ATTRIBUTION_SUBTITLE",
    "DAY_WEEK_PAIR_WORDS",
    "DIRECTION_WORDS",
    "EARLIER_VERSION_WORDS",
    "EVIDENCE_NAMES",
    "EXPERIMENTAL_WORDS",
    "EXPLANANDA",
    "GRADIENTS_BASELINE_WORDS",
    "ICE_WORDS",
    "IMPORTANCE_POOLED_KEY",
    "INTERVALS_LABEL",
    "KEPT_IN_SAMPLE_WORDS",
    "LATER_VERSION_WORDS",
    "METHOD_WORDS",
    "MIN_AGREEMENT_ITEMS",
    "MIXED",
    "MIXED_WORDS",
    "NEW_TITLE",
    "NO_EVIDENCE",
    "NO_INTERVAL",
    "NO_RANKS_WORDS",
    "NUMBERS_ACROSS_PARTS",
    "NUMBERS_DECIMALS",
    "NUMBERS_EVIDENCE",
    "NUMBERS_INTERVAL",
    "NUMBERS_LABEL",
    "NUMBERS_POOLED",
    "OCCLUSION_CAUTION",
    "OCCLUSION_WORDS",
    "PERSON_WORDS",
    "PLANS",
    "POOLED",
    "RELIED_ON",
    "RELIES_ON_WORDS",
    "REMOVAL_WORDS",
    "REPRODUCED_WORDS",
    "RowsReader",
    "SAVE_LABEL",
    "SCOPE_WORDS",
    "SCORE_ACROSS_PARTS",
    "SCORING_NOT_KEPT_WORDS",
    "SECTIONS",
    "SECTION_TITLES",
    "SUMMARY_HEADING",
    "TECHNIQUE_WORDS",
    "TOP_INPUTS",
    "TREE_SHAP_WORDS",
    "about_lines",
    "agreement_unread",
    "agreement_items",
    "agreement_words",
    "ale_ticks",
    "axis_words",
    "button_words",
    "by_push",
    "checks_table",
    "control_agreement",
    "deciles",
    "design_words",
    "earlier_words",
    "effect_inputs",
    "effects_count_words",
    "effects_gaps_words",
    "effects_words",
    "evidence",
    "evidence_words",
    "explanandum_words",
    "floor_words",
    "governed_words",
    "ice_sample_words",
    "importance_choices",
    "importance_numbers",
    "importance_view",
    "interval_details",
    "item_words",
    "kind_words",
    "maker_words",
    "model_words",
    "n_more",
    "not_explained_words",
    "outputs",
    "pair_control",
    "people",
    "permutation_words",
    "person_label",
    "plan_details",
    "plan_words",
    "prediction_words",
    "ranked_inputs",
    "reading_line",
    "reproduction_words",
    "round_label",
    "round_ranks",
    "round_scores",
    "round_scores_words",
    "rounds_words",
    "run_label",
    "sample_words",
    "score_words",
    "scoring_not_kept",
    "sections",
    "set_labels",
    "shows_across_rounds",
    "summary_lines",
    "task_words",
    "technique_details",
    "towards_words",
    "tree_shap_words",
    "whole_number_points",
]

# --- names said again, each held to its source by a test --------------------------------------------

#: The pooled row's round (``models.schema.FOLD_ALL``): the headline, the mean over rounds.
POOLED: str = "all"

#: What an explanation is about (``models.explain.explanations.EXPLANANDA``).
EXPLANANDA: tuple[str, ...] = ("scoring_rounds", "select_rounds", "held_out", "in_sample", "another_root")

#: ``output`` of a row one number covers every output of (``models.explain.tables.ALL_OUTPUTS``).
ALL_OUTPUTS: str = "*"

# --- the fixed words ------------------------------------------------------------------------------

#: Under the tab's title: the tab is new.
EXPERIMENTAL_WORDS: str = "Experimental: these views are new, and what they show and how they say it may change."

#: Said once, under what is explained: what an explanation says, and what it does not.
SCOPE_WORDS: str = ("These views say what the model relies on to make its predictions, among the inputs it was given. "
                    "They do not say what causes the outcome, and inputs that carry the same information can share or "
                    "trade credit.")

#: A novelty experiment or a clustering: not explained in this version.
LATER_VERSION_WORDS: str = ("This experiment's models are explained in a later version: for now RISE UP explains "
                            "models that predict a label or a number.")

#: An explanation made by another version of RISE UP (no contract, or another one): listed, never read.
EARLIER_VERSION_WORDS: str = ("made by another version of RISE UP, so it can't be shown here; explain the model "
                              "again to make a new one")

#: TreeSHAP's mode and output, said behind the expander of every SHAP view (``shap.TreeExplainer`` with no background
#: data).
TREE_SHAP_WORDS: str = ("SHAP here is TreeSHAP in its path-dependent mode (no background data), computed on the "
                        "model's raw output: {output}.")

#: Integrated gradients' baseline, said behind the expander of every view of it.
GRADIENTS_BASELINE_WORDS: str = ("Integrated gradients measure each push from a baseline of zero in the standardised "
                                 "inputs: the training mean.")

#: Block occlusion, said behind the expander of every view of it.
OCCLUSION_WORDS: str = ("Occlusion marks one block of a channel missing at a time, as a gap in a recording is marked, "
                        "and measures how the prediction changes: positive where the block raised it.")

#: Block occlusion's caution: a channel removed alone.
OCCLUSION_CAUTION: str = ("A channel removed alone, while the others stay, shows the network an input it saw only as "
                          "often as that channel went missing alone in training: familiar for a sensor that is often "
                          "absent, rare for one that seldom is.")

#: Behind the expander of every ICE panel: what a line reads, and the bold line.
ICE_WORDS: str = ("Each line follows one window as one input moves across its range, the window's other inputs as "
                  "they were, so a line asks the model about combinations of values no one may have. The bold line "
                  "is the ALE curve of all rounds together, drawn from the same starting point.")

#: What each map's method takes a block away to, in its words.
REMOVAL_WORDS: dict[str, str] = {"integrated_gradients": "from the training mean",
                                 "occlusion": "each block marked missing"}

#: What a permutation control's readings are: one draw of chance, scored on the shuffled labels it was fitted on (as
#: the experiment scores a control); the experiment's own reading of chance takes at least
#: ``results_view.CONTROL_MIN_DRAWS`` draws.
_CONTROL_DRAW_WORDS: str = ("a model trained on shuffled labels and scored on those same shuffled labels, so its "
                            "losses are one draw of what chance gives: they lie around zero, more tightly with more "
                            "people, and one draw can sit away from zero by chance. One draw is a rough guide; an "
                            f"experiment run with {results_view.CONTROL_MIN_DRAWS} or more permutation controls shows "
                            "chance on the Results tab.")

#: Behind the expander under a permutation chart with the control's marks: what those marks are, in full.
CONTROL_CHANCE_WORDS: str = f"The hollow marks are the permutation control's, read the same way: {_CONTROL_DRAW_WORDS}"

#: Said in the checks of a control's own explanation.
CONTROL_OWN_WORDS: str = f"This is the permutation control's own explanation: {_CONTROL_DRAW_WORDS}"

#: What :func:`control_agreement` is: the reading, then (:func:`agreement_words`) how to read it.
CONTROL_AGREEMENT_WORDS: str = "**{what}**: {value}"

#: How to read an :class:`AgreementReading` whose ``rounds`` is given: against the model's own rounds.
_AGREEMENT_ROUNDS_WORDS: str = ", against {rounds} among the model's own rounds: {verdict}."

#: How to read an :class:`AgreementReading` with no ``rounds``: one round, so nothing to set it beside.
_AGREEMENT_ONE_ROUND_WORDS: str = (": one round, so there is no agreement among rounds to set it beside; a high value "
                                   "says these views follow the inputs more than what the model learned")

#: The verdict of an :class:`AgreementReading` set beside its rounds' agreement.
AGREEMENT_LOWER: str = "lower, as it should be"
AGREEMENT_NOT_LOWER: str = ("not lower, so these views may follow the inputs more than what the model learned from the "
                            "labels")

# --- the techniques, in a reader's words -------------------------------------------------------------

#: Each technique the tab draws, in a sentence or three: why it exists (the question it answers), what is drawn and
#: how to read it. No formula and no implementation detail: what a careful reader may want besides is behind an
#: expander (:func:`technique_details`, :func:`interval_details`) or in the user guide. ``coefficients`` and
#: ``shap_dependence`` are the direction view's readings of a linear model and of SHAP; ``person_heatmap``,
#: ``beeswarm`` and ``person_map`` the one-person view's figures.
TECHNIQUE_WORDS: dict[str, str] = {
    "permutation": ("Shuffle one input across the windows, so that it no longer carries any information, and see how "
                    "much the model's score gets worse: the more it does, the more the model relied on that input."),
    "shap": ("SHAP (Shapley additive explanations) shares out each window's prediction among the inputs: each input "
             "gets a push, up or down, and the pushes add up to how far the prediction is from the average "
             "prediction. A bar is an input's average push, whichever way. It works inside the model's own trees, so "
             "it comes with tree models only."),
    "linear": ("A linear model adds up one term per input to make its prediction, its weight times the input's "
               "value, so an input's push on a window is simply its term. A bar is an input's average push, "
               "whichever way."),
    "integrated_gradients": ("For a network: it shares out each prediction among the hours of each channel, by "
                             "following how the prediction changes as the recording is brought from an average one to "
                             "the real one. A bar is a channel's average push, whichever way."),
    "occlusion": ("For a network: it hides one block of a channel at a time (an hour of the day, or a day of the "
                  "window), as a gap in a recording is marked, and "
                  "sees how much the prediction changes. A bar is a channel's average change, whichever way. Hiding "
                  "a channel the network has rarely seen missing can move the prediction for that reason alone."),
    "ale": ("Accumulated local effects (ALE): how the prediction changes, on average, as one input rises while each "
            "window's other inputs stay as they are. A rising curve means higher values push the prediction up; a "
            "flat one, that the input makes little difference. Every panel shares one scale. The ticks split the "
            "windows into tenths: trust the curve where they are close together. The thin grey lines are the "
            "rounds' own curves: where they run apart, do not read the slope."),
    "ice": ("The curve above is an average over windows. Individual conditional expectation (ICE) draws one line per "
            "window instead, each following that window as the input moves, so you can see whether windows agree: "
            "lines that run apart mean the input's effect depends on the window's other inputs or, where several rounds' "
            "models are drawn together, that those models differ."),
    "shap_dependence": ("One dot per window: its value of the input (across) and how far that value pushed its "
                        "prediction (up). A clear slope shows which way the input moves the prediction; dots spread "
                        "up and down at one value, that its push depends on the other inputs."),
    "coefficients": ("A linear model's own weights: how far the model's output moves for one standard deviation more "
                     "of the input, the other inputs held still. Above zero pushes the prediction up, below zero "
                     "down."),
    "person_heatmap": ("One row per person, one column per input: red pushed that person's predictions up, blue "
                       "down, on average over their windows. The people with the strongest pushes come first."),
    "beeswarm": ("One dot per window and input: how far that input pushed this person's prediction, up (right) or "
                 "down (left), coloured by the input's value, light for low and dark for high."),
    "person_map": ("Each cell is one hour of one day of the window, averaged over this person's windows: red pushed "
                   "the prediction up, blue down, blank where nothing was recorded."),
    "control": ("The permutation control is a copy of the model trained on labels shuffled at random, so it has "
                "nothing to learn. Which inputs it leans on should match the model's less closely than the "
                "model's own rounds match one another; if it matches as closely, these views follow the inputs themselves "
                "(how they vary together), not what the model learned. Each line gives the rank correlation of the two orders of inputs: 1 the "
                "same, 0 unrelated, below 0 roughly opposite (still lower)."),
    "control_marks": ("The hollow diamonds are the permutation control, a copy of the model trained on labels "
                      "shuffled at random: it has nothing real to learn, so its drops show what chance looks like. "
                      "They are one draw, a rough guide, and can sit away from zero by chance: the bar's colour, not its gap to "
                      "the diamond, says whether an input is relied on."),
    "floor": ("A baseline that uses no input should lose nothing when an input is shuffled. If it did, the method "
              "itself would be adding importance."),
    "reproduction": ("The explanation works out again the predictions of the models it explains, and compares them with "
                     "those the experiment scored. They should match, so that these views describe the very models "
                     "the experiment scored."),
    "ranks": ("Each round trained its own model: ranks that stay put from round to round say the ordering is "
              "settled, ranks that move a lot say it is not."),
}

#: Above the views of one person: what the view is for.
PERSON_WORDS: str = ("Which {items} pushed individual people's predictions up or down. A push says the model's "
                     "output moved; whether the model relies on that {item} is under **What it relies on**.")

#: Above the maps of the hour and the day: what the view is for, and why two techniques are drawn for each.
#: ``{output}`` is the prediction's direction (:func:`towards_words`).
DAY_WEEK_WORDS: str = ("When a network's pushes happen: each cell is a channel at one hour of the day, or on one day "
                       "of the window (its position in the window, not a weekday), and its colour is the average "
                       "push {output}: red up, blue down, blank where nothing was recorded. A cell says what the "
                       "recorded values at that time did to the prediction, not which way a higher value pushes. It "
                       "is an average, so pushes up for some people and down for others cancel. Integrated gradients "
                       "measures each push from an average recording (the training mean); occlusion hides each block "
                       "in turn. Each pair of grids shares one colour scale.")

#: Under each pair of the hour-and-day grids: how to read the two together.
DAY_WEEK_PAIR_WORDS: str = ("Compare the two grids: the same colours in the same cells, a firmer reading; different "
                            "colours, trust neither; pale in both, nothing to read.")

#: Above the checks: what they are for.
CHECKS_WORDS: str = "Each check below tests one way these views could mislead, and says whether it passes."

#: Above the direction view: what it is for.
DIRECTION_WORDS: str = ("Which way each input moves the prediction: up as the input rises, down, or hardly at all. "
                        "A curve says the model's output moved; whether the model relies on that input is under "
                        "**What it relies on**.")

#: Beside the ALE figure where some input's ticks mark its curve's points (:func:`ale_ticks`), not its tenths: the
#: ALE technique's words (``TECHNIQUE_WORDS["ale"]``) say the ticks split the windows into tenths. Worded for what
#: :func:`whole_number_points` knows: the points are whole numbers one apart, which is usually every value the
#: input takes, not always.
ALE_POINTS_WORDS: str = ("Where an input's curve is drawn only at whole numbers one apart, its ticks mark those "
                         "points, not tenths of the windows: usually every value the input takes, such as a flag's "
                         "0 and 1.")

#: Above the importance view: what it is for.
RELIES_ON_WORDS: str = ("Which inputs the model relies on most, largest first. Permutation importance asks it of any "
                        "model, by how much the score suffers without an input.")

#: Said before the charts of a model's own attributions (SHAP, a linear model's terms, integrated gradients,
#: occlusion), which carry no interval and so no evidence state: what their bars measure, and which reading wins.
ATTRIBUTION_WORDS: str = ("The charts below measure how much the model's output moves with an {item}, not whether "
                          "its score depends on it: a model's output can move with an {item} that does not help it "
                          "predict. Their bars carry no interval, so they are drawn in orange, a colour that claims "
                          "nothing about reliance. Where an {item} has a bar here and no evidence above, go by "
                          "permutation importance.")

#: The heading over the charts of :data:`ATTRIBUTION_WORDS`.
ATTRIBUTION_HEADING: str = "Other measures: how much the output moves"

#: The subtitle of an attribution's bar chart, so a saved figure carries the caution too.
ATTRIBUTION_SUBTITLE: str = "how much the output moves, not evidence of reliance"

#: Said after a permutation chart's answer where an input has mixed evidence: what the two intervals ask.
MIXED_WORDS: str = ("Mixed evidence means the two intervals disagree: the interval over people asks whether the drop "
                    "would hold for other people like these, the interval across the parts whether it would hold if "
                    "the model were trained again.")

#: The views, each a sub-tab, by the reader's question, in the order they are drawn: the views over everyone, then one
#: person, then the checks. What is explained is not one of them: it heads the page, above them
#: (:func:`summary_lines`).
SECTIONS: tuple[str, ...] = ("relies_on", "direction", "day_week", "person", "checks")
SECTION_TITLES: dict[str, str] = {
    "relies_on": "What it relies on",
    "direction": "Which way inputs push",
    "day_week": "Hour and day",
    "person": "One person",
    "checks": "How far to trust it",
}

#: The sub-tab that makes a new explanation of the model picked, after the views.
NEW_TITLE: str = "New explanation"

#: The heading of the summary at the top of the page.
SUMMARY_HEADING: str = "What is explained"

#: The expander under the summary.
ABOUT_LABEL: str = "More about this explanation"

#: The expander under a permutation chart: its intervals, its colours and the control's marks.
INTERVALS_LABEL: str = "How to read the intervals and colours"

#: The expander under any other technique's figure.
DETAILS_LABEL: str = "More detail"

#: The expander holding a permutation chart's numbers.
NUMBERS_LABEL: str = "The numbers"

#: The popover that saves a figure.
SAVE_LABEL: str = "Save this figure"

# --- the evidence an input is relied on --------------------------------------------------------------

#: The states of an input's permutation importance (:func:`evidence`): every interval shown above zero, exactly one
#: of two, none of them; :data:`NO_INTERVAL` where no interval is shown (a mean absolute attribution's bar, which is
#: drawn in full colour and claims nothing).
RELIED_ON: str = "relied_on"
MIXED: str = "mixed"
NO_EVIDENCE: str = "no_evidence"
NO_INTERVAL: str = ""

#: Each state's name, in plain words: the numbers' column, the start of each legend entry.
EVIDENCE_NAMES: dict[str, str] = {RELIED_ON: "relied on", MIXED: "mixed evidence", NO_EVIDENCE: "no evidence"}

#: How many single inputs an importance chart draws: a display choice.
TOP_INPUTS: int = 20

#: The methods in words (``models.explain.tables.METHODS``).
METHOD_WORDS: dict[str, str] = {
    "permutation": "permutation importance",
    "shap": "SHAP",
    "linear": "linear terms",
    "integrated_gradients": "integrated gradients",
    "ale": "input effects (ALE and ICE)",
    "occlusion": "occlusion",
}

#: The short name of what is explained: a picker's label and a button's words.
_SHORT: dict[str, str] = {
    "scoring_rounds": "the models the experiment scored",
    "select_rounds": "each round's chosen model",
    "held_out": "the kept model, on the evaluation set",
    "in_sample": "the kept model, on everyone it was trained on (in sample)",
    "another_root": "the kept model, on this dataset",
}

#: A button's words, by what its dry run says it will explain.
BUTTON_WORDS: dict[str, str] = {explanandum: f"Explain {short}" for explanandum, short in _SHORT.items()}

#: How a permutation control explained in a kept model's place is named where the kept model would be.
_CONTROL_SUBJECT: str = "Its permutation control, trained and scored on shuffled labels"


def _control_short(explanandum: str | None) -> str:
    """A control's short name: "its control, on the evaluation set" where its rung's kept model would be read alone
    (never "the kept model", which it is not), "its control: the models the experiment scored" over rounds."""
    short = _SHORT.get(explanandum or "", "the kept model")
    kept = "the kept model"
    return f"its control{short[len(kept):]}" if short.startswith(kept) else f"its control: {short}"

#: The sections a sample of people is read for (local attributions).
_SAMPLED_METHODS: frozenset[str] = frozenset({"shap", "linear", "integrated_gradients", "occlusion"})

#: What a scale reads, as an axis names it.
_SCALE_WORDS: dict[str, str] = {"log_odds": "the predicted log-odds", "probability": "the predicted probability",
                                "target_units": "the predicted value, in the label's units"}


# --- what is explained ----------------------------------------------------------------------------


def _people_units(n_people: int | None, n_units: int | None) -> str:
    people = "" if n_people is None else plural(int(n_people), "person", "people")
    units = "" if n_units is None else plural(int(n_units), "window")
    return ", ".join(p for p in (people, units) if p)


def explanandum_words(explanandum: str | None, *, n_rounds: int, n_people: int | None, n_units: int | None,
                      control: str | None = None) -> str:
    """What an explanation is about, in one sentence with the people counted.

    Parameters
    ----------
    explanandum : str or None
        One of :data:`EXPLANANDA`.
    n_rounds : int
        The models read (the manifest's pieces).
    n_people, n_units : int or None
        Everyone explained.
    control : str or None
        The permutation control explained, where the explanation is of one: named in the kept model's place where
        one model is read (a single split's control is its own model, never "the kept model"), and before the rounds'
        models where several are.
    """
    counted = _people_units(n_people, n_units)
    in_brackets = f" ({counted})" if counted else ""
    if explanandum == "scoring_rounds":
        words = (f"Each of the {n_rounds} copies of this model the experiment trained and scored, one per round, on "
                 f"the people its round held out{in_brackets}.")
    elif explanandum == "select_rounds":
        words = (f"Each of the {n_rounds} models its rounds chose, on the people its round held out{in_brackets}. "
                 "These are not the models the experiment scored: each round trained its choice again, on more "
                 "people, before scoring it.")
    else:
        model = _CONTROL_SUBJECT if control else "The kept model"
        if explanandum == "held_out":
            return f"{model}, on the people it was judged on and never fitted on, the evaluation set{in_brackets}."
        if explanandum == "in_sample":
            people = "" if n_people is None else f" ({plural(int(n_people), 'person', 'people')})"
            return f"{model}, on people it was fitted on: in sample{people}."
        if explanandum == "another_root":
            return f"{model}, on the people of this dataset{in_brackets}."
        return f"{model}{in_brackets}."
    if control:
        return f"{_CONTROL_SUBJECT}: {words[0].lower()}{words[1:]}"
    return words


def sample_words(sample: t.Mapping[str, t.Any] | None, *, n_rounds: int,
                 pieces: t.Sequence[t.Mapping[str, t.Any]] | None = None) -> str | None:
    """The people the local attributions (each window's pushes) were computed for, where a sample left anyone out:
    "Each window's pushes were computed for a sample of up to 200 people per round (600 people in all)." ``None``
    where the manifest records no sample, or where ``pieces`` (each with its ``n_people``) show no round had more
    people than the limit, so everyone was included. **Pure.**"""
    if not sample or sample.get("max_people") is None:
        return None
    limit = int(sample["max_people"])
    counted = [p.get("n_people") for p in pieces or ()]
    if counted and all(n is not None for n in counted) and not any(int(n) > limit for n in counted):
        return None
    per = " per round" if n_rounds > 1 else ""
    n = sum(int(v) for v in (sample.get("n_people") or {}).values())
    computed = f" ({plural(n, 'person', 'people')} in all)" if n else ""
    return f"Each window's pushes were computed for a sample of up to {limit:,} people{per}{computed}."


def task_words(task: t.Mapping[str, t.Any] | None) -> str | None:
    """The task an experiment's models learned, in a line: the groups told apart (Study design's
    ``groups_sentence``) or the number predicted, the label file they come from, and the level a result describes
    (``results_view.LEVEL_WORDS``). ``None`` where the task names no label file. **Pure.**

    ``task`` is the experiment record's ``spec``'s ``task_spec``."""
    task = dict(task or {})
    labelling = task.get("labelling")
    if labelling is None:
        return None
    classes = task.get("classes") or {}
    if task.get("target_kind") == "value":
        what = f"predict the number in the label file `{labelling}`"
    elif len(classes) == 2:
        first, second = (study_design_view.groups_sentence({name: cats}) for name, cats in classes.items())
        what = f"tell {first} from {second}, from the label file `{labelling}`"
    elif classes:
        what = f"tell apart {study_design_view.groups_sentence(classes)}, from the label file `{labelling}`"
    else:
        what = f"from the label file `{labelling}`"
    level = results_view.LEVEL_WORDS.get(str(task.get("level")))
    return f"{what}; one result per {level}" if level else what


def design_words(record: t.Mapping[str, t.Any] | None, *, n_rounds: int) -> str | None:
    """The study design in a line: its name (``results_view.protocol_words``), the split it used, and, where the
    explanation reads several rounds, how many. ``None`` without a recorded protocol. **Pure.**"""
    spec = (record or {}).get("spec") or {}
    protocol = spec.get("protocol")
    if protocol is None:
        return None
    words = results_view.protocol_words(protocol)
    split = (spec.get("task_spec") or {}).get("split")
    if split:
        words = f"{words} on the split `{split}`"
    if n_rounds > 1:
        words = f"{words}: {n_rounds} rounds, each holding out one part of the people"
    return words


def model_words(run: t.Any) -> str:
    """The model explained, in a line: its name in the experiment and what kind of model it is (the Models tab's
    ``models_view.MODEL_WORDS``); a permutation control named as such; a trivial baseline with the model whose inputs
    it was explained against. **Pure.** ``run`` is a ``readers.ExplanationRun``."""
    kind = models_view.MODEL_WORDS.get(str(run.model), (str(run.model),))[0]
    words = f"`{run.rung}`, {kind[:1].lower()}{kind[1:]}" if run.rung else kind
    if run.control:
        words = f"{words}: its permutation control, trained and scored on shuffled labels (`{run.control}`)"
    if run.inputs_of:
        other = str(run.inputs_of)
        own = str(getattr(run, "kept_id", "") or "").split("/")[0]
        if own and other.startswith(f"{own}/"):
            other = other[len(own) + 1:]  # a model of the same experiment, by its name in it
        words = (f"{words}: a trivial baseline, which uses no input; it is tested here on the inputs of "
                 f"`{other}`")
    return words


def summary_lines(run: t.Any, *, record: t.Mapping[str, t.Any] | None = None,
                  metrics: t.Mapping[str, t.Any] | None = None, output_kind: str | None = None,
                  output: str | None = None, across: tuple[float, float] | None = None) -> list[str]:
    """The top of the page, always in view under :data:`SUMMARY_HEADING`, a Markdown line each: the task
    (:func:`task_words`), the study design (:func:`design_words`), the model (:func:`model_words`), what is explained
    and on whom (:func:`explanandum_words`), what the prediction is (:func:`prediction_words`, from the manifest's
    ``output_kind`` and the output picked), the score on the people explained (:func:`score_words`) and, where a
    sample left people out, whose pushes were computed (:func:`sample_words`), each where it is known.
    :data:`SCOPE_WORDS` is said once, after them, by the tab. **Pure.**

    ``run`` is a ``readers.ExplanationRun``; ``record`` the experiment's record; ``metrics`` the explanation's
    ``metrics.json``; ``across`` its pooled score's interval across the parts, where the tab shows it
    (:func:`score_words`)."""
    n_rounds = _n_rounds(run)
    lines = []
    task = task_words(((record or {}).get("spec") or {}).get("task_spec"))
    if task:
        lines.append(f"**Task**: {task}.")
    design = design_words(record, n_rounds=n_rounds)
    if design:
        lines.append(f"**Study design**: {design}.")
    lines.append(f"**Model**: {model_words(run)}.")
    explained = explanandum_words(run.explanandum, n_rounds=n_rounds, n_people=run.n_people, n_units=run.n_units,
                                  control=run.control)
    lines.append(f"**Explained**: {explained[:1].lower()}{explained[1:]}" if not explained.startswith("`")
                 else f"**Explained**: {explained}")
    prediction = prediction_words(output_kind, output, methods=run.methods or ())
    if prediction:
        lines.append(f"**Prediction**: {prediction}")
    score = score_words(metrics, control=bool(run.control), across=across)
    if score:
        lines.append(f"**Score**: {score[:1].lower()}{score[1:]}")
    sample = sample_words(run.sample, n_rounds=n_rounds, pieces=run.pieces)
    if sample:
        lines.append(f"**Sample**: {sample[:1].lower()}{sample[1:]}")
    return lines


def about_lines(run: t.Any, found: t.Any) -> list[str]:
    """What the expander under the summary (:data:`ABOUT_LABEL`) says, a line each: which rounds' models were
    explained (:func:`rounds_words`), the methods, whether the models explained were checked against the
    experiment's predictions where nothing was scored (:func:`reproduction_words`' ``None``; one that does not
    reproduce is said on the face of the page), and what the run noted of itself. The tab adds where it is saved.
    **Pure.**

    ``run`` is a ``readers.ExplanationRun``, ``found`` its ``readers.Explanation``."""
    lines = [rounds_words(run.pieces) or "",
             f"Methods: {', '.join(METHOD_WORDS.get(m, m) for m in run.methods)}."]
    if run.reproduced is None:
        lines.append(reproduction_words(None) or "")
    lines.extend(str(note) for note in found.notes)
    return [line for line in lines if line]


def _n_rounds(run: t.Any) -> int:
    pieces = getattr(run, "pieces", None)
    if pieces:
        return len(pieces)
    n = (getattr(run, "sample", None) or {}).get("n_people") or {}
    return max(len(n), 1)


def not_explained_words(readout: t.Mapping[str, t.Any] | None, *, later_version: bool) -> str | None:
    """Why the Explain tab explains no kept model of a rung, or ``None`` where it explains it. **Pure.**

    ``later_version``: the experiment is a novelty experiment or a clustering, explained in a later version
    (:data:`LATER_VERSION_WORDS`). ``readout``: the rung's entry in ``experiments.results.readouts`` (a readout of
    frozen foundation models, whose numbers mean nothing one by one: ``readouts.explain_words``), ``None`` for any
    other rung. The Explain tab refuses on it, and Results points to the Explain tab only where it is ``None``: one
    rule for both.
    """
    if later_version:
        return LATER_VERSION_WORDS
    if readout is not None:
        return readouts_view.explain_words(readout)
    return None


def reproduction_words(reproduced: bool | None, *, max_error: float | None = None,
                       fitted_again: bool = False) -> str | None:
    """Whether the models read give the predictions the experiment scored, said where it is not ``true``.

    ``False`` (a network off by more than the tolerance) says by how much; where a round's model was fitted again to
    be kept, that it is a second fit of the same rows and seed, which does not reproduce the scored model's
    predictions. ``None`` says nothing was scored to compare with.
    """
    if reproduced is True:
        return None
    if reproduced is False:
        by = "" if max_error is None or not math.isfinite(max_error) else f" (by up to {max_error:.2g})"
        if fitted_again:
            return ("The models explained here are a second fit of the same rows and seed, which does not reproduce the "
                    f"scored model's predictions{by}: they are still held out, but siblings of the models the "
                    "experiment scored, not those models.")
        return (f"The models explained here do not give exactly the predictions the experiment scored{by}, so these views "
                "describe models close to, but not exactly, the ones scored.")
    return ("Not checked against the experiment's predictions: no round predicted these people with the models "
            "explained here.")


def earlier_words(n: int) -> str:
    """How many of a model's explanations another version of RISE UP made, said under the picker of explanations:
    listed nowhere else, never read. **Pure.**"""
    were = "was" if n == 1 else "were"
    return (f"{plural(n, 'older explanation')} {were} made by another version of RISE UP and can't be shown by this "
            "one; they are left out of the list above, and nothing needs doing.")


def run_label(run: t.Any) -> str:
    """One explanation as the picker lists it: what it explains, its methods and when it was made; one made by an
    earlier version says so (:data:`EARLIER_VERSION_WORDS`)."""
    when = (run.created_utc or "")[:16].replace("T", " ")
    when = f"{when} UTC" if when else ""
    if run.contract is None:
        return " · ".join(p for p in (when, EARLIER_VERSION_WORDS) if p)
    what = _control_short(run.explanandum) if run.control else _SHORT.get(run.explanandum or "", "the kept model")
    methods = ", ".join(METHOD_WORDS.get(m, m) for m in run.methods)
    return " · ".join(p for p in (what, methods, when) if p)


def button_words(plan: t.Mapping[str, t.Any], *, control: bool = False) -> str:
    """A launch button's words, from its own dry run's ``plan_record``: what it will explain, never a fixed label."""
    explanandum = str(plan.get("explanandum"))
    if control:
        return f"Explain {_control_short(explanandum)}"
    return BUTTON_WORDS.get(explanandum, "Explain the kept model")


#: The ways a kept model is offered for explaining, by the name the tab keys each dry run and command with: the
#: default people (``scored``), everyone in sample (``everyone``) and the permutation control (``control``).
PLANS: tuple[str, ...] = ("scored", "everyone", "control")


def governed_words(protocol: str | None) -> dict[str, str]:
    """What each command explains, by :data:`PLANS`' names, said before it where the page shows the commands only
    (a dataset in cloud storage) and no dry run words it. **Pure.**

    The default people follow ``riseup.run.explain``'s order for a kept model of ``protocol`` (its ``kept.json``'s
    ``provenance.protocol``): ``single_split``, the kept model on the evaluation set (:func:`explanandum_words`'
    ``held_out``); ``nested_cv``, the models the experiment scored where it kept them, else each round's chosen model
    where those kept their weights, else the kept model on everyone, in sample. Any other protocol, or none, is
    left to the dry run to say.
    """
    if protocol == "single_split":
        scored = explanandum_words("held_out", n_rounds=1, n_people=None, n_units=None)
    elif protocol == "nested_cv":
        scored = ("The models the experiment scored, each on the people its round held out, where it kept them; "
                  "otherwise each model its rounds chose, on the same people, where the rounds kept those models "
                  "(not the models the experiment scored); otherwise the kept model, on everyone, in sample. Its dry "
                  "run (add `--dry-run`) says which.")
    else:
        scored = ("The people the model held out. Its dry run (add `--dry-run`) says which models read them, and "
                  "whether any are in sample.")
    return {"scored": scored,
            "everyone": "The kept model, on everyone it was trained on (in sample).",
            "control": "Its permutation control, read the same way and scored on the shuffled labels it was fitted "
                       "on, where the experiment kept the control's models."}


def plan_words(plan: t.Mapping[str, t.Any]) -> list[str]:
    """What a dry run's ``plan_record`` says it will do, in sentences: on whom, how, the sample and the cost.

    Where the estimate carries ``metric_seconds`` (one score timed during the dry run, times their number), how
    long computing those scores alone should take on this computer, in a reader's words
    (``build_estimate.duration_words``). A record without it, or with ``None`` (no permutation importance, or no
    labels), says no time. The counts of the work are :func:`plan_details`', behind the check's expander.
    """
    pieces = plan.get("pieces") or []
    lines = [explanandum_words(plan.get("explanandum"), n_rounds=max(len(pieces), 1), n_people=plan.get("n_people"),
                               n_units=plan.get("n_units"), control=plan.get("control"))]
    methods = [METHOD_WORDS.get(m, m) for m in plan.get("methods") or []]
    if methods:
        lines.append(f"With {_joined(methods)}.")
    sampled = _SAMPLED_METHODS & set(plan.get("methods") or [])
    said = sample_words(plan.get("sample"), n_rounds=max(len(pieces), 1), pieces=pieces) if sampled else None
    if said:
        lines.append(said)
    scoring = plan.get("scoring")
    if scoring:
        lines.append(f"Each input is shuffled {scoring['n_repeats']} times and the model scored by "
                     f"{results_view.metric_name(scoring['metric'])} each time; the interval re-draws the people "
                     f"{int(scoring['n_draws']):,} times.")
    estimate = plan.get("estimate") or {}
    seconds = estimate.get("metric_seconds")
    if seconds is not None and math.isfinite(float(seconds)):
        lines.append(f"Computing those scores alone should take {build_estimate.duration_words(float(seconds))} on "
                     "this computer, timed from one of them; the predictions and the other methods add to it.")
    return lines


def plan_details(plan: t.Mapping[str, t.Any]) -> list[str]:
    """The counts of a dry run's work, behind its expander: the predictions, the scores permutation importance
    computes (``n_metric_evaluations``: each shuffle, scored once and under every re-draw of the people) and the
    other methods' work. Empty where the estimate counts nothing. **Pure.**"""
    estimate = plan.get("estimate") or {}
    cost = [f"about {int(estimate[k]):,} {words}" for k, words in (
        ("n_predictions", "predictions to shuffle the inputs"), ("n_metric_evaluations", "scores to compute"),
        ("n_ale_predictions", "predictions for the effects"), ("n_occlusion_forwards", "network passes for occlusion"),
        ("n_attribution_rows", "pushes to compute")) if estimate.get(k)]
    return [f"The work: {_joined(cost)}."] if cost else []


def maker_words(methods: t.Sequence[str]) -> str:
    """The maker's opening: the techniques that apply to the model (in the reader's words), then what **Check**
    does. **Pure.**"""
    return (f"This model can be explained with {_joined(list(methods))}. **Check** finds its models and people and "
            "counts the work, then offers each way of explaining it; nothing starts before you choose.")


#: Above the maker: what the kept model and "in sample" are, the words its buttons use.
KEPT_IN_SAMPLE_WORDS: str = ("The **kept model** is the trained model the experiment kept for use (the Results tab "
                             "says how it was trained). **In sample** means on people a model was trained on: it then "
                             "shows what the model learned, not how it does on people it has not seen.")


def _joined(items: t.Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# --- which sections apply -------------------------------------------------------------------------


def _with_round(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with a ``round`` column, every row pooled where it has none (a single piece's tables before rounds
    were recorded)."""
    return frame if "round" in frame.columns else frame.assign(round=POOLED)


def sections(importance: pd.DataFrame, attributions: pd.DataFrame, effects: pd.DataFrame | None) -> list[str]:
    """The views (sub-tabs) an explanation's tables give rows to, in :data:`SECTIONS`' order; the checks always. What
    is explained is not one of them: it heads the page (:func:`summary_lines`). ``attributions`` is the table or only
    its index (``readers.Explanation.attribution_index``): its ``method`` and ``axis`` are read."""
    found = []
    if len(importance.loc[importance["statistic"] != "coefficient"]):
        found.append("relies_on")
    local = attributions.loc[attributions["axis"] == "input"]
    if ((effects is not None and len(effects)) or (importance["statistic"] == "coefficient").any()
            or (local["method"] == "shap").any()):
        found.append("direction")
    if attributions["axis"].isin(["hour", "day"]).any():
        found.append("day_week")
    if len(local) or (attributions["axis"] == "person_day_hour").any():
        found.append("person")
    found.append("checks")
    return found


def outputs(importance: pd.DataFrame, attributions: pd.DataFrame) -> list[str]:
    """The outputs an explanation names, but :data:`ALL_OUTPUTS`, sorted: a page picks one where there are several.
    ``attributions`` is the table or only its index (``readers.Explanation.attribution_index``)."""
    named = set(importance["output"].astype(str)) | set(attributions["output"].astype(str))
    return sorted(named - {ALL_OUTPUTS})


# --- what the model relies on ---------------------------------------------------------------------


def evidence(ci_low: t.Any, t_low: t.Any = None) -> np.ndarray:
    """How far each input's permutation importance is evidence that the model relies on it, in three states.
    **Pure.**

    One-sided, on a loss. An interval is *shown* where its lower end is finite, and *above zero* where that lower end
    is above zero. ``ci_low`` is the people interval's lower end (the whiskers); ``t_low``, where given, the lower end
    of the interval across the parts (the corrected interval), which the tab passes where it shows it beside the
    whiskers (the scoring rounds, several pieces: :func:`shows_across_rounds`). Then:

    - :data:`RELIED_ON` where every interval shown is above zero;
    - :data:`MIXED` where two are shown and exactly one is above zero;
    - :data:`NO_EVIDENCE` where none is: a loss reliably below zero (the score rises when the input is shuffled) is
      no evidence of reliance either;
    - :data:`NO_INTERVAL` where none is shown.

    With one interval there are two states. The state is worked out when the tab draws and never stored.

    Returns
    -------
    numpy.ndarray
        One state per input, as strings.
    """
    low = np.asarray(ci_low, dtype="float64")
    across = (np.full(low.shape, np.nan) if t_low is None
              else np.broadcast_to(np.asarray(t_low, dtype="float64"), low.shape))
    with np.errstate(invalid="ignore"):
        shown = np.isfinite(low).astype(int) + np.isfinite(across).astype(int)
        above = (np.isfinite(low) & (low > 0.0)).astype(int) + (np.isfinite(across) & (across > 0.0)).astype(int)
    return np.where(shown == 0, NO_INTERVAL,
                    np.where(above == shown, RELIED_ON, np.where(above == 0, NO_EVIDENCE, MIXED))).astype(object)


def evidence_words(*, across_rounds: bool = False) -> dict[str, str]:
    """Each state of :func:`evidence` in plain words, as a chart's legend names it: its name
    (:data:`EVIDENCE_NAMES`), then the rule. Where the interval across the parts is shown beside the whiskers
    (``across_rounds``) the rule reads both intervals, and there are three states; otherwise one interval, and two.
    **Pure.**"""
    if across_rounds:
        return {RELIED_ON: f"{EVIDENCE_NAMES[RELIED_ON]}: both intervals above zero",
                MIXED: f"{EVIDENCE_NAMES[MIXED]}: only one interval above zero",
                NO_EVIDENCE: f"{EVIDENCE_NAMES[NO_EVIDENCE]}: neither interval above zero"}
    return {RELIED_ON: f"{EVIDENCE_NAMES[RELIED_ON]}: its interval above zero",
            NO_EVIDENCE: f"{EVIDENCE_NAMES[NO_EVIDENCE]}: its interval not above zero"}


def set_labels(parts: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, str]:
    """A short name for each set of inputs a chart draws, by its source as written: "steps features (descriptive)"
    for ``features:E3600_L7_S7_steps__my_split-pretrain_held_out[descriptive]``, "demographics (age, sex)", "steps
    window quality", "nights"; a source of any other kind as written. Where two sources would get the same short
    name, both keep theirs as written. **Pure.**

    ``parts`` maps each source as written to its parts (``experiments.design.source_parts``, the source grammar's own
    parser: ``kind``, ``name``, ``families``, ``roles``). A feature set's signal is read from its name
    (``preprocessing.io.features.config_slug``'s ``E<epoch>_L<length>_S<step>_<signal>``, then its population after
    ``__``); a name of another shape is said as it is.
    """
    short: dict[str, str] = {}
    for text, part in parts.items():
        kind, name = part.get("kind"), str(part.get("name") or "")
        signal = _signal(name)
        if kind == "features":
            families = [*part.get("families", ()), *part.get("named", ())]
            short[text] = f"{signal} features" + (f" ({', '.join(families)})" if families else "")
        elif kind == "demographics":
            roles = list((part.get("roles") or {}).keys())
            short[text] = "demographics" + (f" ({', '.join(roles)})" if roles else "")
        elif kind == "window_qc":
            short[text] = f"{signal} window quality"
        elif kind == "nights":
            short[text] = "nights"
        else:
            short[text] = str(text)
    counts: dict[str, int] = {}
    for label in short.values():
        counts[label] = counts.get(label, 0) + 1
    return {text: label if counts[label] == 1 else str(text) for text, label in short.items()}


def _signal(name: str) -> str:
    """A feature set's signal, from its name (``E3600_L7_S7_steps__population`` gives ``steps``); the name itself
    where it has another shape."""
    head = name.split("__", 1)[0]
    pieces = head.split("_", 3)
    if (len(pieces) == 4 and pieces[0][:1] == "E" and pieces[0][1:].isdigit() and pieces[1][:1] == "L"
            and pieces[1][1:].isdigit() and pieces[2][:1] == "S" and pieces[2][1:].isdigit() and pieces[3]):
        return pieces[3]
    return name


def by_push(names: t.Sequence[str], importance: pd.DataFrame, *, method: str, output: str) -> list[str]:
    """``names`` (a network's channels) with the largest pooled mean push of ``method`` first, as its chart orders
    them; a name with no row last, in its given order. **Pure.**"""
    rows = _with_round(importance)
    rows = rows.loc[(rows["method"] == method) & (rows["statistic"] == "mean_abs") & (rows["round"] == POOLED)
                    & (rows["output"].astype(str).isin([output, ALL_OUTPUTS]))]
    push = rows.groupby(rows["input"].astype(str))["value"].max()
    return sorted(names, key=lambda n: (-float(push.get(str(n), -np.inf)), list(names).index(n)))


def importance_choices(importance: pd.DataFrame) -> list[dict[str, str]]:
    """The importance charts the importance view draws, in order: grouped importance first (feature families,
    channels), then single inputs; within each, permutation importance first, then the attribution methods. A
    coefficient is the direction view's."""
    rows = importance.loc[importance["statistic"] != "coefficient"]
    order = {"permutation": 0, "shap": 1, "linear": 2, "integrated_gradients": 3, "occlusion": 4}
    combos = rows[["kind", "method", "statistic", "output"]].drop_duplicates()
    found = [dict(zip(("kind", "method", "statistic", "output"), map(str, c))) for c in combos.itertuples(index=False)]
    return sorted(found, key=lambda c: (c["kind"] != "group", order.get(c["method"], 9), c["output"]))


def importance_view(importance: pd.DataFrame, *, method: str, kind: str, statistic: str, output: str,
                    top_n: int | None = None, control: pd.DataFrame | None = None,
                    corrected: pd.DataFrame | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """One importance chart's rows: the pooled row of each input (largest first, the top ``top_n``), each round's
    value beside it, and the control's pooled rows of the same inputs.

    Largest first means, for a loss of score, the largest loss: a loss below zero (the score improved when the input
    was shuffled) is no evidence of reliance, so it sorts below every loss above zero, however large its size. A
    coefficient sorts by its size, its sign kept; a mean absolute attribution is never below zero.

    ``corrected`` is the explanation's corrected interval frame where the tab shows the interval across the parts
    (:func:`importance_numbers`' ``corrected``): its lower end is the second interval :func:`evidence` reads, on the
    rows it is shown beside.

    Returns
    -------
    pooled : pandas.DataFrame
        ``input``, ``value``, ``ci_low``, ``ci_high``, ``across_low``, ``across_high`` (the interval across the
        parts, NaN where it is not shown), ``n_people``, ``n_units``, ``scale``, ``evidence`` (:func:`evidence`,
        worked out on a loss, the only rows with an interval; :data:`NO_INTERVAL` on any other), largest first.
    rounds : pandas.DataFrame
        ``input``, ``round``, ``value``: each round's own reading of the inputs drawn.
    control : pandas.DataFrame or None
        ``input``, ``value``, ``ci_low``, ``ci_high``: the control's pooled reading of the inputs drawn, where
        ``control`` (its importance table) is given.
    """
    def mine(frame: pd.DataFrame) -> pd.DataFrame:
        frame = _with_round(frame)
        return frame.loc[(frame["method"] == method) & (frame["kind"] == kind) & (frame["statistic"] == statistic)
                         & (frame["output"] == output)]

    rows = mine(importance)
    pooled = rows.loc[rows["round"] == POOLED]
    order = pooled["value"] if statistic == "loss_of_score" else pooled["value"].abs()
    pooled = (pooled.assign(order=order).sort_values(["order", "input"], ascending=[False, True])
              .drop(columns="order"))
    if top_n is not None:
        pooled = pooled.head(top_n)
    nan = np.full(len(pooled), np.nan)
    if statistic != "loss_of_score":  # the only rows with an interval (the importance table's gate)
        state = np.full(len(pooled), NO_INTERVAL, dtype=object)
        across_low, across_high = nan, nan.copy()
    else:
        across_low, across_high = _across_rounds(pooled, corrected, method=method, kind=kind, statistic=statistic,
                                                 output=output)
        state = evidence(pooled["ci_low"], across_low)
    pooled = pooled.assign(evidence=state, across_low=across_low, across_high=across_high)
    pooled = pooled[["input", "value", "ci_low", "ci_high", "across_low", "across_high", "n_people", "n_units",
                     "scale", "evidence"]].reset_index(drop=True)
    shown = set(pooled["input"])
    rounds = rows.loc[(rows["round"] != POOLED) & rows["input"].isin(shown), ["input", "round", "value"]]
    rounds = rounds.reset_index(drop=True)
    chance = None
    if control is not None:
        theirs = mine(control)
        chance = theirs.loc[(theirs["round"] == POOLED) & theirs["input"].isin(shown),
                            ["input", "value", "ci_low", "ci_high"]].reset_index(drop=True)
    return pooled, rounds, chance


def n_more(importance: pd.DataFrame, *, method: str, kind: str, statistic: str, output: str, top_n: int) -> int:
    """How many pooled rows of the chart :func:`importance_view` leaves out past ``top_n``."""
    rows = _with_round(importance)
    rows = rows.loc[(rows["method"] == method) & (rows["kind"] == kind) & (rows["statistic"] == statistic)
                    & (rows["output"] == output) & (rows["round"] == POOLED)]
    return max(len(rows) - top_n, 0)


def ranked_inputs(pooled: pd.DataFrame) -> list[str] | None:
    """The inputs whose rank across rounds is worth showing, from :func:`importance_view`'s ``pooled``: those drawn
    relied on or with mixed evidence, in its order; ``None`` where its rows carry no evidence state (a chart with no
    interval), so every input is ranked. An empty list says nothing is relied on: there is no order to compare across
    rounds. **Pure.**"""
    states = pooled["evidence"].astype(str) if "evidence" in pooled.columns else pd.Series(dtype=str)
    if not (states != NO_INTERVAL).any():
        return None
    return list(pooled.loc[states.isin([RELIED_ON, MIXED]), "input"].astype(str))


#: Said in the ranks' place where no input is relied on (:func:`ranked_inputs` empty).
NO_RANKS_WORDS: str = "No input is relied on, so there is no order of inputs to compare across rounds."


def reading_line(pooled: pd.DataFrame, labels: t.Mapping[str, str] | None = None, *,
                 noun: str = "inputs") -> str | None:
    """The answer of a permutation chart in one line, from its ``pooled`` rows' evidence: the inputs relied on, those
    with mixed evidence and how many have none, by name (``labels`` where given; ``noun`` what a row is, plural),
    then, where one has mixed evidence, what that means (:data:`MIXED_WORDS`). ``None`` where the rows carry no
    evidence state. **Pure.**"""
    if "evidence" not in pooled.columns or not (pooled["evidence"].astype(str) != NO_INTERVAL).any():
        return None
    named = {state: [f"`{(labels or {}).get(str(i), str(i))}`" for i in pooled.loc[pooled["evidence"] == state,
                                                                                 "input"]]
             for state in (RELIED_ON, MIXED, NO_EVIDENCE)}
    parts = []
    for state in (RELIED_ON, MIXED):
        if named[state]:
            parts.append(f"**{EVIDENCE_NAMES[state].capitalize()}**: {_joined(named[state])}.")
    none = named[NO_EVIDENCE]
    if none and not parts:
        return (f"**{EVIDENCE_NAMES[NO_EVIDENCE].capitalize()}** for all {len(none)} {noun} drawn: nothing is "
                "relied on.")
    if none:
        said = _joined(none) if len(none) <= 3 else f"the other {len(none)}"
        parts.append(f"**{EVIDENCE_NAMES[NO_EVIDENCE].capitalize()}**: {said}.")
    if named[MIXED]:
        parts.append(MIXED_WORDS)
    return " ".join(parts)


def _short_metric(metric: str) -> str:
    """A metric's short name for an axis: its abbreviation where its full name ends with one, ``AUROC``."""
    name = results_view.metric_name(metric)
    if name.endswith(")") and "(" in name:
        return name[name.rindex("(") + 1:-1]
    return name


#: Said after the whiskers' words where the importance is pooled over more than one round. Each round's people also
#: trained the other rounds' models, so the rounds' losses move together, and the pooled interval, which re-draws
#: people within each round as if the rounds were independent, is too narrow: under no signal an input that carries
#: none was measured to escape a two-sided rule on the whiskers about one time in nine, where one in twenty is meant.
_NARROW_WHISKER_WORDS: str = ("Over all the rounds together, the whiskers re-draw people only, so they are narrower than they "
                              "should be: each round's people also trained the other rounds' models.")

#: Said after :data:`_NARROW_WHISKER_WORDS` where the numbers under the chart hold the interval across the parts
#: (:func:`importance_numbers`): Nadeau and Bengio's corrected resampled t interval of the rounds' own values, the
#: Results tab's interval across the parts, which counts the variation between training runs that the whiskers leave
#: out. It is usually the wider of the two, not always: it rests on the K rounds' values alone, a t interval on K - 1
#: degrees of freedom whose own width varies a lot, so it comes out narrower now and then.
ACROSS_PARTS_WORDS: str = ("The numbers give a second interval, the interval across the parts, as on the Results tab: "
                           "each round holds out one part of the people, and this interval measures how the rounds' own "
                           "values spread, with a standard correction for the overlap between their training sets "
                           "(Nadeau and Bengio's), an approximation, not an exact interval. It also counts how the "
                           "value would move with another training run, so it is usually wider; resting on the "
                           "rounds' own values alone (K − 1 degrees of freedom for K rounds), it can also come out "
                           "narrower.")

#: The three states in a careful reader's words (behind the expander), where both intervals are read.
_STATES_BOTH_WORDS: str = ("An interval is above zero where its lower end is. Full colour, relied on: both intervals "
                           "are above zero. Lighter and hatched, mixed evidence: one is and the other is not, so the two "
                           "readings disagree. Grey, no evidence: neither is. A drop reliably below zero, where the "
                           "score improves when the input is shuffled, is no evidence of reliance either, so it is "
                           "grey.")

#: The two states where one interval is read.
_STATES_ONE_WORDS: str = ("An interval is above zero where its lower end is. Full colour, relied on: the interval is "
                          "above zero. Grey, no evidence: it is not. A drop reliably below zero, where the score "
                          "improves when the input is shuffled, is no evidence of reliance either, so it is grey.")


#: Permutation importance's opening, said of what one bar is: a set of inputs, shuffled together, or a network's
#: channel (:data:`TECHNIQUE_WORDS` holds the single input's).
_PERMUTATION_OF: dict[str, str] = {
    "group": ("Shuffle a set of inputs together across the windows (a set is the inputs that come from one source, "
              "such as one table of features), so that they no longer carry any information, and see how much the "
              "model's score gets worse: the more it does, the more the model relied on that set."),
    "channel": ("Shuffle one channel across the windows, so that it no longer carries any information, and see how "
                "much the model's score gets worse: the more it does, the more the model relied on that channel."),
}


def permutation_words(scoring: t.Mapping[str, t.Any] | None, *, n_rounds: int = 1, across_rounds: bool = False,
                      kind: str = "input", network: bool = False) -> str | None:
    """What a permutation importance chart says, on the face of the page: the technique, said of what one bar is (a
    single input, :data:`TECHNIQUE_WORDS`; a set of inputs shuffled together; a network's channel, ``kind`` ``group``
    with ``network``), what a bar, a whisker and a dot are, and what its colour means, in two states or, where the
    interval across the parts is shown (``across_rounds``), three. ``None`` without a scoring record. **Pure.**

    The detail (on whom the input is shuffled, the intervals' caveats, the states' rule) is
    :func:`interval_details`'."""
    if not scoring:
        return None
    opening = (TECHNIQUE_WORDS["permutation"] if kind != "group"
               else _PERMUTATION_OF["channel" if network else "group"])
    what = "the input" if kind != "group" else ("the channel" if network else "the set")
    metric = _short_metric(str(scoring.get("metric")))
    change = "drop" if scoring.get("greater_is_better", True) else "rise"
    if n_rounds > 1 and across_rounds:
        each = (f"Each bar is the {change} in {metric}, the mean over the rounds; the whisker is its 95 % interval "
                f"over people, the dashed line its interval across the parts, and each dot one round's own {change}.")
    elif n_rounds > 1:
        each = (f"Each bar is the {change} in {metric}, the mean over the rounds, with its 95 % interval over people "
                f"as a whisker; each dot is one round's own {change}.")
    else:
        each = f"Each bar is the {change} in {metric}, with its 95 % interval over people as a whisker."
    if across_rounds:
        colour = (f"A bar's colour is the evidence that the model relies on {what}: full colour, "
                  f"**{EVIDENCE_NAMES[RELIED_ON]}** (both intervals above zero); lighter and hatched, "
                  f"**{EVIDENCE_NAMES[MIXED]}** (only one); grey, **{EVIDENCE_NAMES[NO_EVIDENCE]}** (neither).")
    else:
        colour = (f"A bar's colour is the evidence that the model relies on {what}: full colour, "
                  f"**{EVIDENCE_NAMES[RELIED_ON]}** (its interval above zero); grey, "
                  f"**{EVIDENCE_NAMES[NO_EVIDENCE]}**.")
    return f"{opening} {each} {colour}"


def interval_details(scoring: t.Mapping[str, t.Any] | None, *, explanandum: str | None, n_rounds: int = 1,
                     across_rounds: bool = False) -> list[str]:
    """What a careful reader may want of a permutation chart, behind its expander (:data:`INTERVALS_LABEL`), one
    paragraph each. **Pure.**

    On whom the input is shuffled: among the windows of the people its round held out (or of the people explained,
    for a single model), the rows of a piece's units permuted one input at a time, as scikit-learn's
    ``permutation_importance`` does; what the whiskers are; where ``n_rounds`` (the pieces read) is more than one,
    that pooled they are too narrow; where the numbers also show the interval across the parts (``across_rounds``:
    :func:`importance_numbers` returned one), what that interval counts (:data:`ACROSS_PARTS_WORDS`); then the rule
    of the states (:func:`evidence`). Empty without a scoring record."""
    if not scoring:
        return []
    metric = results_view.metric_name(str(scoring.get("metric")))
    among = ("the windows of the people its round held out" if explanandum in ("scoring_rounds", "select_rounds")
             else "the windows of the people explained")
    change = "drops" if scoring.get("greater_is_better", True) else "rises"
    lines = [f"The score is the {metric}. Each input in turn is shuffled among {among}, and the score {change}. "
             "The whiskers are a 95 % interval over re-drawn people."]
    if n_rounds > 1:
        lines.append(_NARROW_WHISKER_WORDS)
        if across_rounds:
            lines.append(ACROSS_PARTS_WORDS)
    lines.append(_STATES_BOTH_WORDS if across_rounds and n_rounds > 1 else _STATES_ONE_WORDS)
    return lines


# --- the interval across the parts ----------------------------------------------------------------

#: The importance table's columns that key a pooled row (``models.explain.tables.IMPORTANCE_KEY`` without
#: ``round``): the key a corrected interval frame is read by (``experiments.results.corrected_intervals``' ``by``),
#: said again because ``viz`` may not import ``models``; a test holds it equal.
IMPORTANCE_POOLED_KEY: tuple[str, ...] = ("method", "kind", "input", "output", "statistic")

#: :func:`importance_numbers`' columns: the pooled value, the people interval (the whiskers), the interval across the
#: parts (the Results tab's name for the same correction) and the evidence (:data:`EVIDENCE_NAMES`), then each round's
#: own value (:func:`round_label`).
NUMBERS_POOLED: str = "mean over rounds"
NUMBERS_INTERVAL: str = "interval over people (the whisker)"
NUMBERS_ACROSS_PARTS: str = "interval across the parts (the dashed line)"
NUMBERS_EVIDENCE: str = "evidence"

#: The decimals :func:`importance_numbers` rounds its values to, as its intervals are written
#: (``results_view.interval_words``).
NUMBERS_DECIMALS: int = 3


def shows_across_rounds(pieces: t.Sequence[t.Any], *, explanandum: str | None) -> bool:
    """Whether the importance view's numbers show the interval across the parts: an explanation of the models the experiment
    scored (``explanandum`` ``"scoring_rounds"``) over several pieces (one model per round), whose people interval is
    pooled over rounds. **Pure.**

    The correction's ratio of people held out to people trained on, 1 / (K - 1), is the scoring rounds': each of
    their models was fitted on the other K - 1 parts. Each round's chosen model (``"select_rounds"``) was fitted on
    K - 2 of them, so the interval would come out too narrow there, and it is not shown. A single piece (a kept
    model) gets none."""
    return explanandum == "scoring_rounds" and len(pieces) > 1


def _across_rounds(pooled: pd.DataFrame, corrected: pd.DataFrame | None, *, method: str, kind: str, statistic: str,
                   output: str) -> tuple[np.ndarray, np.ndarray]:
    """Each pooled row's interval across the parts, (low, high), from ``corrected``'s rows of the same chart joined
    by input: NaN where ``corrected`` is ``None``, the row has no people interval to set it beside, or either end is
    not finite. The one join :func:`importance_numbers` shows and :func:`importance_view`'s :func:`evidence` reads."""
    nan = np.full(len(pooled), np.nan)
    if corrected is None or not len(pooled):
        return nan, nan.copy()
    people = (np.isfinite(pooled["ci_low"].to_numpy(dtype="float64"))
              & np.isfinite(pooled["ci_high"].to_numpy(dtype="float64")))
    mine = corrected.loc[((corrected["method"].astype(str) == method) & (corrected["kind"].astype(str) == kind)
                          & (corrected["statistic"].astype(str) == statistic)
                          & (corrected["output"].astype(str) == output)).to_numpy(dtype=bool)]
    # One row per input: the frame holds one row per key of IMPORTANCE_POOLED_KEY.
    by_input = mine.set_index(mine["input"].astype(str))
    inputs = pooled["input"].astype(str).to_numpy()
    low = pd.to_numeric(by_input[results_view.CORRECTED_LOW].reindex(inputs), errors="coerce").to_numpy(
        dtype="float64")
    high = pd.to_numeric(by_input[results_view.CORRECTED_HIGH].reindex(inputs), errors="coerce").to_numpy(
        dtype="float64")
    across = people & np.isfinite(low) & np.isfinite(high)
    return np.where(across, low, np.nan), np.where(across, high, np.nan)


def importance_numbers(pooled: pd.DataFrame, rounds: pd.DataFrame, corrected: pd.DataFrame | None, *, method: str,
                       kind: str, statistic: str, output: str, network: bool = False) -> pd.DataFrame | None:
    """The numbers of one pooled importance chart: each input drawn (``pooled`` and ``rounds``,
    :func:`importance_view`'s, in its order), its value over all rounds with the people interval (the whiskers) and,
    beside it, the interval across the parts and the evidence it is relied on (``pooled``'s ``evidence``, by
    :data:`EVIDENCE_NAMES`), then each round's own value: the spread across rounds in numbers. Every value is rounded
    to :data:`NUMBERS_DECIMALS` decimals, as its intervals are written. **Pure.**

    ``corrected`` is the explanation's corrected interval frame (``experiments.results.corrected_intervals`` over its
    importance table, by :data:`IMPORTANCE_POOLED_KEY`: Nadeau and Bengio's corrected resampled t interval of each
    pooled row, from its rounds' values), of which the chart's rows (``method``, ``kind``, ``statistic``, ``output``)
    are joined by input. The interval across the parts is shown only beside a people interval (permutation
    importance's; a mean absolute attribution has none), so an input without one has an empty cell.

    Returns
    -------
    pandas.DataFrame or None
        ``input`` (``set of inputs`` for a group, ``channel`` for a network's), :data:`NUMBERS_POOLED`,
        :data:`NUMBERS_INTERVAL`,
        :data:`NUMBERS_ACROSS_PARTS` (each interval as ``low to high``, three decimals), :data:`NUMBERS_EVIDENCE`,
        then ``round 0``, …; ``None`` where ``corrected`` is ``None`` or no input drawn has both intervals: a single
        piece, or a chart with no people interval.
    """
    if corrected is None or not len(pooled):
        return None
    people_low = pooled["ci_low"].to_numpy(dtype="float64")
    people_high = pooled["ci_high"].to_numpy(dtype="float64")
    inputs = pooled["input"].astype(str).to_numpy()
    low, high = _across_rounds(pooled, corrected, method=method, kind=kind, statistic=statistic, output=output)
    if not np.isfinite(low).any():
        return None
    states = pooled["evidence"] if "evidence" in pooled.columns else pd.Series(NO_INTERVAL, index=pooled.index)
    table = pd.DataFrame({
        ("channel" if network else "set of inputs") if kind == "group" else "input": inputs,
        NUMBERS_POOLED: _rounded(pooled["value"].to_numpy(dtype="float64")),
        NUMBERS_INTERVAL: [_interval(lo, hi) for lo, hi in zip(people_low, people_high)],
        NUMBERS_ACROSS_PARTS: [_interval(lo, hi) for lo, hi in zip(low, high)],
        NUMBERS_EVIDENCE: [EVIDENCE_NAMES.get(str(state), "") for state in states],
    })
    if len(rounds):
        each = rounds.assign(input=rounds["input"].astype(str)).pivot_table(
            index="input", columns="round", values="value", aggfunc="first")
        for part in sorted(each.columns, key=_part_order):
            table[round_label(part)] = _rounded(each[part].reindex(inputs).to_numpy(dtype="float64"))
    return table


def _rounded(values: t.Any) -> np.ndarray:
    """Values rounded to :data:`NUMBERS_DECIMALS` decimals, a negative zero made zero (never "−0.000")."""
    return np.round(np.asarray(values, dtype="float64"), NUMBERS_DECIMALS) + 0.0


def _interval(low: float, high: float) -> str:
    """An interval as ``results_view.interval_words`` writes it, an end that would be written "-0.000" written
    "0.000"."""
    return results_view.interval_words(*(0.0 if pd.notna(end) and abs(end) < 5e-4 else end for end in (low, high)))


def axis_words(*, method: str, statistic: str, scale: str, scoring: t.Mapping[str, t.Any] | None = None,
               output_scale: str | None = None, output: str | None = None) -> str:
    """An importance or effect axis in plain units: "drop in AUROC", "change in the predicted probability of
    `case`"; never "SHAP value" alone.

    ``scale`` is the row's (``loss_of_score``'s metric, ``mean_abs``'s space, ``standardised_input`` for a
    coefficient); ``statistic`` ``"local"`` names one window's push (a dependence plot's axis); ``output_scale`` the
    space a linear model's output is in (its ``mean_abs`` rows' scale), which a coefficient's axis names; ``output``
    the group whose probability (or log-odds) the prediction is, named after it (not :data:`ALL_OUTPUTS`, nor a
    number's).
    """
    if statistic == "loss_of_score":
        greater = True if scoring is None else bool(scoring.get("greater_is_better", True))
        return f"{'drop' if greater else 'rise'} in {_short_metric(scale)} when shuffled"
    space = _space(scale, output)
    if statistic == "coefficient":
        out = _space(output_scale or "", output) if output_scale in _SCALE_WORDS else "the model's output"
        return f"change in {out} per standard deviation of the input"
    if method == "occlusion":
        return f"mean change in {space}, either way, when the channel is hidden"
    if method == "integrated_gradients":
        return f"mean push on {space}, either way, from the training mean"
    if statistic == "local":
        return f"push on {space} ({METHOD_WORDS.get(method, method)})"
    if method == "shap":
        return f"mean push on {space}, either way (SHAP)"
    if method == "linear":
        return f"mean push on {space}, either way (the input's term)"
    if method in ("ale", "ice"):
        return f"change in {space}"
    return space


def _space(scale: str, output: str | None) -> str:
    """What a scale measures, as an axis names it, with the group the probability or log-odds is of."""
    space = _SCALE_WORDS.get(scale, scale)
    if output and output != ALL_OUTPUTS and scale in ("probability", "log_odds"):
        space = f"{space} of {output}"
    return space


def towards_words(output: str | None, *, markdown: bool = True) -> str:
    """Which way "up" points, as the hour-and-day view says it: "towards `case`" for a group's probability; "up" for a
    number or every output. **Pure.**"""
    if not output or output == ALL_OUTPUTS:
        return "up"
    return f"towards `{output}`" if markdown else f"towards {output}"


#: :func:`prediction_words`' name for the pushes of each method that measures a classifier's pushes in log-odds.
_LOG_ODDS_PUSHES: dict[str, str] = {"shap": "SHAP's pushes", "linear": "the linear terms"}


def prediction_words(output_kind: str | None, output: str | None, *, methods: t.Iterable[str] = ()) -> str | None:
    """What the prediction is, for the summary: the predicted probability of the group picked, up meaning towards it;
    or the predicted number. ``None`` where the manifest does not say. **Pure.**

    ``output_kind`` is the manifest's (``models.schema.OUTPUT_KINDS``: ``probability``, ``score``, ``regression``).
    Where the explanation's ``methods`` hold one whose pushes on a classifier are in log-odds (SHAP on a tree model,
    a logistic regression's linear terms), that is said here once, so a chart in log-odds under a probability does
    not surprise."""
    named = output is not None and output != ALL_OUTPUTS
    if output_kind == "probability" and named:
        pushes = [_LOG_ODDS_PUSHES[m] for m in _LOG_ODDS_PUSHES if m in set(methods)]
        said = " and ".join(pushes)
        log_odds = (f" {said[:1].upper()}{said[1:]} are on the model's own scale, the log-odds: compare them with one "
                    "another." if pushes else "")
        return f"the model's predicted probability of `{output}`; a push up means towards `{output}`.{log_odds}"
    if output_kind == "probability":
        return "the model's predicted probability of each group."
    if output_kind == "score" and named:
        return f"the model's score for `{output}`, higher meaning more; a push up means towards `{output}`."
    if output_kind == "regression":
        return "the model's predicted number, in the label's units; a push up means a larger number."
    return None


def tree_shap_words(scale: str | None) -> str:
    """:data:`TREE_SHAP_WORDS` with the model's raw output named: the log-odds for a classifier."""
    output = {"log_odds": "the log-odds, for a classifier", "probability": "the predicted probability",
              "target_units": "the predicted value, in the label's units"}.get(scale or "", "its raw output")
    return TREE_SHAP_WORDS.format(output=output)


def technique_details(technique: str, *, scale: str | None = None) -> list[str]:
    """What a careful reader may want of a technique, behind its expander (:data:`DETAILS_LABEL`), one paragraph
    each: SHAP's mode and output (:func:`tree_shap_words`, ``scale`` its rows' scale), integrated gradients' baseline,
    occlusion's caution, what an ICE line reads. Empty for a technique that needs none. **Pure.**"""
    if technique in ("shap", "shap_dependence"):
        return [tree_shap_words(scale)]
    if technique == "integrated_gradients":
        return [GRADIENTS_BASELINE_WORDS]
    if technique == "occlusion":
        return [OCCLUSION_WORDS, OCCLUSION_CAUTION]
    if technique == "ice":
        return [ICE_WORDS]
    return []


def item_words(kind: str, *, network: bool = False, many: bool = False) -> str:
    """What one row of an importance chart is, bare: "input", "set of inputs", or a network's "channel" (``many``:
    the plural). **Pure.**"""
    if kind == "group":
        if network:
            return "channels" if many else "channel"
        return "sets of inputs" if many else "set of inputs"
    return "inputs" if many else "input"


def kind_words(kind: str, *, network: bool = False) -> str:
    """What an importance chart's rows are: each input, or, grouped, each set of inputs (a network's: each channel).
    **Pure.**"""
    if kind == "group":
        return "each channel" if network else "each set of inputs"
    return "each input"


def round_label(part: t.Any) -> str:
    """A round as a page names it: "round 2", from its part; the pooled row "all rounds"."""
    return "all rounds" if str(part) == POOLED else f"round {part}"


def round_ranks(importance: pd.DataFrame, *, method: str, kind: str, statistic: str, output: str,
                top_n: int = 10, inputs: t.Collection[str] | None = None,
                evidence: t.Mapping[str, str] | None = None) -> pd.DataFrame:
    """Each round's rank of the pooled top inputs (1 the one relied on most): the spread across rounds in numbers.

    Ranked as :func:`importance_view` orders a chart: a loss by its value (a loss below zero ranks below every loss
    above it), anything else by its size. ``inputs``, where given, keeps only those inputs' rows (each still ranked
    among every input of its round): the tab passes the inputs drawn relied on or mixed (:func:`ranked_inputs`).
    ``evidence``, where given, maps an input to its state, said in an ``evidence`` column after ``input``
    (:data:`EVIDENCE_NAMES`).

    Returns
    -------
    pandas.DataFrame
        ``input``, ``all rounds`` (the pooled rank), then one column per round (``round 1``, …), the top ``top_n``
        pooled inputs in order; empty where the chart has no round rows.
    """
    rows = _with_round(importance)
    rows = rows.loc[(rows["method"] == method) & (rows["kind"] == kind) & (rows["statistic"] == statistic)
                    & (rows["output"] == output)]
    if not (rows["round"] != POOLED).any():
        return pd.DataFrame(columns=["input"])
    size = rows.assign(size=rows["value"] if statistic == "loss_of_score" else rows["value"].abs())
    size["rank"] = size.groupby("round")["size"].rank(ascending=False, method="min").astype("int64")
    ranks = size.pivot(index="input", columns="round", values="rank")
    rounds = sorted((r for r in ranks.columns if r != POOLED), key=_part_order)
    if inputs is not None:
        ranks = ranks.loc[ranks.index.isin(list(inputs))]
    ranks = ranks.sort_values(POOLED).head(top_n)[[POOLED, *rounds]]
    ranks.columns = [round_label(c) for c in ranks.columns]
    out = ranks.reset_index().astype({c: "Int64" for c in ranks.columns})
    if evidence is not None:
        out.insert(1, "evidence", [EVIDENCE_NAMES.get(str(evidence.get(str(i), "")), "") for i in out["input"]])
    return out


def _part_order(part: t.Any) -> tuple[int, str]:
    text = str(part)
    return (int(text), "") if text.lstrip("-").isdigit() else (10 ** 9, text)


#: :func:`round_scores`' column for the pooled score's interval across the parts, after its ``interval``.
SCORE_ACROSS_PARTS: str = "interval across the parts"


def round_scores(metrics: t.Mapping[str, t.Any] | None, *,
                 across: tuple[float, float] | None = None) -> pd.DataFrame | None:
    """Each round's baseline score and the pooled mean (``metrics.json``'s ``rounds`` and its top level), one row
    each: ``round``, ``score``, ``interval``, ``people``, ``windows``; with :data:`SCORE_ACROSS_PARTS` after
    ``interval``, filled on the pooled row alone, where ``across`` (the pooled score's interval across the parts,
    :func:`score_words`) has both ends finite and the pooled row has a people interval to sit beside. ``None``
    without a score. **Pure.**"""
    if not metrics:
        return None
    def row(label: str, entry: t.Mapping[str, t.Any]) -> dict:
        low, high = entry.get("ci_low"), entry.get("ci_high")
        interval = "" if low is None or high is None else _interval(low, high)
        return {"round": label, "score": float(_rounded(entry["value"])), "interval": interval,
                "people": int(entry["n_people"]), "windows": int(entry["n_units"])}
    rounds = metrics.get("rounds") or {}
    out = [row(round_label(part), rounds[part]) for part in sorted(rounds, key=_part_order)]
    pooled = "the mean over rounds" if rounds else "everyone explained"
    out.append(row(pooled, metrics))
    table = pd.DataFrame(out)
    beside = _score_across(metrics, across)
    if beside:
        table.insert(list(table.columns).index("interval") + 1, SCORE_ACROSS_PARTS,
                     [""] * (len(table) - 1) + [beside])
    return table


def _score_across(metrics: t.Mapping[str, t.Any], across: tuple[float, float] | None) -> str:
    """The pooled score's interval across the parts as written (``low to high``), or ``""``: shown only where both
    ends are finite and the score has a people interval to sit beside, as the importance numbers show theirs."""
    if across is None or metrics.get("ci_low") is None or metrics.get("ci_high") is None:
        return ""
    low, high = across
    if not (np.isfinite(low) and np.isfinite(high)):
        return ""
    return _interval(low, high)


def score_words(metrics: t.Mapping[str, t.Any] | None, *, control: bool,
                across: tuple[float, float] | None = None) -> str | None:
    """The score on the people explained (``metrics.json``'s top level), for context, as the summary says it.
    **Pure.**

    A permutation control's (``control``) is scored on the shuffled labels it was fitted on, as the experiment scores
    a control, and says so. Where the explanation pools rounds, each round's score is under the checks. ``across``
    is the pooled score's interval across the parts (``experiments.results.score_corrected_interval``: Nadeau and
    Bengio's corrected interval of the rounds' scores), which the tab passes where it shows the interval across the
    parts (:func:`shows_across_rounds`); it is said after the people interval, and only beside one, where both its
    ends are finite. ``None`` without a score.
    """
    if not metrics:
        return None
    beside = _score_across(metrics, across)
    across_words = (f"; across the parts, which also counts how the score would move with another training run: "
                    f"{beside}") if beside else ""
    interval = "" if metrics.get("ci_low") is None else (
        f" (95 % interval over re-drawn people: {_interval(metrics['ci_low'], metrics['ci_high'])}{across_words})")
    each = f" Each round's is under **{SECTION_TITLES['checks']}**." if metrics.get("rounds") else ""
    name = results_view.metric_name(str(metrics["metric"]), markdown=True)
    whose = (f"the control's {name}, scored on the shuffled labels it was fitted on," if control
             else f"the model's {name}")
    rounds = len(metrics.get("rounds") or ())
    mean = f", the mean of its {rounds} rounds' scores as the experiment averages them" if rounds > 1 else ""
    return (f"On these {int(metrics['n_people']):,} people {whose} is "
            f"{float(metrics['value']):.3f}{mean}{interval}.{each}")


def round_scores_words(metric: str, *, control: bool) -> str:
    """The caption over :func:`round_scores`' table; a permutation control's (``control``) scores are on the
    shuffled labels it was fitted on. **Pure.**"""
    name = results_view.metric_name(metric, markdown=True)
    if control:
        return (f"The control's {name}, scored on the shuffled labels it was fitted on, on the people each round's "
                "model predicted, and their mean, as the experiment averages its rounds.")
    return (f"The model's {name} on the people each round's model predicted, and their mean, as the experiment "
            "averages its rounds.")


# --- which way it moves the prediction --------------------------------------------------------------


def effects_words(record: t.Mapping[str, t.Any] | None) -> str | None:
    """Which inputs were drawn, from the manifest's ``effects`` record's ``inputs_rule`` (the face of the page says
    what a curve is, :data:`TECHNIQUE_WORDS`' ``ale``). **Pure.**

    ``{"named": [...]}``: the inputs named when the explanation was made. ``{"by": "permutation", "n": N,
    "per_group": P}``: the default rule (``models.explain.effects.default_inputs``), up to N single inputs, at most P
    from one set of inputs, ranked by their set's pooled permutation loss, then their own. A record without a rule
    says nothing (``None``).
    """
    rule = (record or {}).get("inputs_rule") or {}
    if rule.get("named"):
        return "The inputs drawn are those named when the explanation was made."
    if rule.get("by") == "permutation" and rule.get("n") is not None:
        per = rule.get("per_group")
        at_most = "" if per is None else f", at most {int(per)} from each set of inputs"
        return (f"The inputs drawn: up to {int(rule['n'])}{at_most}, ranked by permutation importance, first their "
                "set's, then their own.")
    return None


def effects_count_words(drawn: int, of: int, record: t.Mapping[str, t.Any] | None = None) -> str | None:
    """How many inputs the effects draw, on the face of the page, where some are left out: "4 of the 6 inputs are
    drawn; **More detail** says which." ``None`` where every input is drawn, or the total is unknown. **Pure.**"""
    if of <= drawn or drawn <= 0:
        return None
    are = "is" if drawn == 1 else "are"
    rule = (record or {}).get("inputs_rule") or {}
    if rule.get("by") == "permutation" and rule.get("per_group") is not None:
        return (f"{drawn} of the {of} inputs {are} drawn: at most {int(rule['per_group'])} from each set of inputs, "
                "those that permutation importance ranks first.")
    return f"{drawn} of the {of} inputs {are} drawn; **{DETAILS_LABEL}** says how they were chosen."


def effect_inputs(effects: pd.DataFrame, *, output: str, method: str = "ale") -> list[str]:
    """The inputs with a curve of ``method`` for ``output``, in the order the run wrote them (its pick)."""
    rows = effects.loc[(effects["method"] == method) & (effects["output"] == output)]
    return list(dict.fromkeys(rows["input"].astype(str)))


def deciles(effects: pd.DataFrame, *, input: str, output: str) -> list[float]:
    """An input's deciles (10 % to 90 %), read from its pooled ALE curve: the grid's edges and the units in each bin
    give the share of units at or below each edge, and each decile is interpolated between edges."""
    rows = effects.loc[(effects["method"] == "ale") & (effects["round"] == POOLED) & (effects["input"] == input)
                       & (effects["output"] == output)].sort_values("position")
    if len(rows) < 2:
        return []
    x = rows["x"].to_numpy(dtype="float64")
    counts = rows["n_units"].astype("Float64").fillna(0).to_numpy(dtype="float64")
    share = np.cumsum(counts)
    if share[-1] <= 0:
        return []
    share = share / share[-1]
    return [float(np.interp(q, share, x)) for q in np.arange(1, 10) / 10]


def whole_number_points(effects: pd.DataFrame, *, input: str, output: str,
                        attributions: pd.DataFrame | None = None) -> list[float]:
    """The points of an input's pooled ALE curve where they are whole numbers one apart (at least two), and no value
    the run's attributions hold of the input lies off them; otherwise ``[]``.

    An ALE grid (``models.explain.effects.grid``) holds the input's least and greatest values over every window
    explained, and only values it takes: all of them where it takes at most ``n_bins`` + 1, quantiles of them
    otherwise. Points that are whole numbers one apart therefore leave no whole number between them that the
    input could take, so for an input of whole numbers (a flag, a count, a level) they are all its values, and
    marking them reads better than :func:`deciles` interpolated between them. The effects table does not say which
    branch built the grid, so the points can also be the quantiles of an input that takes other values: a share
    from 0 to 1 over too few windows for more than one bin has the grid [0, 1]. Where the run's attributions hold
    the input's values (``input_value`` of SHAP's or the linear model's rows, the units they sampled), one off the
    points shows that, and the input keeps its deciles; without them the points stand, and the words that name them
    (:data:`ALE_POINTS_WORDS`) say only what is known. A few-valued input whose values are not whole numbers one
    apart (halves, 0, 2 and 4) keeps its deciles. **Pure.**
    """
    rows = effects.loc[(effects["method"] == "ale") & (effects["round"] == POOLED) & (effects["input"] == input)
                       & (effects["output"] == output)].sort_values("position")
    x = rows["x"].to_numpy(dtype="float64")
    if len(x) < 2 or not np.isfinite(x).all() or not (x == np.round(x)).all() or not (np.diff(x) == 1).all():
        return []
    if attributions is not None and not np.isin(_attributed_values(attributions, input), x).all():
        return []
    return [float(v) for v in x]


#: The columns of the attributions table :func:`ale_ticks` reads (an input's values, :func:`whole_number_points`):
#: handed these alone, of its inputs' per-input rows, it finds what it finds in the whole table.
ALE_TICK_COLUMNS: tuple[str, ...] = ("axis", "input", "input_value")


def _attributed_values(attributions: pd.DataFrame, input: str) -> np.ndarray:
    """The values of ``input`` the attributions hold (``input_value`` of its per-input rows; NaN, a value the model
    was handed as missing, left out): empty where none holds it."""
    rows = attributions.loc[(attributions["axis"] == "input") & (attributions["input"] == input), "input_value"]
    return rows.dropna().to_numpy(dtype="float64")


def ale_ticks(effects: pd.DataFrame, *, inputs: t.Sequence[str], output: str,
              attributions: pd.DataFrame | None = None) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """What the ALE figure marks on each input's axis: ``(deciles, points)``, each input in one of the two, its curve's
    points where :func:`whole_number_points` finds them whole numbers one apart (checked against ``attributions``
    where given), its :func:`deciles` otherwise (``riseup.viz.render.explain.ale_curves`` draws and names each kind).
    **Pure.**"""
    deciles_of: dict[str, list[float]] = {}
    points_of: dict[str, list[float]] = {}
    for name in inputs:
        found = whole_number_points(effects, input=name, output=output, attributions=attributions)
        if found:
            points_of[name] = found
        else:
            deciles_of[name] = deciles(effects, input=name, output=output)
    return deciles_of, points_of


def people(attributions: pd.DataFrame) -> list[str]:
    """The people with local attributions (a unit's, or a person's day-by-hour map), sorted: whom the one-person view
    offers. ``attributions`` is the table or only its index (``readers.Explanation.attribution_index``)."""
    local = attributions.loc[attributions["axis"].isin(["input", "person_day_hour"])]
    return sorted(str(p) for p in local["participant_id"].dropna().unique())


# --- the checks -----------------------------------------------------------------------------------


def checks_table(checks: t.Mapping[str, t.Any] | None, pieces: t.Sequence[t.Mapping[str, t.Any]] = (), *,
                 methods: t.Collection[str] = ()) -> pd.DataFrame:
    """The checks recorded in the manifest, one row per check and round where it is per round: ``check``,
    ``round``, ``value`` (in words: "0", "below 0.000001", or six decimals). A check not computed is left out."""
    checks = dict(checks or {})
    said = {
        "reproduction_max_error": "the largest difference between the predictions worked out here and those the "
                                  "experiment scored",
        "additivity_max_error": f"{'the linear terms' if 'linear' in methods and 'shap' not in methods else 'SHAP'}"
                                ": the largest gap between a window's prediction and the average prediction plus "
                                "its pushes",
        "completeness_max_delta": "integrated gradients: the largest gap between a window's pushes and its "
                                  "prediction's distance from the baseline",
    }
    rows = []
    per_round = checks.get("rounds") or {}
    for name, words in said.items():
        for part in sorted(per_round, key=_part_order):
            value = (per_round[part] or {}).get(name)
            if value is not None:
                rows.append({"check": words, "round": round_label(part), "value": _plain(float(value))})
        if checks.get(name) is not None:
            rows.append({"check": words, "round": "the largest" if per_round else "",
                         "value": _plain(float(checks[name]))})
    again = [piece.get("part") if piece.get("part") is not None else POOLED for piece in pieces
             if piece.get("model_fitted_again")]
    if again:
        rows.append({"check": "models fitted again to be kept (their predictions are checked above)",
                     "round": _joined([round_label(p) for p in sorted(again, key=_part_order)]), "value": ""})
    return pd.DataFrame(rows, columns=["check", "round", "value"])


def _plain(value: float) -> str:
    """A check's difference in plain words, never in scientific notation."""
    if not math.isfinite(value):
        return ""
    if value == 0.0:
        return "0"
    if abs(value) < 1e-6:
        return "below 0.000001"
    return f"{value:.6f}"


def pair_control(run: t.Any, runs: t.Sequence[t.Any]) -> t.Any | None:
    """The complete explanation of ``run``'s permutation control made with the same people and settings, newest
    first, or ``None``.

    The same kept model, the same subset, the same rounds read (``run.explanandum``: the models the experiment scored,
    or the kept model in sample), the same settings (``run.settings``) and the same people sample: what makes its
    readings one draw of chance beside the model's, and its attributions comparable (:func:`control_agreement`).
    """
    max_people = (run.sample or {}).get("max_people")
    for other in runs:
        if (other.control and other.status == "complete" and other.contract is not None
                and other.kept_id == run.kept_id and other.subset == run.subset
                and other.explanandum == run.explanandum
                and other.settings == run.settings and (other.sample or {}).get("max_people") == max_people):
            return other
    return None


def _round_cells(attributions: pd.DataFrame, *, method: str, output: str,
                 rounds: t.Mapping[str, str] | None) -> pd.Series:
    """A network's mean absolute attribution per round and (channel, hour) cell of the ``hour`` axis: per round, the
    mean over its units of each unit's absolute hour sum (every unit as one round, :data:`POOLED`, where ``rounds``
    is not given). Indexed by ``round``, ``input``, ``position``."""
    rows = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == "hour")
                            & (attributions["output"] == output)]
    rows = rows.loc[np.isfinite(rows["value"].to_numpy(dtype="float64"))]
    rows = rows.assign(size=rows["value"].abs(),
                       round=rows["participant_id"].astype(str).map(dict(rounds or {})).fillna(POOLED))
    return rows.groupby(["round", "input", "position"])["size"].mean()


def _cells(per_round: pd.Series) -> pd.Series:
    """:func:`_round_cells` pooled: each cell's mean over the rounds."""
    return per_round.groupby(level=["input", "position"]).mean()


#: How a network's hour rows are read for :func:`control_agreement`: ``rows(found, columns=AGREEMENT_COLUMNS,
#: method=..., axis="hour", output=...)``, those columns of the rows of ``found``'s attributions holding those values
#: (the tab hands its cached slice).
RowsReader = t.Callable[..., pd.DataFrame]
#: The columns of a network's hour rows the agreement reads (:func:`_round_cells`).
AGREEMENT_COLUMNS: tuple[str, ...] = ("method", "axis", "output", "participant_id", "input", "position", "value")


def _own_rows(found: t.Any, *, columns: t.Sequence[str] | None = None, **equal: str) -> pd.DataFrame:
    """An explanation's attribution rows holding the values given, read by the explanation itself
    (``readers.Explanation.attribution_rows``): :func:`control_agreement`'s reader where none is handed."""
    return found.attribution_rows(columns=columns, **equal)


def _round_items(found: t.Any, *, method: str, output: str, rows: RowsReader | None = None) -> pd.Series:
    """Each round's own mean absolute attribution per item, indexed by ``round`` then the item: a table model's
    per-round ``mean_abs`` importance rows (by input), a network's :func:`_round_cells` of its hour rows, read
    through ``rows`` (:data:`RowsReader`; the explanation's own reader where ``None``)."""
    if method in ("shap", "linear"):
        table = _with_round(found.importance)
        table = table.loc[(table["method"] == method) & (table["kind"] == "input")
                          & (table["statistic"] == "mean_abs") & (table["output"] == output)]
        return table.set_index(["round", "input"])["value"].astype("float64")
    hours = (rows or _own_rows)(found, columns=AGREEMENT_COLUMNS, method=method, axis="hour", output=output)
    return _round_cells(hours, method=method, output=output, rounds=getattr(found, "people_rounds", None))


def _spearman(a: pd.Series, b: pd.Series) -> float | None:
    """Spearman's rank correlation of two series on the items both hold: ``None`` under :data:`MIN_AGREEMENT_ITEMS`
    items or where a side is constant."""
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < MIN_AGREEMENT_ITEMS or joined["a"].nunique() < 2 or joined["b"].nunique() < 2:
        return None
    value = joined["a"].corr(joined["b"], method="spearman")
    return float(value) if value is not None and math.isfinite(value) else None


def _rounds_agreement(per_round: pd.Series, items: pd.Index) -> float | None:
    """The mean, over each pair of rounds, of Spearman's correlation between the two rounds' values on ``items``
    (:func:`_spearman`): ``None`` with fewer than two rounds or no pair it can be computed on."""
    names = [r for r in per_round.index.get_level_values("round").unique() if r != POOLED]
    values = []
    for first, second in itertools.combinations(sorted(names, key=_part_order), 2):
        a = per_round.xs(first, level="round").reindex(items)
        b = per_round.xs(second, level="round").reindex(items)
        pair = _spearman(a, b)
        if pair is not None:
            values.append(pair)
    return float(np.mean(values)) if values else None


def _rounds_unread(found: t.Any) -> bool:
    """Whether a pooled explanation (more than one round read) holds no record of which round read each person:
    ``people_rounds`` empty, because the split could not be read or no longer matches the run."""
    parts = {p.get("part") for p in (getattr(found, "pieces", None) or ()) if p.get("part") is not None}
    return len(parts) > 1 and not getattr(found, "people_rounds", None)


def agreement_unread(model: t.Any, control: t.Any, *, method: str) -> bool:
    """Whether :func:`control_agreement` gives no value for a network's ``method`` because either pooled explanation
    holds no record of which round read each person: its (channel, hour) cells are pooled round by round, the
    experiment's way, and pooling them over every window instead would be another statistic. A table model's
    agreement reads the pooled rows the run wrote, and is never concerned. **Pure.**"""
    return method not in ("shap", "linear") and (_rounds_unread(model) or _rounds_unread(control))


#: The fewest items (inputs, or a network's channel-and-hour cells) :func:`control_agreement` correlates: under it,
#: a rank correlation says too little to read.
MIN_AGREEMENT_ITEMS: int = 5


@dataclasses.dataclass(frozen=True)
class AgreementReading:
    """:func:`control_agreement`'s reading.

    ``value`` is the Spearman rank correlation between the model's and its control's pooled mean absolute
    attributions, over ``n_items`` items (inputs, or a network's channel-and-hour cells). ``rounds`` is the model's
    own rounds' agreement on the same items, the reference the control's should fall below: the mean, over each pair
    of rounds, of their Spearman correlation, each round's attributions read on their own; ``None`` for a single
    piece, or where no pair of rounds gives one.
    """

    value: float
    n_items: int
    rounds: float | None


def control_agreement(model: t.Any, control: t.Any, *, method: str, output: str,
                      rows: RowsReader | None = None) -> AgreementReading | None:
    """How far the control's attributions agree with the model's (Adebayo et al. 2018's data-randomisation test),
    beside how far the model's own rounds agree with one another.

    The Spearman rank correlation between the model's and its control's pooled mean absolute attributions: per input
    for a table model (SHAP, linear: the pooled ``mean_abs`` importance rows), per (channel, hour) cell of the
    ``hour`` axis for a network (integrated gradients, occlusion: each cell averaged per round, then over the
    rounds). The control's agreement should be lower than the rounds' own (:class:`AgreementReading`'s ``rounds``,
    on the same items): one as high says the explanation follows the inputs more than what the model learned.

    ``model`` and ``control`` are ``readers.Explanation``\\ s (their ``importance``, ``pieces`` and
    ``people_rounds``, and a network's hour rows, read through ``rows``: :data:`RowsReader`, each explanation's own
    ``attribution_rows`` where ``None``; nothing else of their attributions is read). ``None`` where it cannot be
    computed: fewer than :data:`MIN_AGREEMENT_ITEMS` items in common, one side constant, or a pooled network
    explanation whose rounds cannot be told (:func:`agreement_unread`).
    """
    if agreement_unread(model, control, method=method):
        return None
    joined, rounds_only = _agreement_joined(model, control, method=method, output=output, rows=rows)
    value = _spearman(joined["model"], joined["control"])
    if value is None:
        return None
    return AgreementReading(value=value, n_items=len(joined), rounds=_rounds_agreement(rounds_only, joined.index))


def agreement_items(model: t.Any, control: t.Any, *, method: str, output: str,
                    rows: RowsReader | None = None) -> int:
    """How many items (inputs, or a network's channel-and-hour cells) the model's and its control's attributions
    have in common, as :func:`control_agreement` compares them (``rows`` as there): why a reading is not given,
    where it is not."""
    return len(_agreement_joined(model, control, method=method, output=output, rows=rows)[0])


def _agreement_joined(model: t.Any, control: t.Any, *, method: str, output: str,
                      rows: RowsReader | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """The model's and its control's pooled mean absolute attributions side by side (``model``, ``control``), on the
    items both have, and the model's own per-round rows (:func:`control_agreement`)."""
    model_rounds = _round_items(model, method=method, output=output, rows=rows)
    if method in ("shap", "linear"):
        def pooled(values: pd.Series) -> pd.Series:  # the run's own pooled rows
            return values.loc[values.index.get_level_values("round") == POOLED].droplevel("round")
        a = pooled(model_rounds)
        b = pooled(_round_items(control, method=method, output=output, rows=rows))
        rounds_only = model_rounds.loc[model_rounds.index.get_level_values("round") != POOLED]
    else:
        a = _cells(model_rounds)
        b = _cells(_round_items(control, method=method, output=output, rows=rows))
        rounds_only = model_rounds
    joined = pd.concat([a.rename("model"), b.rename("control")], axis=1, join="inner").dropna()
    return joined, rounds_only


#: Said in :data:`CONTROL_AGREEMENT_WORDS`' place for a value where :func:`agreement_unread` holds.
_ROUNDS_UNREAD_WORDS: str = ("not given: which round read each person could not be read back, so the hours cannot be "
                             "averaged round by round as the rounds' scores are")


def agreement_words(reading: AgreementReading | None, *, method: str, rounds_unread: bool = False,
                    n_items: int | None = None) -> str:
    """One line for :func:`control_agreement`'s reading (the rule is :data:`TECHNIQUE_WORDS`' ``control``, said
    once above): the method and what was compared, over how many items, the model's agreement with its control,
    then the model's own rounds' agreement and the verdict (:data:`AGREEMENT_LOWER`, :data:`AGREEMENT_NOT_LOWER`),
    or that one round gives nothing to set it beside. Where there is no reading, why: ``rounds_unread``
    (:func:`agreement_unread`) that the rounds could not be told apart; else, with ``n_items``
    (:func:`agreement_items`), too few items in common, by number, or one side the same everywhere; without it,
    either. **Pure.**"""
    table = method in ("shap", "linear")
    what = "each input's mean push" if table else "each channel's mean push at each hour of the day"
    item, items = ("input", "inputs") if table else ("channel-and-hour cell", "channel-and-hour cells")
    name = METHOD_WORDS.get(method, method)
    name = name[:1].upper() + name[1:]
    if reading is None:
        if rounds_unread:
            shown = _ROUNDS_UNREAD_WORDS
        elif n_items is not None and n_items < MIN_AGREEMENT_ITEMS:
            shown = (f"not given: it needs at least {MIN_AGREEMENT_ITEMS} {items} in common with the control, and "
                     f"there {'is' if n_items == 1 else 'are'} {n_items}")
        elif n_items is not None:
            shown = "not given: the model's or the control's pushes are the same everywhere"
        else:
            shown = (f"not given: too few {items} in common (under {MIN_AGREEMENT_ITEMS}), or one side the same "
                     "everywhere")
        return CONTROL_AGREEMENT_WORDS.format(what=f"{name} ({what})", value=shown) + "."
    head = CONTROL_AGREEMENT_WORDS.format(
        what=f"{name} ({what}, over {plural(reading.n_items, item, items)})",
        value=f"{_signed(reading.value)} between the model and its control")
    if reading.rounds is None:
        return head + _AGREEMENT_ONE_ROUND_WORDS + "."
    verdict = AGREEMENT_LOWER if reading.value < reading.rounds else AGREEMENT_NOT_LOWER
    return head + _AGREEMENT_ROUNDS_WORDS.format(rounds=_signed(reading.rounds), verdict=verdict)


def _signed(value: float) -> str:
    """A correlation to two decimals, with a true minus sign where it is below zero."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "−")


def floor_words(importance: pd.DataFrame) -> str | None:
    """A trivial baseline explained against another model's inputs (it uses none of its own): the verdict on the
    largest score it loses when one of them is shuffled, which should be exactly zero (the why is
    :data:`TECHNIQUE_WORDS`' ``floor``). ``None`` without permutation rows."""
    rows = _with_round(importance)
    rows = rows.loc[(rows["method"] == "permutation") & (rows["round"] == POOLED)]
    if not len(rows):
        return None
    largest = float(rows["value"].abs().max())
    if largest == 0.0:
        return "Shuffling any input costs it exactly nothing, as it should: the check passes."
    return (f"Shuffling an input costs it up to {largest:.3g}, which a model using no input cannot lose: the check "
            "fails, so the method itself adds importance here.")


#: The reproduction check's verdict where the models explained give exactly the predictions the experiment scored
#: (:func:`reproduction_words` says nothing then).
REPRODUCED_WORDS: str = ("The models explained give exactly the predictions the experiment scored: the check "
                         "passes.")

#: Why a nested cross-validation's kept model is explained in sample, and what would read it held out instead.
SCORING_NOT_KEPT_WORDS: str = ("The experiment did not keep each round's trained model, so these people are read by "
                               "the kept model, which was fitted on all of them. Launching the experiment again from "
                               "the Models tab keeps each round's model (its results do not change), and the "
                               "explanation is then read on the people each round held out.")


def scoring_not_kept(explanandum: str | None, *, subset: str | None, protocol: str | None) -> bool:
    """Whether an explanation of a nested cross-validation's kept model on its held-out parts fell back to the kept
    model, in sample, because the experiment kept no scoring model: :data:`SCORING_NOT_KEPT_WORDS` then says what
    would read it held out."""
    return explanandum == "in_sample" and subset == "evaluate" and protocol == "nested_cv"


def rounds_words(pieces: t.Sequence[t.Mapping[str, t.Any]]) -> str | None:
    """Which rounds' models were explained: "Explained with 3 models, one per round: rounds 0, 1 and 2." ``None``
    for one."""
    parts = [p.get("part") for p in pieces if p.get("part") is not None]
    if len(parts) < 2:
        return None
    return (f"Explained with {len(parts)} models, one per round: rounds "
            f"{_joined([str(p) for p in sorted(parts)])}.")


def person_label(participant_id: str, rounds: t.Mapping[str, str] | None) -> str:
    """A person as the picker lists them, with the round that read them where known."""
    part = (rounds or {}).get(str(participant_id))
    return str(participant_id) if part is None else f"{participant_id} ({round_label(part)})"


def ice_sample_words(settings: t.Mapping[str, t.Any] | None, *, n_rounds: int) -> str | None:
    """The people ICE lines are drawn for: "Drawn for up to 50 people per round, one window each." ``None`` where
    the settings do not say."""
    people_n = ((settings or {}).get("ale") or {}).get("ice_people")
    if people_n is None:
        return None
    per = " per round" if n_rounds > 1 else ""
    return f"Drawn for up to {int(people_n):,} people{per}, one window each."


def effects_gaps_words(record: t.Mapping[str, t.Any] | None) -> list[str]:
    """What the feature effects left out, from the manifest's ``effects`` record, one line per input concerned: the
    windows missing the input (left out of its curves) and the rounds that drew no curve for it. Empty where nothing
    was left out."""
    lines = []
    for name, entry in sorted(((record or {}).get("inputs") or {}).items()):
        missing = int(entry.get("n_units_missing") or 0)
        rounds = [str(p) for p in entry.get("rounds_without_curve") or []]
        said = []
        if missing:
            said.append(f"{plural(missing, 'window')} missing it, left out of its curves")
        if rounds:
            said.append(f"no curve in {'round' if len(rounds) == 1 else 'rounds'} {_joined(sorted(rounds))}")
        if said:
            lines.append(f"{name}: {'; '.join(said)}.")
    return lines
