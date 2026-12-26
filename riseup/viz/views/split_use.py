"""What Study design ⑤ says about how a dataset is used, and the words it says it in.

**It decides about the dataset; it never fits.** Pane ⑤ asks one question, how the dataset is used, answered by a
named **design**: **Hold-out**, **Nested cross-validation** or **Describe** (:data:`DESIGN_WORDS`). Each design names
one protocol of the experiment spec (:func:`protocol_of`), so the protocol is chosen in Study design and said by the
design's name (:func:`design_words`) in the study's summary. Then the **split** (a frozen split, the code's word too),
listed only where it suits the design (:func:`splits_for`), or, describing, chosen for the reader where one includes
everyone (:func:`split_for_describe`); with its people in a sentence (:func:`split_facts`: with its freeze record,
which folds became which set and what it is balanced on) and how ②'s groups, or a participants column, spread over
it (:func:`spread_table`, :func:`spread_warnings`), over the people with a window in the study once its windows are
known (:func:`people_with_windows`); and, where a label file is read, how the people were recruited (the task's
``representative``, :func:`representative_of`).

A split's people may be dealt into **folds** (the code's *parts*, ``task_fold``), and its three task sets are, on
the page, the **training set** (``task_fit``), the **model-selection set** (``task_select``) and the **evaluation
set** (``task_evaluate``): :data:`PLACE_WORDS`. Every study designed here reads only the people held out from
pre-training (``pretrain_held_out``); in a split with no pre-training (every split drawn here) that is everyone, and
the page names no part of pre-training's. Where a page does name one, a picker among a split's parts above all, its
words are the glossary's (:data:`SET_TERMS`, :func:`set_words`). Every count is exact: the app shows its user what
it holds.

- :data:`INTRO`, :data:`FOLDS_AND_SETS_WORDS`, :data:`DESIGN_QUESTION`, :data:`DESIGN_WORDS`,
  :data:`DESIGN_CAPTIONS` (:func:`design_caption`, with a clustering's), :data:`PLAIN_CV_WORDS`,
  :data:`UNCERTAINTY_WORDS` (:func:`uncertainty_words`; its first sentence :data:`INTERVAL_WORDS`) and
  :data:`CLUSTERS_HELD_OUT_WORDS`: the question, in plain words;
  :func:`designs_offered`, the designs an analysis's preset allows (``Preset.protocols``, read by
  ``riseup.experiments.design.protocols``); :func:`protocol_of`, the protocol a design names; :func:`design_of`, a
  saved experiment's protocol back as its design; :func:`design_words` and :data:`DESIGN_TERMS`, a design by its
  name and its glossary entry; :func:`sketch_caption`, what the sketch of the designs shows
  (:mod:`riseup.viz.views.split_example`);
- :data:`SET_TERMS` and :func:`set_words`: every part and set of a split by its glossary term, the one place a
  picker or a table takes a set's words from; :func:`sets_in_words`, the same words in a record's own sentence;
- :func:`suits`, :func:`splits_for`, :func:`needs_split`, :func:`split_for_describe` (with :func:`reserves_nobody`
  and :func:`chosen_for_you_words`) and :func:`split_facts` (with :func:`split_holds`, :func:`read_split_record`,
  :func:`folds_to_sets_words` and :func:`balanced_on_words`): the splits a design may read, the one Describe takes
  without asking, and what one holds;
- :func:`read_split` (the frozen split, through the outcome gate), :func:`group_values`, :func:`column_values`,
  :func:`spread_table` and :func:`spread_warnings` (with :data:`FEW_PEOPLE`): the spread of ②'s groups, or of a
  participants column, over a split, and where a group has nobody, or few people, in a set or fold; counted over
  every person dealt into the split until the study's windows are known, then over the people with a window in it
  (:func:`people_with_windows`), and said so under each table (:func:`spread_caption`); and where age, sex and the
  like are handled (:data:`SPREAD_COLUMNS_CAPTION`);
- :data:`RECRUITMENT_QUESTION`, :data:`RECRUITMENT_WORDS`, :func:`recruitment_answers`, :func:`recruitment_options`,
  :func:`recruitment_words`, :func:`representative_of` and :func:`recruitment_of`: how the people were recruited, in
  answers worded per analysis, and the task's ``representative`` it gives; and the same question asked again of one
  label file when a finished clustering is compared with it on Results (:func:`comparison_recruitment_question`,
  :data:`COMPARISON_RECRUITMENT_WORDS`), with the same answers;
- :func:`splits_table`, :func:`balance_of`, :func:`warning_words`, :func:`still_needs_words` and the forms' words
  (:data:`NAME_LABEL` and those beside it): the dataset's splits, and what a new one would save
  (``riseup.run.split``'s outcome record), its warnings worded from their facts.
"""

from __future__ import annotations

import dataclasses
import re
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.preprocessing.outcomes import split_files, splits
from riseup.run import split as split_runner

__all__ = [
    "BALANCE_CAPTION",
    "BALANCE_LABEL",
    "BALANCE_ROWS_HEADING",
    "BALANCE_TABLE_LINE",
    "BALANCED_ON_WORDS",
    "Balance",
    "CHECK_FIRST_DRAW_WORDS",
    "CHECK_FIRST_FILE_WORDS",
    "CHECK_HELP",
    "CHECK_LABEL",
    "CHOSEN_FOR_YOU_WORDS",
    "CLUSTERS_HELD_OUT_WORDS",
    "DEFAULTS_CAPTION",
    "DESCRIBE",
    "DESCRIPTIVE",
    "DESIGNS",
    "DESIGN_CAPTIONS",
    "DESIGN_QUESTION",
    "DESIGN_TERMS",
    "DESIGN_WORDS",
    "FEW_PEOPLE",
    "EVERYONE_WORDS",
    "FILE_CAPTION",
    "FOLDS_AND_SETS_WORDS",
    "FOLDS_CAPTION",
    "FOLDS_LABEL",
    "HOLD_OUT",
    "INTERVAL_WORDS",
    "INTRO",
    "MIN_FOLDS",
    "NAME_HELP",
    "NAME_LABEL",
    "NESTED",
    "NESTED_CV",
    "NEW_HEADING",
    "NEW_LABEL",
    "NOT_BALANCED_WORDS",
    "NOT_SAVED_NOTE",
    "NO_SPLITS_WORDS",
    "NO_SPLIT_WORDS",
    "ONLY_SPLIT_WORDS",
    "OWN_FILE_LINK",
    "PLACE_WORDS",
    "PLAIN_CV_WORDS",
    "COMPARISON_RECRUITMENT_QUESTION",
    "COMPARISON_RECRUITMENT_WORDS",
    "POPULATION_ANSWER",
    "RECRUITMENT_COLUMN_LABEL",
    "RECRUITMENT_QUESTION",
    "RECRUITMENT_VALUES_LABEL",
    "RECRUITMENT_WORDS",
    "REPLACE_HELP",
    "REPLACE_LABEL",
    "SAVED_WORDS",
    "SAVE_LABEL",
    "SET_TERMS",
    "SHARES_LABEL",
    "SHARE_LABELS",
    "SINGLE_SPLIT",
    "SPLIT_LABEL",
    "SPLIT_PLACEHOLDER",
    "SPLIT_TERM",
    "SPREAD_COLUMNS_CAPTION",
    "SPREAD_COLUMNS_LABEL",
    "SPREAD_DEALT_CAPTION",
    "SPREAD_HEADING",
    "SPREAD_WINDOWS_CAPTION",
    "STILL_NEEDS_WORDS",
    "UNCERTAINTY_WORDS",
    "balance_of",
    "balanced_on_words",
    "chosen_for_you_words",
    "column_values",
    "design_caption",
    "design_of",
    "design_words",
    "designs_offered",
    "fold_label",
    "folds_to_sets_words",
    "group_values",
    "needs_split",
    "people_with_windows",
    "protocol_of",
    "read_split",
    "read_split_record",
    "comparison_recruitment_question",
    "recruitment_answers",
    "recruitment_of",
    "recruitment_options",
    "recruitment_words",
    "uncertainty_words",
    "representative_of",
    "reserves_nobody",
    "set_words",
    "sets_in_words",
    "sketch_caption",
    "split_facts",
    "split_holds",
    "split_for_describe",
    "splits_for",
    "splits_table",
    "still_needs_words",
    "spread_caption",
    "spread_table",
    "spread_warnings",
    "suits",
    "warning_words",
]

#: The protocols ⑤ names (``models.experiment.PROTOCOLS``, held equal by ``tests/viz/test_split_use_view.py``; ``viz``
#: imports no ``models``). ``apply`` (testing a kept model on another dataset) is the command line's
#: (``riseup.run.apply``), never a design here nor on any tab.
SINGLE_SPLIT, NESTED_CV, DESCRIPTIVE = "single_split", "nested_cv", "descriptive"

#: The fewest folds nested cross-validation needs (``models.experiment.rounds_for`` refuses ``nested_cv`` on fewer),
#: and the fewest the three sets can be made from (``splits.default_subset_mapping``): one fold each.
MIN_FOLDS: int = 3

#: What a split is, said once, in ⑤'s introduction (and the glossary's entry, ``viz.views.model.GLOSSARY``).
SPLIT_TERM: str = "A **split** fixes, once and for all, which people are used for what."

#: ⑤'s introduction, always shown.
INTRO: str = ("Models are developed on some people and evaluated on others, so that results describe people the "
              f"models have never seen. {SPLIT_TERM} A person's recordings always stay together.")

#: Said right after :data:`INTRO`, before the sketch of the designs uses them: what folds and the three sets are
#: (the glossary's entries ``fold``, ``training set``, ``model-selection set`` and
#: ``evaluation set``, ``viz.views.model.GLOSSARY``, in one paragraph).
FOLDS_AND_SETS_WORDS: str = (
    "People may be dealt into **folds** of about equal size, each person in one fold only. Three **sets** have "
    "three jobs: models learn from the **training set**, the best model is chosen on the **model-selection "
    "set**, and it is evaluated once on the **evaluation set**.")

#: The designs, by key, in the page's order; their names, what each says beneath it, and the protocol each names.
HOLD_OUT, NESTED, DESCRIBE = "hold_out", "nested_cross_validation", "describe"
DESIGNS: tuple[str, ...] = (HOLD_OUT, NESTED, DESCRIBE)
DESIGN_QUESTION: str = "How is this dataset used?"
DESIGN_WORDS: dict[str, str] = {
    HOLD_OUT: "Hold-out",
    NESTED: "Nested cross-validation",
    DESCRIBE: "Describe",
}
#: The captions. A model chosen learns again from the people it was chosen with before it is evaluated (the
#: ``refit``, which ``nested_cv`` always does and ``single_split`` does unless a ``tuned`` threshold turns it off:
#: ``models.experiment._refit``; the Models tab's cut-off chosen on the model-selection set);
#: ``nested_cv``'s final round, fitted on every fold, is its kept model (the one Explain reads). Under ``nested_cv``,
#: choosing by inner cross-validation is said to be steadier and nothing more, as the Models tab says it
#: (``models_view.INNER_ADVICE``, with the literature behind it): averaging over several folds is steadier than
#: choosing on one. Under ``descriptive`` the number of clusters is the one typed on the Models tab: nothing chooses
#: it (``models.experiment._check_descriptive``); a comparison with labels there is made on the people clustered, so
#: it describes and does not test (``models.experiment.DESCRIPTIVE_MARK``, no permutation control under
#: ``descriptive``).
#: Nested cross-validation's kept model starts a paragraph of its own (a blank line: a radio's caption is Markdown,
#: its paragraphs drawn on lines of their own), and its caption ends on its trade-off, as Hold-out's does.
#: A clustering has no groups and no cut-off, so its Hold-out caption leaves the clause on the cut-off out
#: (:func:`design_caption`).
_HOLD_OUT_CHOSEN: str = ("People are split once into a training set, a model-selection set and an evaluation set. "
                         "Models learn from the training set, the best is chosen on the model-selection set and learns "
                         "again from both")
_HOLD_OUT_CUTOFF: str = " (not when the Models tab chooses its cut-off between groups on the model-selection set too)"
_HOLD_OUT_EVALUATED: str = (", and it is evaluated once on the evaluation set. Simple, but on a small dataset the "
                            "evaluation set is small and its results uncertain.")
DESIGN_CAPTIONS: dict[str, str] = {
    HOLD_OUT: _HOLD_OUT_CHOSEN + _HOLD_OUT_CUTOFF + _HOLD_OUT_EVALUATED,
    NESTED: ("People are dealt into folds. In each round one fold is the evaluation set, models are chosen on another "
             "fold (or by cross-validation over the rest, chosen on the Models tab: the steadier of the two) and "
             "learn from the remaining folds, and the best learns again from every fold but the evaluation set. The "
             "rounds rotate until everyone has been evaluated once.\n\n"
             "Then a final model learns from everyone, with the hyperparameters that "
             "scored best on the rounds' model-selection folds (or, with cross-validation over the rest, chosen by one "
             "more cross-validation over every fold), and that model is kept. It costs one training per round, but "
             "everyone is evaluated once."),
    DESCRIBE: ("Everyone is put in clusters at once, and nobody is held out, so the clusters describe these people "
               "only. The number of clusters is the one you give on the Models tab: nothing chooses it on these "
               "people. Comparing the clusters with labels here shows how well they match on these same people; it "
               "does not test them. To test them, hold people out (Hold-out or Nested cross-validation)."),
}

#: Said under the designs, always: the cross-validation that is not offered, and why (``models.experiment``
#: retires ``cv``; every protocol it runs chooses on people it does not evaluate).
PLAIN_CV_WORDS: str = ("Plain cross-validation, which chooses hyperparameters and evaluates on the same folds, is "
                       "not offered: its results are optimistic, which is why the nested version exists.")

#: Said under the designs, always: how sure a score is. A score over the people's results carries a bootstrap
#: interval (``analysis.bootstrap``: people resampled, a person's rows together, within each stratum; ``n`` 1000 in
#: ``compose.FIXED_FIELDS``); a clustering model's own criteria carry none (``analysis.clustering``: a
#: ``model_reported`` metric is not bootstrapped). The split is drawn once, so the deal's own variation is not measured.
#: Its first sentence, :data:`INTERVAL_WORDS`, is also what the Models tab says of the experiment's ``bootstrap``.
INTERVAL_WORDS: str = (
    "On the Results tab, a score comes with an interval from resampling the people scored 1,000 times (a person's "
    "sessions together and, with groups, within each group).")
_SPLIT_DRAWN_ONCE: str = ("Under Hold-out and Nested cross-validation the split is drawn once, so how much a result "
                          "depends on who fell in which set or fold is not measured.")
UNCERTAINTY_WORDS: str = f"{INTERVAL_WORDS} {_SPLIT_DRAWN_ONCE}"
_CLUSTER_CRITERIA_UNCERTAINTY: str = ("The scores a clustering model gives about itself, such as the silhouette, come "
                                      "without one.")


def design_caption(design: str, analysis: str | None) -> str:
    """What ``design`` says beneath it (:data:`DESIGN_CAPTIONS`) for ``analysis``: for a clustering, Hold-out's without
    the cut-off between groups, which a clustering never chooses. **Pure.**"""
    if design == HOLD_OUT and analysis == "clustering":
        return _HOLD_OUT_CHOSEN + _HOLD_OUT_EVALUATED
    return DESIGN_CAPTIONS[design]


def uncertainty_words(analysis: str | None) -> str:
    """:data:`UNCERTAINTY_WORDS` for ``analysis``; for a clustering, with the scores that carry no interval. **Pure.**"""
    if analysis != "clustering":
        return UNCERTAINTY_WORDS
    return f"{INTERVAL_WORDS} {_CLUSTER_CRITERIA_UNCERTAINTY} {_SPLIT_DRAWN_ONCE}"

#: Said under the designs for a clustering: what holding people out means for clusters. Under ``single_split`` and
#: ``nested_cv`` a clustering model is fitted on the fit people, its settings chosen on the select people, refitted on
#: both, and it assigns the evaluate people.
CLUSTERS_HELD_OUT_WORDS: str = (
    "Under hold-out or nested cross-validation, the clusters are found on the training set and their hyperparameters "
    "are chosen on the model-selection set; then the clusters are found again on both, and each person of the "
    "evaluation set is put in one of them. This tests whether the clusters hold in people not used to find them.")

#: The protocol each design names.
_PROTOCOLS: dict[str, str] = {HOLD_OUT: SINGLE_SPLIT, NESTED: NESTED_CV, DESCRIBE: DESCRIPTIVE}

#: The glossary's entry for each design that holds people out (``viz.views.model.GLOSSARY``).
DESIGN_TERMS: dict[str, str] = {HOLD_OUT: "hold-out", NESTED: "nested cross-validation"}


def protocol_of(design: str | None) -> str | None:
    """The protocol a design names: Hold-out ``single_split``, Nested cross-validation ``nested_cv``, Describe
    ``descriptive``; ``None`` while none is chosen. **Pure.**"""
    return _PROTOCOLS.get(str(design)) if design is not None else None


def design_of(protocol: str | None) -> str | None:
    """A saved experiment's protocol as ⑤'s design; ``None`` for one no design names. **Pure.**"""
    return {p: d for d, p in _PROTOCOLS.items()}.get(str(protocol))


def designs_offered(protocols: t.Iterable[str]) -> list[str]:
    """The designs whose protocol an analysis's preset allows, in the page's order. **Pure.** Describe is offered
    where ``descriptive`` is (a clustering's preset alone)."""
    allowed = set(protocols)
    return [d for d in DESIGNS if _PROTOCOLS[d] in allowed]


def design_words(design: str) -> str:
    """A design by its name (``Nested cross-validation``), as the study's summary says it. **Pure.**"""
    return DESIGN_WORDS[design]


def sketch_caption(*, n_people: int, n_folds: int, nested: bool) -> str:
    """What the sketch of the designs shows (:mod:`riseup.viz.views.split_example`), said beneath it. **Pure.**

    ``nested`` says whether the sketch draws Nested cross-validation, whose model-selection set it draws one way, and
    its kept model, which has no evaluation set of its own: how well it does is what the rounds measured, the pooled
    result of the outer rounds (``models.experiment``, its final round).
    """
    out = (f"A made-up dataset of {int(n_people)} people, not your data, dealt into {int(n_folds)} folds by the same "
           "code that deals a real split.")
    if nested:
        out += (" Under nested cross-validation each round's model-selection set is drawn as the next fold; the "
                "other way, cross-validation over the remaining folds, is chosen on the Models tab. The kept model "
                "learns from every fold; how well it does is what the rounds measured on people they had not seen.")
    return out


# --- the split ------------------------------------------------------------------------------------------------

#: The split selector's words, and what is said where the dataset holds none for the design, needs none, or holds
#: one Describe takes without asking.
SPLIT_LABEL: str = "Split"
SPLIT_PLACEHOLDER: str = "Choose a split"
#: Said under the split when only one suits the design (Hold-out or Nested cross-validation): it is chosen for the
#: reader, who can make another. Describe takes its split by its own rule (:func:`split_for_describe`).
ONLY_SPLIT_WORDS: str = "The only split that suits this design is chosen for you. To use another, make it below."
NO_SPLIT_WORDS: str = "This dataset has no split for this design yet: make one below."
EVERYONE_WORDS: str = "This dataset has no split, so everyone with recordings is put in clusters."
CHOSEN_FOR_YOU_WORDS: str = "Everyone in the split `{name}` is put in clusters: {people}, so it is chosen for you."

#: Each part and set of a split by the glossary's term for it (``viz.views.model.GLOSSARY`` holds an entry under
#: each, held so by ``tests/viz/test_split_use_view.py``): the three task sets an analysis uses
#: (``splits.TASK_SETS``) and pre-training's three parts (``splits.PRETRAIN_SETS``). The page never shows a set's
#: identifier where these words can stand for it: a picker's ``format_func`` and a table's cells read
#: :func:`set_words`.
SET_TERMS: dict[str, str] = {
    splits.TASK_FIT: "training set",
    splits.TASK_SELECT: "model-selection set",
    splits.TASK_EVALUATE: "evaluation set",
    splits.PRETRAIN_FIT: "pre-training set",
    splits.PRETRAIN_SELECT: "pre-training selection set",
    splits.PRETRAIN_HELD_OUT: "held out from pre-training",
}


def set_words(name: t.Any) -> str:
    """A part or set of a split as a picker or a table names it: its glossary term (:data:`SET_TERMS`),
    capitalised (``Training set``, ``Held out from pre-training``); any other name as it is. **Pure.**"""
    term = SET_TERMS.get(str(name))
    return term[:1].upper() + term[1:] if term else str(name)


#: The three task sets of a split (``splits.TASK_SETS``), as the page's tables and captions name them.
PLACE_WORDS: dict[str, str] = {k: set_words(k) for k in splits.TASK_SETS}

#: A part or set identifier in a record's own sentence, alone or a union of them (``task_fit+task_select``,
#: ``models.schema.SCORED_SETS``), never inside a longer identifier.
_SET_NAMES: re.Pattern = re.compile(
    r"(?<![\w+])((?:" + "|".join(sorted(map(re.escape, SET_TERMS), key=len, reverse=True)) + r")"
    r"(?:\+(?:" + "|".join(sorted(map(re.escape, SET_TERMS), key=len, reverse=True)) + r"))*)(?![\w+])")


def _the(name: str) -> str:
    term = SET_TERMS[name]
    return f"the people {term}" if name == splits.PRETRAIN_HELD_OUT else f"the {term}"


def sets_in_words(text: str) -> str:
    """A record's own sentence with every part or set identifier said in the glossary's words: ``task_select`` as
    *the model-selection set*, a union as each one's words joined by *and*, a sentence's first word capitalised;
    every other word the record's. **Pure.**

    For the sentences a page shows as the library wrote them (a kept model's statement of where its expected
    performance comes from, a count keyed ``"<rung> on <set>"``), which name sets by their identifiers.
    """
    def said(match: re.Match) -> str:
        words = " and ".join(_the(name) for name in match.group(1).split("+"))
        before = text[:match.start()].rstrip()
        return words[:1].upper() + words[1:] if not before or before.endswith((".", "!", "?")) else words

    return _SET_NAMES.sub(said, str(text))

#: How a fold is named in a table's column.
_FOLD: str = "Fold "


def fold_label(k: int) -> str:
    """A fold as a table's column names it: ``Fold 0``. **Pure.**"""
    return f"{_FOLD}{int(k)}"


def suits(summary: t.Any, protocol: str) -> bool:
    """Whether a split (``model.SplitSummary``) suits the protocol a design names. **Pure.**

    It must be read as a run reads it and frozen whole (its three sets fingerprinted where it has them, which every
    task requires); then Hold-out (``single_split``) needs its three sets, Nested cross-validation (``nested_cv``)
    :data:`MIN_FOLDS` folds or more, and Describe (``descriptive``) any frozen split.
    """
    if summary.problem is not None or not summary.frozen:
        return False
    if protocol == SINGLE_SPLIT:
        return any(summary.subsets.values())
    if protocol == NESTED_CV:
        return len(summary.parts) >= MIN_FOLDS
    return protocol == DESCRIPTIVE


def splits_for(summaries: t.Iterable[t.Any], protocol: str) -> list[str]:
    """The names of the splits that suit ``protocol`` (:func:`suits`), in the dataset's order. **Pure.**"""
    return [s.name for s in summaries if suits(s, protocol)]


def needs_split(summaries: t.Iterable[t.Any], protocol: str) -> bool:
    """Whether the design needs a split. **Pure.**

    Always, but for describing a dataset that holds no frozen split at all (no freeze record in force, a summary's
    ``recorded``): the task's ``split`` is then null and everyone with recordings is put in clusters, which the
    library allows under ``descriptive`` only and on such a root only (``tasks.support``).
    """
    return protocol != DESCRIPTIVE or any(s.recorded for s in summaries)


def reserves_nobody(summary: t.Any) -> bool:
    """Whether a split reserves nobody for pre-training: nobody is in ``pretrain_fit`` or ``pretrain_select``, and
    someone is held out from pre-training (``pretrain_held_out``), the people a study reads. **Pure.**"""
    sets = summary.sets or {}
    return (not sets.get(splits.PRETRAIN_FIT) and not sets.get(splits.PRETRAIN_SELECT)
            and bool(sets.get(splits.PRETRAIN_HELD_OUT)))


def split_for_describe(summaries: t.Sequence[t.Any], kept: str | None = None) -> str | None:
    """The split Describe takes without asking, or ``None`` to ask. **Pure.**

    A split that suits Describe (:func:`suits`) and reserves nobody for pre-training (:func:`reserves_nobody`) puts
    everyone it holds in clusters, so there is nothing to choose: where one such split qualifies, or several holding
    the same people (equal ``assignment_hash``, the membership's content hash), the first in the dataset's order is
    taken. Where they hold different people, or none qualifies, the reader chooses. A split already chosen
    (``kept``: the selector's value, or a saved experiment's split opened here) is kept where it qualifies, and the
    reader is asked where it does not: the page never replaces a split the reader or a saved experiment named.
    """
    every = [s for s in summaries if suits(s, DESCRIPTIVE) and reserves_nobody(s)]
    if not every or len({s.assignment_hash for s in every}) != 1:
        return None
    if kept is not None:
        return kept if kept in {s.name for s in every} else None
    return every[0].name


def _people(n: int) -> str:
    return "1 person" if int(n) == 1 else f"{int(n):,} people"


def chosen_for_you_words(summary: t.Any) -> str:
    """What ⑤ says where Describe takes a split without asking (:func:`split_for_describe`), its exact count.
    **Pure.**"""
    return CHOSEN_FOR_YOU_WORDS.format(name=summary.name, people=_people(summary.sets.get(splits.PRETRAIN_HELD_OUT, 0)))


#: What a split is balanced on, said after its facts as a fact, no warning:
#: its freeze record's ``provenance.balanced_on``, a label file's name or a column's, in the order balanced.
BALANCED_ON_WORDS: str = "Balanced on {sources}."
NOT_BALANCED_WORDS: str = "Not balanced on any column."


def read_split_record(root: paths.StorePath, name: str, *, filesystem=None) -> dict | None:
    """A frozen split's freeze record, read through the outcome gate (``split_files.read_frozen_split``); ``None``
    where the split cannot be read, so the page says nothing the record cannot tell."""
    try:
        return split_files.read_frozen_split(root, name, filesystem=filesystem).record
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return None


def folds_to_sets_words(record: t.Mapping[str, t.Any] | None, folds: t.Iterable[t.Any]) -> str | None:
    """Which folds became which of the three sets, from a split's freeze record: ``fold 0 the evaluation set, fold 1
    the model-selection set, the rest the training set``. **Pure.**

    Read from the record's ``subsets`` (``split_files.SUBSETS_RECORD_KEY``) where they were made from whole folds
    (``split_files.SUBSETS_FROM_FOLDS``, its ``mapping``: ``splits.default_subset_mapping`` unless the split was
    given another); ``folds`` are the split's folds (``SplitSummary.parts``), so the training set is *the rest* where
    it holds every fold the other two do not, and its folds are named otherwise. ``None`` where the record does not
    say: no record, sets drawn by shares or given in a file, or a split with no folds.
    """
    made = (record or {}).get(split_files.SUBSETS_RECORD_KEY)
    if not isinstance(made, t.Mapping) or made.get("from") != split_files.SUBSETS_FROM_FOLDS:
        return None
    mapping = made.get("mapping")
    every = sorted(int(f) for f in folds)
    if not isinstance(mapping, t.Mapping) or not every:
        return None
    try:
        by_set = {k: sorted(int(f) for f in mapping.get(k) or ()) for k in splits.TASK_SETS}
    except (TypeError, ValueError):
        return None
    if not all(by_set.values()):
        return None
    rest = sorted(set(every) - set(by_set[splits.TASK_EVALUATE]) - set(by_set[splits.TASK_SELECT]))
    fit = "the rest" if by_set[splits.TASK_FIT] == rest else _folds_words(by_set[splits.TASK_FIT])
    return (f"{_folds_words(by_set[splits.TASK_EVALUATE])} the {PLACE_WORDS[splits.TASK_EVALUATE].lower()}, "
            f"{_folds_words(by_set[splits.TASK_SELECT])} the {PLACE_WORDS[splits.TASK_SELECT].lower()}, "
            f"{fit} the {PLACE_WORDS[splits.TASK_FIT].lower()}")


def balanced_on_words(record: t.Mapping[str, t.Any] | None) -> str | None:
    """What a split is balanced on, from its freeze record, as a fact: :data:`BALANCED_ON_WORDS` naming each label
    file and column in the order balanced (``provenance.balanced_on``, written by ``riseup.run.split``), or
    :data:`NOT_BALANCED_WORDS` where it was balanced on nothing. ``None`` where the record cannot tell: no record, or
    one with no ``balanced_on`` (a split given in a file, or saved before RISE UP recorded it). **Pure.**"""
    provenance = (record or {}).get("provenance")
    balanced = provenance.get("balanced_on") if isinstance(provenance, t.Mapping) else None
    if not isinstance(balanced, list):
        return None
    if not balanced:
        return NOT_BALANCED_WORDS
    names = [b.get("labelling") or b.get("column") for b in balanced if isinstance(b, t.Mapping)]
    if not names or not all(names):
        return None
    return BALANCED_ON_WORDS.format(sources=_and([f"`{n}`" for n in names]))


def split_facts(summary: t.Any, protocol: str, *, record: t.Mapping[str, t.Any] | None = None) -> str:
    """What a chosen split holds for the design, in a sentence, from its exact counts. **Pure.**

    Hold-out: its people and each set's (the people held out from pre-training, in its three task sets); Nested
    cross-validation: its people and the size of its folds; Describe: the people put in clusters (its
    ``pretrain_held_out`` people).

    With the split's freeze record (``record``, :func:`read_split_record`), and only where it tells: under Hold-out,
    which folds became which set (:func:`folds_to_sets_words`, in brackets); under Hold-out and Nested
    cross-validation, what the split is balanced on (:func:`balanced_on_words`), a sentence of its own. Describe holds
    nobody out, so balancing is not said there.
    """
    out = f"`{summary.name}` {split_holds(summary, protocol)}"
    if protocol == SINGLE_SPLIT:
        made = folds_to_sets_words(record, summary.parts)
        return _then_balance(out + (f" ({made})." if made else "."), record)
    if protocol == NESTED_CV:
        return _then_balance(f"{out}.", record)
    return f"{out}."


def split_holds(summary: t.Any, protocol: str) -> str:
    """What a chosen split holds for the design, after its name: :func:`split_facts`' words without the name, the
    full stop or the freeze record's facts, as the study's summary says them (``deals 150 people into 5 folds of 30``). **Pure.**"""
    if protocol == SINGLE_SPLIT:
        n = {k: int(summary.subsets.get(k, 0)) for k in splits.TASK_SETS}
        return (f"splits {_people(sum(n.values()))}: {n[splits.TASK_FIT]:,} into the training set, "
                f"{n[splits.TASK_SELECT]:,} into the model-selection set, {n[splits.TASK_EVALUATE]:,} into the evaluation set")
    if protocol == NESTED_CV:
        sizes = [int(v) for v in summary.parts.values()]
        low, high = min(sizes), max(sizes)
        of = f"{low:,}" if low == high else f"{low:,} to {high:,}"
        return f"deals {_people(sum(sizes))} into {len(sizes)} folds of {of}"
    return f"holds {_people(summary.sets.get(splits.PRETRAIN_HELD_OUT, 0))}, all put in clusters at once"


def _then_balance(facts: str, record: t.Mapping[str, t.Any] | None) -> str:
    """``facts``, then what the split is balanced on where its record tells (:func:`balanced_on_words`)."""
    balanced = balanced_on_words(record)
    return f"{facts} {balanced}" if balanced else facts


# --- how the groups, or a column, spread over a split ---------------------------------------------------------

#: The line above the spread of ②'s groups, and the picker of participants columns to spread.
SPREAD_HEADING: str = "How your groups from ② spread over this split:"
SPREAD_COLUMNS_LABEL: str = "Also show the spread of participants columns"

#: Said under the picker of participants columns: where age, sex and the like are handled.
#: Nothing in a study designed here adjusts for a participants column; the split can be balanced on
#: one (``riseup.run.split``'s ``--stratify-column``, the draw form's **Balance the split**), and a table model on the
#: Models tab can read demographics alone (a ``demographics[...]`` source, ``compose.demographics_roles``), the
#: reference a wearable model is compared with.
SPREAD_COLUMNS_CAPTION: str = (
    "Age, sex and other participants columns are not adjusted for here. Check their spread over the split above, "
    "balance the split on them when you make one, and on the Models tab add a model that reads age and sex alone: if "
    "the models reading the wearable data do no better, they have not shown that the wearable data add anything beyond "
    "age and sex.")

#: What a spread table counts, said under it: until the study's windows are
#: known, every person dealt into the split; once they are, only the people with a window in the study, the people it
#: scores (:func:`spread_caption`).
SPREAD_DEALT_CAPTION: str = "People dealt into the split; those with no usable window are included."
SPREAD_WINDOWS_CAPTION: str = "People with windows in this study: {counted}."


def read_split(root: paths.StorePath, name: str, *, filesystem=None) -> pd.DataFrame:
    """A frozen split's rows, read through the outcome gate (``split_files.read_frozen_split``): one row per person
    with ``pretrain_set`` and, where it has them, ``task_fold`` and ``task_set``."""
    return split_files.read_frozen_split(root, name, filesystem=filesystem).frame


def _places(frame: pd.DataFrame, protocol: str) -> tuple[pd.Series, list[str]] | None:
    """Each ``pretrain_held_out`` person's column of the spread table, by id, and the columns in order; ``None``
    without any.

    Hold-out: the three sets. Nested cross-validation: the folds. Describe: the folds where the split has them,
    else its three sets.
    """
    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    ids = held_out[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy()
    has_folds = splits.TASK_FOLD_COLUMN in held_out.columns and held_out[splits.TASK_FOLD_COLUMN].notna().any()
    has_sets = splits.TASK_SET_COLUMN in held_out.columns and held_out[splits.TASK_SET_COLUMN].notna().any()
    if has_folds and protocol in (NESTED_CV, DESCRIPTIVE):
        folds = pd.Series(held_out[splits.TASK_FOLD_COLUMN].to_numpy(), index=ids).dropna().astype(int)
        return folds.map(fold_label), [fold_label(k) for k in sorted(folds.unique())]
    if has_sets and protocol in (SINGLE_SPLIT, DESCRIPTIVE):
        subsets = pd.Series(held_out[splits.TASK_SET_COLUMN].to_numpy(), index=ids).dropna().astype(str)
        return subsets.map(PLACE_WORDS), [PLACE_WORDS[k] for k in splits.TASK_SETS]
    return None


def people_with_windows(units: pd.DataFrame, *, groups: bool) -> pd.DataFrame:
    """The people with at least one window in a study, each with the groups their windows are in. **Pure.**

    ``units`` is the study's units as an experiment's plan builds them (``tasks.support.build_task``'s ``units``:
    one row per window, with ``participant_id`` and ``target``); ``groups`` says whether its ``target`` is ②'s group
    (a task of classes), not a number or nothing. One row per person and group they have a window in; ``value`` is
    null for a person whose windows carry no group (a regression, a clustering of everyone). A person dealt into the
    split with no window has no row: the study gives them no result, so a spread read through these
    (:func:`group_values`, :func:`column_values`) counts the people it scores.
    """
    ids = units[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy()
    held = (units["target"].astype("string").to_numpy() if groups and "target" in units.columns
            else [pd.NA] * len(units))
    out = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: ids, "value": pd.array(held, dtype="string")})
    return out.drop_duplicates().reset_index(drop=True)


def _among(values: pd.DataFrame, windows: pd.DataFrame | None, *, by_group: bool = False) -> pd.DataFrame:
    """``values`` kept for the people with windows (:func:`people_with_windows`), and, ``by_group``, for the groups
    their windows are in; unchanged where ``windows`` is ``None`` (the study's windows not yet known)."""
    if windows is None:
        return values
    pid = schema.PARTICIPANT_ID_COLUMN
    if not by_group:
        return values.loc[values[pid].astype(str).isin(set(windows[pid].astype(str))).to_numpy(dtype=bool)]
    grouped = windows.dropna(subset=["value"])
    held = set(zip(grouped[pid].astype(str), grouped["value"].astype(str)))
    return values.loc[[(str(p), str(v)) in held for p, v in zip(values[pid], values["value"])]]


def group_values(rows: pd.DataFrame, classes: t.Mapping[str, t.Sequence[str]], *,
                 windows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each person's groups from ②, from a label file's rows (``cohort_labels.read_rows``): one row per person and
    group they hold, a category mapped to its group, a category in no group left out. **Pure.**

    ``windows``, once the study's windows are known (:func:`people_with_windows`), keeps a person's group only where
    they have a window in it: a person with no window in the study is left out, as the study gives them no result.
    """
    group_of = {str(c): str(g) for g, cats in classes.items() for c in cats}
    values = rows[schema.LABEL_STATE_COLUMN].astype("string").map(group_of)
    out = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: rows[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy(),
                        "value": values.to_numpy()})
    return _among(out.dropna().drop_duplicates(), windows, by_group=True)


def column_values(people: pd.DataFrame, column: str, *, windows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each person's values of a participants column, as the file holds them: one row per person and value they hold
    (a column that changes between visits gives a person several). **Pure.**

    ``windows``, once the study's windows are known (:func:`people_with_windows`), keeps only the people with a window
    in the study.
    """
    out = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: people[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy(),
                        "value": people[column].to_numpy()})
    return _among(out.dropna().drop_duplicates(), windows)


def spread_caption(frame: pd.DataFrame, windows: pd.DataFrame | None) -> str:
    """What a spread table counts, said under it, every count exact. **Pure.**

    Before the study's windows are known (``windows`` ``None``): every person dealt into the split
    (:data:`SPREAD_DEALT_CAPTION`). Once known: the people with a window in the study, out of the split's
    ``pretrain_held_out`` people (:data:`SPREAD_WINDOWS_CAPTION`); that those without one get no result is ③'s to say
    (``study_design.windows_facts``), so it is not said twice.
    """
    if windows is None:
        return SPREAD_DEALT_CAPTION
    dealt = set(frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT),
                          schema.PARTICIPANT_ID_COLUMN].astype(str))
    n_dealt = len(dealt)
    n_with = len(dealt & set(windows[schema.PARTICIPANT_ID_COLUMN].astype(str)))
    if n_with == n_dealt:
        counted = f"all {n_dealt:,} in the split" if n_dealt != 1 else "the 1 person in the split"
        return SPREAD_WINDOWS_CAPTION.format(counted=counted)
    return SPREAD_WINDOWS_CAPTION.format(counted=f"{n_with:,} of the {n_dealt:,} in the split")


def _sorted(values: t.Iterable[t.Any]) -> list[t.Any]:
    values = list(values)
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def spread_table(frame: pd.DataFrame, values: pd.DataFrame, *, protocol: str, rows: t.Sequence[t.Any] | None = None,
                 name: str | None = None) -> pd.DataFrame | None:
    """How many people of each value sit in each column of a split, exactly. **Pure.**

    ``frame`` is the split (:func:`read_split`); ``values`` one row per person and value (:func:`group_values`,
    :func:`column_values`, kept to the people with windows once the study's are known). Only its
    ``pretrain_held_out`` people are counted, each once per value they hold. The columns are the
    three sets (Hold-out), or the folds (Nested cross-validation; Describe, where the split has folds, else its three
    sets); the rows are ``rows`` in their order (②'s groups, every one even where nobody holds it), else the values
    held, sorted, the index named ``name``. ``None`` where the split has no column to spread over.
    """
    placed = _places(frame, protocol)
    if placed is None:
        return None
    where, columns = placed
    held = values.loc[values[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(where.index)]
    held = held.assign(where=held[schema.PARTICIPANT_ID_COLUMN].astype(str).map(where))
    order = list(rows) if rows is not None else _sorted(held["value"].unique())
    counts = (held.groupby(["value", "where"])[schema.PARTICIPANT_ID_COLUMN].nunique()
              .unstack(fill_value=0) if len(held) else pd.DataFrame())
    table = counts.reindex(index=order, columns=columns, fill_value=0).fillna(0).astype(int)
    table.index.name = name
    table.columns.name = None
    return table


#: What a group missing from one of the three sets costs (Hold-out), by the column it is missing from. Planning
#: refuses it too: ``single_split`` needs every group in every set (``models.experiment``).
_HOLD_OUT_WARNINGS: dict[str, str] = {
    PLACE_WORDS[splits.TASK_FIT]: ("Nobody of group *{group}* is in the training set, so no model can learn it, and this "
                              "study would be refused when planned."),
    PLACE_WORDS[splits.TASK_SELECT]: ("Nobody of group *{group}* is in the model-selection set, so the best model cannot "
                                 "be chosen on it, and this study would be refused when planned."),
    PLACE_WORDS[splits.TASK_EVALUATE]: ("Nobody of group *{group}* is in the evaluation set, so the scores that compare "
                                   "groups cannot be measured on it, and this study would be refused when planned."),
}

#: What a group missing from a fold costs (Nested cross-validation; ``tasks.support``'s check of the folds).
_NESTED_WARNING: str = ("Group *{group}* has nobody in fold {fold}. Nested cross-validation needs every group in every "
                        "fold, so this study would be refused when planned.")

#: Fewer people of a group than this in a set or fold, and the page warns. 10 is RISE UP's own rule of thumb for
#: drawing the reader's attention to a small group, not a published threshold, so the warnings state the count and
#: never call 10 a published limit. A warning only: it refuses, hides and changes nothing, and it is no disclosure
#: floor. How each round chooses its model under nested cross-validation is asked on Models ①, with the same advice
#: for every study of labels or values (``models_view.INNER_ADVICE``); Results' warning on a small category reads the
#: same number (``results.FEW_PEOPLE_WORDS``).
FEW_PEOPLE: int = 10

#: What few people of a group in one of the three sets costs (Hold-out), by the set, said below :data:`FEW_PEOPLE`
#: (RISE UP's rule of thumb, not a published threshold): the direction of each cost, never a claim about 10 itself;
#: the model-selection set's in ``models_view.INNER_ADVICE``'s terms (the choice depends heavily on who the few people
#: are). Each warning ends on what puts more people of the group in that set.
_HOLD_OUT_FEW: dict[str, str] = {
    PLACE_WORDS[splits.TASK_FIT]: "models learn this group from few examples",
    PLACE_WORDS[splits.TASK_SELECT]: ("the best model is chosen on few people of this group, so the choice depends "
                                      "heavily on who they are"),
    PLACE_WORDS[splits.TASK_EVALUATE]: "its scores are measured on few people of this group, and are uncertain",
}
_HOLD_OUT_FEW_WARNING: str = ("Group *{group}* has {n} in the {place}, fewer than {few}: {cost}. Put categories "
                              "together in ②, or make a split that puts more people in that set.")

#: Said where a group has some people, but fewer than :data:`FEW_PEOPLE`, in folds (Nested cross-validation): only
#: the count, fold by fold, and where it matters: step ① of the Models tab asks how each round chooses its model
#: (``models_view.INNER_QUESTION``) and says how many people of each group one fold holds
#: (``models_view.fold_sizes_words``). No published threshold ties a way of choosing a model to a fold's size, so the
#: warning advises none; ①'s advice is the same for every study of labels or values (``models_view.INNER_ADVICE``).
_NESTED_FEW_WARNING: str = ("Group *{group}* has fewer than {few} people in {where}. Step ① of the Models tab, which "
                            "asks how each round chooses its model, shows how many people of each group one fold "
                            "holds.")


def _and(items: t.Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def spread_warnings(table: pd.DataFrame | None, protocol: str) -> list[str]:
    """Where ②'s groups miss a column of the spread table (:func:`spread_table`), or hold fewer than
    :data:`FEW_PEOPLE` people in one, the warnings, in the table's order. **Pure.**

    First a group missing from one of the three sets (Hold-out), or from a fold (Nested cross-validation), which the
    library refuses when the study is planned. Then a group with some people, but fewer than :data:`FEW_PEOPLE` (RISE
    UP's rule of thumb, not a published threshold), in a set (Hold-out: one warning per set, saying what few people
    there cost and what puts more of them in that set) or in folds (Nested cross-validation: one warning per group,
    naming its folds with their counts and pointing to step ① of the Models tab, which asks how each round chooses
    its model; it advises no way of choosing), which nothing refuses. Describe holds nobody out, so nothing is said
    there.
    """
    if table is None or protocol not in (SINGLE_SPLIT, NESTED_CV):
        return []
    out, few = [], []
    for group in table.index:
        small_folds = []
        for column in table.columns:
            n = int(table.at[group, column])
            if protocol == SINGLE_SPLIT and column in _HOLD_OUT_WARNINGS:
                if n == 0:
                    out.append(_HOLD_OUT_WARNINGS[column].format(group=group))
                elif n < FEW_PEOPLE:
                    few.append(_HOLD_OUT_FEW_WARNING.format(group=group, n=_people(n), place=str(column).lower(),
                                                            few=FEW_PEOPLE,
                                                            cost=_HOLD_OUT_FEW[column]))
            elif protocol == NESTED_CV and str(column).startswith(_FOLD):
                if n == 0:
                    out.append(_NESTED_WARNING.format(group=group, fold=str(column)[len(_FOLD):]))
                elif n < FEW_PEOPLE:
                    small_folds.append(f"fold {str(column)[len(_FOLD):]} ({n})")
        if small_folds:
            few.append(_NESTED_FEW_WARNING.format(group=group, few=FEW_PEOPLE, where=_and(small_folds)))
    return out + few


# --- how the people were recruited (the task's ``representative``) -------------------------------------------

RECRUITMENT_QUESTION: str = "How were the people in this dataset recruited?"
#: ⑥'s answer *drawn from the population*: its key, and the task's ``representative`` it gives
#: (``analysis.experiment.REPRESENTATIVE_ALL``, said again because ``viz`` may not import ``analysis``; a test holds
#: the two equal).
POPULATION_ANSWER: str = "all"
#: The answers, as a classification's page words them (:func:`recruitment_answers` words them per analysis).
RECRUITMENT_WORDS: dict[str, str] = {
    "none": "A number chosen for each group, as in a case-control study (for example, patients and healthy controls)",
    "all": "Drawn from the population the question is about (for example, everyone attending a clinic)",
    "column": "Only a marked part was drawn that way",
}
#: The first answer, worded for the analyses that do not recruit ②'s groups:
#: a regression's people across a range of the number, a clustering's by its label file's categories.
_RECRUITED_IN_CHOSEN_NUMBERS: dict[str, str] = {
    "regression": "Across a chosen range of the number (for example, equal numbers of mild and severe cases)",
    "clustering": "A number chosen for each category (for example, patients and healthy controls)",
}
RECRUITMENT_COLUMN_LABEL: str = "Column of the split"
RECRUITMENT_VALUES_LABEL: str = "Its values marking the people drawn from the population"

#: Why a clustering's agreement with a label file needs to know how its people were chosen: said under ⑥ on Study
#: design (:data:`_RECRUITMENT_EXPLAINED`) and under the same question when a finished clustering is compared with a
#: label file on Results (:data:`COMPARISON_RECRUITMENT_WORDS`). AMI and ARI are ``prevalence_dependent`` in
#: ``analysis.metrics.registry``.
_AGREEMENT_NEEDS_POPULATION: str = (
    "Two comparisons with your labels depend on how common each category is: the adjusted mutual information "
    "(AMI), the main one, and the adjusted Rand index (ARI). In a study that chose how many people to recruit in "
    "each category, they change with the share of each category even when the clusters do not. So they are computed "
    "only for people drawn from the population: with the first answer, they are not computed at all.")

#: What the recruitment changes, by analysis, with more than two groups too, and why some scores mislead: the
#: scores that depend on how common each group is (``prevalence_dependent`` in ``analysis.metrics.registry``) or on how
#: widely the numbers spread (``spread_dependent``), and those always computed.
_RECRUITMENT_EXPLAINED: dict[str, str] = {
    "classification": (
        "Some scores depend on how common each group is among the people evaluated: log loss, and with two groups the "
        "area under the precision-recall curve (AUPRC) and the Brier score. In a study that chose how many people to "
        "recruit in each group, they describe that mix, not a clinic or a population: they change with the share of "
        "each group even when the model does not. So they are computed only for people drawn from the population: "
        "with the first answer, they are not computed at all. The area under the ROC "
        "curve does not depend on it and is always computed. With two groups, the scores that need a cut-off between "
        "them are computed once the Models tab says where the cut-off comes from: sensitivity, specificity, balanced "
        "accuracy and the false-positive and false-negative rates always, and accuracy, precision and F1, which "
        "depend on how common each group is too, only for people drawn from the population. With more than two "
        "groups, each result is placed in its most likely group and scored there: balanced accuracy always, and "
        "accuracy, F1 and precision (the last two averaged over the groups) only for people drawn from the "
        "population."),
    "clustering": (
        f"{_AGREEMENT_NEEDS_POPULATION} The scores that do not depend on it, such as the cluster-score AUROC (how "
        "well the score of the cluster richest in a category picks out that category) and the silhouette, are always "
        "computed."),
    "regression": (
        "Two scores depend on how widely the numbers spread among the people evaluated: R² and skill (the share of "
        "the trivial baseline's error the model removes). In a study that "
        "recruited people across a chosen range, they describe that range, not a population, so unless you say who "
        "was drawn from the population they are computed on everyone, with a note saying so. The others, such as the "
        "mean absolute error, are always computed."),
}


#: ⑥ asked again of one label file, when a finished clustering is compared with it on Results: ``{file}`` is the
#: file's name. The answers are ⑥'s for a clustering (:func:`recruitment_answers`, :func:`recruitment_options`), and
#: each gives the comparison's ``representative`` as it gives a task's (:func:`representative_of`). Asked per file,
#: since an answer says how the people holding *that* file's categories were chosen.
COMPARISON_RECRUITMENT_QUESTION: str = "How were the people in `{file}` chosen?"

#: Said under :data:`COMPARISON_RECRUITMENT_QUESTION`: what the answer changes. With the first answer, each cluster's
#: odds ratios between categories are shown instead, which sampling by category leaves unchanged.
COMPARISON_RECRUITMENT_WORDS: str = (
    f"{_AGREEMENT_NEEDS_POPULATION} What is shown then, for each cluster, is how each category's people spread over "
    "the clusters and the odds ratios between categories, which choosing how many people to recruit in each category "
    "leaves unchanged. The table of who is in which cluster is exact whatever the answer.")


def comparison_recruitment_question(labelling: str) -> str:
    """:data:`COMPARISON_RECRUITMENT_QUESTION` for the label file ``labelling``. **Pure.**"""
    return COMPARISON_RECRUITMENT_QUESTION.format(file=labelling)


def recruitment_options(*, columns: bool) -> list[str]:
    """The answers offered: a marked part only where the chosen split has a column to mark it. **Pure.**"""
    return ["none", "all"] + (["column"] if columns else [])


def recruitment_answers(analysis: str | None) -> dict[str, str]:
    """The answers offered, by key (:func:`recruitment_options`), worded for ``analysis`` (``"classification"``,
    ``"regression"``, ``"clustering"``). **Pure.**

    The first (``"none"``) is said per analysis: per group for a classification, across a range of the number for a
    regression, per category for a clustering; the others read the same for every analysis. The keys, and so the
    task's ``representative`` each gives (:func:`representative_of`), are the same for all.
    """
    answers = dict(RECRUITMENT_WORDS)
    if analysis in _RECRUITED_IN_CHOSEN_NUMBERS:
        answers["none"] = _RECRUITED_IN_CHOSEN_NUMBERS[str(analysis)]
    return answers


def recruitment_words(analysis: str) -> str | None:
    """What the recruitment changes for ``analysis`` (``"classification"``, ``"regression"``, ``"clustering"``),
    said under the question; ``None`` for another. **Pure.**"""
    return _RECRUITMENT_EXPLAINED.get(analysis)


def representative_of(choice: str | None, column: str | None = None,
                      values: t.Sequence[str] = ()) -> tuple[bool, t.Any]:
    """The task's ``representative`` from the answer, and whether the answer is complete. **Pure.**

    ``"none"`` writes none (nobody is named as drawn from the population); ``"all"`` writes ``"all"``; a marked part
    writes ``{"column": ..., "values": [...]}`` once a column and a value are chosen. ``(False, None)`` while
    anything is still to choose.
    """
    if choice == "none":
        return True, None
    if choice == "all":
        return True, "all"
    if choice == "column" and column and values:
        return True, {"column": column, "values": list(values)}
    return False, None


def recruitment_of(representative: t.Any) -> tuple[str, str | None, list[str]]:
    """A saved task's ``representative`` as the answer, ``(choice, column, values)``. **Pure.**"""
    if representative is None:
        return "none", None, []
    if representative == "all":
        return "all", None, []
    return "column", representative.get("column"), list(representative.get("values") or [])


# --- the dataset's splits, and a new one ----------------------------------------------------------------------

#: The expander holding the splits and the forms making a new one, titled for both as ②'s is for the label files;
#: what it says with none; and the note on a split whose three sets' fingerprints
#: its freeze record does not hold.
NEW_LABEL: str = "See this dataset's splits, or make a new one"
NO_SPLITS_WORDS: str = "None yet. Draw one below, or use your own file."
NOT_SAVED_NOTE: str = "⚠️ its three sets are not saved yet"

#: The forms' words: their heading, the link to the docs on a split of one's own, and the
#: draw form's settings.
NEW_HEADING: str = "A new split"
OWN_FILE_LINK: str = "A split of your own, in full"
NAME_LABEL: str = "Name of the split"
#: A saved split is meant to stay as it is; the one way to change it is :data:`REPLACE_LABEL`, offered where the name
#: is taken (``split_files.freeze_split``'s ``overwrite``), so the help names it and does not say "fixed".
NAME_HELP: str = ("It becomes splits/<name>.parquet. A saved split is meant to stay as it is, so that every result "
                  "made with it deals the same people the same way: a different split takes a new name. Where the "
                  "name is taken, the form offers to replace the saved split instead.")
FOLDS_LABEL: str = "How many folds?"
FOLDS_CAPTION: str = ("People are dealt into folds of nearly equal size. The three sets are made from whole folds too "
                      "(fold 0 the evaluation set, fold 1 the model-selection set, the rest the training set), so one "
                      "split serves both hold-out and nested cross-validation.")
SHARES_LABEL: str = "Split by shares instead, with no folds"
SHARE_LABELS: dict[str, str] = {"fit": "Training share", "select": "Model-selection share",
                                "evaluate": "Evaluation share"}
BALANCE_LABEL: str = "Balance the split (optional)"
#: Balancing on the label file the study uses is the field's default, stratified k-fold on the label;
#: under the dealt rule a category with as many people as folds has someone in each.
BALANCE_CAPTION: str = ("Balancing spreads the people of each category evenly over the folds and sets. A label file "
                        "balances on each person's categories; a column on its values. Balancing on the label file "
                        "your study uses is the usual choice: it keeps every group in every fold where its numbers "
                        "allow.")
#: The line above each balancing source's table, in what a check shows; ``per`` names its columns: fold, set, or
#: both.
BALANCE_TABLE_LINE: str = "Balance on **{source}** (people in each {per}):"
#: The heading of a balance table's rows: a label file's categories, or a column's values.
BALANCE_ROWS_HEADING: str = "category"
#: The draw's settings the form does not ask (``riseup.run.split.DRAW_DEFAULTS``: seed 0,
#: ``--pretrain-held-out-fraction`` 1 and ``--pretrain-select-fraction`` 0, so nobody is reserved for pre-training,
#: and the page need not say so).
DEFAULTS_CAPTION: str = "Every setting not asked here keeps RISE UP's default (seed 0), which the split records."
CHECK_LABEL: str = "Check the split"
CHECK_HELP: str = "Draws the split and shows it. Writes nothing."
CHECK_FIRST_DRAW_WORDS: str = "Check first: the people per fold and set are shown before the split is saved."
SAVE_LABEL: str = "Save this split"
REPLACE_LABEL: str = "Replace the split of this name"
#: What replacing does (``split_files.freeze_split`` with ``overwrite``: the new assignment is written under the name,
#: the previous record kept beside it as ``<name>.frozen.<stamp>.json``).
REPLACE_HELP: str = ("Writes this split over the saved one, under the same name; a note of the old one's record is "
                     "kept beside it, not its file. Results already made with the old split were made with other "
                     "folds or sets: to compare with them, give this split a new name instead.")
#: Said once the runner has saved a split (in the expander, under the dataset's splits).
SAVED_WORDS: str = "the split is saved; it is listed above."
#: Said under a form for a new split while something is still to give:
#: "Still to choose" is the study's line alone.
STILL_NEEDS_WORDS: str = "The new split still needs: {missing}."

#: The own-file form's words, naming the file's columns (``splits.PRETRAIN_SET_COLUMN``) and the part a study reads
#: (``splits.PRETRAIN_HELD_OUT``) as the file holds them; the three task sets in the page's words
#: (:data:`PLACE_WORDS`). A split by site or by period is a split of one's own: RISE UP draws neither (``splits``),
#: and a file giving each person's fold passes the same gate (internal-external validation).
FILE_CAPTION: str = (f"Your file lists each person and, if you wish, their `{splits.PRETRAIN_SET_COLUMN}` and each "
                     f"`{splits.PRETRAIN_HELD_OUT}` person's fold and whether they are in the training, "
                     "model-selection or evaluation set. RISE UP checks it, then saves it, changing none of its "
                     "values. A split by site or by period (each site its own fold, say) is made this way: give each "
                     "person's fold in the file.")
CHECK_FIRST_FILE_WORDS: str = "Check first: the people in each set and fold are shown before the split is saved."


def still_needs_words(missing: t.Sequence[str]) -> str:
    """What a form for a new split still needs, in :data:`STILL_NEEDS_WORDS`: ``The new split still needs: a name,
    the number of folds.`` **Pure.**"""
    return STILL_NEEDS_WORDS.format(missing=", ".join(missing))


def _sets_cell(subsets: t.Mapping[str, int]) -> str:
    return ", ".join(f"{PLACE_WORDS[k].lower()}: {int(v):,}" for k, v in subsets.items() if k in PLACE_WORDS)


def splits_table(summaries: t.Iterable[t.Any]) -> list[dict[str, t.Any]]:
    """The dataset's splits as table rows: people, folds, the three sets and how each was made. **Pure.**"""
    rows = []
    for s in summaries:
        if s.problem:
            rows.append({"split": s.name, "people": None, "folds": "", "sets": "", "how": "",
                         "note": "⚠️ " + s.problem})
            continue
        rows.append({
            "split": s.name, "people": s.n_participants,
            "folds": ", ".join(f"{k}: {v:,}" for k, v in s.parts.items()) or "none",
            "sets": _sets_cell(s.subsets) or "none",
            "how": s.how, "note": "" if s.frozen else NOT_SAVED_NOTE,
        })
    return rows


@dataclasses.dataclass(frozen=True)
class Balance:
    """What a draw, or a file of the user's own, would save, from ``riseup.run.split``'s outcome record.

    Attributes
    ----------
    save : str
        The line saying how many people it would save, in Markdown.
    notes : tuple of str
        The people it leaves out, or keeps without scoring, each a sentence.
    folds, sets : str or None
        People per fold, and per set of the three, in a line; ``None`` where it makes none.
    tables : tuple
        ``(line, table)`` per balancing source: the line above the table (:data:`BALANCE_TABLE_LINE`), and its
        categories (rows) over the folds or sets (columns).
    warnings : tuple of str
        The runner's warnings, in the page's words (:func:`warning_words`).
    """

    save: str
    notes: tuple[str, ...]
    folds: str | None
    sets: str | None
    tables: tuple[tuple[str, pd.DataFrame], ...]
    warnings: tuple[str, ...]


def _place(where: str) -> str:
    """A balance record's place (a fold's number or a task set) as a column names it."""
    return PLACE_WORDS.get(where, fold_label(int(where)) if str(where).isdigit() else str(where))


def _have(n: int) -> str:
    return f"{_people(n)} {'has' if n == 1 else 'have'}"


def _listed(items: t.Sequence[str], conjunction: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {conjunction} {items[-1]}"


def _folds_words(folds: t.Sequence[t.Any]) -> str:
    return ("fold " if len(folds) == 1 else "folds ") + _listed([str(int(f)) for f in folds])


def _sets_words(subsets: t.Sequence[str]) -> str:
    return _listed([f"the {PLACE_WORDS.get(str(s), str(s)).lower()}" for s in subsets])


def _save_line(outcome: t.Mapping[str, t.Any]) -> str:
    """How many people a split would save, and where: the analyses' folds or sets; and, only where some are
    reserved for pre-training (``pretrain_fit`` or ``pretrain_select``: a split made elsewhere, since a draw here
    reserves nobody), how many are kept out of every study designed here, which reads ``pretrain_held_out`` alone."""
    n = int(outcome.get("n_participants", 0))
    sets = outcome.get("sets") or {}
    used = int(sets.get(splits.PRETRAIN_HELD_OUT, 0))
    reserved = int(sets.get(splits.PRETRAIN_FIT, 0)) + int(sets.get(splits.PRETRAIN_SELECT, 0))
    parts = outcome.get("parts") or {}
    where = (f"dealt into the {len(parts)} folds" if parts else
             "split into the three sets" if any((outcome.get("subsets") or {}).values()) else
             "for the analyses designed here")
    if used == n and not reserved:
        return f"**What it would save:** {_people(n)}, all {where}."
    line = f"**What it would save:** {_people(n)}: {used:,} {where}."
    if reserved:
        line += f" {_people(reserved)} {'is' if reserved == 1 else 'are'} kept out of every study designed here."
    return line


def _label_file_sources(outcome: t.Mapping[str, t.Any]) -> tuple[bool, ...]:
    """Whether each balancing source of a draw is a label file, in the runner's order: the order its outcome's
    ``balance`` rows first name them, the order of a stratum warning's ``values`` too. The runner names a label file
    by its path (``labels/<name>.parquet``) and a participants column by its name."""
    sources = dict.fromkeys(str(row["source"]) for row in outcome.get("balance") or [])
    return tuple(source.startswith(f"{labels_io.LABELS_DIRNAME}/") for source in sources)


def _stratum_value_words(value: t.Mapping[str, t.Any], *, label_file: bool) -> str:
    """One balancing source's value in a stratum, as a warning says it. A participants column's is its value
    (``sex female``). A label file's is the set of categories a person holds over all their labels in it
    (``riseup.run.split.strata_from_labelling``: ``episode`` for a person whose every label is *episode*,
    ``episode + well`` for one holding both and nothing else), so the words say no other category is held: the people
    counted are fewer than those holding the category at some label, as a count of the file's categories gives them.
    A person with no label in it is said so (``riseup.run.split.UNLABELLED_STRATUM``)."""
    name, said = value["name"], str(value["value"])
    if not label_file:
        return f"{name} {said}"
    if said == split_runner.UNLABELLED_STRATUM:
        return f"no label in {name}"
    return f"{name} {said} (no other category in any of their labels)"


def warning_words(facts: t.Mapping[str, t.Any], *, label_files: t.Sequence[bool] = ()) -> str | None:
    """One of ``riseup.run.split``'s warnings in the page's words, from its facts (the outcome record's
    ``warning_facts``), every count exact; the runner's own text for a kind the page does not word, and ``None`` for
    one the check's notes already say (a supplied file's people this dataset lacks, where it has no folds or sets).
    **Pure.**

    A *stratum* is the people sharing one value of every balancing source (each person's set of categories in the
    label file, a value of each column): under the dealt rule one smaller than the folds misses some.
    ``label_files`` says which of a stratum's values are a label file's, in order (:func:`_label_file_sources`); a
    label file's value is said as the set of categories it is (:func:`_stratum_value_words`), and where it is not
    known every value is said as it is, in the runner's order; where it is known, the columns' values come first.
    A *category* of the label file that misses a fold or set makes an analysis keeping it as a group of its own
    refused before it runs.
    """
    kind, size = facts.get("kind"), int(facts.get("size", 0))
    if kind == "stratum":
        values = facts["values"]
        known = tuple(label_files) if len(label_files) == len(values) else (False,) * len(values)
        # A label file's value last, so its words close the list (``group case and no label in mood_state``).
        ordered = sorted(zip(values, known), key=lambda pair: pair[1])
        who = " and ".join(_stratum_value_words(v, label_file=f) for v, f in ordered)
        if facts["places"] == "parts":
            missed = facts["missed"]
            return (f"Only {_have(size)} {who}, fewer than the {int(facts['of'])} folds: {_folds_words(missed)} "
                    f"{'has' if len(missed) == 1 else 'have'} none.")
        missed = facts["missed"]
        return f"{_have(size)} {who}, and {_sets_words(missed)} {'has' if len(missed) == 1 else 'have'} none."
    if kind == "category":
        category, missed = facts["category"], facts["missed"]
        if facts["places"] == "parts":
            places = f"fewer than the {int(facts['of'])} folds: {_folds_words(missed)}"
            sets = facts.get("missed_sets") or []
            after = f", and so {_sets_words(sets)} {'has' if len(sets) == 1 else 'have'} none" if sets else ""
        else:
            places, after = f"fewer than the {int(facts['of'])} sets: {_sets_words(missed)}", ""
        return (f"Only {_have(size)} the category {category} of {facts['label_file']}, {places} "
                f"{'has' if len(missed) == 1 else 'have'} none{after}. An analysis that keeps {category} as a group "
                "of its own is refused before it runs.")
    if kind == "not_in_dataset":
        places = [{"parts": "folds", "subsets": "sets"}[p] for p in facts.get("places") or []]
        if not places:
            return None
        one = " or ".join(p.removesuffix("s") for p in places)
        return (f"{_people(size)} of the file who {'is' if size == 1 else 'are'} not in this dataset "
                f"{'is' if size == 1 else 'are'} counted in the {' and '.join(places)} shown, so a {one} may hold "
                "fewer people here than it shows: an analysis refuses one that misses a group.")
    return str(facts.get("text", ""))


def balance_of(outcome: t.Mapping[str, t.Any]) -> Balance:
    """What the runner's dry run says a split would save, in the page's words, every count exact. **Pure.**"""
    save = _save_line(outcome)
    notes = []
    if outcome.get("n_excluded"):
        n = int(outcome["n_excluded"])
        notes.append(f"{_have(n)} no value to balance on and {'is' if n == 1 else 'are'} in no set.")
    if outcome.get("n_outside_split"):
        notes.append(f"{int(outcome['n_outside_split']):,} people of this dataset are not in the file, and are put in "
                     "no set.")
    if outcome.get("n_not_in_store"):
        notes.append(f"{int(outcome['n_not_in_store']):,} people of the file are not in this dataset: they are kept "
                     "in the split, and no analysis here scores them.")
    folds = ("People per fold: " + ", ".join(f"fold {k}: {int(v):,}" for k, v in outcome["parts"].items())
             if outcome.get("parts") else None)
    subsets = outcome.get("subsets") or {}
    in_sets = ("People per set: " + ", ".join(f"{PLACE_WORDS.get(k, k).lower()}: {int(v):,}"
                                              for k, v in subsets.items())
               if any(subsets.values()) else None)
    balance = pd.DataFrame(outcome.get("balance") or [])
    tables = []
    for source, rows in (balance.groupby("source", sort=False) if len(balance) else []):
        where = rows["where"].astype(str)
        per = ("fold" if where.str.isdigit().all() else "set" if not where.str.isdigit().any() else "fold or set")
        table = rows.assign(where=where.map(_place)).pivot_table(
            index="stratum", columns="where", values="n_participants", aggfunc="sum", sort=False)
        table.columns.name = None
        table.index.name = BALANCE_ROWS_HEADING
        tables.append((BALANCE_TABLE_LINE.format(source=source, per=per), table))
    facts = outcome.get("warning_facts")
    sources = _label_file_sources(outcome)
    warnings = (tuple(words for words in (warning_words(f, label_files=sources) for f in facts) if words)
                if facts is not None else tuple(str(w) for w in outcome.get("warnings") or []))
    return Balance(save=save, notes=tuple(notes), folds=folds, sets=in_sets, tables=tuple(tables),
                   warnings=warnings)
