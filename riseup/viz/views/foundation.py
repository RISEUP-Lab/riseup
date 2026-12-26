"""What the Models tab says about a foundation model for time series, and the words it says it in. **Pure.**

A **foundation model** here is a network others trained on many series and published, used unchanged by RISE UP:
it reads each window's measures and gives a list of numbers per measure, and RISE UP trains only a small model on
those numbers (logistic regression for groups, ridge regression for a number; the experiment's *readout*,
``experiments.compose.READOUT_FIXED``). This module words it, as Models ② offers it
and ⑤ computes it.

**It decides about a model's words; it never reads a model.** ``viz`` imports neither ``models`` nor
``experiments``, so a model arrives as plain data (:class:`Model`, built by :func:`model_from` from the catalogue's
card, ``foundation.base.facts`` and its pinned weights), and whatever needs the library to say is said there and
handed over: whether a window is too long for it (``foundation.base.series_length_problem``, the one rule), whether
its library is installed (``Registry.availability``), whether its weights are on this machine
(``foundation.weights.weights_available``). Nothing here is true of one dataset only: every sentence is made of the
model's facts and the open study's windows (:func:`slots_of`).

- :class:`Model`, :func:`model_from`, :func:`option` and :func:`slots_of`: a model as plain data, its name in a list,
  and how many values per measure the study's windows hold;
- :data:`KIND`, :data:`KIND_WORDS`, :data:`KIND_CAPTION`: the group of ② (``models_view.KIND_WORDS`` lists it), and
  :func:`offered`, the rule offering it (a readout reads the study's label);
- :func:`not_offered_words` with :func:`library_words`, and :func:`design_refusal_words` with
  :data:`DESIGN_REFUSAL_WORDS`: why a model cannot run here (or under the experiment's design, also said beside one
  already in the experiment) and what would unlock it;
  :func:`weights_words`, :func:`download_label`: weights not on this machine;
- the form: :func:`gives_words`, :data:`MEASURES_LABEL`, :func:`measure_option`, :func:`measures_for` (the measures
  a model may read), :func:`unscored_window_words`, :func:`as_recorded_words` (with :data:`FITTED_INPUT_WORDS` for a
  model standardised across people, :data:`SHIFT_WORDS` for one fed each measure less a value), :func:`gap_words`
  (with :data:`FILLED_GAP_WORDS`), :func:`resample_words`, :func:`regularisation_words`;
- the card: :func:`card_lines`, :func:`card_markdown`, :data:`TRAINED_TO_WORDS`, :data:`RESCALE_WORDS`,
  :func:`card_heading`;
- a readout's one name on every page, :func:`readout_label` (:data:`READOUT_WORDS`, by learner), and a model in the
  experiment's list and plan: :func:`readout_line`, :func:`readout_what`;
- ⑤: :func:`reading_needed_words`, :func:`read_label`, :func:`unscored_words`,
  :func:`read_words`, :data:`READING_HEADING`, :data:`READING_LIVE_HEADING`, :data:`READING_LIVE_WORDS`,
  :data:`READING_STOP_WORDS`, :func:`governed_reading_words`, :func:`reading_failed_words`,
  :func:`reading_out_of_memory_words`, :func:`reading_no_outcome_words`, :func:`launch_now_words`; and, so that
  reading is never taken for the launch, :data:`READING_NOT_LAUNCH_WORDS`, :func:`read_saves_words` and
  :data:`READ_WAITS_SAVE_WORDS` (the reading button saves the experiment first).
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.preprocessing.windowing import dense
from riseup.viz.views import build_estimate
from riseup.viz.views import cohort_summary as cohort_summary_view
from riseup.viz.views import machine as machine_view
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.words import size_words

__all__ = [
    "DESIGN_REFUSAL_WORDS",
    "FILLED_GAP_WORDS",
    "KIND",
    "KIND_CAPTION",
    "KIND_WORDS",
    "LIBRARY_BY_HAND_WORDS",
    "LIBRARY_WORDS",
    "MEASURES_LABEL",
    "Model",
    "READING_HEADING",
    "READING_NOT_LAUNCH_WORDS",
    "READ_WAITS_SAVE_WORDS",
    "READING_LIVE_HEADING",
    "READING_MEMORY_NEXT_STEP",
    "READING_LIVE_WORDS",
    "READING_STOP_WORDS",
    "READOUT_WORDS",
    "RESCALE_WORDS",
    "SHIFT_WORDS",
    "STRONGER",
    "TRAINED_TO_WORDS",
    "as_recorded_words",
    "card_heading",
    "card_lines",
    "card_markdown",
    "design_refusal_words",
    "download_label",
    "gap_words",
    "gives_words",
    "governed_reading_words",
    "launch_now_words",
    "measure_option",
    "model_from",
    "not_offered_words",
    "offered",
    "option",
    "read_label",
    "read_saves_words",
    "read_words",
    "reading_failed_words",
    "reading_no_outcome_words",
    "reading_out_of_memory_words",
    "reading_needed_words",
    "readout_label",
    "readout_line",
    "readout_what",
    "regularisation_words",
    "resample_words",
    "slots_of",
    "unscored_window_words",
    "unscored_words",
    "weights_words",
]

#: The group's key on ② (``models_view.KIND_WORDS``), its name and what it means.
KIND: str = "foundation"
KIND_WORDS: str = "Foundation models for time series"
KIND_CAPTION: str = ("Networks already trained by others on many series, used unchanged. RISE UP trains only a small "
                     "model, the *readout*, on what they produce for each window.")

#: Each readout's learner in words, by its registry key (``compose.READOUT_FIXED``'s learners): the one definition
#: every sentence naming a readout reads.
READOUT_WORDS: dict[str, str] = {"logreg": "logistic regression", "ridge": "ridge regression"}

#: What a readout reads, by the target kind it serves (``compose.READOUT_FIXED``'s keys), in the card's words.
_SERVES: dict[str, str] = {"classes": "groups", "value": "a number"}

#: What a model was trained to do (``foundation.catalogue.TRAINED_TO``), in plain words.
TRAINED_TO_WORDS: dict[str, str] = {
    "forecast": "Forecast the next values of a series.",
    "tell_apart": "Tell series of different kinds apart.",
    "fill_in": "Fill in parts of a series that were hidden from it.",
}


@dataclasses.dataclass(frozen=True)
class Model:
    """One foundation model as plain data: its card (``foundation.catalogue.Card``), how it reads a window
    (``foundation.base.facts``) and its pinned weights (``foundation.catalogue.Weights``). Built by
    :func:`model_from`; nothing here is restated by hand."""

    key: str
    name: str
    maker: str
    reference: str
    url: str
    parameters: int
    trained_on: str
    trained_to: str
    worth_knowing: str | None
    width: int
    max_series_length: int | None
    resamples_to: int | None
    #: The step that subtracts a value from each series first (``facts["shifts_by"]``, a key of
    #: :data:`SHIFT_WORDS`: TimesFM 2.5's), or ``None``.
    shifts_by: str | None
    gaps: str
    #: For a model whose gaps are filled, what RISE UP does at a window's edges (``facts["gap_edges"]``, a key of
    #: :data:`FILLED_GAP_WORDS`: MantisV2's ``"held"``, TimesFM 2.5's ``"start_left_out"``), or ``None``.
    gap_edges: str | None
    channels: str
    rescales: bool
    #: For a model that rescales its input itself, how (``facts["rescales_by"]``, a key of :data:`RESCALE_WORDS`:
    #: ``"series"``, ``"running"``), or ``None``.
    rescales_by: str | None
    fitted_input: str | None
    reads: tuple[str, ...] | None
    epochs_per_day: int | None
    size_bytes: int
    licence: str
    code_licence: str
    #: Whether it reads blocks of values and reads no window with no block of a measure recorded whole
    #: (``facts["whole_blocks"]``: MOMENT's and PAT's rule).
    whole_blocks: bool
    #: The command installing its library by hand, where no extra can carry it (``foundation.catalogue.BY_HAND``:
    #: MOMENT's); ``None`` for every other model.
    by_hand: str | None = None


def model_from(key: str, card: t.Mapping[str, t.Any], facts: t.Mapping[str, t.Any],
               weights: t.Mapping[str, t.Any], *, by_hand: str | None = None) -> Model:
    """A model from its card's fields, its facts and its weights' fields, each as plain data, and the command
    installing its library by hand where it has one (``foundation.catalogue.BY_HAND``). **Pure.**"""
    return Model(key=key, name=card["name"], maker=card["maker"], reference=card["reference"], url=card["url"],
                 parameters=int(card["parameters"]), trained_on=card["trained_on"], trained_to=card["trained_to"],
                 worth_knowing=card.get("worth_knowing"), width=int(facts["width"]),
                 max_series_length=facts["max_series_length"], resamples_to=facts["resamples_to"],
                 shifts_by=facts["shifts_by"], gaps=facts["gaps"], gap_edges=facts["gap_edges"],
                 channels=facts["channels"], rescales=bool(facts["rescales"]), rescales_by=facts["rescales_by"],
                 fitted_input=facts["fitted_input"],
                 reads=None if facts["reads"] is None else tuple(facts["reads"]),
                 epochs_per_day=facts["epochs_per_day"],
                 size_bytes=int(weights["size_bytes"]),
                 licence=weights["licence"], code_licence=weights["code_licence"],
                 whole_blocks=bool(facts["whole_blocks"]), by_hand=by_hand)


def option(model: Model) -> str:
    """A model as a list offers it: ``Chronos-2 (chronos2)``. **Pure.**"""
    return f"{model.name} ({model.key})"


def offered(target_kind: str, readout_kinds: t.Collection[str]) -> bool:
    """Whether ② offers foundation models for this study: a readout reads its label, its target kind among
    ``readout_kinds`` (``compose.READOUT_FIXED``'s keys, handed in by the page). **Pure.**"""
    return str(target_kind) in set(readout_kinds)


def _learner(learner: str | None) -> str:
    """A readout's learner in words (:data:`READOUT_WORDS`), its key where none is held."""
    return READOUT_WORDS.get(str(learner), f"`{learner}`")


def readout_label(model_name: str, learner: str | None) -> str:
    """A readout's one name, on every page: ``Chronos-2 with a logistic regression readout``; ``Chronos-2 with a
    readout`` where the learner is not known. ``model_name`` is the foundation model's (several joined by the
    caller), ``learner`` its readout's registry key. **Pure.**"""
    return f"{model_name} with a {_learner(learner)} readout" if learner else f"{model_name} with a readout"


def slots_of(epoch_length_s: int, length: int) -> int:
    """The values per measure one of the study's windows holds: its days times the slots of a day. **Pure.**"""
    return int(length) * dense.epochs_per_day(int(epoch_length_s))


def _size(n_bytes: int) -> str:
    return size_words(int(n_bytes))


def _count(n: int) -> str:
    return f"{int(n):,}"


# --- why a model is not offered here, and what would unlock it ----------------------------------------------------

#: A model whose library is not installed (``Registry.availability`` says why).
LIBRARY_WORDS: str = "{name}'s library is not installed: add `riseup[foundation]` and restart the app."

#: A model whose library is not installed and that no extra can bring (``Model.by_hand``: MOMENT's), with the command
#: that installs it by hand.
LIBRARY_BY_HAND_WORDS: str = ("{name}'s library is not installed, and `riseup[foundation]` cannot bring it: add "
                              "`riseup[foundation]`, then run `{command}`, and restart the app.")


def library_words(model: Model) -> str:
    """Said where ``model``'s library is not installed: what to install, by hand where no extra can bring it
    (:data:`LIBRARY_BY_HAND_WORDS`), and restart. **Pure.**"""
    if model.by_hand is not None:
        return LIBRARY_BY_HAND_WORDS.format(name=model.name, command=model.by_hand)
    return LIBRARY_WORDS.format(name=model.name)


def _resolution_words(epochs_per_day: int) -> str:
    """How often a grid holds a value, in words: ``one value a minute``, ``one value an hour``, ``one value every 5
    minutes``. **Pure.**"""
    seconds = dense.SECONDS_PER_DAY // int(epochs_per_day)
    if seconds % 3600 == 0:
        return "one value an hour" if seconds == 3600 else f"one value every {seconds // 3600} hours"
    if seconds % 60 == 0:
        return "one value a minute" if seconds == 60 else f"one value every {seconds // 60} minutes"
    return f"one value every {seconds} seconds"


#: Why the experiment's design refuses a model whose input is standardised across people (``Model.fitted_input``),
#: by the loader's answer (``models.experiment.fitted_input_refusal``: its keys ``FITTED_INPUT_REFUSALS``, a test holds
#: them equal), in three parts: under which design, why, and what would unlock it (``{name}`` the model's, ``{cv}`` and
#: ``{holdout}`` ①'s answers). The rule is the loader's alone; these are its words, put together by
#: :func:`design_refusal_words` for a model not offered and for one already in the experiment alike.
DESIGN_REFUSAL_WORDS: dict[str, tuple[str, str, str]] = {
    "inner_cv": ("while each round chooses its best model {cv}",
                 "{name} compares each value with the people in the training set, never with people a choice is made "
                 "on, and with this answer every person in the training set is one a choice is made on in some round",
                 "Choose “{holdout}” in ①, or Hold-out in step ⑤ of the Study design tab"),
    "nested_bayes": ("with a Bayesian search under nested cross-validation",
                     "its final search would choose on people {name} was compared with",
                     "Choose Hold-out in step ⑤ of the Study design tab, or a grid or random search in the saved "
                     "experiment's file"),
}


def design_refusal_words(model: Model, design_refusal: str, *, in_experiment: bool) -> str:
    """Why the experiment's design refuses ``model`` (``design_refusal``, a key of :data:`DESIGN_REFUSAL_WORDS`: the
    loader's answer, handed in), and what would unlock it: for the list of models offered, *Not offered …, to use
    it*; for a model already in the experiment (``in_experiment``), *… cannot run …, or remove it*. The one wording of
    both. **Pure.**"""
    # ①'s answers in its own words (``models_view`` imports this module, so it is imported here, at call time).
    from riseup.viz.views import models_view

    cv = models_view.INNER_WORDS["cv"]
    when, why, unlock = (part.format(name=model.name, cv=cv[:1].lower() + cv[1:],
                                     holdout=models_view.INNER_WORDS["holdout"])
                         for part in DESIGN_REFUSAL_WORDS[design_refusal])
    if in_experiment:
        return f"{model.name} cannot run {when}: {why}. {unlock}, or remove it."
    return f"Not offered {when}: {why}. {unlock}, to use it."


def not_offered_words(model: Model, *, slots: int, epoch_length_s: int, too_long: bool, library_missing: bool,
                      measures: t.Collection[str], design_refusal: str | None) -> str | None:
    """Why ``model`` cannot run on this study, with what would unlock it; ``None`` when it can. **Pure.**

    ``epoch_length_s`` is the study's resolution, against the one a model reads (``Model.epochs_per_day``,
    ``foundation.base.Embedder.EPOCHS_PER_DAY``); ``too_long`` is ``foundation.base.series_length_problem``'s answer
    for the study's windows (the library's one rule, never decided here); ``library_missing`` whether its library is
    absent here; ``measures`` the measures the dataset holds at the study's resolution (what the page offers,
    measured); ``design_refusal`` the experiment loader's answer for this model under the experiment's design
    (``models.experiment.fitted_input_refusal``, a key of :data:`DESIGN_REFUSAL_WORDS`, or ``None``: the one rule,
    asked by the page and handed in, never decided here). A model reading another resolution is said first, then one
    too long for the windows, then one reading none of the dataset's measures (``Model.reads``): installing nothing
    would unlock any of them; then one the design refuses, which another answer in ① or another design unlocks.
    """
    here = dense.epochs_per_day(int(epoch_length_s))
    if model.epochs_per_day is not None and here != model.epochs_per_day:
        return (f"Not offered for these windows: it reads {_resolution_words(model.epochs_per_day)}, the resolution "
                f"it was trained on, and these windows have {_resolution_words(here)}. Build the tables at "
                f"{_resolution_words(model.epochs_per_day)} on **Preprocess**, from recordings that have it, and "
                "choose that resolution in step ③ of the Study design tab.")
    if too_long:
        said = (f"Not offered for these windows: it reads at most {_count(model.max_series_length)} values per measure "
                f"and these have {_count(slots)}. Choose shorter windows in step ③ of the Study design tab")
        # A model of one resolution is refused at any other, so a coarser one would not unlock it.
        if model.epochs_per_day is None:
            said += ", or build the tables at a coarser resolution on **Preprocess**"
        return said + "."
    if not measures_for(model, measures):
        if model.reads is None:
            return "Not offered: this dataset holds no measure at this resolution."
        return (f"Not offered on this dataset: it reads only {_reads_words(model)}, and this dataset holds none of them "
                "at this resolution. It is offered on a dataset that does.")
    if design_refusal is not None:
        return design_refusal_words(model, design_refusal, in_experiment=False)
    if library_missing:
        return library_words(model)
    return None


def weights_words(model: Model, *, governed: bool) -> str:
    """Said where ``model``'s weights (the checkpoint its catalogue entry pins on Hugging Face) are not on this machine:
    downloaded, when asked, before it reads the windows (⑤), or, on a governed dataset, the data owner's decision.
    **Pure.**"""
    if governed:
        return (f"{model.name}'s weights ({_size(model.size_bytes)}, on Hugging Face) are not on this computer. RISE UP "
                "downloads nothing here; whether these weights may be fetched is the data owner's decision.")
    return (f"{model.name}'s weights ({_size(model.size_bytes)}, on Hugging Face) are not on this computer. Step ⑤, "
            f"*Check and launch*, offers to download them; {model.name} then reads the windows, before the experiment "
            "is launched.")


def download_label(model: Model) -> str:
    """The button downloading ``model``'s weights (then reading the windows). **Pure.**"""
    return f"Download {model.name} ({_size(model.size_bytes)})"


# --- the form ----------------------------------------------------------------------------------------------------

#: The measures picker: as for a network, nothing preselected.
MEASURES_LABEL: str = "Measures it reads"


def measure_option(channel: str) -> str:
    """A measure as the picker lists it: its name in words and its column, ``pulse rate (hr_avg)``; the column alone
    where it has no name in words. **Pure.**"""
    words = cohort_summary_view.signal_words(channel)
    return channel if words == channel else f"{words} ({channel})"


def _reads_words(model: Model) -> str:
    """The measures a model limited to some reads (``Model.reads``) that the page can ever offer
    (``preprocess.sweepable``, the rule the measures picker's list comes from), in words: never one the page cannot
    offer, so *It is offered on a dataset that does* stays true."""
    return ", ".join(measure_option(c) for c in model.reads or () if preprocess_view.sweepable(c))


def measures_for(model: Model, measures: t.Iterable[str]) -> list[str]:
    """The dataset's ``measures`` (what the page measured on it) that ``model`` may read, in their order: every one,
    or those its adapter declares (``Model.reads``, ``foundation.base.Embedder.READS``). **Pure.**"""
    return [c for c in measures if model.reads is None or c in model.reads]


def gives_words(model: Model, *, learner: str) -> str:
    """What the model gives and what RISE UP trains on it, the readout's ``learner`` (its registry key,
    ``compose.READOUT_FIXED``'s, handed in by the page). **Pure.**"""
    return (f"{model.name} reads each window's measures and gives {_count(model.width)} numbers per measure. RISE UP "
            f"then trains a {_learner(learner)} on those numbers. {model.name} itself is not changed.")


def unscored_window_words(model: Model) -> str:
    """Said under the measures: a window a chosen measure was never recorded in gets no numbers, and Results says how
    many people that leaves without a score (``experiments.results.readouts``' count, in people). **Pure.**"""
    return (f"{model.name} gives no numbers for a window where a chosen measure was never recorded"
            f"{_NO_WHOLE_BLOCK if model.whole_blocks else ''}; that window is not scored, and Results says how many "
            "people this leaves without a score.")


#: The second reason a model that reads blocks of values (``Model.whole_blocks``) leaves a window unread.
_NO_WHOLE_BLOCK: str = ", or where no block of values it reads was recorded whole for one of them"


#: How a model whose input is standardised across people (``Model.fitted_input``) is fed, in the words of
#: :func:`as_recorded_words` and the card (statistics fitted per round on its training set only).
FITTED_INPUT_WORDS: str = (
    "Each measure goes to {name} compared with the people in the training set at the same moment of the window: "
    "their mean and spread there, each person counted once, as {name}'s authors prepared its training data. These are "
    "worked out again in each round of the experiment from that round's training set (the final model of a "
    "cross-validated experiment: from everyone), never from people that round chooses or scores on.")


#: How each measure goes in where RISE UP subtracts a value from it first, by the step's name (``facts["shifts_by"]``,
#: ``foundation.base.SHIFTS``'s names; a test holds the two lists equal), in the words of :func:`as_recorded_words`.
SHIFT_WORDS: dict[str, str] = {
    "first_observed": ("with its first recorded value in the window subtracted from all its values, so a measure "
                       "that holds one value from the start is read as constant"),
}


def as_recorded_words(model: Model) -> str:
    """How every measure goes in, and what the model does with its level and spread: its own declared
    facts (``facts["fitted_input"]``, ``facts["shifts_by"]``, ``facts["rescales"]``, from the model's code). A model
    standardised across people at each moment of the window (PAT) is said so (:data:`FITTED_INPUT_WORDS`); a measure
    RISE UP subtracts a value from first (TimesFM 2.5) is said so (:data:`SHIFT_WORDS`), any other goes as
    recorded; one that standardises each series makes the unit a measure is recorded in change nothing; one that
    reads the level and spread as well (MantisV2, each patch's; Chronos-3, each series') makes it matter. **Pure.**"""
    if model.fitted_input is not None:
        return FITTED_INPUT_WORDS.format(name=model.name)
    how = "as recorded" if model.shifts_by is None else SHIFT_WORDS[model.shifts_by]
    if model.rescales:
        return f"Each measure goes to {model.name} {how}; {model.name} rescales it itself."
    return (f"Each measure goes to {model.name} {how}. Besides its shape, {model.name} reads its level and "
            "spread, so the unit a measure is recorded in matters.")


#: What a model whose gaps are filled is told, and what RISE UP does first, by the adapter's rule at a window's edges
#: (``facts["gap_edges"]``, ``foundation.base.GAP_EDGE_RULES``' names; a test holds the two lists equal), after the
#: model's name in :func:`gap_words` and after "it" on the card. A gap between two recorded values is filled with a
#: straight line either way (each adapter's one ``gap_fill`` rule, ``"linear"``). ``"held"`` (MantisV2) holds the
#: first recorded value flat back to the window's start and the last to its end; ``"start_left_out"`` (TimesFM 2.5)
#: hands the stretch before the first recorded value to the model as padding, which it reads as absent (its mask is
#: for front padding alone), and holds the last recorded value flat to the end.
FILLED_GAP_WORDS: dict[str, str] = {
    "held": ("cannot be told where values are missing, so RISE UP fills each gap first: a straight line between the "
             "recorded values on either side, the first recorded value held flat back to the window's start and the "
             "last held flat to its end"),
    "start_left_out": ("can be told only that a series starts late, not where it has gaps, so RISE UP leaves out the "
                       "stretch before the first recorded value, as if the series started there, and fills each later "
                       "gap first: a straight line between the recorded values on either side, the last recorded "
                       "value held flat to the window's end"),
}


def gap_words(model: Model) -> str | None:
    """For a model whose gaps are filled (``facts["gaps"] == "filled"``): what it is told and what RISE UP does
    first, by the adapter's rule at a window's edges (:data:`FILLED_GAP_WORDS`); ``None`` for one that is told
    where values are missing. **Pure.**"""
    if model.gaps != "filled":
        return None
    return f"{model.name} {FILLED_GAP_WORDS[model.gap_edges]}."


#: How a model that rescales its input itself does it (``facts["rescales_by"]``, ``foundation.base.RESCALINGS``'
#: names; a test holds the two lists equal), in the card's words: each series by the mean and spread of its recorded
#: values (Chronos-2, MOMENT), or each block of values (a patch) by the running mean and spread of the values read up to
#: and including it, filled ones among them (TimesFM 2.5).
RESCALE_WORDS: dict[str, str] = {
    "series": "it rescales each series by its own mean and spread, so a measure's unit changes nothing",
    "running": ("it rescales each block of values as it reads it, by the mean and spread of the values from the "
                "series' start to the block's end, so a measure's unit changes nothing"),
}


def resample_words(model: Model, *, slots: int) -> str | None:
    """For a model that reads one fixed length (``facts["resamples_to"]``): how the study's windows are resampled
    to it, and, where they shrink, about one value in how many it keeps; ``None`` for a model that reads them as
    they are, or windows already that long. **Pure.**"""
    target = model.resamples_to
    if target is None or int(slots) == int(target):
        return None
    said = (f"These windows have {_count(slots)} values per measure; {model.name} reads {_count(target)}, so RISE UP "
            f"resamples each to {_count(target)} first, as its authors do")
    if slots > target:
        said += f": it keeps about one value in {round(slots / target)}"
    return said + "."


#: Which way each readout's setting regularises more: logistic regression's ``C`` is the inverse of the penalty's
#: weight, ridge's ``alpha`` the weight itself (scikit-learn's parametrisations).
STRONGER: dict[str, str] = {"C": "smaller", "alpha": "larger"}


def regularisation_words(model: Model, *, setting: str, values: t.Sequence[float]) -> str:
    """The readout's one setting, read only: chosen from ``values`` on the model-selection set.
    ``setting`` is its name and ``values`` its grid (``compose.READOUT_FIXED``'s). **Pure.**"""
    shown = ", ".join(f"{v:g}" for v in values[:-1]) + f" or {values[-1]:g}"
    return (f"The readout's regularisation strength is chosen from {_number_words(len(values))} values on the "
            f"model-selection set ({setting}: {shown}; a {STRONGER[setting]} {setting} regularises more). Stronger "
            f"regularisation stops it memorising {_count(model.width)} numbers per measure from few people.")


def _number_words(n: int) -> str:
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(int(n), str(n))


# --- the card ----------------------------------------------------------------------------------------------------


def card_heading(model: Model) -> str:
    """The card's heading, the expander opening it: ``About Chronos-2``. **Pure.**"""
    return f"About {model.name}"


def _parameters(n: int) -> str:
    """``120 million``, ``4.2 million``, ``1.2 billion`` parameters."""
    for size, word in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if n >= size:
            value = n / size
            return f"{value:.1f}".rstrip("0").rstrip(".") + f" {word}"
    return _count(n)


def _reads(model: Model, *, slots: int | None) -> str:
    together = ("the chosen measures together, as one series of several measures" if model.channels == "together"
                else "one measure at a time")
    if model.resamples_to is not None:
        length = f"any number of values per measure, each resampled to {_count(model.resamples_to)} first"
    elif model.max_series_length is not None:
        length = f"at most {_count(model.max_series_length)} values per measure"
        if model.epochs_per_day is not None and model.max_series_length % model.epochs_per_day == 0:
            days = model.max_series_length // model.epochs_per_day
            length += f" ({_count(days)} {'day' if days == 1 else 'days'})"
    else:
        length = "any number of values per measure"
    if model.epochs_per_day is not None:
        length = f"{_resolution_words(model.epochs_per_day)} only, the resolution it was trained on; {length}"
    gaps = ("it is told where values are missing" if model.gaps == "told"
            else f"it {FILLED_GAP_WORDS[model.gap_edges]}")
    if model.fitted_input is not None:
        scale = ("each value is compared with the mean and spread, at the same moment of the window, of the people "
                 "in the training set, worked out again in each round from that round's training set (the final "
                 "model of a cross-validated experiment: from everyone), never from people that round chooses or "
                 "scores on, so a measure's unit changes nothing")
    elif model.rescales:
        scale = RESCALE_WORDS[model.rescales_by]
    else:
        scale = "besides the shape, it reads the level and spread as recorded, so a measure's unit matters"
    said = f"{together[:1].upper()}{together[1:]}; {length}; {gaps}; {scale}."
    if model.reads is not None:
        said += f" It reads only {_reads_words(model)}."
    if slots is not None:
        said += f" This study's windows have {_count(slots)} values per measure."
    return said


def card_lines(model: Model, *, slots: int | None, readouts: t.Mapping[str, str]) -> list[tuple[str, str]]:
    """The card, line by line as ``(label, text)``. **Pure.**

    Every line from the model's card, facts and weights; ``slots`` (the study's values per measure,
    :func:`slots_of`) adds how this study's windows compare, ``None`` for the card on its own (the docs).
    ``readouts`` is each target kind's learner (``compose.READOUT_FIXED``: ``{"classes": "logreg", "value": "ridge"}``),
    handed in by the page, so the card names the readouts as everything else does (:data:`READOUT_WORDS`).
    """
    trained = " or ".join(f"a {_learner(learner)} for {_SERVES.get(kind, kind)}" for kind, learner in readouts.items())
    lines = [
        ("Made by", f"{model.maker}. {model.reference} {model.url}"),
        ("Size", f"{_parameters(model.parameters)} parameters; its weights are a {_size(model.size_bytes)} download."),
        ("Trained on", model.trained_on),
        ("Trained to", TRAINED_TO_WORDS[model.trained_to]),
        ("Reads", _reads(model, slots=slots)),
        ("How RISE UP uses it here", "Unchanged (frozen): RISE UP trains only a small model on the numbers it gives "
                                     f"for each window, {trained}. It is not fine-tuned on your data."),
        ("Licence", f"its weights {model.licence}, the code that runs it {model.code_licence}."),
    ]
    if model.worth_knowing:
        lines.append(("Worth knowing", model.worth_knowing))
    return lines


def card_markdown(model: Model, *, slots: int | None, readouts: t.Mapping[str, str]) -> str:
    """The card as Markdown, one line per entry: what the page and the docs show alike (``readouts`` as for
    :func:`card_lines`). **Pure.**"""
    out = []
    for label, text in card_lines(model, slots=slots, readouts=readouts):
        if label == "Made by":
            text = f"{model.maker}. [{model.reference}]({model.url})"
        out.append(f"- **{label}**: {text}")
    return "\n".join(out)


# --- a model in the experiment's list and plan -------------------------------------------------------------------


def _channel_words(channels: t.Sequence[str]) -> str:
    said = [cohort_summary_view.signal_words(str(c)) for c in channels]
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]


def readout_what(model: Model, *, readout: str, key: str | None = None) -> str:
    """A readout rung as the plan's table names it: its one name (:func:`readout_label`) with its key beside it, as
    Models shows keys: ``Chronos-2 with a logistic regression readout (chronos2)``. ``readout`` is the rung's learner
    (``logreg`` or ``ridge``), ``key`` its name in the experiment (the model's key by default). **Pure.**"""
    return f"{readout_label(model.name, readout)} ({key or model.key})"


def readout_line(model: Model, *, readout: str, channels: t.Sequence[str], role_words: str | None = None,
                 key: str | None = None) -> str:
    """A readout rung in the experiment's list: ``**Chronos-2 with a logistic regression readout** (`chronos2`): the
    numbers it gives for steps and pulse rate``. ``role_words`` adds a role (a permutation control), ``key`` its name
    in the experiment (the model's key by default). **Pure.**"""
    role = f", {role_words}" if role_words else ""
    return (f"**{readout_label(model.name, readout)}** (`{key or model.key}`){role}: the numbers it gives for "
            f"{_channel_words(channels)}")


# --- ⑤: the windows read first -----------------------------------------------------------------------------------

#: The heading over ⑤'s reading step.
READING_HEADING: str = "Foundation models read the windows first"

#: Under the heading: reading the windows is not the experiment (a finished reading can be taken for a finished
#: experiment), so the step says what comes after it.
READING_NOT_LAUNCH_WORDS: str = ("This is a step before the experiment, not the experiment itself: a foundation model "
                                 "reads each window once and keeps what it found. When every model has read them, "
                                 "press **Launch** to run the experiment.")


def read_saves_words(name: str) -> str:
    """Under a reading button: the reader runs on the saved experiment, so the button saves it first. **Pure.**"""
    return (f"The button first saves the experiment as `{name}`, then starts the reading. It does not launch the "
            "experiment.")


#: A reading button waits for the experiment to be saveable (a name; the tick replacing a saved one).
READ_WAITS_SAVE_WORDS: str = ("A model reads the windows of a saved experiment: give this one a name below (and tick "
                              "the box if it replaces a saved one), and the button saves it first.")

#: While a model reads the windows: the panel's heading and what Stop does.
READING_LIVE_HEADING: str = "A foundation model is reading the windows"
READING_LIVE_WORDS: str = ("You can close this page; it carries on. Stop ends it cleanly: the parts it finished are "
                           "kept, and reading again resumes it.")
READING_STOP_WORDS: str = "Stopping… the part being read is abandoned; the parts finished are kept."


def reading_needed_words(model: Model, *, n_windows: int, n_bytes: int, n_runs: int, n_runs_done: int,
                         seconds: float | None = None) -> str:
    """A model that has not read the study's windows yet (the plan's ``embeddings`` entry: ``n_runs`` and
    ``n_runs_complete``), with how long reading takes where ``seconds`` is known
    (``viz.views.embed_estimate.estimate_seconds``), timed on the computer Preprocess's estimates were
    (``build_estimate.MEASURED_ON``). A model standardised across people reads the windows once per round's training
    set (``n_runs``). **Pure.**"""
    if n_runs > 1:
        # No time for a set read once per training set: a rate measured for one full read would understate it. A
        # future rate must be n_runs x (the statistics pass over the training set + a full read of every window).
        return (f"{model.name} must first read {_count(n_windows)} windows {_count(n_runs)} times, once for each "
                f"round's training set ({size_words(n_bytes, about=True)} in all): {_count(n_runs_done)} of "
                f"{_count(n_runs)} "
                "done.")
    text = f"{model.name} must first read {_count(n_windows)} windows ({size_words(n_bytes, about=True)}; once only)."
    if seconds is None:
        return text
    return (f"{text} It takes {build_estimate.duration_words(seconds)} as timed on {build_estimate.MEASURED_ON}; "
            "another computer may be faster or slower.")


def read_label(model: Model) -> str:
    """The button letting a model read the windows. **Pure.**"""
    return f"Let {model.name} read the windows"


def read_words(model: Model, *, n_windows: int, n_runs: int) -> str:
    """A model that has read every window, once per round's training set where it is standardised across people.
    **Pure.**"""
    if n_runs <= 1:
        return f"{model.name} has read the {_count(n_windows)} windows."
    return f"{model.name} has read the {_count(n_windows)} windows, once for each of {_count(n_runs)} training sets."


_NO_WHOLE_BLOCK_IN_THEM: str = ", or no block of values it reads was recorded whole"


def unscored_words(model: Model, *, n_windows: int, n_not_read: int,
                   by_measure: t.Mapping[str, int] | None) -> str | None:
    """How many windows a model could not read once its run is complete (``n_not_embeddable``,
    ``n_channel_unobserved``), and why; ``None`` when it read every one. **Pure.**

    Every window unread is said plainly: a chosen measure was never recorded on this dataset (a table whose
    columns are kept in csv or tsv is not checked for it beforehand), or, for a model that reads blocks of values
    (``Model.whole_blocks``), no block of one was recorded whole.
    """
    if not n_not_read:
        return None
    measures = [f"{cohort_summary_view.signal_words(str(c))} in {_count(n)}" for c, n in (by_measure or {}).items()
                if n]
    why = f" (never recorded: {', '.join(measures)})" if measures else ""
    why = (_NO_WHOLE_BLOCK_IN_THEM if model.whole_blocks else "") + why
    if int(n_not_read) >= int(n_windows):
        return (f"{model.name} could read none of the {_count(n_windows)} windows: a measure chosen for it was never "
                f"recorded in them{why}. Remove that measure from it, or remove the model.")
    return (f"{model.name} could not read {_count(n_not_read)} of the {_count(n_windows)} windows: a measure chosen "
            f"for it was never recorded in them{why}. This model does not score them, and Results says how many "
            "people this leaves without a score.")


def governed_reading_words(models: t.Sequence[Model]) -> str:
    """On a governed dataset, where the app launches nothing: the foundation models read the windows from a terminal
    first, and fetching their weights is the data owner's decision. **Pure.**"""
    names = [m.name for m in models]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (f"Before the experiment, {who} must read the windows, from a terminal: run the first command below, "
            "then the experiment's. RISE UP downloads nothing here; whether a model's weights may be fetched is the "
            "data owner's decision (`--download-weights` fetches them).")


def launch_now_words(model_names: t.Sequence[str]) -> str:
    """The last reading this app started ended well, and no experiment has been launched since: reading the windows
    is not running the experiment, so the next step is Launch. **Pure.**"""
    if not model_names:
        return "The windows have been read. Now press **Launch** to run the experiment."
    who = model_names[0] if len(model_names) == 1 else ", ".join(model_names[:-1]) + " and " + model_names[-1]
    has = "has" if len(model_names) == 1 else "have"
    return f"{who} {has} read the windows. Now press **Launch** to run the experiment."


def reading_failed_words(model_names: t.Sequence[str]) -> str:
    """The last reading this app started ended with an error. **Pure.**"""
    return ("The last reading of the windows (" + ", ".join(model_names) + ") stopped with an error, and said:"
            if model_names else "The last reading of the windows stopped with an error, and said:")


#: What to do after a reading that ran out of memory, or most likely did: the parts it finished are kept
#: (``riseup.run.embed`` resumes at the part it stopped on).
READING_MEMORY_NEXT_STEP: str = ("The parts it finished are kept: close other programs and let the model read the "
                                 "windows again, which resumes it.")


def reading_out_of_memory_words(model_names: t.Sequence[str]) -> str:
    """The last reading this app started ran out of memory (its outcome records ``out_of_memory``). **Pure.**"""
    who = " (" + ", ".join(model_names) + ")" if model_names else ""
    return f"The last reading of the windows{who} stopped: {machine_view.OUT_OF_MEMORY} {READING_MEMORY_NEXT_STEP}"


def reading_no_outcome_words() -> str:
    """The last reading this app started ended without recording how, memory the likeliest cause. **Pure.**"""
    return (f"The last reading of the windows ended without reporting how. {machine_view.NO_OUTCOME_CAUSES} "
            f"{READING_MEMORY_NEXT_STEP}")
