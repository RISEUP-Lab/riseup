"""A refusal in plain words: which part of the study it is about, what happened, and what to try.

**Why this exists.** The library refuses in its own words, written for whoever reads the code: *"rung 'kmeans':
…/dataset_description.json: UnusableColumns must be an object of tables …"*. A reader of the dashboard does not
code, and such a message names a model when the dataset is at fault, and says nothing of what to do. So the page
says three things first: **which part** has the problem (the dataset, a step of Study
design, one particular model, a choice on Models, or the computer), **what happened**, in everyday words, and
**what to try**; the library's own words stay underneath, verbatim, to copy into a bug report.

**It translates; it never decides.** No rule is restated here: each entry of :data:`CATALOGUE` recognises one
message the library raises, by its words, and words it. Nothing here is a check, and a message it does not know is
said honestly as unknown, never guessed at. A reworded library message therefore falls back to *unknown*; each
entry is pinned by a test that makes the library raise its real message (``tests/viz/test_refusals.py``), so the
rewording fails a test instead.

**Sets are said in the page's words.** A message naming a set by its identifier (``task_select``,
``pretrain_fit``) is said, in what happened and what to try, in the glossary's words (*the model-selection set*),
by ``riseup.viz.views.split_use.sets_in_words``, applied once in :func:`plain` to every entry's words; the details
keep the identifier. Text the catalogue does not know is shown only in the details, so it stays as written.

**The forms a refusal arrives in.** The loaders' refusal of the composed specs
(``riseup.experiments.specs.check_specs``'s ``SpecsRefused``, prefixed ``task:`` for the task's), a model's
settings refused by the experiment's own gate (``riseup.experiments.compose.read_search``), and what a runner
printed (``python -m riseup.run.experiment --dry-run``, or a run that stopped): the runner prints its plan, then
warnings, then the refusal on a line of its own starting ``REFUSED:`` (or ``FAILED:``, ``NOT SCORED:``,
``OUT OF MEMORY:``, ``bad experiment spec:``; ``riseup.run.experiment``). :func:`plain` reads the last such line
and what follows it, or a traceback's last line, or the whole text, and matches the catalogue there. One refusal is
plain already, the path-length one (``riseup.experiments.places.long_path_refusal``, worded by
``riseup.viz.views.dataset.run_path_notice``): its entry sorts the notice's own sentences into what happened and
what to try, and adds no advice.

- :data:`PARTS` -- the parts a refusal can be about;
- :class:`Plain` -- one refusal, said: its part, where, what happened, what to try, and the original text;
- :func:`plain` -- a refusal's text in plain words; pure, and never raises;
- :func:`which` -- the catalogue entry a text matches, by name (for the tests and the decision note);
- :func:`message` -- the box's text, in Markdown: where, what happened, what to try;
- :data:`DETAILS_LABEL` -- the heading over the original text;
- :data:`CATALOGUE` -- the refusals known, most specific first.

The dashboard draws it (``riseup.dashboard.refusal.show``); a step or a card may read :class:`Plain`'s fields
itself (``where`` on a card, ``part`` to choose the step).
"""

from __future__ import annotations

import dataclasses
import re
import typing as t

from riseup.viz.words import plural

__all__ = [
    "CATALOGUE",
    "DETAILS_LABEL",
    "Entry",
    "PARTS",
    "Plain",
    "UNKNOWN_TRY",
    "UNKNOWN_WHAT",
    "message",
    "plain",
    "which",
]

#: The parts a refusal can be about, as :attr:`Plain.part` names them:
#:
#: - ``"dataset"`` -- the dataset folder's own files (its description file, its tables); fixed by whoever prepared
#:   the dataset, or on the Preprocess tab, never on Study design or Models;
#: - ``"study"`` -- a choice made on Study design (its windows, labels, split or level);
#: - ``"model"`` -- one model of the experiment: what it reads, or its hyperparameters (Models ②);
#: - ``"settings"`` -- a choice on Models made for the whole experiment: how each round chooses its best model (①),
#:   what "best" means and the cut-off (③), the controls (④); never one model's own fault, whichever model met it
#:   (a score that scores none of the models compared, a round in which no model could be scored);
#: - ``"computer"`` -- what this computer, or a run's limits, could not give (memory, the size of a read, the length
#:   of a file's path on a Windows with long paths off);
#: - ``"unknown"`` -- a refusal the catalogue does not know: said honestly, never guessed at.
PARTS: tuple[str, ...] = ("dataset", "study", "model", "settings", "computer", "unknown")

#: The heading of the folded section holding the library's own words, verbatim.
DETAILS_LABEL: str = "Details, to copy into a bug report"

#: What happened, for a refusal the catalogue does not know.
UNKNOWN_WHAT: str = "RISE UP stopped and said why, in the details below."

#: What to try, for a refusal the catalogue does not know.
UNKNOWN_TRY: str = ("The details name what was refused. If they do not say what to change, copy them into a bug "
                    "report.")

# The lines a runner prints a refusal on (``riseup.run.experiment``, ``riseup.run._entry``): the refusal is the last
# of them and what follows it.
_MARKER = re.compile(
    r"^(?:REFUSED|FAILED|NOT SCORED|OUT OF MEMORY|PAUSED|bad experiment spec|bad configuration"
    r"|could not resolve (?:the dataset folder|a store root)):[ \t]*", re.MULTILINE)

# A traceback's last line: ``ValueError: …``, ``riseup.experiments.specs.SpecsRefused: …``.
_TRACEBACK_LAST = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?[A-Z]\w*(?:Error|Exception|Refused|Failed|Scored): (.+)$",
                             re.MULTILINE)

# A model the message names: ``rung 'kmeans': …``, ``rung(s) ['mlp', 'cnn'] …``.
_NAMED_ONE = re.compile(r"\brung '(?P<name>[^']+)'")
_NAMED_LIST = re.compile(r"\brung\(s\) \[(?P<names>[^\]]*)\]")


@dataclasses.dataclass(frozen=True)
class Plain:
    """One refusal, in plain words.

    Attributes
    ----------
    part : str
        One of :data:`PARTS`.
    where : str
        Which part, in words: ``"the dataset's description file (dataset_description.json)"``, ``"the model
        'kmeans'"``; ``""`` where nothing says (an unknown refusal no caller attributed to a model).
    what : str
        What happened, in everyday words.
    try_ : str
        What to try; where nothing on the page can fix it, who can. Never ``""`` for a refusal the catalogue knows.
    details : str
        The original text, verbatim.
    """

    part: str
    where: str
    what: str
    try_: str
    details: str


#: An entry's words: ``(match, who) -> (where, what, try_)``, where ``who`` is the model the caller named, else the
#: one the message names, else ``None``.
Words = t.Callable[[re.Match, "str | None"], tuple[str, str, str]]


@dataclasses.dataclass(frozen=True)
class Entry:
    """One refusal the catalogue knows: its name, its part, the words it is recognised by, and how it is said.

    Attributes
    ----------
    name : str
        The entry's name (:func:`which`).
    part : str
        One of :data:`PARTS`.
    pattern : re.Pattern
        Searched in the refusal (the text from a runner's last refusal line, or the whole text).
    words : callable
        ``(match, who) -> (where, what, try_)``.
    """

    name: str
    part: str
    pattern: re.Pattern
    words: Words


# --- words shared by the entries --------------------------------------------------------------------------------------


def _quoted_list(names: t.Sequence[str]) -> str:
    """``'a'``, ``'a' and 'b'``, ``'a', 'b' and 'c'``."""
    quoted = [f"'{n}'" for n in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def _listed(text: str) -> list[str]:
    """The names inside a printed Python list, ``"'a', 'b'"`` -> ``["a", "b"]``."""
    return re.findall(r"'([^']+)'", text)


def _the_model(who: str | None, default: str) -> str:
    return f"the model '{who}'" if who else default


def _the_models(who: str | None, names: t.Sequence[str], kind: str = "") -> str:
    """The model(s) a list-naming refusal is about: the caller's model, else the names, ``kind`` before them."""
    kind = f"{kind} " if kind else ""
    if who:
        return f"the {kind}model '{who}'"
    if not names:
        return f"a {kind}model"
    return f"the {kind}{'model' if len(names) == 1 else 'models'} {_quoted_list(names)}"


def _metric(name: str) -> str:
    """A score by its name in full, as the page names it (``results.metric_name``: *the area under the ROC curve
    (AUROC)*, *the silhouette*); quoted where the page has no words for it."""
    try:
        from riseup.viz.views import results as results_view

        said = results_view.metric_name(name)
    except Exception:  # noqa: BLE001 -- words, never a reason to fail
        return f"'{name}'"
    return f"'{name}'" if said == name and not re.fullmatch(r"[a-z ]+", name) else f"the {said}"


def _night_measure(column: str) -> str:
    """A night measure by its plain name (``models_view.night_option``: ``Total sleep (TST)``)."""
    try:
        from riseup.viz.views import models_view

        said = models_view.night_option(column)
    except Exception:  # noqa: BLE001
        return f"'{column}'"
    return f"'{column}'" if said == column else said


def _night_statistic(statistic: str) -> str:
    """A night statistic in words (``models_view.NIGHT_STATISTIC_WORDS``)."""
    try:
        from riseup.viz.views import models_view

        return models_view.NIGHT_STATISTIC_WORDS.get(statistic, statistic)
    except Exception:  # noqa: BLE001
        return statistic


def _inner(answer: str) -> str:
    """An answer to Models ①'s question by its words on the page (``models_view.INNER_WORDS``)."""
    try:
        from riseup.viz.views import models_view

        return models_view.INNER_WORDS[answer]
    except Exception:  # noqa: BLE001
        return answer


def _as_given() -> str:
    """The settings form's first answer, by its words on the page (``models_view.SEARCH_CHOICES``)."""
    try:
        from riseup.viz.views import models_view

        return models_view.SEARCH_CHOICES["as_given"]
    except Exception:  # noqa: BLE001
        return "Give each one value"


def _nights_of(who: str | None, night_set: str) -> str:
    return _the_model(who, f"the nights of sleep a model reads (named '{night_set}')")


def _hyperparameters_of(who: str | None) -> str:
    return f"the hyperparameters of the model '{who}'" if who else "a model's hyperparameters"


#: Where a refusal of the dataset's description file is.
_DESCRIPTION_FILE = "the dataset's description file (dataset_description.json)"

#: The step a night set is chosen on, and the step the windows are.
_NIGHTS_ON_MODELS = "on Models ②"
_LONGER_WINDOWS = "or make the windows longer on Study design ③"


# --- the entries -------------------------------------------------------------------------------------------------------


def _description_malformed(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _DESCRIPTION_FILE,
        "The dataset's description file has a mistake: its list of the columns that cannot be used is not written "
        "in the form RISE UP reads. This is about the dataset, not your study or your models.",
        "Ask whoever prepared the dataset to correct that list in dataset_description.json (the details below say "
        "what is wrong with it). Nothing on this page can change the file.",
    )


def _declared_unusable(m: re.Match, who: str | None) -> tuple[str, str, str]:
    reason = m["reason"].strip().rstrip(".")
    if m["store"]:
        read = f"the feature set '{m['store']}', made from the signal '{m['signal']}'"
        other = "another feature set, or other inputs,"
    else:
        read = _night_measure(m["column"]) if m["table"] == "intervals" else f"'{m['column']}'"
        other = "other inputs"
    return (
        _the_model(who, "a model's inputs"),
        f"The model reads {read}, which the dataset's description file marks as unusable on this dataset, "
        f"saying: “{reason}”.",
        f"Choose {other} for this model on Models ②.",
    )


def _night_sd_one_day(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _nights_of(who, m["set"]),
        "The model summarises each window's nights of sleep by their standard deviation, but your study's windows "
        "are one day long, so each holds one night and has no spread to measure.",
        f"Summarise this model's nights by the mean (and the number of nights) only, {_NIGHTS_ON_MODELS}; "
        f"{_LONGER_WINDOWS}.",
    )


def _night_min_above(m: re.Match, who: str | None) -> tuple[str, str, str]:
    asked, days, most = int(m["asked"]), int(m["days"]), int(m["most"])
    return (
        _nights_of(who, m["set"]),
        f"The model asks for at least {plural(asked, 'night')} of sleep in each window, but your study's windows "
        f"are {plural(days, 'day')} long, so each holds at most {plural(most, 'night')}.",
        f"Lower “from at least (nights)” to {most} or fewer for this model, {_NIGHTS_ON_MODELS}; "
        f"{_LONGER_WINDOWS}.",
    )


def _features_overlap(m: re.Match, who: str | None) -> tuple[str, str, str]:
    # The page composes this away for whole families (``experiments.compose.disjoint_inputs``); it is still met
    # where a feature is named on its own beside its family, which only an experiment written by hand does.
    return (
        f"what two models read from the feature set '{m['store']}' (Models ②)",
        f"Two models read some of the same features of the feature set '{m['store']}', each written in its own way "
        f"(“{m['first']}” and “{m['second']}”). An experiment puts every model's inputs in one table, so a feature "
        "can be written there in one way only.",
        "On Models ②, remove one of the two models and add it again, choosing whole families of the feature set: "
        "models that share whole families are written so that they do not clash. For an experiment written by "
        "hand, the details say how to write the two models' inputs.",
    )


def _nights_overlap(m: re.Match, who: str | None) -> tuple[str, str, str]:
    summary = f"the {_night_statistic(m['statistic'])} of {_night_measure(m['column'])}"
    return (
        "the nights of sleep two models read (Models ②)",
        f"Two models ask for {summary}, each set up in its own way (from a different number of nights, for "
        "example). An experiment holds each summary of a measure once, so that every model reading it reads the "
        "same numbers.",
        "On Models ②, remove one of the two models and add it again with the same “from at least (nights)” as the "
        "other, or with another measure or summary.",
    )


def _night_column_unavailable(m: re.Match, who: str | None) -> tuple[str, str, str]:
    measure = _night_measure(m["column"])
    return (
        _nights_of(who, m["set"]),
        f"No night in your study's windows has a usable value of {measure}: a night counts when it falls in a "
        "window, passed the dataset's quality check for nights, and holds a value.",
        f"Leave {measure} out of this model's nights of sleep, {_NIGHTS_ON_MODELS}.",
    )


def _night_no_value(m: re.Match, who: str | None) -> tuple[str, str, str]:
    measure, statistic, n = _night_measure(m["column"]), _night_statistic(m["statistic"]), int(m["n"])
    two = " (a standard deviation needs at least two)" if m["two"] else ""
    return (
        _nights_of(who, m["set"]),
        f"No window of your study holds {plural(n, 'usable night')} of {measure}{two}, so its {statistic} cannot be "
        "given for any window. A night counts when it passed the dataset's quality check for nights and holds a "
        "value.",
        f"Lower “from at least (nights)” for this model, or leave out the {statistic} of {measure}, "
        f"{_NIGHTS_ON_MODELS}.",
    )


_TABLE_STATES: dict[str, str] = {
    "absent": "This dataset has no table of nights of sleep, so no model can read nights.",
    "partial": "This dataset's table of nights of sleep is only partly built, so no model can read nights yet.",
    "stale": ("This dataset's table of nights of sleep is being rebuilt, or a rebuild stopped part way, so no model "
              "can read nights until it is finished."),
}


def _nights_table_incomplete(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        "the dataset's table of nights of sleep",
        _TABLE_STATES[m["state"]],
        "Leave nights of sleep out of the models on Models ②; or build the dataset's canonical tables, nights "
        "included, on the Preprocess tab (or ask whoever prepared the dataset).",
    )


def _circadian_empty(m: re.Match, who: str | None) -> tuple[str, str, str]:
    if m["length"]:
        length, minimum = int(m["length"]), int(m["minimum"])
        why = (f"the feature set's windows are {plural(length, 'day')} long, shorter than the "
               f"{plural(minimum, 'day')} those features need, so they are empty in every window")
        other = f"; or use windows of at least {plural(minimum, 'day')} on Study design ③"
    else:
        why = ("no window of the feature set passed the quality check those features need, so they would be "
               "empty")
        other = ""
    return (
        _the_model(who, "a model's inputs"),
        f"The model reads the daily-rhythm (circadian) features, but {why}.",
        f"Leave the circadian features out of this model's inputs on Models ②{other}.",
    )


#: What a model gives, said for a score that cannot be worked out from it (``models.schema.SCORED_OUTPUT_KINDS``,
#: and a clustering model's assignment); a kind not named here is said without it.
_OUTPUTS: dict[str, str] = {
    "score": "a score for each one that is not a probability",
    "assignment": "a cluster for each one, and no measure of how well each one fits a cluster",
    "probability": "a probability for each one",
    "regression": "a predicted value for each one",
}


def _output_kind(m: re.Match, who: str | None) -> tuple[str, str, str]:
    metric = _metric(m["metric"])
    gives = _OUTPUTS.get(m["output"])
    why = (f"this model gives {gives}, which is not what that score is worked out from" if gives
           else "what this model gives is not what that score is worked out from")
    where = _the_model(who or m["rung"], "one of the models")
    if m["role"] == "the target":
        return (where,
                f"The model cannot be scored by {metric}, the score chosen to pick the best model: {why}.",
                "Choose another score to pick the best model by on Models ③, or remove this model on Models ②.")
    if m["role"] == "its own selection metric":
        return (where,
                f"The model is set to choose its own hyperparameters by {metric}, and {why}.",
                "On Models ②, remove this model and add it again, choosing its hyperparameters by another score.")
    return (where,
            f"The experiment reports {metric} for every model, and it cannot be worked out for this one: {why}.",
            "Remove this model on Models ②, or use another kind of model in its place. The scores an experiment "
            "reports follow from the study, so nothing on this page leaves that one out.")


def _unreported_search_target(m: re.Match, who: str | None) -> tuple[str, str, str]:
    metric = _metric(m["metric"])
    return (
        _hyperparameters_of(who or m["rung"]),
        f"Several values of this model's hyperparameters are to be tried, and the best kept by {metric}. This kind "
        "of model gives no such score, so no value could be told from another, and the model could never be "
        "trained.",
        "On Models ②, remove this model and add it again with one value for each hyperparameter (it then runs, "
        "without competing to be the model chosen), or choosing its hyperparameters by a score it gives; or choose "
        "another score to pick the best model by on Models ③.",
    )


def _no_competing_scored(m: re.Match, who: str | None) -> tuple[str, str, str]:
    metric = _metric(m["metric"])
    return (
        "the score the best model is chosen by (Models ③)",
        f"None of the models to choose among gives {metric}, the score chosen to pick the best model. No model "
        "could be chosen, so the experiment would stop after training them all.",
        "Choose another score on Models ③, or add a model that gives this score on Models ②.",
    )


def _nothing_chosen(m: re.Match, who: str | None) -> tuple[str, str, str]:
    where = m["where"]
    if where == "the one round":
        there = "No model could be scored on the model-selection set"
    else:
        there = f"In {where}, no model could be scored on the data the best model is chosen on"
    return (
        "the models, and the score that chooses among them (Models ② and ③)",
        f"{there}, so no model could be chosen and the experiment stopped. The details below give each model's "
        "reason.",
        "Give the models other hyperparameters (another number of clusters, for example) on Models ②, or choose "
        "another score on Models ③, then launch again. What was already trained is kept.",
    )


def _target_undefined(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _the_model(who, "one of the models"),
        f"The model could not be scored by {_metric(m['metric'])}, the score chosen to pick the best model: on the "
        "people (or recordings) it was scored on, it put everyone in one single cluster, or each in a cluster of "
        "their own, and that score cannot be measured either way.",
        "Give this model other hyperparameters (another number of clusters, for example) on Models ②, choose "
        "another score on Models ③, or remove this model.",
    )


def _target_not_finite(m: re.Match, who: str | None) -> tuple[str, str, str]:
    metric = _metric(m["metric"])
    gave = "it gave no value of it" if m["value"] == "None" else "its value came out as no number"
    what = f"The model could not be scored by {metric}, the score chosen to pick the best model: {gave}."
    if m["diverged"]:
        what += " Its training did not settle with these hyperparameters (it diverged)."
        try_ = "Give this model other hyperparameters on Models ②, or remove it."
    else:
        try_ = "Choose another score to pick the best model by on Models ③, or remove this model on Models ②."
    every = re.search(r"has no successful trial among (\d+)", m.string)
    if every:
        what += (" This happened with every combination of hyperparameters tried "
                 f"({plural(int(every[1]), 'combination')}).")
    return _the_model(who, "one of the models"), what, try_


def _no_trial_succeeded(m: re.Match, who: str | None) -> tuple[str, str, str]:
    n = int(m["n"])
    return (
        _hyperparameters_of(who),
        f"Every combination of hyperparameters tried ({plural(n, 'combination')}) failed, so no best one could be "
        "chosen. The details give each failure's reason.",
        "Give this model other hyperparameters, or fewer to search, on Models ②; or remove it.",
    )


def _array_inner_cv(m: re.Match, who: str | None) -> tuple[str, str, str]:
    names = _listed(m["names"])
    return (
        _the_models(who, names, "deep-learning"),
        f"Deep-learning models cannot yet choose their best version “{_inner('cv')}”, the answer given on "
        "Models ①.",
        f"On Models ①, answer “{_inner('holdout')}”; or remove the deep-learning "
        f"{'model' if len(names) <= 1 else 'models'} on Models ②.",
    )


def _array_bayes_nested(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _the_models(who, _listed(m["names"]), "deep-learning"),
        "A deep-learning model cannot yet search its hyperparameters the Bayesian way under nested "
        "cross-validation.",
        "Give it a grid or random search instead, in its hyperparameters on Models ②; or use Hold-out on Study "
        "design ⑤.",
    )


def _schedule_follows_score(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _the_models(who, _listed(m["names"]), "deep-learning"),
        "Its learning rate follows the score on the model-selection set as it trains (the 'plateau' schedule). "
        "Under nested cross-validation the final model is trained on everyone, with no model-selection set to "
        "follow: it would repeat the median of the rounds' learning rates, a rule that is settled but not built "
        "yet.",
        "Choose another learning-rate schedule in its hyperparameters on Models ②; or use Hold-out on Study "
        "design ⑤.",
    )


def _own_score_inner_cv(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _the_models(who, _listed(m["names"])),
        "It chooses its own hyperparameters by a score that reads no label, which is not available yet with "
        f"“{_inner('cv')}” (Models ①).",
        f"On Models ①, answer “{_inner('holdout')}”; or let the experiment's score choose this model's "
        "hyperparameters, on Models ②.",
    )


def _tuned_cutoff_next_fold(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        "the cut-off between the two groups (Models ③)",
        f"A cut-off chosen on the model-selection set cannot be combined with “{_inner('holdout')}” (Models ①): "
        "each round would keep its chosen model without training it again, while the final model is trained "
        "again on everyone, so the rounds would test something other than the model kept.",
        f"On Models ①, answer “{_inner('cv')}”; or, on Models ③, take the cut-off from somewhere else.",
    )


def _settings_not_yaml(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _hyperparameters_of(who),
        "The hyperparameters written in YAML cannot be read: the text is not valid YAML (the details below say "
        "where).",
        f"Correct the YAML, or go back to “{_as_given()}”.",
    )


def _settings_not_mapping(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _hyperparameters_of(who),
        "The hyperparameters written in YAML are not in the form they take: `params`, each hyperparameter with its "
        "one value, and `search`, the values to try, and nothing else.",
        f"Write them in that form (the YAML the page first shows is an example), or go back to “{_as_given()}”.",
    )


def _parameter_unknown(m: re.Match, who: str | None) -> tuple[str, str, str]:
    names = _listed(m["names"]) if m["names"] else [m["name"]]
    it = "is not a hyperparameter" if len(names) == 1 else "are not hyperparameters"
    return (
        _hyperparameters_of(who),
        f"{_quoted_list(names)} {it} this model takes. The details below list the ones it takes.",
        f"Remove {'it' if len(names) == 1 else 'them'} from the YAML, or go back to “{_as_given()}”, which asks "
        "only the hyperparameters the model takes.",
    )


def _parameter_outside(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        _hyperparameters_of(who),
        f"The hyperparameter '{m['param']}' was given {m['value']}, and it takes {m['takes'].strip()}.",
        f"Give '{m['param']}' a value it takes, in this model's hyperparameters on Models ②.",
    )


def _out_of_memory(m: re.Match, who: str | None) -> tuple[str, str, str]:
    return (
        "this computer's memory",
        "This computer ran out of memory, and the run stopped.",
        "Close other programs and try again, or run the experiment on a computer with more memory.",
    )


def _read_too_large(m: re.Match, who: str | None) -> tuple[str, str, str]:
    if m["size"] and m["verb"] == "write":
        # The same budget prices what a reader writes: the numbers a foundation model gives each window.
        what = (f"Reading the windows with this model would write about {m['size']} of numbers to the dataset "
                f"folder, more than RISE UP writes unless it is asked to ({m['budget']}), so it did not start.")
        try_ = ("Have the model read fewer measures. Nothing on this page lifts the limit; it is lifted when the "
                "reading is run from a terminal (the details say how).")
        return "how much reading the windows with this model writes", what, try_
    if m["unpriced_write"]:
        what = ("RISE UP could not tell how much reading the windows with this model would write, so it did not "
                "start.")
        try_ = "Check on the Dataset tab that the dataset's tables are complete; the details say what is missing."
        return "how much reading the windows with this model writes", what, try_
    if m["size"]:
        what = (f"This experiment would read about {m['size']} of the dataset, more than RISE UP reads unless it is "
                f"asked to ({m['budget']}), so it did not start.")
        try_ = ("Compare fewer models in one experiment. Nothing on this page lifts the limit; it is lifted when "
                "the experiment is run from a terminal (the details say how).")
    else:
        what = ("RISE UP could not tell how much of the dataset this experiment would read, so it did not start: "
                "a table it needs was not found in the dataset.")
        try_ = "Check on the Dataset tab that the dataset's tables are complete."
    return "how much of the dataset this experiment reads", what, try_


def _path_too_long(m: re.Match, who: str | None) -> tuple[str, str, str]:
    # The notice is already plain (``viz.views.dataset.run_path_notice``): its own sentences, sorted into what
    # happened and what to try, the shorter dataset folder first as it puts it. No advice is added to its own.
    over = int(m["over"])
    names = (f" The path also holds {m['names']}: a label file or a model with a shorter name saves characters too."
             if m["names"] else "")
    return (
        "the dataset folder's place on this computer (the length of its path)",
        f"This experiment would save files whose path is up to {m['length']} characters long, and Windows on this "
        f"computer limits a file's path to {m['limit']} characters, so it was not started and nothing was written. "
        "This is about the length of the folders' and files' names, not your data or your models.",
        f"Move the dataset to a folder with a shorter path, such as `{m['folder']}` (its folder's path is "
        f"{m['now']} characters now): the path has to be {plural(over, 'character')} shorter.{names} Or ask whoever "
        "manages this computer to turn on long paths in Windows.",
    )


# One set's lack inside the Hold-out refusal: ``task_select holds no unit of ['case'] (case: 0, control: 12
# participants)``.
_LACKING = re.compile(r"(?P<set>[\w+]+) holds no unit of \[(?P<missing>[^\]]*)\] \((?P<counts>[^)]*) participants\)")


def _set_lacks_group(m: re.Match, who: str | None) -> tuple[str, str, str]:
    # The sets are written by their identifiers, as the message names them: :func:`plain` says every identifier in
    # the glossary's words (``split_use.sets_in_words``), here as in any text an entry quotes.
    lacks = []
    for found in _LACKING.finditer(m["lacking"]):
        missing = _listed(found["missing"])
        group = "group" if len(missing) == 1 else "groups"
        lacks.append(f"{found['set']} holds nobody of the {group} {_quoted_list(missing)} (people in it: "
                     f"{found['counts']})")
    here = (" Here, " + "; ".join(lacks) + ".") if lacks else ""
    return (
        "the split's three sets (Study design ⑤)",
        "Hold-out needs people of every group in each of its three sets: in the training set for the models to "
        "learn from, in the model-selection set to choose the best model, and in the evaluation set to score "
        f"it.{here}",
        "On Study design ⑤, choose or make a split whose three sets each hold every group, or use nested "
        "cross-validation.",
    )


#: The refusals known, each recognised by its words; searched in this order, so a message naming another inside it
#: (a search whose every trial failed, each for a reason) is said by its most specific entry.
CATALOGUE: tuple[Entry, ...] = (
    Entry("description_malformed", "dataset",
          re.compile(r"UnusableColumns must be an object of tables"), _description_malformed),
    Entry("declared_unusable", "model",
          re.compile(r"(?:the feature store '(?P<store>[^']+)' summarises the signal '(?P<signal>[^']+)'"
                     r"|(?:names|reads channel) '[^']+'), and .*?declares (?P<table>epochs|intervals|daily)"
                     r"\.(?P<column>\S+) unusable: (?P<reason>.+)", re.DOTALL),
          _declared_unusable),
    Entry("night_sd_one_day", "model",
          re.compile(r"night set '(?P<set>[^']+)' names sd, and the task's unit is one day"), _night_sd_one_day),
    Entry("night_min_above", "model",
          re.compile(r"night set '(?P<set>[^']+)' asks for min_nights=(?P<asked>\d+), and the task's unit of "
                     r"(?P<days>\d+) day\(s\) holds at most (?P<most>\d+) night\(s\)"), _night_min_above),
    Entry("features_overlap", "model",
          re.compile(r"sources '(?P<first>features:[^']+)' and '(?P<second>features:[^']+)' both read the "
                     r"(?:famil\(ies\)|column\(s\)) \[[^\]]*\] of store '(?P<store>[^']+)'"), _features_overlap),
    Entry("nights_overlap", "model",
          re.compile(r"night sets '(?P<one>[^']+)' and '(?P<other>[^']+)' both give the column "
                     r"'night__(?P<column>\w+?)__(?P<statistic>mean|sd|n)'"), _nights_overlap),
    Entry("night_column_unavailable", "model",
          re.compile(r"source 'nights:(?P<set>[^']+)': the night column '(?P<column>[^']+)' is not available"),
          _night_column_unavailable),
    Entry("night_no_value", "model",
          re.compile(r"source 'nights:(?P<set>[^']+)': (?P<column>\S+) (?P<statistic>\w+) has no value for any unit: "
                     r"no unit holds min_nights=(?P<n>\d+) usable nights of it(?P<two> \(and an sd needs two\))?"),
          _night_no_value),
    Entry("nights_table_incomplete", "dataset",
          re.compile(r"a night set reads the root's canonical intervals table \(one row per night\), and this "
                     r"root's is (?P<state>absent|partial|stale)"), _nights_table_incomplete),
    Entry("circadian_empty", "model",
          re.compile(r"reads the circadian famil\(ies\) \[[^\]]*\], and (?:its store's windows are (?P<length>\d+) "
                     r"day\(s\), below min_valid_days_per_window=(?P<minimum>\d+)|no window of its store passed)"),
          _circadian_empty),
    Entry("nothing_chosen", "settings",
          re.compile(r"in (?P<where>the one round|rounds? [\d, and]+), no model could be scored on the selection "
                     r"data \(.*?\), so nothing can be chosen there and the experiment stops", re.DOTALL),
          _nothing_chosen),
    Entry("output_kind", "model",
          re.compile(r"rung '(?P<rung>[^']+)' \(model '[^']+', which outputs '(?P<output>[^']+)'\): "
                     r"(?P<role>the target|a tracked metric|its own selection metric) '(?P<metric>[^']+)' cannot be "
                     r"computed on what this model outputs"), _output_kind),
    Entry("unreported_search_target", "model",
          re.compile(r"rung '(?P<rung>[^']+)' \(model '[^']+'\) searches its settings by '(?P<metric>[^']+)', which "
                     r"this model never reports"), _unreported_search_target),
    Entry("no_competing_scored", "settings",
          re.compile(r"selection\.metric '(?P<metric>[^']+)' gives none of the models the choice is made among a "
                     r"score on the selection data: (?P<reasons>.+?)\. Nothing could be chosen", re.DOTALL),
          _no_competing_scored),
    Entry("target_undefined", "model",
          re.compile(r"the model-reported target '(?P<metric>[^']+)' is undefined on these keys"), _target_undefined),
    Entry("target_not_finite", "model",
          re.compile(r"the target '(?P<metric>[^']+)' is not finite \((?P<value>[^)]*)\)"
                     r"(?P<diverged>: the setting diverged)?"), _target_not_finite),
    Entry("no_trial_succeeded", "model",
          re.compile(r"has no successful trial among (?P<n>\d+)"), _no_trial_succeeded),
    Entry("array_inner_cv", "model",
          re.compile(r"rung\(s\) \[(?P<names>[^\]]*)\] are array rungs, and their inner rounds under inner \"cv\" "
                     r"are not built"), _array_inner_cv),
    Entry("array_bayes_nested", "model",
          re.compile(r"rung\(s\) \[(?P<names>[^\]]*)\] are array rungs with a bayes search under nested_cv"),
          _array_bayes_nested),
    Entry("schedule_follows_score", "model",
          re.compile(r"rung\(s\) \[(?P<names>[^\]]*)\] are networks whose learning-rate schedule follows each "
                     r"epoch's tuning score"), _schedule_follows_score),
    Entry("own_score_inner_cv", "model",
          re.compile(r"rung\(s\) \[(?P<names>[^\]]*)\] choose by their own criterion, which is built under "
                     r"single_split and nested_cv with inner 'holdout'"), _own_score_inner_cv),
    Entry("tuned_cutoff_next_fold", "settings",
          re.compile(r"a tuned threshold under nested_cv with inner \"holdout\" is refused"), _tuned_cutoff_next_fold),
    Entry("settings_not_yaml", "model", re.compile(r"the settings are not valid YAML"), _settings_not_yaml),
    Entry("settings_not_mapping", "model", re.compile(r"the settings are a mapping of \["), _settings_not_mapping),
    Entry("parameter_unknown", "model",
          re.compile(r"takes no parameter(?:\(s\) \[(?P<names>[^\]]*)\]| '(?P<name>[^']+)')"), _parameter_unknown),
    Entry("parameter_outside", "model",
          re.compile(r"params\.(?P<param>[\w.]+): (?P<value>.+?) is outside the domain of (?P=param), which takes "
                     r"(?P<takes>[^;\n]+)"), _parameter_outside),
    Entry("out_of_memory", "computer",
          re.compile(r"ran out of memory"), _out_of_memory),
    Entry("read_too_large", "computer",
          re.compile(r"this run (?:would (?P<verb>read|write) about (?P<size>.+?)(?: through the VM)? "
                     r"\(budget (?P<budget>[^)]+)\)"
                     r"|could not be priced(?: through the VM)?(?P<unpriced_write>: how much it would write)?)"),
          _read_too_large),
    Entry("set_lacks_group", "study",
          re.compile(r"protocol 'single_split' needs every class in every task set .*? -- and (?P<lacking>.+?)\. "
                     r"Give the split other task sets", re.DOTALL), _set_lacks_group),
    Entry("path_too_long", "computer",
          re.compile(r"would save files whose path is up to (?P<length>\d+) characters long, and Windows on this "
                     r"computer limits a file's path to (?P<limit>\d+) characters, so it was not started and nothing "
                     r"was written\. The path has to be (?P<over>\d+) characters? shorter\. The simplest way is to "
                     r"move the dataset to a folder with a shorter path, such as (?P<folder>.+?) \(its folder's path "
                     r"is (?P<now>\d+) characters now\)\. (?:The path also holds (?P<names>.+?): a label file or a "
                     r"model with a shorter name saves characters too\. )?Or ask whoever manages this computer to "
                     r"turn on long paths in Windows", re.DOTALL),
          _path_too_long),
)


# --- reading a refusal -------------------------------------------------------------------------------------------------


def _refusal(text: str) -> str:
    """The refusal inside ``text``: from a runner's last refusal line (its marker kept) to the end; else a
    traceback's last line; else the whole text."""
    found = list(_MARKER.finditer(text))
    if found:
        return text[found[-1].start():].strip()
    lines = _TRACEBACK_LAST.findall(text)
    if lines and "Traceback (most recent call last)" in text:
        return lines[-1].strip()
    return text.strip()


def _named(refusal: str) -> str | None:
    """The one model the refusal names (``rung 'kmeans': …``, ``rung(s) ['mlp'] …``), else ``None``."""
    one = _NAMED_ONE.search(refusal)
    if one:
        return one["name"]
    listed = _NAMED_LIST.search(refusal)
    names = _listed(listed["names"]) if listed else []
    return names[0] if len(names) == 1 else None


def _match(text: str) -> tuple[Entry, re.Match, str] | None:
    refusal = _refusal(text)
    for entry in CATALOGUE:
        found = entry.pattern.search(refusal)
        if found:
            return entry, found, refusal
    return None


def _sets_said(words: str) -> str:
    """``words`` with every set or part identifier (``task_select``, ``pretrain_fit``, a union of them) said in
    the glossary's words, *the model-selection set* (``split_use.sets_in_words``, the one definition); ``words``
    as they are should that fail."""
    try:
        from riseup.viz.views import split_use

        return split_use.sets_in_words(words)
    except Exception:  # noqa: BLE001 -- words, never a reason to fail
        return words


def which(text: str) -> str | None:
    """The name of the :data:`CATALOGUE` entry ``text`` is said by, or ``None`` where none knows it. **Pure.**"""
    try:
        found = _match(text if isinstance(text, str) else str(text))
    except Exception:  # noqa: BLE001 -- never raises
        return None
    return None if found is None else found[0].name


def plain(text: str, *, model: str | None = None) -> Plain:
    """A refusal in plain words: which part it is about, where, what happened, and what to try. **Pure.**

    A set the words name by its identifier is said in the glossary's words (``split_use.sets_in_words``).
    Never raises: text the catalogue does not know (or anything that fails while it is worded) is part
    ``"unknown"``, with :data:`UNKNOWN_WHAT` and :data:`UNKNOWN_TRY`, and the text in ``details``.

    Parameters
    ----------
    text : str
        The refusal as the page received it: a ``SpecsRefused`` message, a settings refusal, or a runner's
        output (its refusal found inside it, after its plan and warnings).
    model : str, optional
        The model the caller knows the refusal is about (a card's). It names ``where`` for a refusal about a model,
        before any model the message names; a refusal of the dataset, of a choice on Models or of the computer
        stays where it is, whichever model met it.

    Returns
    -------
    Plain
        ``details`` is ``text``, verbatim.
    """
    try:
        details = text if isinstance(text, str) else str(text)
    except Exception:  # noqa: BLE001 -- an object whose str() fails
        details = repr(type(text))
    try:
        found = _match(details)
        if found is not None:
            entry, matched, refusal = found
            who = model or _named(refusal)
            where, what, try_ = entry.words(matched, who)
            return Plain(part=entry.part, where=where, what=_sets_said(what), try_=_sets_said(try_),
                         details=details)
    except Exception:  # noqa: BLE001 -- a refusal is never made worse by its words failing
        pass
    return Plain(part="unknown", where=f"the model '{model}'" if model else "", what=UNKNOWN_WHAT,
                 try_=UNKNOWN_TRY, details=details)


def message(said: Plain) -> str:
    """The box's text, in Markdown: where (when known), what happened, and what to try. **Pure.**

    The original text is not in it: the page shows it apart, under :data:`DETAILS_LABEL`.
    """
    lines = []
    if said.where:
        lines.append(f"**Where:** {said.where}")
    lines.append(f"**What happened:** {said.what}")
    if said.try_:
        lines.append(f"**What to try:** {said.try_}")
    return "\n\n".join(lines)
