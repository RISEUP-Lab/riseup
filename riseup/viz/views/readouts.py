"""What the Results tab says of a readout of frozen foundation models, in its words. **Pure.**

A **readout** is a small model (a logistic regression for groups, a ridge regression for a number, as the Models
tab composes it) trained on the numbers a frozen foundation model gives each window of the study. Which rungs of an
experiment are readouts is ``riseup.experiments.results.readouts``' answer, from what the record says each rung read,
never from a rung's name; the dashboard hands it here as plain data, one mapping per rung (``model_names``,
``learner``, ``unscored``), and draws what this module returns. It reads no file and imports neither ``models``,
``analysis`` nor ``experiments`` (``tests/dashboard/test_import_purity.py``).

- :func:`label` and :func:`names` -- a readout by its foundation models' names and its learner's (*Chronos-2 with a
  logistic regression readout*: ``foundation.readout_label``, the name the Models tab gives it too), the rung's name
  beside it (``names``), wherever Results names a model: its tables, the choice, the trials, the model picked in
  detail (a readout is a row of the same table);
- :func:`unscored_words` -- the people it gave no score, because its foundation model could not read their windows,
  and that its numbers are over the others: the experiment's own count,
  in people, as the results tables count people (``analysis.experiment.N_UNSCORED``), by the set they were scored on
  in the page's words; said once for a model, never for each draw of its permutation control;
- :func:`explain_words` -- why *What this model relies on* is not offered for it, said before the reader tries:
  ``models.explain.explanations`` refuses a model reading embeddings, whose numbers mean nothing one by one.
"""

from __future__ import annotations

import typing as t

from riseup.preprocessing.outcomes import splits
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import results as results_view
from riseup.viz.views import split_use

__all__ = ["EXPLAIN_WORDS", "explain_words", "label", "names", "unscored_words"]

#: Why a readout's explanation is not offered, its foundation models named.
EXPLAIN_WORDS: str = ("This model weighs the numbers {model} produces for each measure. Those numbers mean nothing "
                      "one by one, so RISE UP does not list which of them matter.")

#: Which scored set comes first in a sentence: the one a result is read on, then the one the choice was made on.
_SET_ORDER: tuple[str, ...] = (splits.TASK_EVALUATE, splits.TASK_SELECT)


def _joined(words: t.Sequence[str], conjunction: str) -> str:
    """``A``, ``A and B``, ``A, B and C`` (``or`` likewise)."""
    words = [str(w) for w in words]
    if len(words) <= 1:
        return "".join(words)
    return f"{', '.join(words[:-1])} {conjunction} {words[-1]}"


def label(readout: t.Mapping[str, t.Any]) -> str:
    """A readout in plain words, as the Models tab names it too (``foundation.readout_label``, the one definition):
    its foundation models, then its learner. **Pure.**

    ``Chronos-2 with a logistic regression readout``; ``Chronos-2 and MantisV2 with a ridge regression readout``;
    ``Chronos-2 with a readout`` where the record names no learner.
    """
    return foundation_view.readout_label(_joined(readout.get("model_names") or [], "and"), readout.get("learner"))


def names(readouts: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, str]:
    """Each readout's name in a table cell, by rung: :func:`label` with the rung's own name beside it, as the Models
    tab names a model with its key (``Chronos-2 with a logistic regression readout (chronos2)``). **Pure.**"""
    return {str(rung): f"{label(readout)} ({rung})" for rung, readout in readouts.items()}


def _place(key: str | None) -> str:
    """Where people were scored, in the page's words: `` in the evaluation set`` (``split_use.PLACE_WORDS``); nothing
    for the held-out parts (``None``), the set's own name for one the page does not name."""
    if key is None:
        return ""
    words = split_use.PLACE_WORDS.get(str(key))
    return f" in the {words[:1].lower()}{words[1:]}" if words else f" in {key}"


def unscored_words(rung: str, readout: t.Mapping[str, t.Any], *, level: t.Any) -> str | None:
    """The people a readout gave no score, why, and what its numbers are over; ``None`` where it scored everyone.
    **Pure.**

    ``readout["unscored"]`` maps the set the people were scored on (``task_evaluate``, ``task_select``; ``None`` for
    the held-out parts) to how many people have no score there: the experiment's own count, in people at every level,
    as the results tables' *people* column counts them. Each set is named in the page's words
    (``split_use.PLACE_WORDS``: *the evaluation set*, *the model-selection set*), the first count with its own noun
    (*1 person*, *2 people*), the verb plural when the total is above one. At ``participant`` level such a person has
    no score; at another level they have one or more recording sessions (or visits) with none, and may be scored on
    others. Said for a model, never for each draw of a permutation control (the caller leaves those out).
    """
    counts = {key: int(n) for key, n in (readout.get("unscored") or {}).items() if n and int(n) > 0}
    if not counts:
        return None
    order = [k for k in _SET_ORDER if k in counts] + sorted(k for k in counts if k is not None and k not in _SET_ORDER)
    order += [None] if None in counts else []
    first, rest = order[0], order[1:]
    who = f"{counts[first]:,} {'person' if counts[first] == 1 else 'people'}{_place(first)}"
    who += "".join(f" and {counts[k]:,}{_place(k)}" if k is not None else f" and {counts[k]:,} more" for k in rest)
    have = "have" if sum(counts.values()) > 1 else "has"
    level = str(level) if level is not None else "participant"
    what = ("no score" if level == "participant"
            else f"one or more {results_view.LEVEL_PLURALS.get(level, 'units')} with no score")
    model = _joined(readout.get("model_names") or [], "or")
    return (f"**{label(readout)}** ({rung}): {who} {have} {what} from this model, because {model} could not read "
            "their windows; its numbers are over the others.")


def explain_words(readout: t.Mapping[str, t.Any]) -> str:
    """Why *What this model relies on* is not offered for a readout (:data:`EXPLAIN_WORDS`), its foundation models
    named. **Pure.**"""
    return EXPLAIN_WORDS.format(model=_joined(readout.get("model_names") or [], "and"))
