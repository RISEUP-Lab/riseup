"""A made-up dataset dealt into folds and used by each design: the sketch above Study design ⑤'s question.

**Made up, then dealt by the real draw.** :data:`EXAMPLE_PEOPLE` made-up people are dealt into :data:`EXAMPLE_FOLDS`
folds by ``splits.draw_split``, the one interface a draw goes through, with the settings the page's draw form never
asks (``riseup.run.split.DRAW_DEFAULTS``, restated here as :data:`DRAW_SETTINGS` and held equal by a test, since
``viz`` imports no runner): everyone held out from pre-training (``pretrain_held_out``), seed 0, dealt folds. Then
each design the analysis offers is drawn from them:

- **Hold-out**: the three sets the draw makes from whole folds (``splits.default_subset_mapping`` applied by
  ``splits.subsets_from_folds``: fold 0 the evaluation set, fold 1 the model-selection set, the rest the training
  set);
- **Nested cross-validation**: one row per outer round, by :func:`nested_round` (round *k* evaluates fold *k*, does
  its model selection on fold (*k* + 1) mod *K* and learns from the rest: ``models.experiment.rounds_for`` under
  ``inner: "holdout"``, restated because ``viz`` imports no ``models`` and held equal by a test), then the kept
  model, which learns from every fold (its final round);
- **Describe**: everyone put in clusters at once (``descriptive``'s one round), drawn as one row with no folds,
  since Describe deals nobody into them (:func:`by_fold`).

Nothing here re-implements the draw or the mapping, so the sketch shows what a split drawn on the page holds.

**Pure**: no file, no figure. ``riseup.viz.render.mpl.split_example_figure`` draws it, and
``riseup.viz.views.split_use.sketch_caption`` says what it shows.
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.preprocessing.outcomes import splits
from riseup.viz.views import split_use

__all__ = [
    "CLUSTERED",
    "DRAW_SETTINGS",
    "EVERYONE_ROW",
    "EXAMPLE_FOLDS",
    "EXAMPLE_PEOPLE",
    "KEPT_ROW",
    "ROLES",
    "ROLE_WORDS",
    "SketchRow",
    "SplitExample",
    "by_fold",
    "example_ids",
    "nested_round",
    "round_label",
    "split_example",
]

#: How many made-up people the sketch deals, and into how many folds.
EXAMPLE_PEOPLE: int = 20
EXAMPLE_FOLDS: int = 5

#: The draw's settings the page never asks (``riseup.run.split.DRAW_DEFAULTS``): everyone held out from pre-training
#: (``pretrain_held_out``), nobody reserved for it, seed 0, folds dealt.
DRAW_SETTINGS: dict[str, t.Any] = {"pretrain_held_out_fraction": 1.0, "pretrain_select_fraction": 0.0, "seed": 0,
                                   "fold_rule": "dealt"}

#: A person's role in a row: one of the three sets (``splits.TASK_SETS``), or put in clusters at once (Describe).
CLUSTERED: str = "clustered"
ROLES: tuple[str, ...] = (*splits.TASK_SETS, CLUSTERED)

#: The last row of Nested cross-validation: the model kept, fitted on every fold.
KEPT_ROW: str = "Kept model"

#: Describe's one row: everyone, put in clusters at once.
EVERYONE_ROW: str = "Everyone"

#: Each role as the sketch's legend names it: the three sets in the page's words (``split_use.PLACE_WORDS``).
ROLE_WORDS: dict[str, str] = {**split_use.PLACE_WORDS, CLUSTERED: "Put in clusters"}


def example_ids() -> list[str]:
    """The made-up people's ids: ``person_01`` to ``person_20``. **Pure.**"""
    return [f"person_{i:02d}" for i in range(1, EXAMPLE_PEOPLE + 1)]


def round_label(k: int) -> str:
    """Outer round ``k`` (numbered from 0, as its evaluation fold is) as its row is named: ``Round 1``. **Pure.**"""
    return f"Round {int(k) + 1}"


def nested_round(k: int, n_folds: int) -> dict[str, tuple[int, ...]]:
    """The folds of outer round ``k`` of nested cross-validation, the next fold doing its model selection, by set:
    ``{"task_fit": (...), "task_select": ((k + 1) mod K,), "task_evaluate": (k,)}``. **Pure.**

    ``models.experiment.rounds_for("nested_cv", K, inner="holdout")``'s rule, held equal to it by a test.
    """
    select = (int(k) + 1) % int(n_folds)
    fit = tuple(f for f in range(int(n_folds)) if f not in (int(k), select))
    return {splits.TASK_FIT: fit, splits.TASK_SELECT: (select,), splits.TASK_EVALUATE: (int(k),)}


@dataclasses.dataclass(frozen=True)
class SketchRow:
    """One row of a design's panel.

    Attributes
    ----------
    label : str
        Its name (``Round 1``, ``Kept model``, ``Everyone``), or empty for Hold-out's one row.
    roles : tuple of str
        Each person's role in it (:data:`ROLES`), in :attr:`SplitExample.people`'s order.
    """

    label: str
    roles: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SplitExample:
    """What the sketch draws.

    Attributes
    ----------
    people : tuple of str
        The made-up people, by fold, then by id.
    folds : tuple of int
        Each person's fold, in the same order.
    n_folds : int
    panels : tuple
        ``(design, rows)`` for each design drawn, in the page's order (``split_use.DESIGNS``).
    """

    people: tuple[str, ...]
    folds: tuple[int, ...]
    n_folds: int
    panels: tuple[tuple[str, tuple[SketchRow, ...]], ...]


def by_fold(design: str) -> bool:
    """Whether a design's panel shows the people grouped by fold: Hold-out's sets and Nested cross-validation's rounds
    are made from whole folds; Describe deals nobody into them, so its row is everyone, unbroken. **Pure.**"""
    return design != split_use.DESCRIBE


def split_example(designs: t.Iterable[str]) -> SplitExample:
    """The made-up people dealt into folds, and a panel for each of ``designs`` (``split_use.designs_offered``'s).
    **Pure.**"""
    frame = splits.draw_split(
        example_ids(), pretrain_held_out_fraction=DRAW_SETTINGS["pretrain_held_out_fraction"],
        pretrain_select_fraction=DRAW_SETTINGS["pretrain_select_fraction"],
        seed=DRAW_SETTINGS["seed"], n_folds=EXAMPLE_FOLDS, fold_rule=DRAW_SETTINGS["fold_rule"], fractions=None,
        subset_mapping=splits.default_subset_mapping(EXAMPLE_FOLDS))
    frame = frame.assign(_fold=frame[splits.TASK_FOLD_COLUMN].astype(int)).sort_values(["_fold", "participant_id"])
    people = tuple(frame["participant_id"].astype(str))
    folds = tuple(int(f) for f in frame["_fold"])
    wanted = set(designs)
    panels = []
    for design in (d for d in split_use.DESIGNS if d in wanted):
        if design == split_use.HOLD_OUT:
            rows = (SketchRow("", tuple(frame[splits.TASK_SET_COLUMN].astype(str))),)
        elif design == split_use.NESTED:
            rounds = []
            for k in range(EXAMPLE_FOLDS):
                role_of = {f: role for role, fs in nested_round(k, EXAMPLE_FOLDS).items() for f in fs}
                rounds.append(SketchRow(round_label(k), tuple(role_of[f] for f in folds)))
            rows = (*rounds, SketchRow(KEPT_ROW, tuple(splits.TASK_FIT for _ in people)))
        else:
            rows = (SketchRow(EVERYONE_ROW, tuple(CLUSTERED for _ in people)),)
        panels.append((design, rows))
    return SplitExample(people=people, folds=folds, n_folds=EXAMPLE_FOLDS, panels=tuple(panels))
