"""The participant split -- one definition, behind a strategy registry.

**Splits are on ``participant_id`` and nowhere below it.** Windows of one
participant overlap heavily (86 % at ``window_len=7, step_size=1``) and a
person's own recording is the strongest predictor of itself, so a split drawn
on windows leaks the evaluation set into training.

Every consumer -- the DL reader, a future classical path, the normalisation
pass -- calls :func:`assign`, so there cannot be a second split. The strategy
is a named entry in :data:`STRATEGIES`; adding one (shard-aligned, stratified,
temporal) is a new entry, not a new call site. **The strategy is expected to be
revisited**, and :func:`describe` records which
one a run used, with a hash of the assignment, so two runs are comparable only
when those agree.

Strategies
----------

``"hash"`` (the default)
    ``u = sha256(f"{seed}:{participant_id}")`` mapped to ``[0, 1)``; ``pretrain_held_out`` below
    ``pretrain_held_out_fraction``, ``pretrain_select`` below ``pretrain_held_out_fraction + pretrain_select_fraction``,
    ``pretrain_fit`` otherwise. The
    assignment of a participant depends on ``(seed, participant_id)`` alone, so
    it is **stable under cohort growth** -- a new data release moves nobody --
    and needs neither a stored assignment nor a view of the whole cohort. The
    fractions are approximate: binomial, about +/- 0.2 % at 50,000
    participants and about +/- 3 % at 120.

``"permutation"``
    A seeded permutation of the sorted ids, cut at exact fractions. Exact
    sizes, but one added participant reshuffles everyone.

``"frozen"`` (:data:`FROZEN_STRATEGY`)
    Not drawn at all: read from ``<root>/splits/<name>.parquet``, a split a
    study drew once and froze (``my_split``). The reading is
    ``outcomes/split_files.py``; this module holds the pure half --
    :func:`parts_from_frame`, :func:`frozen_split_id` and
    :func:`describe_frozen`. A frozen split is the membership itself, so its
    identity is its assignment hash, not a rule. Not in :data:`STRATEGIES`,
    which holds only strategies that draw.

The outer folds
---------------

A frozen split may also carry :data:`TASK_FOLD_COLUMN`, the outer fold of each
``pretrain_held_out`` participant, for the downstream tasks' cross-validation
among the people held out from pre-training. Who is in which fold has a fingerprint of its own,
:func:`fold_assignment_hash` of :func:`folds_from_frame`, kept apart from
:func:`assignment_hash` on purpose: widening that one would change the identity
of every split frozen before folds were fingerprinted, and pre-training, which
never reads the folds, would see a different split. The fold fingerprint enters
the specs of the downstream runs, never :func:`frozen_split_id`.

Drawing a split to freeze
-------------------------

:func:`draw_split` is the one interface a draw goes through:
what a study freezes
(``split_files.freeze_split``, the ``riseup.run.split`` runner), drawn at the
person level, seeded, balanced on strata when asked. It composes three steps,
each a strategy of its own:

1. **Membership**, by the ``"hash"`` rule with the user's seed: who is in
   ``pretrain_fit``, ``pretrain_select`` and ``pretrain_held_out``.
2. **Parts** -- the *K* outer folds of ``pretrain_held_out`` (``task_fold``), when *K* is
   given: :func:`outer_folds` with ``seed + 1`` (:func:`draw_folds` is steps
   1 and 2). *K* has **no default**: any value of at least 2
   the cohort supports.
3. **Task sets** (``task_set``), from one of two sources: whole parts,
   by a mapping (:func:`subsets_from_folds`); or **fractions** of ``pretrain_held_out``
   drawn person by person (:func:`draw_subsets`, with ``seed + 2``), which
   need no parts. A split drawn from fractions alone has no parts, so nothing
   cross-validates over it.

A supplied split (``riseup.run.split --from-file``) skips all three and passes
the same gate, ``split_files.freeze_split``.

The parts are dealt by one of two **fold rules** (:data:`FOLD_RULES`):

- ``"dealt"``: people in hash order, within each stratum when the draw is
  balanced (one stratum otherwise), dealt to the folds by one counter running
  across the strata, so fold sizes differ by at most one person (as
  scikit-learn's ``KFold`` gives) and every fold holds its share of each
  stratum. **Not stable** when the cohort grows: one added person shifts the
  rest of their stratum by one fold. What a small cohort needs.
- ``"hash"``: a person's fold is ``floor(K * u)`` of their own hash,
  **stable under cohort growth**; folds may come out uneven, or empty on a small cohort. Unbalanced
  only.

Task sets from fractions are cut **within each stratum** (the draw's strata):
each set takes the whole part of its share of the stratum,
and the people left over go one each to sets the stratum has nobody in yet,
then to those furthest below their share of ``pretrain_held_out`` so far. So every
count is its share rounded down or up in every stratum (and over ``pretrain_held_out``
when there is one stratum), and the order the leftovers go in keeps the held-out
totals close to their shares. A task set holding nobody at all is refused.

**Every class the deal could place everywhere must reach every part and every task
set**: a round scores a class only if its part (or task set) holds
someone of it. A candidate **class** is a state of the labelling the draw is
balanced on; the split cannot know which states a task will take as classes. After
the deal (:func:`missed_classes`), a state with at least as many holders as places
(*K* parts, or the three task sets drawn from fractions) that still misses one is
**refused** by :func:`draw_split`, named with its holders and what it misses; a
state with fewer holders cannot reach every place by construction, and is
**warned** about by the runner (a task taking it as a class is refused when its
experiment is planned). A stratum is a balancing device, not a class: a stratum (a
column's value, a combination of sources) smaller than *K*, or missing from a task
set, is only warned about. Without a balancing labelling no class is known when
the split is drawn, and nothing is refused here.

A split is frozen once, so stability matters only when a cohort is redrawn.

**What a draw balances on** is a stratum per person:
a labelling's states (the set a person holds, ``riseup.run.split``), and
per-person participants columns (:func:`column_strata`: a categorical column as
it is, a numeric one only with bins, a missing value refused, its own stratum,
or the person excluded from the split). The strata are their combinations
(:func:`combine_strata`).

The matched sets
----------------

A frozen split may also carry **matched sets** (``splits/<name>_matching.parquet``,
:data:`MATCHED_SET_COLUMNS`): for each case of a labelling, the controls of
``pretrain_held_out`` it is compared with and the dates each one contributes, drawn once
with the split so that every downstream evaluation compares the same people
over the same days. They have a third fingerprint, :func:`matched_sets_hash`,
for the same reason as the folds': adding them changes neither the split's
identity nor its folds'. ``split_files.read_matched_sets`` checks them. A set
may carry the rule that drew its controls (:data:`MATCH_RULE_COLUMN`: the
primary rule, or a fallback).

The task sets
-------------

A frozen split may also carry :data:`TASK_SET_COLUMN`, each ``pretrain_held_out``
participant's part in the holdout: ``task_fit``, ``task_select`` or
``task_evaluate`` (:data:`TASK_SETS`). One column whether a study supplies the
task sets or they are made from the folds, so a reader always reads a column.
They have a fourth fingerprint, :func:`subset_assignment_hash` of
:func:`subsets_from_frame`, for the folds' reason: adding task sets to a frozen
split moves neither its identity nor its folds'. Each task set holds someone,
unless the split declares a **two-set holdout** in its freeze record
(:data:`TWO_TASK_SETS`, :func:`check_task_set_declaration`): a development set
(``task_select``) and an evaluation set (``task_evaluate``), ``task_fit`` empty,
for a study that fits nothing across the people it scores; its ``task_fold``
then mirrors the task sets (:data:`TWO_TASK_SET_FOLDS`).

Pure: no I/O, no torch.
"""

from __future__ import annotations

import hashlib
import json
import math
import typing as t
from fractions import Fraction

import numpy as np

if t.TYPE_CHECKING:
    import pandas as pd

#: The pre-training set that pre-training fits on.
PRETRAIN_FIT: str = "pretrain_fit"

#: The pre-training set that pre-training chooses on (early stopping, checkpoints).
PRETRAIN_SELECT: str = "pretrain_select"

#: The people pre-training never sees: where the tasks' sets are cut.
PRETRAIN_HELD_OUT: str = "pretrain_held_out"

#: The pre-training sets, in the order the loaders are returned. **The order is load-bearing**: the
#: draws assign by position, and callers index the tuple.
PRETRAIN_SETS: tuple[str, ...] = (PRETRAIN_FIT, PRETRAIN_SELECT, PRETRAIN_HELD_OUT)

#: The column of a split file holding each participant's pre-training set (null: in no set).
PRETRAIN_SET_COLUMN: str = "pretrain_set"

#: The strategy a caller gets when it names none.
DEFAULT_STRATEGY: str = "hash"

#: The strategy that reads a frozen split file rather than drawing one.
FROZEN_STRATEGY: str = "frozen"

#: The optional column of a split file holding each held-out participant's outer fold.
TASK_FOLD_COLUMN: str = "task_fold"

#: The optional column of a split file holding each held-out participant's **task set**: the
#: part they play in the holdout (fit on ``task_fit``, choose on ``task_select``, score
#: ``task_evaluate``).
TASK_SET_COLUMN: str = "task_set"

#: The task set an analysis fits on.
TASK_FIT: str = "task_fit"

#: The task set an analysis chooses on.
TASK_SELECT: str = "task_select"

#: The task set an analysis is scored on, once.
TASK_EVALUATE: str = "task_evaluate"

#: The task sets, in the order the holdout uses them. **The order is load-bearing** (the draws break
#: ties by it).
TASK_SETS: tuple[str, ...] = (TASK_FIT, TASK_SELECT, TASK_EVALUATE)

#: The short names a subset mapping may use for :data:`TASK_SETS` (``fit=2-4,select=1,evaluate=0``).
TASK_SET_SHORT_NAMES: dict[str, str] = {"fit": TASK_FIT, "select": TASK_SELECT, "evaluate": TASK_EVALUATE}

#: Common names for a split file's columns and values that RISE UP does not read, each with the name it
#: reads in its place: three columns, then six values. The gate (``split_files.check_split_frame``)
#: refuses a file holding one and prints this map, and the dashboard's split-file help lists it; nothing
#: is repaired.
OLD_SPLIT_NAMES: dict[str, str] = {
    "split": PRETRAIN_SET_COLUMN,
    "test_subset": TASK_SET_COLUMN,
    "test_fold": TASK_FOLD_COLUMN,
    "train": PRETRAIN_FIT,
    "val": PRETRAIN_SELECT,
    "test": PRETRAIN_HELD_OUT,
    "test_fit": TASK_FIT,
    "test_select": TASK_SELECT,
    "test_evaluate": TASK_EVALUATE,
}

#: Columns of a matched-sets file, one row per member of a set:
#: ``set_id`` numbers the sets; ``task`` is ``trait`` or ``state``; ``labelling`` is the label
#: file (its stem) and ``case_state`` the case's state in it; ``role`` is ``case`` or ``control``;
#: ``rank`` is 0 for the case and 1, 2, ... for its controls in the order they were drawn;
#: ``window_start``/``window_end`` (both days included) bound the dates the member contributes.
#: :data:`MATCH_RULE_COLUMN` is an optional tenth column.
MATCHED_SET_COLUMNS: tuple[str, ...] = ("set_id", "task", "labelling", "case_state", "role", "participant_id",
                                        "rank", "window_start", "window_end")
#: The values of ``role`` in a matched-sets file.
MATCHED_SET_ROLES: tuple[str, ...] = ("case", "control")

#: The optional column of a matched-sets file saying which rule drew a set's controls: 0, the study's primary rule,
#: then 1, 2, ... its fallbacks in the order they were tried; the same on every row of a set. What each fallback
#: relaxes is the study's, recorded in its freeze provenance (for example: any site, then a wider age band,
#: then any sex). A file without the column stays valid, and its fingerprint is unchanged.
MATCH_RULE_COLUMN: str = "match_rule"
#: The values :data:`MATCH_RULE_COLUMN` may hold, stored as ``int8``: the primary rule and up to three fallbacks.
MATCH_RULES: tuple[int, ...] = (0, 1, 2, 3)

#: The task sets of a **two-set holdout**: a split whose held-out people are a development set, on which settings
#: are chosen (``task_select``), and an evaluation set (``task_evaluate``), with nobody in ``task_fit`` because
#: nothing is fitted across the people scored. A split declares it in its freeze record
#: (``split_files.TASK_SETS_RECORD_KEY``); without the declaration every task set of :data:`TASK_SETS` must hold
#: someone.
TWO_TASK_SETS: tuple[str, ...] = (TASK_SELECT, TASK_EVALUATE)
#: The task sets a split may declare: all three (the default, never written), or the two of a two-set holdout.
DECLARABLE_TASK_SETS: tuple[tuple[str, ...], ...] = (TASK_SETS, TWO_TASK_SETS)
#: ``task_fold`` under the two-set declaration, mirroring ``task_set`` so that matched sets, which are kept inside
#: one fold, read the same way on every split: 1 the development set (``task_select``), 0 the evaluation set.
TWO_TASK_SET_FOLDS: dict[str, int] = {TASK_SELECT: 1, TASK_EVALUATE: 0}

#: The rules that deal ``pretrain_held_out`` into outer folds (module docstring, "Drawing a split to freeze").
FOLD_RULES: tuple[str, ...] = ("dealt", "hash")

#: What a missing value of a balancing column does: refuse the draw, form a stratum
#: of its own (:data:`MISSING_STRATUM`), or leave the person out of the split (an empty ``pretrain_set``).
MISSING_POLICIES: tuple[str, ...] = ("refuse", "stratum", "exclude")

#: The policy of a balancing column for which a run states none: a missing value is refused.
DEFAULT_MISSING_POLICY: str = "refuse"

#: The stratum of a missing value under the ``stratum`` policy.
MISSING_STRATUM: str = "missing"

#: What joins the strata of several sources into one (a labelling's, then each column's).
STRATA_JOIN: str = " | "

Assignment = dict[str, list[str]]


def in_set(frame: "pd.DataFrame", name: str) -> np.ndarray:
    """Which rows of a split's frame are in set ``name``: a boolean mask, ``False`` where the cell is null.

    The one way code selects a set's rows. ``name`` is a pre-training set (:data:`PRETRAIN_SETS`, read from
    :data:`PRETRAIN_SET_COLUMN`) or a task set (:data:`TASK_SETS`, read from :data:`TASK_SET_COLUMN`), and
    anything else is refused: a name spelled wrong would otherwise select nobody, silently.

    Raises
    ------
    ValueError
        ``name`` is neither a pre-training set nor a task set.
    KeyError
        The frame lacks the column that holds ``name``.
    """
    if name in PRETRAIN_SETS:
        column = PRETRAIN_SET_COLUMN
    elif name in TASK_SETS:
        column = TASK_SET_COLUMN
    else:
        raise ValueError(f"{name!r} is not a set of a split: the sets are {list(PRETRAIN_SETS)} and {list(TASK_SETS)}")
    if column not in frame.columns:
        raise KeyError(f"the frame has no {column} column, so no {name} rows")
    return (frame[column] == name).fillna(False).to_numpy(dtype=bool)


def check_task_set_declaration(value: t.Any) -> tuple[str, ...]:
    """The task sets a split declares, checked: one of :data:`DECLARABLE_TASK_SETS`, in :data:`TASK_SETS`' order.

    ``None`` is the default, all three task sets. The two of a two-set holdout (:data:`TWO_TASK_SETS`) may be given
    in either order.

    Raises
    ------
    ValueError
        Anything else: names that are not task sets, one set alone, or a declaration leaving out ``task_evaluate``
        or ``task_select``.
    """
    if value is None:
        return TASK_SETS
    if isinstance(value, str) or not isinstance(value, t.Iterable):
        raise ValueError(f"declared task sets must be a list of task sets, got {value!r}")
    names = [str(v) for v in value]
    for declared in DECLARABLE_TASK_SETS:
        if len(names) == len(declared) and set(names) == set(declared):
            return declared
    raise ValueError(f"a split may declare its task sets as {list(TASK_SETS)} (the default) or "
                     f"{list(TWO_TASK_SETS)} (a two-set holdout, task_fit empty), not {names}")


def _unique_sorted(participant_ids: t.Iterable[str]) -> list[str]:
    # The caller may hand ids in any order (a shard listing, a set, a groupby)
    # and the split must not depend on it.
    return sorted(set(map(str, participant_ids)))


def hash_unit_interval(participant_id: str, *, seed: int) -> float:
    """``participant_id`` mapped to ``[0, 1)`` by a seeded, process-stable hash.

    ``hashlib`` rather than the built-in ``hash``, which is salted per process
    and would draw a different split on every run.
    """
    digest = hashlib.sha256(f"{seed}:{participant_id}".encode()).hexdigest()
    return int(digest[:16], 16) / 2**64


def _hash(ids: list[str], *, pretrain_select_fraction: float, pretrain_held_out_fraction: float,
          seed: int) -> Assignment:
    parts: Assignment = {name: [] for name in PRETRAIN_SETS}
    for participant_id in ids:
        u = hash_unit_interval(participant_id, seed=seed)
        if u < pretrain_held_out_fraction:
            parts[PRETRAIN_HELD_OUT].append(participant_id)
        elif u < pretrain_held_out_fraction + pretrain_select_fraction:
            parts[PRETRAIN_SELECT].append(participant_id)
        else:
            parts[PRETRAIN_FIT].append(participant_id)
    return parts


def outer_folds(
    held_out_ids: t.Iterable[str],
    *,
    n_folds: int,
    seed: int,
    rule: str,
    strata: t.Mapping[str, str] | None = None,
) -> "pd.Series":
    """Each ``pretrain_held_out`` participant's outer fold, by a fold rule (:data:`FOLD_RULES`).

    - ``rule="hash"`` (unbalanced only): ``min(floor(n_folds * u), n_folds - 1)``
      with ``u = hash_unit_interval(participant_id, seed=seed)``. A person's fold depends on their own id
      and the seed alone, so it is stable when the cohort grows; folds may come
      out uneven, or empty on a small cohort.
    - ``rule="dealt"``: within each stratum (everyone one stratum without
      ``strata``), taken in sorted order, people sorted by ``u`` (then id) are
      dealt to folds 0, 1, ..., ``n_folds - 1``, 0, ... by **one counter
      running across the strata**, so the folds differ in size by at most one
      and each holds its share of every stratum within one person (a stratum
      of fewer people than ``n_folds`` reaches as many folds as it has people).
      Where a stratum combines sources (``combine_strata``: ``"status | sex"``),
      the first source's groups are contiguous in the sorted order, so each is
      dealt in one run and held within one person per fold too; a later
      source's groups lie scattered in small clumps, each starting wherever the
      counter stands, so they are balanced only approximately. Not stable
      under growth: one person added to a stratum moves everyone after them in
      it.

    Parameters
    ----------
    held_out_ids : iterable of str
        The ``pretrain_held_out`` participants; de-duplicated and sorted.
    n_folds : int
        *K*, at least 2, and at most the number of ``pretrain_held_out`` participants.
    seed : int
        Seeds the hash.
    rule : str
        ``"dealt"`` or ``"hash"``. Required: it decides who is in which fold.
    strata : mapping, optional
        ``participant_id -> stratum``; every held-out participant must have one.
        Dealt only.

    Returns
    -------
    pandas.Series
        ``Int64``, indexed by ``participant_id`` (sorted), named
        :data:`TASK_FOLD_COLUMN`.

    Raises
    ------
    ValueError
        ``n_folds`` below 2, or above the number of ``pretrain_held_out`` participants;
        an unknown rule; strata under the hash rule; a held-out participant
        without a stratum.
    """
    import pandas as pd

    if isinstance(n_folds, bool) or not isinstance(n_folds, (int, np.integer)) or n_folds < 2:
        raise ValueError(f"n_folds must be a whole number of at least 2, got {n_folds!r}")
    if rule not in FOLD_RULES:
        raise ValueError(f"unknown fold rule {rule!r}; known: {list(FOLD_RULES)}")
    if rule == "hash" and strata is not None:
        raise ValueError("the hash fold rule gives each person the fold of their own hash and balances nothing; "
                         "balance with the dealt rule")
    ids = _unique_sorted(held_out_ids)
    if len(ids) < n_folds:
        raise ValueError(f"{n_folds} parts (outer folds) need at least {n_folds} people held out from pre-training, "
                         f"one in each; {len(ids)} are held out. Draw fewer parts (--n-folds), or hold more people out "
                         "from pre-training")
    u = {participant_id: hash_unit_interval(participant_id, seed=seed) for participant_id in ids}
    if rule == "dealt" and strata is None:
        strata = dict.fromkeys(ids, "")
    if rule == "hash":
        folds = [min(int(np.floor(n_folds * u[i])), n_folds - 1) for i in ids]
    else:
        missing = [i for i in ids if i not in strata]
        if missing:
            raise ValueError(f"{len(missing)} held-out participant(s) have no stratum; every one needs one")
        by_stratum: dict[str, list[str]] = {}
        for participant_id in ids:
            by_stratum.setdefault(str(strata[participant_id]), []).append(participant_id)
        fold_of: dict[str, int] = {}
        counter = 0
        for stratum in sorted(by_stratum):
            for participant_id in sorted(by_stratum[stratum], key=lambda i: (u[i], i)):
                fold_of[participant_id] = counter % n_folds
                counter += 1
        folds = [fold_of[i] for i in ids]
    index = pd.Index(ids, dtype="string", name="participant_id")
    return pd.Series(pd.array(folds, dtype="Int64"), index=index, name=TASK_FOLD_COLUMN)


def draw_folds(
    participant_ids: t.Iterable[str],
    *,
    pretrain_held_out_fraction: float,
    pretrain_select_fraction: float,
    n_folds: int,
    seed: int,
    fold_rule: str,
    strata: t.Mapping[str, str] | None = None,
    excluded: t.Iterable[str] = (),
) -> "pd.DataFrame":
    """A split to freeze: each person's pre-training set, and each held-out participant's outer fold.

    Membership is the ``"hash"`` rule (:data:`STRATEGIES`): ``u =
    hash_unit_interval(participant_id, seed=seed)``; ``u < pretrain_held_out_fraction`` is
    ``pretrain_held_out``, ``u < pretrain_held_out_fraction + pretrain_select_fraction`` is
    ``pretrain_select``, the rest ``pretrain_fit``. The folds are :func:`outer_folds` of
    ``pretrain_held_out`` with ``seed + 1``
    (an independent hash from the one seed a user gives), by ``fold_rule``,
    balanced on ``strata`` when given (dealt only). Dealt folds are not stable
    when the cohort grows (:func:`outer_folds`); a split is drawn once and
    frozen (``split_files.freeze_split``), so redrawing a grown cohort is a new
    split. ``excluded`` people (a balancing column's ``exclude`` policy) are in
    the frame with an empty ``pretrain_set``: in no set, so in no task.

    ``pretrain_held_out_fraction`` may be 1: a cohort with nothing to pre-train puts
    everyone in ``pretrain_held_out``, where the supervised tasks score.

    Parameters
    ----------
    participant_ids : iterable of str
        The cohort; de-duplicated and sorted.
    pretrain_held_out_fraction : float
        In ``(0, 1]``.
    pretrain_select_fraction : float
        In ``[0, 1)``, with ``pretrain_held_out_fraction + pretrain_select_fraction <= 1``.
    n_folds : int
        *K*, the outer folds of ``pretrain_held_out``; at least 2.
    seed : int
    fold_rule : str
        ``"dealt"`` or ``"hash"`` (:data:`FOLD_RULES`). Required: it decides the folds.
    strata : mapping, optional
        ``participant_id -> stratum``, read for ``pretrain_held_out`` participants only.
    excluded : iterable of str
        People left out of every set (written with an empty ``pretrain_set``).

    Returns
    -------
    pandas.DataFrame
        ``participant_id`` (``string``), ``pretrain_set`` (``string``, null for
        the excluded), ``task_fold`` (``Int64``, null outside ``pretrain_held_out``),
        sorted by ``participant_id``.

    Raises
    ------
    ValueError
        A fraction out of range; nobody in ``pretrain_held_out``; fewer of them
        than ``n_folds`` (:func:`outer_folds`); an empty fold
        (the message suggests stratifying or fewer folds).
    """
    frame, parts = _membership(participant_ids, pretrain_held_out_fraction=pretrain_held_out_fraction,
                               pretrain_select_fraction=pretrain_select_fraction, seed=seed, excluded=excluded)
    held_out = parts[PRETRAIN_HELD_OUT]
    folds = outer_folds(held_out, n_folds=n_folds, seed=seed + 1, rule=fold_rule,
                        strata=None if strata is None else {i: strata[i] for i in held_out if i in strata})
    sizes = folds.value_counts().reindex(range(n_folds), fill_value=0)
    empty = [int(k) for k, n in sizes.items() if n == 0]
    if empty:
        raise ValueError(
            f"outer fold(s) {empty} are empty: {len(held_out)} participant(s) held out from pre-training over "
            f"{n_folds} folds. "
            "Deal the folds (--fold-rule dealt: every fold then holds within one person of the others), use "
            "fewer folds, or raise pretrain_held_out_fraction")
    frame[TASK_FOLD_COLUMN] = _on_rows(frame, folds, dtype="Int64")
    return frame


def _membership(
    participant_ids: t.Iterable[str],
    *,
    pretrain_held_out_fraction: float,
    pretrain_select_fraction: float,
    seed: int,
    excluded: t.Iterable[str],
) -> tuple["pd.DataFrame", Assignment]:
    """Each person's pre-training set by the ``"hash"`` rule: the frame (``participant_id``, ``pretrain_set``) and sets.

    The first step of every draw (:func:`draw_folds`, :func:`draw_split`);
    ``excluded`` people are rows with a null ``pretrain_set``.
    """
    import pandas as pd

    for value, name in ((pretrain_held_out_fraction, "pretrain_held_out_fraction"),
                        (pretrain_select_fraction, "pretrain_select_fraction")):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
            raise ValueError(f"{name} must be a number, got {value!r}")
    if not 0.0 < pretrain_held_out_fraction <= 1.0:
        raise ValueError(f"pretrain_held_out_fraction must be in (0, 1], got {pretrain_held_out_fraction!r}")
    if not 0.0 <= pretrain_select_fraction < 1.0:
        raise ValueError(f"pretrain_select_fraction must be in [0, 1), got {pretrain_select_fraction!r}")
    if pretrain_held_out_fraction + pretrain_select_fraction > 1.0:
        raise ValueError("pretrain_held_out_fraction + pretrain_select_fraction must be at most 1, got "
                         f"{pretrain_held_out_fraction + pretrain_select_fraction!r}")
    everyone = _unique_sorted(participant_ids)
    out = set(map(str, excluded))
    ids = [i for i in everyone if i not in out]
    parts = _hash(ids, pretrain_select_fraction=float(pretrain_select_fraction),
                  pretrain_held_out_fraction=float(pretrain_held_out_fraction), seed=seed)
    if not parts[PRETRAIN_HELD_OUT]:
        raise ValueError(f"no participant of {len(ids)} is held out from pre-training at pretrain_held_out_fraction "
                         f"{pretrain_held_out_fraction}: raise it, or add participants")
    split_of = {i: name for name in PRETRAIN_SETS for i in parts[name]}
    frame = pd.DataFrame({
        "participant_id": pd.array(everyone, dtype="string"),
        PRETRAIN_SET_COLUMN: pd.array([split_of.get(i) for i in everyone], dtype="string"),
    })
    return frame, parts


def _on_rows(frame: "pd.DataFrame", values: "pd.Series", *, dtype: str):
    """``values`` (indexed by ``participant_id``) on ``frame``'s rows, null where a row has none."""
    import pandas as pd

    by_id = values.copy()
    by_id.index = by_id.index.astype(str)
    return pd.array(frame["participant_id"].astype(str).map(by_id).tolist(), dtype=dtype)


def _as_fraction(value: t.Any, name: str) -> Fraction:
    """One subset's fraction, exactly: a decimal or ratio as written (``"0.6"``, ``"1/3"``), or a number.

    A float is read through its shortest decimal form (``0.7`` is ``7/10``), so
    fractions that sum to 1 as written sum to exactly 1.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name}: {value!r} is not a fraction")
    try:
        if isinstance(value, Fraction):
            return value
        if isinstance(value, (int, np.integer)):
            return Fraction(int(value))
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                raise ValueError
            return Fraction(repr(float(value)))
        if isinstance(value, str):
            return Fraction(value.strip())
    except (ValueError, ZeroDivisionError):
        pass
    raise ValueError(f"{name}: {value!r} is not a number (a decimal such as 0.6, or a ratio such as 1/3)")


def check_fractions(fractions: t.Mapping[str, t.Any]) -> dict[str, Fraction]:
    """The fractions of ``pretrain_held_out`` the task sets are drawn with, checked: each once, above 0, summing to 1.

    Parameters
    ----------
    fractions : mapping
        ``{subset: fraction}``, each subset by its full name (:data:`TASK_SETS`)
        or its short one (:data:`TASK_SET_SHORT_NAMES`); a fraction a
        :class:`fractions.Fraction`, a number, or text (``"0.6"``, ``"1/3"``).

    Returns
    -------
    dict
        ``{subset: Fraction}`` over :data:`TASK_SETS`, in their order. Exact, so
        the shares of a stratum are computed without rounding error.

    Raises
    ------
    ValueError
        An unknown or repeated subset; one with no fraction; a fraction that is
        not a number, or not above 0 (a subset holding nobody cannot fit,
        choose or score); fractions that do not sum to exactly 1.
    """
    out: dict[str, Fraction] = {}
    for key, value in fractions.items():
        name = TASK_SET_SHORT_NAMES.get(str(key).strip(), str(key).strip())
        if name not in TASK_SETS:
            raise ValueError(f"the fractions name {key!r}; the task sets are fit, select and evaluate "
                             f"({list(TASK_SETS)})")
        if name in out:
            raise ValueError(f"the fractions name {name} twice")
        out[name] = _as_fraction(value, name)
    missing = [name for name in TASK_SETS if name not in out]
    if missing:
        raise ValueError(f"the fractions give {missing} no fraction; each task set needs one: "
                         "fit=<a>,select=<b>,evaluate=<c>")
    not_positive = [name for name in TASK_SETS if out[name] <= 0]
    if not_positive:
        raise ValueError(f"the fractions of {not_positive} are not above 0: each task set needs people")
    total = sum(out.values(), Fraction(0))
    if total != 1:
        raise ValueError(f"the fractions sum to {float(total):g}, not 1: they cut the people held out from "
                         "pre-training into the three task sets")
    return {name: out[name] for name in TASK_SETS}


def parse_fractions(text: str) -> dict[str, Fraction]:
    """Fractions from their written form, ``fit=0.6,select=0.2,evaluate=0.2``, checked by :func:`check_fractions`.

    Each part names a task set (``fit``, ``select``, ``evaluate``, or the full
    ``task_`` names) and its fraction of ``pretrain_held_out``, a decimal or a ratio
    (``fit=1/3``).

    Raises
    ------
    ValueError
        A part that is not ``name=fraction``; what :func:`check_fractions`
        refuses.
    """
    named: list[tuple[str, str]] = []
    for part in (p.strip() for p in str(text).split(",")):
        name, sep, value = part.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"fractions are fit=<a>,select=<b>,evaluate=<c>; cannot read {part!r}")
        named.append((name.strip(), value))
    seen = [TASK_SET_SHORT_NAMES.get(name, name) for name, _ in named]
    twice = sorted({name for name in seen if seen.count(name) > 1})
    if twice:
        raise ValueError(f"the fractions name {twice} twice")
    return check_fractions(dict(named))


def format_fractions(fractions: t.Mapping[str, t.Any]) -> str:
    """The written form of fractions, as :func:`parse_fractions` reads it: ``fit=0.6,select=0.2,evaluate=0.2``.

    A fraction with a finite decimal form is written as one, any other as a
    ratio (``1/3``).
    """
    checked = check_fractions(fractions)
    short = {full: name for name, full in TASK_SET_SHORT_NAMES.items()}

    def written(value: Fraction) -> str:
        denominator = value.denominator
        for factor in (2, 5):
            while denominator % factor == 0:
                denominator //= factor
        return repr(float(value)) if denominator == 1 else f"{value.numerator}/{value.denominator}"

    return ",".join(f"{short[name]}={written(checked[name])}" for name in TASK_SETS)


def fractions_record(fractions: t.Mapping[str, t.Any]) -> dict[str, float]:
    """Fractions as a freeze record holds them: ``{subset: float}`` over :data:`TASK_SETS`, JSON-ready."""
    return {name: float(value) for name, value in check_fractions(fractions).items()}


def draw_subsets(
    held_out_ids: t.Iterable[str],
    *,
    fractions: t.Mapping[str, t.Any],
    seed: int,
    strata: t.Mapping[str, str] | None = None,
) -> "pd.Series":
    """Each held-out participant's task set, drawn from fractions of ``pretrain_held_out`` person by person. **Pure.**

    Within each stratum (everyone one stratum without ``strata``), taken in
    sorted order, the stratum's ``n`` people are counted out by the fractions:
    each subset takes ``floor(n * f)``, and the people left over go one each to
    the subsets this stratum has nobody in yet, then to the subsets furthest
    below their share of the held-out participants counted so far, then in the
    order of :data:`TASK_SETS`. No subset takes more than one of them, so every
    subset holds ``floor(n * f)`` or ``ceil(n * f)`` of every stratum, and of
    ``pretrain_held_out`` as a whole within the same rounding where one stratum is drawn.
    The people of a stratum, sorted by ``u = hash_unit_interval(id,
    seed=seed)`` (then id), fill ``task_fit``, ``task_select`` and
    ``task_evaluate`` in turn. Exact: the fractions are rationals
    (:func:`check_fractions`), so a tie is a tie.

    A stratum may come out with none of its people in a subset (two people, or a
    fraction too small for the stratum); that is the caller's to report (a
    stratum is a balancing device; :func:`draw_split` refuses a *class* that
    misses a subset). A subset holding nobody at all is refused. The subsets do
    not follow outer folds: a split drawn with both has parts dealt for
    cross-validation and subsets cut independently.

    Parameters
    ----------
    held_out_ids : iterable of str
        The ``pretrain_held_out`` participants; de-duplicated and sorted.
    fractions : mapping
        ``{subset: fraction}``, checked by :func:`check_fractions`.
    seed : int
        Seeds the order within each stratum (:func:`draw_split` passes the
        draw's seed + 2).
    strata : mapping, optional
        ``participant_id -> stratum``; every held-out participant must have one.

    Returns
    -------
    pandas.Series
        ``task_set`` per held-out participant (``string``), indexed by
        ``participant_id`` (sorted), named :data:`TASK_SET_COLUMN`.

    Raises
    ------
    ValueError
        Fractions :func:`check_fractions` refuses; no held-out participant; a
        held-out participant without a stratum; a task set holding nobody.
    """
    import pandas as pd

    checked = check_fractions(fractions)
    ids = _unique_sorted(held_out_ids)
    if not ids:
        raise ValueError("nobody is held out from pre-training to draw task sets from")
    if strata is None:
        strata = dict.fromkeys(ids, "")
    missing = [i for i in ids if i not in strata]
    if missing:
        raise ValueError(f"{len(missing)} held-out participant(s) have no stratum; every one needs one")
    u = {participant_id: hash_unit_interval(participant_id, seed=seed) for participant_id in ids}
    by_stratum: dict[str, list[str]] = {}
    for participant_id in ids:
        by_stratum.setdefault(str(strata[participant_id]), []).append(participant_id)

    subset_of: dict[str, str] = {}
    held = dict.fromkeys(TASK_SETS, 0)  # each subset's people over the strata counted so far
    counted = 0
    for stratum in sorted(by_stratum):
        people = sorted(by_stratum[stratum], key=lambda i: (u[i], i))
        n = len(people)
        counted += n
        share = {name: checked[name] * n for name in TASK_SETS}
        take = {name: math.floor(share[name]) for name in TASK_SETS}
        left = n - sum(take.values())
        # Only a subset whose share is not whole may take one more: it then holds its share rounded up.
        open_ = [name for name in TASK_SETS if share[name] != take[name]]
        open_.sort(key=lambda name: (take[name] > 0, -(checked[name] * counted - held[name] - take[name]),
                                     TASK_SETS.index(name)))
        for name in open_[:left]:
            take[name] += 1
        start = 0
        for name in TASK_SETS:
            for participant_id in people[start:start + take[name]]:
                subset_of[participant_id] = name
            start += take[name]
            held[name] += take[name]
    empty = [name for name in TASK_SETS if held[name] == 0]
    if empty:
        raise ValueError(
            f"{len(ids)} participant(s) are held out from pre-training, and the fractions {format_fractions(checked)} "
            f"leave {_names(empty)} with nobody: hold more people out from pre-training, or give the smallest task set "
            "a larger fraction")
    index = pd.Index(ids, dtype="string", name="participant_id")
    return pd.Series(pd.array([subset_of[i] for i in ids], dtype="string"), index=index, name=TASK_SET_COLUMN)


def classes_unreached(
    placed: "pd.Series",
    classes: t.Mapping[str, t.Iterable[str]],
    places: t.Sequence[t.Any],
) -> dict[str, tuple[int, list]]:
    """Each class in ``pretrain_held_out`` that some part or task set holds nobody of: its holders and what it misses.

    A **class** here is a state of the labelling a draw is balanced on, and a
    person holds every state they have a row of; a round scores a class only if
    its part (or subset) holds someone of it. **Pure.**

    Parameters
    ----------
    placed : pandas.Series
        Each held-out participant's part or task set, indexed by
        ``participant_id``.
    classes : mapping
        ``participant_id -> states`` they hold; a person absent from it holds
        none (an unlabelled person). Only the people of ``placed`` count.
    places : sequence
        Every part (``range(K)``) or every subset (:data:`TASK_SETS`).

    Returns
    -------
    dict
        ``{state: (holders, [places missed])}``, sorted by state, for the
        states that miss a place; empty when every state reaches every place.
    """
    where: dict[str, set] = {}
    holders: dict[str, int] = {}
    for participant_id, place in placed.items():
        for state in set(map(str, classes.get(str(participant_id), ()))):
            where.setdefault(state, set()).add(place)
            holders[state] = holders.get(state, 0) + 1
    out: dict[str, tuple[int, list]] = {}
    for state in sorted(where):
        missed = [place for place in places if place not in where[state]]
        if missed:
            out[state] = (holders[state], missed)
    return out


def draw_split(
    participant_ids: t.Iterable[str],
    *,
    pretrain_held_out_fraction: float,
    pretrain_select_fraction: float,
    seed: int,
    n_folds: int | None,
    fold_rule: str | None,
    fractions: t.Mapping[str, t.Any] | None,
    subset_mapping: t.Mapping[str, t.Iterable[int]] | None,
    strata: t.Mapping[str, str] | None = None,
    excluded: t.Iterable[str] = (),
    classes: t.Mapping[str, t.Iterable[str]] | None = None,
) -> "pd.DataFrame":
    """A split to freeze, drawn: membership, then parts, then task sets -- the one interface of a draw.

    The three steps of the module docstring ("Drawing a split to freeze"):
    membership by the ``"hash"`` rule with ``seed``; the parts (``task_fold``)
    when ``n_folds`` is given, :func:`draw_folds`'s, with ``seed + 1``; and task
    sets (``task_set``) either from ``fractions`` (:func:`draw_subsets`,
    with ``seed + 2``, on the same strata as the parts) or from whole parts by
    ``subset_mapping`` (:func:`subsets_from_folds`), or none. At least one of
    ``n_folds`` and ``fractions`` is given
    (*K* has no default); a split drawn from
    fractions alone has no ``task_fold`` column, so it has no parts. Every
    setting that decides who goes where is required, ``None`` where it does
    not apply.

    **A class with enough holders reaches every part and every task set
    drawn from fractions**, or the draw is refused (:func:`missed_classes`):
    ``classes`` gives each person the states of the labelling the draw is
    balanced on, and a state with at least as many holders as places that the
    deal left out of one is named with its holders and what it misses. A state
    with fewer holders, and a stratum, are the caller's to warn about. Without
    ``classes`` nothing is refused here.

    Parameters
    ----------
    participant_ids : iterable of str
        The cohort; de-duplicated and sorted.
    pretrain_held_out_fraction, pretrain_select_fraction : float
        As :func:`draw_folds`.
    seed : int
        The draw's one seed.
    n_folds : int or None
        *K*, the parts of ``pretrain_held_out``, at least 2; ``None`` for no parts.
    fold_rule : str or None
        How the parts are dealt (:data:`FOLD_RULES`); ``None`` exactly when
        ``n_folds`` is.
    fractions : mapping or None
        ``{subset: fraction}`` (:func:`check_fractions`) to draw the task
        sets from, person by person.
    subset_mapping : mapping or None
        ``{subset: [fold, ...]}`` to make the task sets from whole parts
        (:func:`check_subset_mapping`); needs ``n_folds``, and excludes
        ``fractions``.
    strata : mapping, optional
        ``participant_id -> stratum``, read for ``pretrain_held_out`` participants
        only: the parts (dealt only) and the fractions' task sets are balanced on it.
    excluded : iterable of str
        People left out of every set (written with an empty ``pretrain_set``).
    classes : mapping, optional
        ``participant_id -> states`` of the balancing labelling (an unlabelled
        person absent); a state with enough holders must reach every part and
        every subset drawn from fractions.

    Returns
    -------
    pandas.DataFrame
        ``participant_id`` and ``pretrain_set`` (``string``), ``task_fold``
        (``Int64``) when there are parts, ``task_set`` (``string``) when
        there are task sets, each null outside ``pretrain_held_out``; sorted by
        ``participant_id``.

    Raises
    ------
    ValueError
        Neither ``n_folds`` nor ``fractions``; a fold rule without parts, or
        parts without one; a mapping without parts, or with fractions; what
        :func:`draw_folds`, :func:`draw_subsets` or
        :func:`check_subset_mapping` refuses; a class with at least as many
        holders as parts (or subsets) that misses one (every one named).
    """
    if n_folds is None and fractions is None:
        raise ValueError("a draw names its parts (--n-folds K, at least 2), the fractions its task sets are drawn "
                         "from (--fractions fit=a,select=b,evaluate=c), or both: K has no default")
    if (n_folds is None) != (fold_rule is None):
        raise ValueError("a fold rule deals parts: give one exactly when the draw has parts (n_folds)"
                         if n_folds is None else "parts are dealt by a fold rule: give fold_rule with n_folds")
    if subset_mapping is not None and (n_folds is None or fractions is not None):
        raise ValueError("task sets come from fractions or from whole parts, not both; a mapping needs parts")
    held_out_strata = None
    if n_folds is not None:
        frame = draw_folds(participant_ids, pretrain_held_out_fraction=pretrain_held_out_fraction,
                           pretrain_select_fraction=pretrain_select_fraction, n_folds=n_folds, seed=seed,
                           fold_rule=fold_rule, strata=strata, excluded=excluded)
        held_out = frame.loc[in_set(frame, PRETRAIN_HELD_OUT)]
        held_out_ids = held_out["participant_id"].astype(str).tolist()
    else:
        check_fractions(fractions)  # refused before anything is drawn
        frame, parts = _membership(participant_ids, pretrain_held_out_fraction=pretrain_held_out_fraction,
                                   pretrain_select_fraction=pretrain_select_fraction, seed=seed, excluded=excluded)
        held_out_ids = parts[PRETRAIN_HELD_OUT]
    if strata is not None:
        held_out_strata = {i: strata[i] for i in held_out_ids if i in strata}
    if fractions is not None:
        subsets = draw_subsets(held_out_ids, fractions=fractions, seed=seed + 2, strata=held_out_strata)
    elif subset_mapping is not None:
        folds = held_out.set_index(held_out["participant_id"].astype(str))[TASK_FOLD_COLUMN]
        subsets = subsets_from_folds(folds, subset_mapping)
    else:
        subsets = None
    if subsets is not None:
        frame[TASK_SET_COLUMN] = _on_rows(frame, subsets, dtype="string")
    if classes is not None:  # subsets from whole parts reach a class wherever the parts do
        _refuse_missed(frame, classes, n_folds=n_folds, with_subsets=fractions is not None)
    return frame


def missed_classes(
    frame: "pd.DataFrame",
    classes: t.Mapping[str, t.Iterable[str]],
    *,
    n_folds: int | None,
    with_subsets: bool,
) -> list[dict[str, t.Any]]:
    """Each class of a drawn split that misses a part, or a task set, and whether the draw is refused for it.

    The one rule of the module docstring ("every class the deal could place
    everywhere must reach every part and every task set"): a state with at
    least as many held-out holders as places (``n_folds`` parts, or the
    :data:`TASK_SETS`) could have reached every one, so missing one is
    ``refused``; a state with fewer cannot, and is only reported (a task
    taking it as a class is refused when its experiment is planned).
    **Pure.**

    Parameters
    ----------
    frame : pandas.DataFrame
        A drawn split (:func:`draw_split`'s frame).
    classes : mapping
        ``participant_id -> states`` of the balancing labelling.
    n_folds : int or None
        *K*, when the split has parts.
    with_subsets : bool
        Check the task sets too (those drawn from fractions; task sets made
        from whole parts reach a class wherever its parts do).

    Returns
    -------
    list of dict
        ``{"state", "holders", "places": "parts" or "subsets", "of": the
        number of places, "missed": [...], "refused": bool}``, parts first,
        each by state.
    """
    held_out = frame.loc[in_set(frame, PRETRAIN_HELD_OUT)]
    by_id = held_out.set_index(held_out["participant_id"].astype(str))
    checks = []
    if n_folds is not None:
        checks.append(("parts", by_id[TASK_FOLD_COLUMN].astype("int64"), list(range(n_folds))))
    if with_subsets:
        checks.append(("subsets", by_id[TASK_SET_COLUMN].astype(str), list(TASK_SETS)))
    out = []
    for places, placed, every in checks:
        for state, (n, missed) in classes_unreached(placed, classes, every).items():
            out.append({"state": state, "holders": n, "places": places, "of": len(every), "missed": missed,
                        "refused": n >= len(every)})
    return out


def missed_strata(
    frame: "pd.DataFrame",
    strata: t.Mapping[str, str],
    *,
    n_folds: int | None,
    with_subsets: bool,
) -> list[dict[str, t.Any]]:
    """Each stratum of a drawn split that misses a part, or a task set: what a draw warns about, never refuses.

    A stratum (a column's value, a combination of balancing sources) is a
    balancing device, not a class, so missing a place is
    reported, never refused. Under the dealt rule a stratum misses a part
    exactly when it holds fewer held-out participants than ``n_folds``. The
    strata are read as one-state classes, so the rule is
    :func:`classes_unreached`'s. **Pure.**

    Parameters
    ----------
    frame : pandas.DataFrame
        A drawn split (:func:`draw_split`'s frame).
    strata : mapping
        ``participant_id -> stratum``; a null stratum (an excluded person) is
        none.
    n_folds : int or None
        *K*, when the split has parts.
    with_subsets : bool
        Check the task sets too.

    Returns
    -------
    list of dict
        ``{"stratum", "size", "places": "parts" or "subsets", "of",
        "missed": [...]}``, parts first, each by stratum.
    """
    import pandas as pd

    as_classes = {str(pid): [str(stratum)] for pid, stratum in strata.items() if not pd.isna(stratum)}
    return [{"stratum": m["state"], "size": m["holders"], "places": m["places"], "of": m["of"], "missed": m["missed"]}
            for m in missed_classes(frame, as_classes, n_folds=n_folds, with_subsets=with_subsets)]


def _refuse_missed(frame: "pd.DataFrame", classes: t.Mapping[str, t.Iterable[str]], *, n_folds: int | None,
                   with_subsets: bool) -> None:
    """Refuse a drawn split in which a class with enough holders misses a part or a subset (:func:`missed_classes`)."""
    refused = [m for m in missed_classes(frame, classes, n_folds=n_folds, with_subsets=with_subsets) if m["refused"]]
    if refused:
        lines = [f"{m['state']!r} (held by {m['holders']} held-out participant(s)) misses "
                 + (f"part(s) {_names(m['missed'])} (of {m['of']})" if m["places"] == "parts" else _names(m["missed"]))
                 for m in refused]
        remedies = []
        if any(m["places"] == "parts" for m in refused):
            remedies.append("for the parts, draw fewer of them (--n-folds), or balance on the labelling alone, or on "
                            "one whose states are merged")
        if any(m["places"] == "subsets" for m in refused):
            remedies.append("for the task sets, give the smallest task set a larger fraction, or balance on fewer or "
                            "coarser strata (fewer sources, a numeric column's bins, a --missing policy)")
        raise ValueError(
            "a class of the balancing labelling with at least as many held-out participants as parts (or task sets) "
            "must reach every one, so that each round can score it, and the deal left it out: " + "; ".join(lines)
            + ". " + "; ".join(remedies)[0].upper() + "; ".join(remedies)[1:])


def _names(places: t.Iterable[t.Any]) -> str:
    """Parts or subsets as a message names them: ``0, 3 and 4``, ``task_select``."""
    names = [str(place) for place in places]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def parse_balance_column(text: str) -> tuple[str, str | None]:
    """``--stratify-column`` as written: ``sex``, ``year_of_birth:q3`` or ``year_of_birth:1960,1975,1990``.

    Returns the column and its bins as written (``None`` for none). The bins are
    checked by :func:`column_strata`, which knows the column's kind.
    """
    column, _, bins = str(text).partition(":")
    column = column.strip()
    if not column:
        raise ValueError(f"--stratify-column {text!r} names no column")
    return column, (bins.strip() or None) if _ else None


def _bin_edges(values: "pd.Series", bins: str) -> tuple[list[float], str]:
    """The cut points of ``bins`` over ``values`` (the people split), and how they were made."""
    if bins.lower().startswith("q"):
        try:
            k = int(bins[1:])
        except ValueError:
            raise ValueError(f"bins {bins!r}: quantile bins are q<k>, e.g. q3 (tertiles)") from None
        if k < 2:
            raise ValueError(f"bins {bins!r}: at least two quantile bins")
        present = values.dropna().astype("float64").to_numpy()
        if not len(present):
            raise ValueError("quantile bins need values; the column holds none for the people split")
        edges = sorted(set(float(e) for e in np.quantile(present, [i / k for i in range(1, k)])))
        return edges, f"q{k}"
    try:
        edges = [float(part) for part in bins.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"bins {bins!r}: q<k>, or cut points such as 1960,1975,1990") from None
    if not edges or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"bins {bins!r}: cut points must be increasing numbers")
    return edges, "edges"


def format_edges(edges: t.Sequence[float]) -> list[str]:
    """Cut points as text, as ``:g`` writes them (six significant digits) unless that writes two alike.

    The fewest significant digits from six up to seventeen that keep every
    edge distinct, so two bins never share a label (and so a stratum):
    ``1234501`` and ``1234502`` are not both ``1.2345e+06``. The one
    definition of how a bin's edges read, in its stratum and in the printout.
    """
    for digits in range(6, 18):
        texts = [f"{float(edge):.{digits}g}" for edge in edges]
        if len(set(texts)) == len(texts):
            return texts
    return [repr(float(edge)) for edge in edges]


def _bin_label(value: float, edges: list[float]) -> str:
    """The bin of ``value``: ``<a``, ``a to <b``, ``>=z`` (each cut point opens the bin above it)."""
    text = format_edges(edges)
    if value < edges[0]:
        return f"<{text[0]}"
    for i, (low, high) in enumerate(zip(edges, edges[1:])):
        if low <= value < high:
            return f"{text[i]} to <{text[i + 1]}"
    return f">={text[-1]}"


def column_strata(
    values: "pd.Series",
    *,
    column: str,
    kind: str,
    bins: str | None,
    missing: str,
) -> tuple["pd.Series", dict]:
    """Each person's stratum on one per-person participants column. **Pure.**

    A categorical or boolean column is a stratum per value; a numeric one
    needs bins -- quantiles over the people split (``q3``) or cut points
    (``1960,1975,1990``) -- and a column of another kind, or bins on a column
    that is not numeric, is refused. **A text column** (no ``Levels``, no
    ``Units``: ``tables/participants.column_kind``) **is refused**, asking for
    its categories under ``Levels``: free text would give one stratum per
    distinct answer, and the balance printout would write each answer out
    (``Levels`` is what turns a column into categories). A
    missing value follows ``missing``:
    ``refuse`` (counted), ``stratum`` (:data:`MISSING_STRATUM`), or ``exclude``
    (the person's stratum is null: they leave the split).

    Parameters
    ----------
    values : pandas.Series
        One value per person, indexed by ``participant_id``: a per-person
        column (``tables/participants.participant_column(per_person=True)``),
        over the people being split.
    column : str
        Its name, for the record and the messages.
    kind : str
        Its kind (``tables/participants.COLUMN_KINDS``).
    bins : str or None
        As :func:`parse_balance_column` returns them.
    missing : str
        One of :data:`MISSING_POLICIES`.

    Returns
    -------
    (pandas.Series, dict)
        The stratum per person (``string``, null for an excluded person), and
        the record of the source: ``column``, ``kind``, ``bins`` (``None``, or
        ``{"rule": "q<k>" or "edges", "edges": [...]}``), ``missing``,
        ``n_missing``, ``n_excluded``, and ``fingerprint`` (a hash of the
        values, so the record says which column it balanced on).
    """
    import pandas as pd


    if missing not in MISSING_POLICIES:
        raise ValueError(f"missing policy {missing!r} for {column!r}; known: {list(MISSING_POLICIES)}")
    values = values.copy()
    values.index = pd.Index(values.index.astype(str), name="participant_id")
    absent = values.isna().to_numpy(dtype=bool)
    numeric = kind == "numeric"
    if bins is not None and not numeric:
        raise ValueError(f"column {column!r} is read as {kind}, and bins are for a numeric column")
    if numeric and bins is None:
        raise ValueError(f"column {column!r} is numeric: give it bins, quantiles over the people split "
                         f"({column}:q3) or cut points ({column}:<a>,<b>,...), so its strata are recorded")
    if kind == "text":
        raise ValueError(
            f"column {column!r} is read as text (its participants.json entry gives it no Levels and no Units), and "
            "a split balances on categories: list the values it holds under Levels in participants.json, each "
            "mapped to what it means; a number is balanced in bins once Units or a numeric Format says it is one")
    if kind not in ("categorical", "boolean", "numeric"):
        raise ValueError(f"column {column!r} is read as {kind}; a split balances on categories or binned numbers")
    if absent.any() and missing == "refuse":
        raise ValueError(
            f"column {column!r} has no value for {int(absent.sum()):,} "
            f"participant(s): say what a missing value does (--missing {column}=stratum makes it a stratum of its "
            f"own; {column}=exclude leaves those people out of the split)")
    record: dict[str, t.Any] = {"column": column, "kind": kind, "bins": None, "missing": missing,
                                "n_missing": int(absent.sum()), "n_excluded": 0}
    if numeric:
        edges, rule = _bin_edges(values.astype("float64"), bins)
        record["bins"] = {"rule": rule, "edges": edges}
        labels = [None if pd.isna(v) else _bin_label(float(v), edges) for v in values.astype("float64")]
    else:
        labels = [None if pd.isna(v) else str(v) for v in values]
    strata = pd.Series(labels, index=values.index, dtype="string")
    if missing == "stratum":
        strata = strata.fillna(MISSING_STRATUM)
    else:
        record["n_excluded"] = int(strata.isna().sum())
    text = pd.DataFrame({"participant_id": values.index.astype(str).to_numpy(),
                         "value": values.astype("string").fillna("").to_numpy()})
    payload = text.sort_values("participant_id").to_csv(index=False, lineterminator="\n").encode("utf-8")
    record["fingerprint"] = "sha256:" + hashlib.sha256(payload).hexdigest()[:16]
    return strata, record


def combine_strata(sources: t.Sequence["pd.Series"]) -> "pd.Series":
    """One stratum per person from several sources: their values joined by :data:`STRATA_JOIN`. **Pure.**

    Each source is a ``string`` series indexed by ``participant_id`` (null for a
    person a source excludes); a person null in any source is null here.
    """
    import pandas as pd

    if not sources:
        raise ValueError("no source to combine")
    frame = pd.concat([source.rename(i) for i, source in enumerate(sources)], axis=1)
    joined = frame.astype("string").agg(lambda row: STRATA_JOIN.join(row) if row.notna().all() else pd.NA, axis=1)
    return joined.astype("string")


def _permutation(ids: list[str], *, pretrain_select_fraction: float, pretrain_held_out_fraction: float,
                 seed: int) -> Assignment:
    shuffled = np.random.default_rng(seed).permutation(ids)
    n = len(shuffled)
    n_val = int(round(n * pretrain_select_fraction))
    n_test = int(round(n * pretrain_held_out_fraction))
    return {
        PRETRAIN_FIT: sorted(shuffled[n_val + n_test :].tolist()),
        PRETRAIN_SELECT: sorted(shuffled[:n_val].tolist()),
        PRETRAIN_HELD_OUT: sorted(shuffled[n_val : n_val + n_test].tolist()),
    }


#: name -> ``f(sorted unique ids, *, pretrain_select_fraction, pretrain_held_out_fraction, seed) -> Assignment``.
STRATEGIES: dict[str, t.Callable[..., Assignment]] = {
    "hash": _hash,
    "permutation": _permutation,
}

#: Every strategy a run may name: the drawing ones, then :data:`FROZEN_STRATEGY`.
STRATEGY_NAMES: tuple[str, ...] = (*sorted(STRATEGIES), FROZEN_STRATEGY)


def assign(
    participant_ids: t.Iterable[str],
    *,
    pretrain_select_fraction: float,
    pretrain_held_out_fraction: float,
    seed: int,
    strategy: str = DEFAULT_STRATEGY,
) -> Assignment:
    """Partition participants into the three pre-training sets (:data:`PRETRAIN_SETS`), seeded and disjoint.

    Parameters
    ----------
    participant_ids : iterable of str
        The cohort. De-duplicated and sorted internally.
    pretrain_select_fraction, pretrain_held_out_fraction : float
        Fractions of *participants*, each in ``[0, 1)``, summing below 1.
    seed : int
        Seeds the strategy.
    strategy : str
        A key of :data:`STRATEGIES`.

    Returns
    -------
    dict
        ``{"pretrain_fit": [...], "pretrain_select": [...], "pretrain_held_out": [...]}``, each sorted,
        disjoint, together covering every input id exactly once.
    """
    if strategy == FROZEN_STRATEGY:
        raise ValueError(
            "a frozen split is read, not drawn: riseup.preprocessing.outcomes.split_files.read_frozen_split, "
            "or riseup.models.data.reader.resolve_split for a ReaderConfig"
        )
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown split strategy {strategy!r}; known: {list(STRATEGY_NAMES)}")
    select, held_out = pretrain_select_fraction, pretrain_held_out_fraction
    if not 0.0 <= select < 1.0 or not 0.0 <= held_out < 1.0:
        raise ValueError(
            f"pretrain_select_fraction and pretrain_held_out_fraction must each be in [0, 1), got {select!r} and "
            f"{held_out!r}"
        )
    if select + held_out >= 1.0:
        raise ValueError(
            "pretrain_select_fraction + pretrain_held_out_fraction must leave a pre-training set (pretrain_fit), got "
            f"{select + held_out!r}"
        )
    return STRATEGIES[strategy](
        _unique_sorted(participant_ids), pretrain_select_fraction=select, pretrain_held_out_fraction=held_out, seed=seed
    )


def split_id(*, strategy: str, seed: int, pretrain_select_fraction: float, pretrain_held_out_fraction: float) -> str:
    """A content hash of the split **rule**, for the run spec.

    🛑 Of the rule, not of the realised assignment. Under the ``hash`` strategy
    the rule determines every participant's split for all time, so a cohort
    that gains participants keeps its ``split_id`` and two runs sharing it
    really did split the same way; hashing the membership would change the id
    whenever the cohort grew, and runs that are in fact comparable would be
    refused as incomparable. The membership is hashed too (:func:`assignment_hash`),
    into the manifest rather than the id, so a strategy without that property
    (``permutation``) is still told apart after the fact.

    Deliberately **not** part of :func:`describe`: that dict is what the
    normalisation record compares on every load (``normalise.NORM_KEYS``), and
    a key added to it would refuse every record fitted before the key existed.

    Returns
    -------
    str
        16 hex characters.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown split strategy {strategy!r}; known: {sorted(STRATEGIES)}")
    payload = json.dumps(
        {
            "strategy": strategy,
            "seed": int(seed),
            "pretrain_select_fraction": float(pretrain_select_fraction),
            "pretrain_held_out_fraction": float(pretrain_held_out_fraction),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def assignment_hash(parts: Assignment) -> str:
    """A content hash of who went where -- what makes two runs' splits comparable."""
    digest = hashlib.sha256()
    for name in PRETRAIN_SETS:
        for participant_id in sorted(parts.get(name, [])):
            digest.update(f"{name}\t{participant_id}\n".encode())
    return digest.hexdigest()[:16]


def describe(
    parts: Assignment, *, pretrain_select_fraction: float, pretrain_held_out_fraction: float, seed: int, strategy: str
) -> dict[str, t.Any]:
    """The split as a manifest records it: how it was drawn, and a hash of the result.

    Carries counts and a hash, never ids -- it is written beside aggregates.
    """
    return {
        "strategy": strategy,
        "seed": int(seed),
        "pretrain_select_fraction": float(pretrain_select_fraction),
        "pretrain_held_out_fraction": float(pretrain_held_out_fraction),
        "n": {name: len(parts.get(name, [])) for name in PRETRAIN_SETS},
        "assignment_hash": assignment_hash(parts),
    }


def parts_from_frame(frame: "pd.DataFrame") -> Assignment:
    """``{set: [participant_id]}`` of a split file: who is in which set, and nothing else.

    A row whose ``pretrain_set`` is null (an excluded participant) is in no set. The
    other columns (status, reasons, folds, availability) do not enter it, so
    :func:`assignment_hash` of the result is the split's identity.

    Parameters
    ----------
    frame : pandas.DataFrame
        With ``participant_id`` and ``pretrain_set``.
    """
    ids = frame["participant_id"].astype(str)
    return {name: sorted(ids[in_set(frame, name)]) for name in PRETRAIN_SETS}


def folds_from_frame(frame: "pd.DataFrame") -> dict[int, list[str]]:
    """``{fold: [participant_id]}`` of a split file's outer folds: who is in which fold, and nothing else.

    Only rows with a :data:`TASK_FOLD_COLUMN` value enter it. ``split_files.py``
    checks that those are exactly the ``pretrain_held_out`` rows, with folds numbered from 0
    and none empty; this function assumes a checked frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        With ``participant_id`` and :data:`TASK_FOLD_COLUMN`.
    """
    has_fold = frame[TASK_FOLD_COLUMN].notna().to_numpy(dtype=bool)
    ids = frame["participant_id"].astype(str)[has_fold]
    folds = frame[TASK_FOLD_COLUMN][has_fold].astype("int64")
    return {int(fold): sorted(ids[folds == fold]) for fold in sorted(folds.unique())}


def subsets_from_frame(frame: "pd.DataFrame") -> dict[str, list[str]]:
    """``{subset: [participant_id]}`` of a split file's task sets: who plays which part, and nothing else.

    Only rows with a :data:`TASK_SET_COLUMN` value enter it. ``split_files.py``
    checks that those are exactly the ``pretrain_held_out`` rows, every value among
    :data:`TASK_SETS` and no task set empty; this function assumes a checked frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        With ``participant_id`` and :data:`TASK_SET_COLUMN`.
    """
    has_subset = frame[TASK_SET_COLUMN].notna().to_numpy(dtype=bool)
    ids = frame["participant_id"].astype(str)[has_subset]
    subsets = frame[TASK_SET_COLUMN][has_subset].astype(str)
    return {name: sorted(ids[subsets == name]) for name in TASK_SETS if (subsets == name).any()}


def default_subset_mapping(n_folds: int) -> dict[str, list[int]]:
    """The default way to make task sets from *K* outer folds: fold 0 evaluates, fold 1 selects, the rest fit.

    With five folds, 3/1/1: 60 % of ``pretrain_held_out`` fits, 20 % selects, 20 % evaluates.
    A default is allowed here
    because the mapping it sets is written into the freeze record and printed.

    Raises
    ------
    ValueError
        Fewer than three folds: each task set needs one.
    """
    if n_folds < 3:
        raise ValueError(f"task sets made from folds need at least 3 outer folds, one per set; the split has "
                         f"{n_folds}")
    return {"task_fit": list(range(2, n_folds)), "task_select": [1], "task_evaluate": [0]}


def parse_subset_mapping(text: str, n_folds: int) -> dict[str, list[int]]:
    """A subset mapping from its written form, checked against *K* outer folds.

    ``"fit=2-4,select=1,evaluate=0"``: each part names a task set (``fit``,
    ``select``, ``evaluate``, or the full ``task_`` names) and the folds it
    takes, as single folds and ranges joined by ``+`` (``fit=0+3-4``).

    Returns
    -------
    dict
        ``{subset: [fold, ...]}`` over :data:`TASK_SETS`, folds sorted.

    Raises
    ------
    ValueError
        A part that is not ``name=folds``; an unknown or repeated task set; a
        fold outside ``0 .. K-1``; a fold named twice or not at all; a task set
        with no fold.
    """
    mapping: dict[str, list[int]] = {}
    for part in (p.strip() for p in str(text).split(",")):
        name, sep, folds = part.partition("=")
        name = TASK_SET_SHORT_NAMES.get(name.strip(), name.strip())
        if not sep or name not in TASK_SETS:
            raise ValueError(f"a mapping of the task sets to folds is fit=<folds>,select=<folds>,evaluate=<folds>; "
                             f"cannot read {part!r}")
        if name in mapping:
            raise ValueError(f"the mapping names the task set {name} twice")
        taken: list[int] = []
        for piece in (q.strip() for q in folds.split("+")):
            low, dash, high = piece.partition("-")
            try:
                start, stop = int(low), int(high if dash else low)
            except ValueError:
                raise ValueError(f"{name}: {piece!r} is not a fold or a range of folds (a-b)") from None
            if start > stop:
                raise ValueError(f"{name}: the range {piece!r} runs backwards")
            taken += list(range(start, stop + 1))
        mapping[name] = sorted(taken)
    return check_subset_mapping(mapping, n_folds)


def check_subset_mapping(mapping: t.Mapping[str, t.Iterable[int]], n_folds: int) -> dict[str, list[int]]:
    """``mapping`` checked against *K* outer folds: every task set once, every fold in exactly one task set.

    Raises
    ------
    ValueError
        As :func:`parse_subset_mapping`.
    """
    out = {name: sorted(int(f) for f in mapping.get(name, [])) for name in TASK_SETS}
    unknown = sorted(set(mapping) - set(TASK_SETS))
    if unknown:
        raise ValueError(f"the mapping names {unknown}; the task sets are {list(TASK_SETS)}")
    empty = [name for name, folds in out.items() if not folds]
    if empty:
        raise ValueError(f"the mapping gives {empty} no fold; each task set needs at least one")
    every = [f for folds in out.values() for f in folds]
    outside = sorted({f for f in every if not 0 <= f < n_folds})
    if outside:
        raise ValueError(f"the mapping names fold(s) {outside}; the split's folds are 0..{n_folds - 1}")
    twice = sorted({f for f in every if every.count(f) > 1})
    if twice:
        raise ValueError(f"the mapping names fold(s) {twice} more than once; each fold goes to one task set")
    missing = sorted(set(range(n_folds)) - set(every))
    if missing:
        raise ValueError(f"the mapping leaves fold(s) {missing} out; every fold goes to one task set")
    return out


def format_subset_mapping(mapping: t.Mapping[str, t.Iterable[int]]) -> str:
    """The written form of a mapping, as :func:`parse_subset_mapping` reads it: ``fit=2-4,select=1,evaluate=0``."""
    short = {full: short for short, full in TASK_SET_SHORT_NAMES.items()}
    parts = []
    for name in TASK_SETS:
        folds = sorted(int(f) for f in mapping[name])
        runs, start = [], folds[0]
        for previous, fold in zip(folds, folds[1:] + [None]):
            if fold is None or fold != previous + 1:  # a run of consecutive folds ends at `previous`
                runs.append(str(start) if start == previous else f"{start}-{previous}")
                start = fold
        parts.append(f"{short[name]}={'+'.join(runs)}")
    return ",".join(parts)


def subsets_from_folds(task_folds: "pd.Series", mapping: t.Mapping[str, t.Iterable[int]]) -> "pd.Series":
    """Each held-out participant's task set, from their outer fold: whole folds only.

    A matched set lies inside one fold, so it lands inside one subset; folds
    dealt balanced on a labelling give subsets balanced too; and the holdout is
    then one round of the cross-validation over the same folds.
    The one derivation, which
    ``riseup.run.split --add-subsets`` uses and new draws will reuse.

    Parameters
    ----------
    task_folds : pandas.Series
        ``task_fold`` per held-out participant, indexed by ``participant_id``
        (``FrozenSplit.task_folds``).
    mapping : mapping
        ``{subset: [fold, ...]}``, checked by :func:`check_subset_mapping`.

    Returns
    -------
    pandas.Series
        ``task_set`` per held-out participant, a string, same index.
    """
    import pandas as pd

    n_folds = int(task_folds.max()) + 1 if len(task_folds) else 0
    checked = check_subset_mapping(mapping, n_folds)
    part_of = {fold: name for name, folds in checked.items() for fold in folds}
    return pd.Series(task_folds.astype("int64").map(part_of).to_numpy(), index=task_folds.index,
                     name=TASK_SET_COLUMN, dtype="string")


def subset_assignment_hash(subsets: t.Mapping[str, t.Iterable[str]]) -> str:
    """A content hash of who is in which task set: the task sets' own fingerprint.

    The fourth fingerprint of a frozen split, kept apart from
    :func:`assignment_hash` and :func:`fold_assignment_hash` for the folds'
    reason (module docstring): adding task sets to a frozen split moves neither
    its identity nor its folds'.

    Parameters
    ----------
    subsets : mapping
        ``{subset: [participant_id]}``, as :func:`subsets_from_frame` returns.

    Returns
    -------
    str
        16 hex characters.
    """
    digest = hashlib.sha256()
    for name in sorted(subsets):
        for participant_id in sorted(map(str, subsets[name])):
            digest.update(f"subset {name}\t{participant_id}\n".encode())
    return digest.hexdigest()[:16]


def fold_assignment_hash(folds: t.Mapping[int, t.Iterable[str]]) -> str:
    """A content hash of who is in which outer fold: what makes two downstream runs' folds the same.

    The fold's counterpart of :func:`assignment_hash`, and deliberately a
    second fingerprint rather than a wider first one (module docstring).

    Parameters
    ----------
    folds : mapping
        ``{fold: [participant_id]}``, as :func:`folds_from_frame` returns.

    Returns
    -------
    str
        16 hex characters.
    """
    digest = hashlib.sha256()
    for fold in sorted(int(f) for f in folds):
        for participant_id in sorted(map(str, folds[fold])):
            digest.update(f"fold {fold}\t{participant_id}\n".encode())
    return digest.hexdigest()[:16]


def matched_sets_hash(frame: "pd.DataFrame") -> str:
    """A content hash of matched sets: every member's :data:`MATCHED_SET_COLUMNS`, in set and rank order.

    The third fingerprint of a frozen split (module docstring). Dates enter as
    ``YYYY-MM-DD``, so the hash does not depend on how a file stored them.
    :data:`MATCH_RULE_COLUMN`, where the frame has it, enters as a tenth field; a
    frame without it hashes as every file did before the column existed.

    Returns
    -------
    str
        16 hex characters.
    """
    import pandas as pd

    columns = [*MATCHED_SET_COLUMNS, *([MATCH_RULE_COLUMN] if MATCH_RULE_COLUMN in frame.columns else [])]
    f = frame[columns].sort_values(["set_id", "rank"], kind="stable")
    text = {c: f[c].astype(str) for c in columns}
    for c in ("window_start", "window_end"):
        text[c] = pd.to_datetime(f[c]).dt.strftime("%Y-%m-%d")
    for c in ("set_id", "rank", *columns[len(MATCHED_SET_COLUMNS):]):
        text[c] = f[c].astype("int64").astype(str)
    lines = text[columns[0]]
    for c in columns[1:]:
        lines = lines + "\t" + text[c]
    digest = hashlib.sha256()
    for line in lines:
        digest.update(f"{line}\n".encode())
    return digest.hexdigest()[:16]


def _minimums(minimums: t.Iterable[t.Sequence]) -> list[list]:
    return [[str(column), float(value)] for column, value in sorted(minimums)]


def frozen_split_id(*, name: str, assignment_hash: str, minimums: t.Iterable[t.Sequence] = ()) -> str:
    """The run spec's ``split_id`` for a frozen split: its name, its frozen membership and any filter.

    The membership rather than a rule, because the membership is what was
    frozen. ``minimums`` (``[(column, value), ...]``) are in it because they
    decide who is read, though they move nobody between sets.

    Returns
    -------
    str
        16 hex characters.
    """
    payload = json.dumps(
        {"strategy": FROZEN_STRATEGY, "name": name, "assignment_hash": assignment_hash,
         "minimums": _minimums(minimums)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def describe_frozen(
    parts: Assignment, *, name: str, frozen_assignment_hash: str, minimums: t.Iterable[t.Sequence] = ()
) -> dict[str, t.Any]:
    """A frozen split as a manifest records it: which split, its frozen hash, and what this run read.

    ``parts`` is the membership a run reads (the store's participants, after
    ``minimums``), so ``n`` and ``assignment_hash`` describe it, beside the
    frozen file's own hash. Counts and hashes, never ids.
    """
    return {
        "strategy": FROZEN_STRATEGY,
        "name": name,
        "frozen_assignment_hash": frozen_assignment_hash,
        "minimums": _minimums(minimums),
        "n": {split: len(parts.get(split, [])) for split in PRETRAIN_SETS},
        "assignment_hash": assignment_hash(parts),
    }


__all__ = [
    "Assignment",
    "DEFAULT_MISSING_POLICY",
    "DEFAULT_STRATEGY",
    "FOLD_RULES",
    "FROZEN_STRATEGY",
    "DECLARABLE_TASK_SETS",
    "MATCHED_SET_COLUMNS",
    "MATCHED_SET_ROLES",
    "MATCH_RULES",
    "MATCH_RULE_COLUMN",
    "MISSING_POLICIES",
    "MISSING_STRATUM",
    "OLD_SPLIT_NAMES",
    "PRETRAIN_FIT",
    "PRETRAIN_HELD_OUT",
    "PRETRAIN_SELECT",
    "PRETRAIN_SETS",
    "PRETRAIN_SET_COLUMN",
    "STRATA_JOIN",
    "STRATEGIES",
    "STRATEGY_NAMES",
    "TASK_EVALUATE",
    "TASK_FIT",
    "TASK_FOLD_COLUMN",
    "TASK_SELECT",
    "TASK_SETS",
    "TASK_SET_COLUMN",
    "TASK_SET_SHORT_NAMES",
    "TWO_TASK_SETS",
    "TWO_TASK_SET_FOLDS",
    "assign",
    "assignment_hash",
    "check_fractions",
    "check_subset_mapping",
    "check_task_set_declaration",
    "classes_unreached",
    "column_strata",
    "format_edges",
    "combine_strata",
    "default_subset_mapping",
    "describe",
    "describe_frozen",
    "draw_folds",
    "draw_split",
    "draw_subsets",
    "fold_assignment_hash",
    "folds_from_frame",
    "format_fractions",
    "format_subset_mapping",
    "fractions_record",
    "frozen_split_id",
    "hash_unit_interval",
    "in_set",
    "matched_sets_hash",
    "missed_classes",
    "missed_strata",
    "outer_folds",
    "parse_balance_column",
    "parse_fractions",
    "parse_subset_mapping",
    "parts_from_frame",
    "split_id",
    "subset_assignment_hash",
    "subsets_from_folds",
    "subsets_from_frame",
]
