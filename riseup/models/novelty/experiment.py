"""A novelty experiment's plan and run: one stream round per scorer setting, chosen on the selection data.

``models.experiment.plan_experiment`` and ``run_experiment`` hand a state task's experiment here. What
differs from a supervised one:

- **The rounds.** Each rung's ``search`` is a grid over its scorer settings (the window and the gate); each
  trial is **one stream round**, role ``stream``, scoring every ``pretrain_held_out`` person of the split on their
  own past (``models.novelty.rounds``). Nothing is fitted across people, so nothing is refitted, and the
  refusal of a person both fitted and scored in one round (``experiment._check_round_people``) is lifted
  for this role alone, which the record says (:data:`PEOPLE_STATEMENT`).
- **The round's identity** is the third form of ``fit.task_content`` (the task spec, the split, each
  events labelling's version); the learner holds the rung's domains, its feature list
  (:func:`rung_features`: the first list and the extra features its domains name) and the
  experiment's ``day`` block (:func:`stream_inputs`); the setting holds the scorer setting and the
  experiment's ``direction`` narrowed to the rung's features (:func:`rung_direction`).
- **The choice** reads each round's stored scores through the scorer ``riseup.experiments`` lends for its rung
  (``NoveltyScoring``, one an alarm grid: ``config()``, ``entry(run_id)``, ``decision_rule(entry)``): the rung's
  alarm grid calibrated on the selection data, the round's score in one number, written to its
  ``metrics.json`` under a scoring configuration that hashes that grid. The **selection data**
  are ``task_fit`` and ``task_select`` when every rung fits nothing across people, else ``task_select``
  (:func:`selection_subsets`).
- **The kept detector**: the chosen round keeps a weightless model (``model/spec.json``, format
  ``none``) and a ``kept.json`` whose decision rule is the alarm policy at its calibrated threshold.

Nothing here reads a label: the scores read the knowledge dates, the lent scorer the selection data's
units.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import time
import typing as t
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import fit as fit_verb
from riseup.models import registry, schema
from riseup.models import search as search_mod
from riseup.models.data import domain as domain_mod
from riseup.models.io import runs
from riseup.models.novelty import common_mode as common_mode_mod
from riseup.models.novelty import contrast as contrast_mod
from riseup.models.novelty import models as stream_models
from riseup.models.novelty import peers as peers_mod
from riseup.models.novelty import population_reference as reference_mod
from riseup.models.novelty import recent_change as recent_mod
from riseup.models.novelty import rounds as stream_rounds
from riseup.models.novelty import scorer as scorer_mod
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import budget, canonical
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "ACROSS_DETECTORS",
    "DETECTOR_KINDS",
    "DETECTOR_RULE",
    "Detector",
    "INPUT_SOURCE",
    "NoveltyPlan",
    "PEOPLE_STATEMENT",
    "ROLE",
    "STREAM_LEVEL",
    "check_roles",
    "check_single_split",
    "counts",
    "detectors",
    "estimate",
    "plan",
    "reads_term",
    "run",
    "rung_direction",
    "rung_features",
    "selection_subsets",
    "stream_inputs",
]

#: A stream round's role (``models.schema.ROUND_ROLES``): the run store's (``runs.STREAM_ROLE``).
ROLE: str = runs.STREAM_ROLE
#: The outer label every stream round is written under (``o0``): one round per setting, over one split.
OUTER: int = 0
#: The input level a stream rung's learner hashes (``RunSpec.level``).
STREAM_LEVEL: str = "stream"
#: The source a stream rung's learner inputs name.
INPUT_SOURCE: str = "stream"
#: What the record says of every stream round's people.
PEOPLE_STATEMENT: str = ("each stream round scores every pretrain_held_out person of the split on their own past, so a "
                         "person is scored by the round that learns from them; nothing is fitted across people, and "
                         "the refusal of a person both fitted and scored in one round is lifted for this role alone")

_PID = pre_schema.PARTICIPANT_ID_COLUMN
_SUBSET = task_units.TASK_SET_COLUMN
_FIT, _SELECT, _EVALUATE = (split_rules.TASK_SET_SHORT_NAMES[role] for role in ("fit", "select", "evaluate"))


@dataclasses.dataclass(frozen=True)
class NoveltyPlan:
    """What a novelty experiment's plan holds beside the supervised plan's fields (module docstring).

    Attributes
    ----------
    people : tuple of str
        The split's ``pretrain_held_out`` people: whom every stream round scores.
    selection_subsets : tuple of str
        The selection data's task sets.
    quiet_period : int
        *R*, the quiet period: the experiment's ``quiet_period_days`` (``models.experiment.QUIET_PERIOD_FIELD``), part
        of the detector and never the task labelling's hot window, so it stays at its length under every labelling
        the detector is read on.
    per_round : dict
        Table -> the bytes one stream round reads (``rounds.price``).
    n_rounds : int
        The stream rounds the experiment runs: every rung's trials.
    counts : pandas.DataFrame
        :func:`counts`: per task set, its people, scored starts and controls' cold person-years.
    workers : int or None
        ``--workers`` (``ExperimentOptions.workers``): the processes the stream rounds score in and the record step
        records the rungs in; ``None`` is ``rounds.default_workers`` (the cores this machine lets a run use, no more
        than its memory holds at ``rounds.PROCESS_BYTES`` each). A property of the machine, in no identity.
    record_workers : int or None
        ``--record-workers`` (``ExperimentOptions.record_workers``): the processes the record step records the rungs
        in, which bounds its memory (``experiments.novelty.record_processes``); ``None`` takes the record step's
        default. In no identity.
    unseal_evaluate : bool
        ``--unseal-evaluate`` (``ExperimentOptions.unseal_evaluate``): the record reads ``task_evaluate``, sealed
        otherwise (``experiments.novelty.evaluate_seal``). In no identity.
    choose_after_unseal : bool
        ``--choose-after-unseal`` (``ExperimentOptions.choose_after_unseal``): a new choice may be made on a split on
        which an experiment's ``task_evaluate`` is unsealed, refused otherwise (``experiments.novelty.check_choice``).
        In no identity.
    roles : dict or None
        :func:`check_roles`' finding: the split column naming the task's controls, checked against the matched sets'
        controls; ``None`` where there was nothing to compare. Recorded as the record's ``novelty.controls``.
    common_mode : dict or None
        The common-mode term's identity (``models.novelty.common_mode.identity``: ``{"id": "cm-<h16>", <the
        settings>}``), fitted once, in the learner inputs of every rung that reads it (:func:`reads_term`);
        ``None`` for an experiment without the field.
    common_mode_read : dict or None
        What fitting the term reads, when the root does not hold it yet (``common_mode.plan_read``'s shards and
        people counts, and the bytes); ``None`` when it is held or the experiment has none.
    population_reference : dict or None
        Each population comparator rung's table identity (``population_reference.identity``: ``{"id": "pr-<h16>",
        <the settings>, "people_fingerprint": ...}``), by rung name, in that rung's learner inputs; ``None`` for an
        experiment without a comparator rung.
    population_reference_read : dict or None
        By comparator rung, what fitting its table reads when the root does not hold it yet (the peer plan's shards
        and people, and the bytes), or ``None`` when it is held.
    contrast : dict or None
        By directional contrast rung, each window setting's target identity (``contrast.identity``:
        ``{"id": "ct-<h16>", ...}``), keyed by ``contrast.window_key``; ``None`` for an experiment without such a rung.
        A rung whose search is not a grid holds ``{}``: its window settings are known only as its search visits them.
    contrast_read : dict or None
        By contrast rung and window setting, what fitting the target reads when the root does not hold it as this code
        fits it (the peer plan's shards and people, the bytes, and ``out_of_date``: ``None``, or, for a target the
        root holds under another burn-in count, ``contrast.TargetOutOfDate``'s words, the run refusing it without
        ``--overwrite``), or ``None`` when it is held.
    """

    people: tuple[str, ...]
    selection_subsets: tuple[str, ...]
    quiet_period: int
    per_round: dict[str, int | None]
    n_rounds: int
    counts: pd.DataFrame
    workers: int | None = None
    unseal_evaluate: bool = False
    record_workers: int | None = None
    choose_after_unseal: bool = False
    roles: dict[str, t.Any] | None = None
    common_mode: dict[str, t.Any] | None = None
    common_mode_read: dict[str, t.Any] | None = None
    population_reference: dict[str, dict[str, t.Any]] | None = None
    population_reference_read: dict[str, dict[str, t.Any] | None] | None = None
    contrast: dict[str, dict[str, dict[str, t.Any]]] | None = None
    contrast_read: dict[str, dict[str, dict[str, t.Any] | None]] | None = None

    @property
    def per_round_bytes(self) -> int | None:
        return None if any(v is None for v in self.per_round.values()) else int(sum(self.per_round.values()))

    @property
    def selection_label(self) -> str:
        """The selection data's subsets as one scored subset's name (``models.schema.SCORED_SETS``)."""
        return "+".join(self.selection_subsets)


def selection_subsets(spec) -> tuple[str, ...]:
    """The selection data: ``task_fit`` and ``task_select`` when every rung's model fits nothing across people
    (``ModelSpec.fits_across_people`` false), else ``task_select``. The models decide, never a field."""
    across = any(registry.MODELS.get(r.model).spec.fits_across_people for r in spec.rungs)
    return (_SELECT,) if across else (_FIT, _SELECT)


def rung_features(rung) -> tuple[str, ...]:
    """The features a stream rung scores: the first feature list
    (``day_features.FEATURES``), which every detector scores, and the extra features (``day_features.EXTRA_FEATURES``)
    its domains name, in ``day_features.ALL_FEATURES``' order. A rung naming no extra feature scores the first list
    alone, so its learner's inputs, and every id under them, are what they were before the extra features existed. A
    comparator given ``recent_days`` scores the one feature it reads, so its table is fitted on no other."""
    named = {f for _, features in rung.domains for f in features}
    if is_comparator(rung) and reads_many_days(rung):
        return tuple(f for f in day_features.ALL_FEATURES if f in named)
    return tuple(f for f in day_features.ALL_FEATURES if f in day_features.FEATURES or f in named)


def rung_direction(rung, spec) -> dict[str, str]:
    """The experiment's ``direction`` narrowed to the rung's features (:func:`rung_features`): what enters the rung's
    setting (the parameters each round hashes) and its scorer. A direction naming a feature the rung does not
    score says nothing about the rung, so a rung's rounds do not move when another rung's feature gains one."""
    features = set(rung_features(rung))
    return {f: side for f, side in dict(spec.novelty["direction"]).items() if f in features}


def stream_inputs(rung, spec, *, common_mode: t.Mapping[str, t.Any] | None = None,
                  population_reference: t.Mapping[str, t.Any] | None = None) -> list[dict[str, t.Any]]:
    """A stream rung's learner inputs: its domains, its feature list (:func:`rung_features`) and the ``day`` block; with
    the experiment's common-mode term, its identity (``common_mode.identity``), a key present only then, so an
    experiment without one keeps every id; for a population comparator rung, its table's identity under
    ``population_reference`` (``population_reference.identity``), and never a ``common_mode`` key, since it compares
    people on the same date; for a directional contrast rung, the experiment's ``contrast`` field under ``contrast``, so
    a change of the peers its target is fitted on moves the rung's ids, beside the term's identity where the rung reads
    it (:func:`reads_term`, applied by :func:`_rung_inputs`). Its target's id is not here: the window setting that
    decides it is the round's own setting.

    Raises
    ------
    ValueError
        Both a common-mode term and a population reference: no rung reads both.
    """
    if common_mode is not None and population_reference is not None:
        raise ValueError("a population comparator rung's inputs carry its table and no common-mode term")
    inputs = {"source": INPUT_SOURCE, "domains": [[d, list(fs)] for d, fs in rung.domains],
              "features": list(rung_features(rung)), "day": dict(spec.novelty["day"])}
    if common_mode is not None:
        inputs["common_mode"] = dict(common_mode)
    if population_reference is not None:
        inputs["population_reference"] = dict(population_reference)
    if is_contrast(rung):
        inputs["contrast"] = dict(spec.novelty["contrast"])
    return [inputs]


def is_comparator(rung) -> bool:
    """Whether ``rung``'s model is the population comparator."""
    return rung.model == reference_mod.MODEL_KEY


def is_contrast(rung) -> bool:
    """Whether ``rung``'s model is the directional contrast."""
    return rung.model == contrast_mod.MODEL_KEY


def is_recent_change(rung) -> bool:
    """Whether ``rung``'s model is the recent change (``models.novelty.recent_change``)."""
    return rung.model == recent_mod.MODEL_KEY


def reads_many_days(rung) -> bool:
    """Whether ``rung`` scores many of a person's days taken together: a recent change (:func:`is_recent_change`), or a
    population comparator given ``recent_days`` (``population_reference.Recent``). Its rounds hold one score a day, never
    ranked again, and it is no setting of the detector that judges one day at a time."""
    return is_recent_change(rung) or (is_comparator(rung) and rung.params.get("recent_days") is not None)


def reads_term(rung) -> bool:
    """Whether ``rung`` reads the experiment's common-mode term: its switch (``models.experiment.Rung.common_mode``)
    is true. The term is one per experiment, fitted once; a rung whose switch is false reads exactly what it reads in
    the same experiment without the field (its inputs, its contrast target), so its rounds are that experiment's,
    and a comparator reads none (the spec loader refuses it a switch)."""
    return rung.common_mode is True


def _term_of(rung, common_mode: t.Any) -> t.Any:
    """The experiment's common-mode term ``common_mode`` (an identity, or a fitted :class:`_Term`) for ``rung``:
    itself when the rung reads it (:func:`reads_term`), else ``None``."""
    return common_mode if reads_term(rung) else None


def _rung_inputs(rung, spec, *, common_mode: t.Mapping[str, t.Any] | None,
                 population_reference: t.Mapping[str, t.Mapping[str, t.Any]] | None) -> list[dict[str, t.Any]]:
    """A rung's learner inputs as the plan and the kept detector both write them (:func:`stream_inputs`): a comparator
    rung's its table's identity and no term, every other rung's the experiment's term where it reads it
    (:func:`reads_term`)."""
    if is_comparator(rung):
        return stream_inputs(rung, spec, population_reference=(population_reference or {})[rung.name])
    return stream_inputs(rung, spec, common_mode=_term_of(rung, common_mode))


#: The kinds of detector a rung belongs to (:func:`detectors`): the person-only detector,
#: the per-person detector with the season term (the common-mode term) and the population comparator.
DETECTOR_KINDS: tuple[str, ...] = ("idiographic", "season", "comparator")

#: What the record says of how a rung's detector is known (``record.novelty.detector_rule``).
DETECTOR_RULE: str = ("a rung's detector is derived, never declared: its kind (comparator for a population_reference "
                      "rung; season for another rung whose common_mode is true; idiographic for any other) and its "
                      "feature set (its domains, whether it is a directional contrast, which reads one feature, "
                      "its projection, and whether it reads many days together, as a recent change does); rungs "
                      "agreeing on both differ only in their forecaster and its settings and "
                      "are one detector, named by its kind where the experiment holds one detector of that kind, "
                      "else <kind>:<its first rung>. The overall choice, the replication and the null maximum are "
                      "made within each detector (novelty.detector_choices), beside the choice over every competing "
                      "rung (overall_choice), and detectors are compared by their chosen rungs only")

#: How a novelty record's ``overall_choice`` is labelled wherever it is shown (the experiment and leaderboard runners'
#: printouts, the dashboard's Results tab): one rung over every detector, while detectors are compared by each one's
#: own choice (``record.novelty.detector_choices``), so the overall choice is never the headline.
#: Plain words, since the dashboard's reader sees them too.
ACROSS_DETECTORS: str = "across detectors, while each detector is read on its own choice"


@dataclasses.dataclass(frozen=True)
class Detector:
    """One detector of an experiment: the rungs that differ only in their forecaster and its settings
    (:func:`detectors`).

    Attributes
    ----------
    name : str
        Its kind where the experiment holds one detector of that kind, else ``<kind>:<its first rung>``.
    kind : str
        One of :data:`DETECTOR_KINDS`.
    common_mode : bool or None
        Its rungs' switch for the common-mode term (``None`` for a comparator, or an experiment without the term).
    contrast : bool
        Whether its rungs are directional contrasts.
    domains : tuple
        Its rungs' domains, ``((domain, (feature, ...)), ...)``, in the first rung's order.
    rungs : tuple of str
        Its rungs' names, in the spec's order.
    alarm_grid : str or None
        The alarm grid its rungs name (one, by the spec's gate, ``models.experiment._check_alarm_grids``).
    """

    name: str
    kind: str
    common_mode: bool | None
    contrast: bool
    domains: tuple[tuple[str, tuple[str, ...]], ...]
    rungs: tuple[str, ...]
    alarm_grid: str | None = None

    def record(self) -> dict[str, t.Any]:
        """Its entry in the record's ``novelty.detector_choices``, before its choice."""
        return {"kind": self.kind, "common_mode": self.common_mode, "contrast": self.contrast,
                "domains": [[d, list(fs)] for d, fs in self.domains], "rungs": list(self.rungs),
                "alarm_grid": self.alarm_grid}


def detectors(spec) -> dict[str, Detector]:
    """The experiment's detectors (:func:`detectors_of` its rungs)."""
    return detectors_of(spec.rungs)


def detectors_of(rungs) -> dict[str, Detector]:
    """The detectors of ``rungs`` (:data:`DETECTOR_RULE`), by name, in the order of their first rung.

    A rung's kind is ``comparator`` (:func:`is_comparator`), ``season`` (:func:`reads_term`) or ``idiographic``; its
    feature set its domains, the order of the domains and of their features aside, whether it is a contrast
    (:func:`is_contrast`) and whether it reads many days together (:func:`reads_many_days`), which is no forecaster of the
    same detector. Rungs agreeing on both are one detector; a feature set or a switch that differs is
    another, so two directional contrasts reading different features are two."""
    idiographic, season, comparator = DETECTOR_KINDS
    keys: dict[tuple, list] = {}
    for rung in rungs:
        kind = comparator if is_comparator(rung) else season if reads_term(rung) else idiographic
        features = tuple(sorted((d, tuple(sorted(fs))) for d, fs in rung.domains))
        key = (kind, is_contrast(rung), reads_many_days(rung), features)
        found = keys.setdefault(key, [kind, rung.common_mode, is_contrast(rung), rung.domains, [],
                                      getattr(rung, "alarm_grid", None)])
        if rung.base not in found[4]:
            found[4].append(rung.base)
    per_kind: dict[str, int] = {}
    for kind, *_ in keys.values():
        per_kind[kind] = per_kind.get(kind, 0) + 1
    out: dict[str, Detector] = {}
    for kind, switch, contrast, domains, names, grid in keys.values():
        name = kind if per_kind[kind] == 1 else f"{kind}:{names[0]}"
        out[name] = Detector(name=name, kind=kind, common_mode=switch, contrast=contrast, domains=tuple(domains),
                             rungs=tuple(names), alarm_grid=grid)
    return out


def _term_unit(spec) -> dict[str, int]:
    """The streamed day's unit the common-mode term is fitted on: the task's."""
    unit = spec.task.unit
    return {"epoch_length_s": int(unit.epoch_length_s), "day_start_hour": int(unit.day_start_hour),
            "min_worn_hours": int(unit.min_worn_hours)}


def _contrast_unit(spec) -> dict[str, int]:
    """The unit a contrast target's peers run under: the term's, and the task's ``reset_after_days`` (their
    restarts)."""
    return {**_term_unit(spec), "reset_after_days": int(spec.task.unit.reset_after_days)}


def common_mode_identity(spec, *, split_id: str, canonical_build_id: str | None, root=None,
                         filesystem=None) -> dict[str, t.Any] | None:
    """The experiment's common-mode term's identity (``common_mode.identity``), ``None`` without the field. A term
    with strata also hashes the participants file's fingerprint over the strata column
    (``peers.covariates_fingerprint``) and, where the strata ask for them, the cut points the task's split records
    (``peers.split_cut_points``), both read from ``root``.

    Raises
    ------
    ValueError
        A term with strata and no ``root`` to read the participants file from; a split that does not record the cut
        points the strata ask for.
    """
    settings = (spec.novelty or {}).get("common_mode")
    if settings is None:
        return None
    fingerprint = _strata_fingerprint(settings, root, filesystem)                 # refuses strata without a root
    return common_mode_mod.identity(
        settings, split_id=split_id, canonical_build_id=canonical_build_id, unit=_term_unit(spec),
        day=spec.novelty["day"], participants_fingerprint=fingerprint,
        split_cut_points=peers_mod.split_cut_points(root, split=spec.task.split,
                                                    banded=common_mode_mod.banded_columns(settings),
                                                    filesystem=filesystem))


def _strata_fingerprint(settings: t.Mapping[str, t.Any], root, filesystem) -> str | None:
    """The participants file's fingerprint over a term's strata column; ``None`` without strata."""
    strata = settings.get("strata") if common_mode_mod.form(settings) == "annual" else None
    if strata is None:
        return None
    if root is None:
        raise ValueError("a common-mode term with strata reads the participants file: its identity needs the root")
    return peers_mod.covariates_fingerprint(root, [strata["column"]], filesystem=filesystem)


def _refusal(what: str, error: ValueError) -> ValueError:
    """A fit's refusal (the common-mode term's, a comparator table's, a contrast target's) as the experiment's own
    (``models.experiment.ExperimentError``, which the runner reports as a refusal), naming ``what`` was being
    fitted; one that is the experiment's already is returned as it is."""
    from riseup.models.experiment import ExperimentError

    return error if isinstance(error, ExperimentError) else ExperimentError(f"{what}: {error}")


class _Term:
    """The experiment's common-mode term, fitted or read once, when the first round that needs it is fitted."""

    def __init__(self, plan_, *, workers: int | None, progress: bool) -> None:
        self.plan, self.workers, self.progress = plan_, workers, progress
        self.settings = common_mode_mod.settings_of(plan_.novelty.common_mode)
        self._table: pd.DataFrame | None = None
        self._record: dict[str, t.Any] | None = None
        self._strata: tuple[dict[str, str], int] | None = None

    def table(self) -> pd.DataFrame:
        if self._table is None:
            plan_ = self.plan
            try:
                self._table, self._record = common_mode_mod.fit_or_reuse(
                    plan_.root, term_identity=plan_.novelty.common_mode, split=plan_.spec.task.split,
                    split_id=plan_.split_id, canonical_build_id=plan_.build_id, unit=_term_unit(plan_.spec),
                    day=plan_.spec.novelty["day"], workers=self.workers, filesystem=plan_.filesystem,
                    progress=self.progress,
                    participants_fingerprint=_strata_fingerprint(self.settings, plan_.root, plan_.filesystem))
            except ValueError as error:
                raise _refusal(f"the common-mode term {plan_.novelty.common_mode['id']}", error) from error
        return self._table

    def scored_strata(self) -> tuple[dict[str, str], int] | None:
        """Each scored person's stratum and the count without a value (``common_mode.strata_of``, at the term's cut
        points); ``None`` for a term without strata.

        Raises
        ------
        ExperimentError
            A term with strata whose record is not on the root (a rescore fits no term): the cut points that band the
            scored people are the record's, and no other source may stand in for them.
        """
        strata = self.settings.get("strata") if common_mode_mod.form(self.settings) == "annual" else None
        if strata is None:
            return None
        if self._strata is None:
            self._strata = self._strata_of(list(self.plan.novelty.people))
        return self._strata

    def _strata_of(self, people: t.Sequence[str]) -> tuple[dict[str, str], int] | None:
        """``people``'s strata and the count without a value (``common_mode.strata_of``, at the term's cut points);
        ``None`` for a term without strata (:meth:`scored_strata`'s rule, for any people)."""
        strata = self.settings.get("strata") if common_mode_mod.form(self.settings) == "annual" else None
        if strata is None:
            return None
        record = self.record()
        if record is None or record.get("cut_points") is None:
            from riseup.models.experiment import ExperimentError

            term_id = self.plan.novelty.common_mode["id"]
            raise ExperimentError(
                f"the common-mode term {term_id} is not on the root (normalisation/{common_mode_mod.DIRNAME}/): a "
                "term with strata bands the scored people at the cut points its record holds, and a term is fitted "
                "only beside a round that is fitted (a rescore fits none); restore the term's files, or rerun with "
                "--overwrite to refit the rounds and the term")
        return common_mode_mod.strata_of(self.plan.root, list(people), column=strata["column"],
                                         cuts=record["cut_points"], filesystem=self.plan.filesystem)

    def adjustment(self, features: t.Sequence[str]) -> common_mode_mod.Adjustment:
        """What a round of a rung scoring ``features`` subtracts (``common_mode.adjustment``)."""
        table = self.table()
        strata = self.scored_strata()
        groups = 0 if strata is None else int(self.settings["strata"]["groups"])
        return common_mode_mod.adjustment(table, features, groups=groups,
                                          log_features=self.settings.get("log_features") or (),
                                          stratum_of=None if strata is None else strata[0])

    def peer_adjustment(self, features: t.Sequence[str], people: t.Sequence[str]) -> common_mode_mod.Adjustment:
        """What ``people`` (a contrast target's peers) have subtracted, as a scored person has (:meth:`adjustment`):
        the term narrowed to ``features``, each peer's stratum from their own value at the term's cut points."""
        table = self.table()
        strata = self._strata_of(people)
        groups = 0 if strata is None else int(self.settings["strata"]["groups"])
        return common_mode_mod.adjustment(table, features, groups=groups,
                                          log_features=self.settings.get("log_features") or (),
                                          stratum_of=None if strata is None else strata[0])

    def record(self) -> dict[str, t.Any] | None:
        """The term's record: the one fitted or read, else the root's (a rescore reads it), else ``None``."""
        if self._record is None:
            held = common_mode_mod.read(self.plan.root, self.plan.novelty.common_mode["id"],
                                        filesystem=self.plan.filesystem)
            self._record = None if held is None else held[1]
        return self._record


class _Comparator:
    """A population comparator rung's table, fitted or read once, when its round is fitted, and the scored
    people's cells; what the record says of it (:meth:`summary`)."""

    def __init__(self, plan_, rung, *, workers: int | None, progress: bool) -> None:
        self.plan, self.rung, self.workers, self.progress = plan_, rung, workers, progress
        self.identity = dict(plan_.novelty.population_reference[rung.name])
        self.settings = reference_mod.settings_of(self.identity)
        self._reference: reference_mod.Reference | None = None
        self._record: dict[str, t.Any] | None = None

    def config_keywords(self) -> dict[str, t.Any]:
        """What the comparator model's ``config`` reads beside a stream model's (``PopulationReferenceModel.config``)."""
        return {"field": self.settings, "reference_id": self.identity["id"]}

    def config(self) -> reference_mod.Config:
        spec = self.plan.spec
        return reference_mod.configure(self.settings, reference_id=self.identity["id"],
                                       domains={d: list(fs) for d, fs in self.rung.domains},
                                       features=rung_features(self.rung), direction=rung_direction(self.rung, spec))

    def reference(self) -> reference_mod.Reference:
        if self._reference is None:
            plan_ = self.plan
            try:
                table, self._record = reference_mod.fit_or_reuse(
                    plan_.root, reference_identity=self.identity, config=self.config(), split=plan_.spec.task.split,
                    split_id=plan_.split_id, canonical_build_id=plan_.build_id, unit=_term_unit(plan_.spec),
                    day=plan_.spec.novelty["day"], workers=self.workers, filesystem=plan_.filesystem,
                    progress=self.progress)
            except ValueError as error:
                raise _refusal(f"rung {self.rung.name!r}", error) from error
            scored = reference_mod.covariates_of(plan_.root, plan_.novelty.people, self.settings,
                                                 filesystem=plan_.filesystem)
            self._reference = reference_mod.Reference.build(table, self._record, scored,
                                                            source=(plan_.root, plan_.filesystem))
        return self._reference

    def record(self) -> dict[str, t.Any] | None:
        """The table's record: the one fitted or read, else the root's (a rescore reads it), else ``None``."""
        if self._record is None:
            held = reference_mod.read(self.plan.root, self.identity["id"], filesystem=self.plan.filesystem)
            self._record = None if held is None else held[1]
        return self._record

    def summary(self, round_id: str) -> dict[str, t.Any]:
        """The experiment record's entry for the rung: the table's identity and what fitted it, and the round's counts
        of its scored statistics by cell level (its manifest's ``population_reference_levels``)."""
        held = self.record() or {}
        manifest = runs.read_manifest(runs.run_dir(self.plan.root, round_id), filesystem=self.plan.filesystem) or {}
        return {"reference": dict(self.identity), "statement": reference_mod.STATEMENT,
                **{k: held.get(k) for k in ("cells", "cut_points_from", "people_per_level", "people_without_value",
                                            "n_people", "participants_columns", "people_fingerprint", "in_sample",
                                            "shards", "n_shards_available", "n_rows", "n_rows_with_value",
                                            "n_rows_below_min_people", "dates", "read_seconds", "fit_seconds",
                                            "peak_rss_bytes")},
                "levels": manifest.get("population_reference_levels")}


class _Contrast:
    """A directional contrast rung's targets, one per window setting, each fitted or read once, when the
    first round at that window is fitted (a rescore fits none); what the record says of them (:meth:`summary`).

    A target's peers have the experiment's common-mode term subtracted as a scored person has (``term``,
    :meth:`_Term.peer_adjustment`), so fitting one fits or reads the term first; ``term`` is ``None`` for a rung that
    reads no term (:func:`reads_term`), whose target is then fitted on unadjusted features, as without the field.

    A target the root holds under another burn-in count (``contrast.TargetOutOfDate``) is refused, naming the file and
    ``--overwrite``, before any round is scored (:meth:`check`); with ``overwrite`` it is fitted anew in its place, as
    a round scored under another count is scored again.
    """

    def __init__(self, plan_, rung, *, term: "_Term | None", workers: int | None, progress: bool,
                 overwrite: bool = False) -> None:
        self.plan, self.rung, self.term, self.workers, self.progress = plan_, rung, term, workers, progress
        self.overwrite = overwrite
        self.identities: dict[str, dict[str, t.Any]] = dict((plan_.novelty.contrast or {}).get(rung.name) or {})
        self._targets: dict[str, np.ndarray] = {}
        self._records: dict[str, dict[str, t.Any]] = {}

    def _held(self, identity: t.Mapping[str, t.Any]) -> dict[str, t.Any] | None:
        """The target's record when the root holds it as this code fits it (``contrast.read``); ``None`` when it holds
        none, or holds it out of date under ``--overwrite`` (fitted anew by :meth:`target`).

        Raises
        ------
        ExperimentError
            The root holds it out of date (``contrast.TargetOutOfDate``), without ``--overwrite``: the file and the
            flag named, as a round scored under another burn-in count is refused (``rounds.check_reused``).
        """
        try:
            return contrast_mod.read(self.plan.root, identity["id"], settings=contrast_mod.settings_of(identity),
                                     filesystem=self.plan.filesystem)
        except contrast_mod.TargetOutOfDate as error:
            if self.overwrite:
                return None
            from riseup.models.experiment import ExperimentError

            raise ExperimentError(f"rung {self.rung.name!r}: {error}") from error

    def check(self) -> None:
        """Refuse, before any round is scored, a target of the plan's the root holds out of date without
        ``--overwrite`` (:meth:`_held`); a window a non-grid search visits is checked when it is reached."""
        for identity in self.identities.values():
            self._held(identity)

    def identity(self, resolved: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
        """The target identity of the window setting ``resolved`` holds (``contrast.identity``): the plan's, or, for a
        window a non-grid search visits, computed here as the plan computes one."""
        window = contrast_mod.window_setting(resolved)
        key = contrast_mod.window_key(window)
        if key not in self.identities:
            plan_ = self.plan
            peer_plan = contrast_mod.plan_read(plan_.root, settings=plan_.spec.novelty["contrast"],
                                               split=plan_.spec.task.split,
                                               epoch_length_s=plan_.spec.task.unit.epoch_length_s,
                                               filesystem=plan_.filesystem)
            self.identities[key] = contrast_identity(
                plan_.spec, self.rung, window, split_id=plan_.split_id, canonical_build_id=plan_.build_id,
                common_mode=_term_of(self.rung, plan_.novelty.common_mode),
                people_fingerprint=runs.people_fingerprint(peer_plan.people))
        return self.identities[key]

    def target(self, resolved: t.Mapping[str, t.Any]) -> np.ndarray:
        """*T* for the window setting ``resolved`` holds: read when the root holds it, else fitted on the peers with
        the term subtracted (``contrast.fit_or_reuse``) and written."""
        identity = self.identity(resolved)
        target_id = identity["id"]
        if target_id not in self._targets:
            plan_ = self.plan
            settings = contrast_mod.settings_of(identity)
            held = self._held(identity)
            if held is not None:
                self._targets[target_id], self._records[target_id] = np.asarray(held["target"], "float64"), held
                return self._targets[target_id]
            features = rung_features(self.rung)
            adjustment = None
            if self.term is not None:
                peer_plan = contrast_mod.plan_read(plan_.root, settings=settings, split=plan_.spec.task.split,
                                                   epoch_length_s=plan_.spec.task.unit.epoch_length_s,
                                                   filesystem=plan_.filesystem)
                adjustment = self.term.peer_adjustment(features, peer_plan.people)
            try:
                target, record = contrast_mod.fit_or_reuse(
                    plan_.root, target_identity=identity, features=features, adjustment=adjustment,
                    split=plan_.spec.task.split, split_id=plan_.split_id, canonical_build_id=plan_.build_id,
                    unit=_contrast_unit(plan_.spec), min_history_days=int(plan_.spec.task.min_history_days),
                    day=plan_.spec.novelty["day"], workers=self.workers, filesystem=plan_.filesystem,
                    progress=self.progress, overwrite=self.overwrite)
            except ValueError as error:
                raise _refusal(f"rung {self.rung.name!r}", error) from error
            self._targets[target_id], self._records[target_id] = target, record
        return self._targets[target_id]

    def config_keywords(self, resolved: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
        """What the contrast model's ``config`` reads beside a stream model's (``DirectionalContrastModel.config``)."""
        return {"target": self.target(resolved)}

    def summary(self) -> dict[str, t.Any]:
        """The experiment record's entry for the rung: by window setting, the target's identity and, where the root
        holds it, *T* and what fitted it."""
        out = {}
        for key, identity in self.identities.items():
            held = self._records.get(identity["id"]) or self._held(identity) or {}
            out[key] = {"identity": dict(identity), **{k: held.get(k) for k in (
                "shards", "n_shards_available", "n_peers_read", "n_peers_contributing", "n_peers_short",
                "n_peers_constant", "n_peers_without_windows", "complete_days", "target", "fit_seconds",
                "peak_rss_bytes")}}
        return {"statement": contrast_mod.STATEMENT, "targets": out}


#: What the record says of an experiment's common-mode term in the trailing form.
COMMON_MODE_STATEMENT: str = ("the common-mode term was fitted on the split's pretrain_fit people (whole sampled "
                              "shards), who are never scored in a state task, and is subtracted from every scored "
                              "person's day features before the detector of each rung reading it (rungs) sees them; "
                              "the stream models still fit nothing across people, so the selection data stay "
                              "task_fit+task_select")


def common_mode_statement(settings: t.Mapping[str, t.Any]) -> str:
    """What the record says of an experiment's common-mode term: :data:`COMMON_MODE_STATEMENT` for the trailing
    form, and for the annual form whom it read."""
    if common_mode_mod.form(settings) == "trailing":
        return COMMON_MODE_STATEMENT
    sets = " and ".join(settings["people"])
    strata = settings["strata"]
    by = "pooled" if strata is None else f"by {strata['groups']} bands of the participants column {strata['column']!r}"
    if strata is not None and peers_mod.cuts_from(strata) == peers_mod.CUTS_FROM_SPLIT:
        by += ", at the cut points the split's freeze record holds"
    return (f"the common-mode term was fitted on the split's {sets} people ({by}, with a pooled term beside), who are "
            "never scored in a state task and of whom no label is read, each one's baseline their own past year "
            "already adjusted by the term, and is subtracted from every scored person's day features before the "
            "detector of each rung reading it (rungs) sees them; the stream models still fit nothing across people, "
            "so the selection data stay task_fit+task_select")


def counts(units: pd.DataFrame) -> pd.DataFrame:
    """Per task set: ``n_people`` (with a span), ``n_starts`` (one per ``participant_id`` and ``start_key``: a
    start's runs of hot days are one start), ``n_start_holders`` and ``control_cold_years`` (cold days of the
    representative people, the controls, over ``schema.PERSON_YEAR_DAYS``). Exact counts, as every count inside the
    governed root."""
    out = []
    kind = units["kind"].astype(str)
    days = ((units["end"] - units["start"]).dt.days + 1).to_numpy()
    controls = units["representative"].fillna(False).astype(bool).to_numpy()
    for subset, rows in units.groupby(units[_SUBSET].astype("string"), dropna=False, sort=True):
        at = rows.index
        hot = (kind.loc[at] == schema.STATE_HOT).to_numpy()
        cold = (kind.loc[at] == schema.STATE_COLD).to_numpy() & controls[at]
        starts = rows.loc[hot, [_PID, schema.START_KEY]].astype(str).drop_duplicates()
        out.append({"task_set": None if pd.isna(subset) else str(subset),
                    "n_people": int(rows[_PID].nunique()), "n_starts": int(len(starts)),
                    "n_start_holders": int(rows.loc[hot, _PID].nunique()),
                    "control_cold_years": float(days[at][cold].sum() / schema.PERSON_YEAR_DAYS)})
    return pd.DataFrame(out)


def check_single_split(task: support.TaskUnits, subsets: t.Sequence[str]) -> None:
    """The single-split check of a state task: a scored start in the selection data and in ``task_evaluate``,
    and a control's cold day in the selection data (the calibration's); ``task_fit`` alone asks nothing. A split without
    task sets, every unit's ``task_set`` null (``tasks.units.state_units`` always carries the column), is
    refused first, naming the remedy.

    Raises
    ------
    ExperimentError
    """
    from riseup.models.experiment import ExperimentError

    units = task.units
    if units[_SUBSET].isna().all():
        raise ExperimentError(f"split {task.spec.split!r} has no task sets (task_set): a novelty experiment "
                              "chooses on its selection data and reads task_evaluate (riseup.run.split --add-subsets)")
    subset = units[_SUBSET].astype("string")
    hot = units["kind"].astype(str) == schema.STATE_HOT
    cold = (units["kind"].astype(str) == schema.STATE_COLD) & units["representative"].fillna(False).astype(bool)
    chosen_on = subset.isin(list(subsets)).fillna(False)
    problems = []
    if not (hot & chosen_on).any():
        problems.append(f"no scored start in the selection data ({'+'.join(subsets)})")
    if not (hot & (subset == _EVALUATE).fillna(False)).any():
        problems.append("no scored start in task_evaluate")
    if not (cold & chosen_on).any():
        problems.append(f"no control's cold day in the selection data ({'+'.join(subsets)}), which the false-alarm "
                        "budgets are calibrated on")
    if problems:
        raise ExperimentError("a novelty experiment needs " + "; ".join(problems))


def check_roles(root, task_spec, *, filesystem=None, byte_budget: int | None = None,
                force_full_read: bool = False) -> dict[str, t.Any] | None:
    """The controls a task names are the matched sets' controls, refused otherwise.

    The false alarms are counted on the cold days of the task's **representative** people, a column of the split file
    (``TaskSpec.representative``) that no fingerprint of the split covers; the chance reference reads the controls of
    the matched sets (``splits/<split>_matching.parquet``, frozen with the split). Where the split holds matched sets
    of the task's labelling, the two must name the same people: the people the column marks are exactly the people
    holding role ``control`` in that labelling's sets, over the whole split. A column edited after the freeze, or a
    task naming another condition's column, is refused here, before anything is fitted.

    Nothing is compared, and ``None`` returned, where the rule has no two sides: a task whose ``representative`` is not
    a split column (``"all"``, or none), a split with no matched sets or sets that are not frozen (the chance reference
    then reads none), or sets holding none of the task's labelling. Frozen matched sets that cannot be read, or that
    no longer match their fingerprint, are refused whatever the task's ``representative``: the run would otherwise go
    on without its chance reference.

    Returns
    -------
    dict or None
        ``{"column", "values", "labelling", "n_controls", "matching_hash"}`` where the two sides were compared and
        agree: what the record says of it.

    Raises
    ------
    models.experiment.ExperimentError
        The column's people and the matched sets' controls differ, with how many are on each side alone; or the
        matched sets changed after they were frozen, or cannot be read.
    """
    from riseup.models.experiment import ExperimentError
    from riseup.models.tasks import spec as task_spec_mod
    from riseup.preprocessing.outcomes import split_files

    if task_spec.split is None:
        return None
    try:
        frozen = split_files.read_frozen_split(root, task_spec.split, filesystem=filesystem)
        sets = split_files.read_matched_sets(frozen, root, filesystem=filesystem, byte_budget=byte_budget,
                                             force_full_read=force_full_read)
    except budget.OverBudget:
        raise
    except (FileNotFoundError, split_files.MatchedSetsNotFrozen):
        return None
    except ValueError as error:
        raise ExperimentError(str(error)) from error
    chosen = task_spec.representative
    if chosen is None or chosen == task_spec_mod.REPRESENTATIVE_ALL:
        return None
    own = sets.loc[(sets["labelling"].astype(str) == task_spec.labelling).to_numpy(dtype=bool)]
    if not len(own):
        return None
    controls = set(own.loc[(own["role"].astype(str) == "control").to_numpy(dtype=bool), _PID].astype(str))
    frame = frozen.frame
    marked = frame[chosen.column].isin(list(chosen.values)).fillna(False).to_numpy(dtype=bool)
    named = set(frame.loc[marked, _PID].astype(str))
    if named != controls:
        raise ExperimentError(
            f"split {task_spec.split!r}: the task's controls (column {chosen.column!r} in {list(chosen.values)}: "
            f"{len(named):,} people) are not the controls of the matched sets of {task_spec.labelling!r} "
            f"({len(controls):,} people): {len(named - controls):,} named by the column hold no control's place in a "
            f"set, and {len(controls - named):,} controls of a set are not named by the column. The false alarms are "
            "counted on the column's people and chance is read on the sets' controls, so the two must be the same "
            "people: name the column that holds this labelling's controls, or freeze the split again")
    return {"column": chosen.column, "values": list(chosen.values), "labelling": task_spec.labelling,
            "n_controls": len(controls), "matching_hash": (frozen.record or {}).get(split_files.MATCHING_RECORD_KEY)}


def plan(root, spec, *, filesystem=None, byte_budget: int | None = None, force_full_read: bool = False,
         options=None):
    """A novelty experiment's plan (module docstring): the units, every stream round's identity, every read priced.

    Reads the label files, the split and the coverage table's state (``tasks.support.build_task``), the shard
    indexes and the parquet footers; scores nothing.

    Raises
    ------
    ExperimentError, BudgetRefused, tasks.support.NotSupported
    """
    from riseup.models import experiment as ex

    try:
        cohort = runs.require_cohort(root, filesystem=filesystem)
    except runs.NoCohort as error:
        raise ex.ExperimentError(str(error)) from error
    task = support.build_task(root, spec.task, filesystem=filesystem, byte_budget=byte_budget,
                              force_full_read=force_full_read)
    subsets = selection_subsets(spec)
    check_single_split(task, subsets)
    roles = check_roles(root, spec.task, filesystem=filesystem, byte_budget=byte_budget,
                        force_full_read=force_full_read)
    people = tuple(task.state.people)
    per_round = stream_rounds.price(root, people, epoch_length_s=spec.task.unit.epoch_length_s,
                                    filesystem=filesystem)
    n_rounds = sum(1 if r.search is None else search_mod.n_candidates(r.search) for r in spec.rungs)
    priced = {f"{table} per stream round": value for table, value in per_round.items()}
    daily = domain_mod.daily_source_bytes(root, filesystem=filesystem)
    if daily is not None:
        priced["daily (the kept detector's domain)"] = daily
    # One stream round reads its inputs once: the budget is held on a round's read, the total stated.
    message = budget.refusal(
        None if any(v is None for v in priced.values()) else int(sum(priced.values())),
        force=force_full_read, budget=byte_budget, root=root,
        hint="a stream round reads the epochs and intervals of the people held out from pre-training once; "
             "raise --byte-budget-gib to what one round reads")
    if message is not None:
        raise ex.BudgetRefused(message)
    build_id = canonical.complete_build_id(root, filesystem=filesystem)
    split_id = split_rules.frozen_split_id(name=spec.task.split, assignment_hash=task.assignment_hash)
    try:
        term_identity = common_mode_identity(spec, split_id=split_id, canonical_build_id=build_id, root=root,
                                             filesystem=filesystem)
    except ValueError as error:
        raise ex.ExperimentError(str(error)) from error
    references, reference_reads = _plan_population_reference(
        root, spec, split_id=split_id, canonical_build_id=build_id, filesystem=filesystem, byte_budget=byte_budget,
        force_full_read=force_full_read)
    for name, reference_identity in (references or {}).items():
        held = reference_reads[name]
        priced[f"population reference {reference_identity['id']} of rung {name} (the peers, fitted once)"] = (
            0 if held is None else held["bytes"])
    term_read = None
    if term_identity is not None:
        term_read = _plan_common_mode(root, spec, term_identity, filesystem=filesystem, byte_budget=byte_budget,
                                      force_full_read=force_full_read)
        term_people = common_mode_mod.settings_of(term_identity)["people"]
        whom = " and ".join(term_people) if common_mode_mod.form(term_identity) == "annual" else term_people
        priced[f"common-mode term {term_identity['id']} ({whom} people, fitted once)"] = (
            0 if term_read is None else term_read["bytes"])
    targets, target_reads = _plan_contrast(root, spec, split_id=split_id, canonical_build_id=build_id,
                                           common_mode=term_identity, filesystem=filesystem, byte_budget=byte_budget,
                                           force_full_read=force_full_read)
    for name, by in (target_reads or {}).items():
        for key, held in by.items():
            target_id = (targets[name].get(key) or {}).get("id", "ct-?")
            stale = "" if held is None or held["out_of_date"] is None else \
                "; out of date, under another burn-in count: --overwrite fits it anew, a run without it refuses it"
            priced[f"contrast target {target_id} of rung {name} at {key} (the peers, fitted once{stale})"] = (
                0 if held is None else held["bytes"])
    record = task.record()
    rows, run_specs = [], {}
    for rung in spec.rungs:
        base = fit_verb.plan_fit(
            model=rung.model, params={**rung.params, "direction": rung_direction(rung, spec)},
            task_record=record, weighting=spec.weighting, level=STREAM_LEVEL,
            inputs=_rung_inputs(rung, spec, common_mode=term_identity, population_reference=references),
            selection=None, seed=rung.seed, split_id=split_id, cohort=cohort, labelling_id=task.labelling_id,
            canonical_build_id=build_id, reads_labels=False)
        run_specs[(rung.name, 0)] = base
        n_trials = 1 if rung.search is None else search_mod.n_candidates(rung.search)
        rows.append({"rung": rung.name, "round": 0, "outer": OUTER, "evaluate_part": None, "select_part": None,
                     "fit_parts": [], "subsets": dict(ex.SINGLE_SPLIT_SUBSETS), "refit": False, "run_id": None,
                     "rounds": None, "state": ex.UNRESOLVED, "inner": None, "n_trials": n_trials, "n_fits": n_trials})
    jobs = pd.DataFrame(rows, columns=ex.JOB_COLUMNS)
    novelty = NoveltyPlan(people=people, selection_subsets=subsets,
                          quiet_period=int(spec.novelty[ex.QUIET_PERIOD_FIELD]),
                          per_round=per_round, n_rounds=n_rounds, counts=counts(task.units),
                          workers=None if options is None else options.workers,
                          unseal_evaluate=False if options is None else options.unseal_evaluate,
                          record_workers=None if options is None else options.record_workers,
                          choose_after_unseal=False if options is None else options.choose_after_unseal,
                          roles=roles,
                          common_mode=term_identity, common_mode_read=term_read,
                          population_reference=references, population_reference_read=reference_reads,
                          contrast=targets, contrast_read=target_reads)
    return ex.ExperimentPlan(root=root, filesystem=filesystem, spec=spec, task_units=task, matched_units=None,
                             rounds=ex.rounds_for("single_split", 0), jobs=jobs, run_specs=run_specs, priced=priced,
                             store_configs={}, cohort=cohort, build_id=build_id, split_id=split_id, novelty=novelty)


def _plan_common_mode(root, spec, term_identity, *, filesystem, byte_budget, force_full_read) -> dict | None:
    """What fitting the experiment's common-mode term reads (``common_mode.plan_read``), priced from parquet footers
    and refused above the byte budget on its own, as a stream round's read is; ``None`` when the root holds the term
    already (reading the table back is a few rows a date)."""
    from riseup.models import experiment as ex

    settings = common_mode_mod.settings_of(term_identity)
    try:
        if common_mode_mod.read(root, term_identity["id"], settings=settings, filesystem=filesystem) is not None:
            return None
        read = common_mode_mod.plan_read(root, settings=settings, split=spec.task.split,
                                         epoch_length_s=spec.task.unit.epoch_length_s, filesystem=filesystem)
    except ValueError as error:
        raise ex.ExperimentError(str(error)) from error
    if common_mode_mod.form(settings) == "trailing":
        n_bytes = common_mode_mod.price(root, read["people"], epoch_length_s=spec.task.unit.epoch_length_s,
                                        filesystem=filesystem)
        hint = ("the common-mode term reads its sampled shards' pretrain_fit people once; fewer "
                "common_mode.sample_shards, or raise --byte-budget-gib")
    else:
        n_bytes = peers_mod.price(root, read["plan"], epoch_length_s=spec.task.unit.epoch_length_s,
                                  filesystem=filesystem)
        hint = (f"the common-mode term reads the epochs and intervals of every {' and '.join(settings['people'])} "
                "person once (about a stream round's read); raise --byte-budget-gib, or a sample "
                "(common_mode.sample_shards)")
    message = budget.refusal(n_bytes, force=force_full_read, budget=byte_budget, root=root, hint=hint)
    if message is not None:
        raise ex.BudgetRefused(message)
    return {"shards": read["shards"], "n_shards_available": read["n_shards_available"],
            "n_people": len(read["people"]), "bytes": n_bytes}


def population_reference_identity(root, spec, rung, *, split_id: str, canonical_build_id: str | None,
                                  peer_plan, filesystem=None) -> dict[str, t.Any]:
    """A comparator rung's table identity (``population_reference.identity``) over the peers ``peer_plan`` reads, with
    the cut points the task's split records where a cell asks for them (``peers.split_cut_points``)."""
    settings = spec.novelty["population_reference"]
    columns, _ = reference_mod.cell_columns(settings)
    return reference_mod.identity(
        settings, domains={d: list(fs) for d, fs in rung.domains}, features=rung_features(rung),
        direction=rung_direction(rung, spec), split_id=split_id, canonical_build_id=canonical_build_id,
        unit=_term_unit(spec), day=spec.novelty["day"],
        participants_fingerprint=peers_mod.covariates_fingerprint(root, columns, filesystem=filesystem),
        people_fingerprint=runs.people_fingerprint(peer_plan.people),
        split_cut_points=peers_mod.split_cut_points(root, split=spec.task.split,
                                                    banded=reference_mod.banded_columns(settings),
                                                    filesystem=filesystem))


def _plan_population_reference(root, spec, *, split_id: str, canonical_build_id: str | None, filesystem, byte_budget,
                               force_full_read) -> tuple[dict | None, dict | None]:
    """Each comparator rung's table identity and what fitting it reads (``peers.plan``, priced by ``peers.price`` and
    refused above the byte budget on its own, as the common-mode term's read is); the read ``None`` where the root
    holds the table. ``(None, None)`` without a comparator rung."""
    from riseup.models import experiment as ex

    rungs = [r for r in spec.rungs if is_comparator(r)]
    if not rungs:
        return None, None
    settings = spec.novelty["population_reference"]
    epoch_length_s = spec.task.unit.epoch_length_s
    try:
        # The cell columns checked first, as the fit reads them: present, a number where a band or an age reads one,
        # and no label column (peers.covariates refuses it).
        reference_mod.covariates_of(root, [], settings, filesystem=filesystem)
        peer_plan = reference_mod.plan_read(root, settings=settings, split=spec.task.split,
                                            epoch_length_s=epoch_length_s, filesystem=filesystem)
        if not peer_plan.people:
            raise ValueError(f"the split's {list(peer_plan.sets)} people hold no epoch in the store: the population "
                             "comparator has no peer")
        identities = {r.name: population_reference_identity(root, spec, r, split_id=split_id,
                                                            canonical_build_id=canonical_build_id, peer_plan=peer_plan,
                                                            filesystem=filesystem) for r in rungs}
        held = {name: reference_mod.read(root, identity["id"], settings=reference_mod.settings_of(identity),
                                         filesystem=filesystem) is not None for name, identity in identities.items()}
    except ValueError as error:
        raise ex.ExperimentError(str(error)) from error
    reads: dict[str, dict[str, t.Any] | None] = {}
    n_bytes = None
    for name in identities:
        if held[name]:
            reads[name] = None
            continue
        if n_bytes is None:
            n_bytes = reference_mod.price(root, peer_plan, epoch_length_s=epoch_length_s, filesystem=filesystem)
            message = budget.refusal(n_bytes, force=force_full_read, budget=byte_budget, root=root,
                                     hint="the population comparator reads every shard holding a peer once, to fit its "
                                          "table; raise --byte-budget-gib to what that read is")
            if message is not None:
                raise ex.BudgetRefused(message)
        reads[name] = {"shards": None if peer_plan.shards is None else list(peer_plan.shards),
                       "n_shards_available": peer_plan.n_shards_available, "n_people": len(peer_plan.people),
                       "bytes": n_bytes}
    return identities, reads


def window_settings(rung, spec) -> list[dict[str, t.Any]] | None:
    """The window settings (``contrast.window_setting``) a contrast rung's rounds run at, distinct, in its grid's
    order: one for a rung with no search; ``None`` for a search that is not a grid, whose settings are known only as it
    visits them."""
    params = {**rung.params, "direction": rung_direction(rung, spec)}
    if rung.search is None:
        candidates = [{}]
    else:
        normalised = search_mod._normalised(rung.search)
        if normalised["method"] != "grid":
            return None
        candidates = list(search_mod._grid(normalised["space"]))
    out: dict[str, dict[str, t.Any]] = {}
    for candidate in candidates:
        resolved = stream_models.resolved_setting(
            fit_verb.resolve_params(rung.model, search_mod.merge_setting(params, candidate)))
        window = contrast_mod.window_setting(resolved)
        out.setdefault(contrast_mod.window_key(window), window)
    return list(out.values())


def contrast_identity(spec, rung, window: t.Mapping[str, t.Any], *, split_id: str, canonical_build_id: str | None,
                      common_mode: t.Mapping[str, t.Any] | None, people_fingerprint: str) -> dict[str, t.Any]:
    """A contrast rung's target identity at a window setting (``contrast.identity``): the rung's one domain's
    features, *v* from the experiment's direction, the experiment's common-mode term's id and the peers'
    fingerprint."""
    (_, features), = rung.domains
    return contrast_mod.identity(
        spec.novelty["contrast"], features=list(features),
        v=contrast_mod.direction_vector(features, rung_direction(rung, spec)), window=window,
        common_mode_id=None if common_mode is None else common_mode["id"], split_id=split_id,
        canonical_build_id=canonical_build_id, unit=_contrast_unit(spec),
        min_history_days=int(spec.task.min_history_days), day=spec.novelty["day"],
        people_fingerprint=people_fingerprint)


def _plan_contrast(root, spec, *, split_id: str, canonical_build_id: str | None, common_mode, filesystem, byte_budget,
                   force_full_read) -> tuple[dict | None, dict | None]:
    """Each contrast rung's target identities, by window setting, and what fitting each reads (``contrast.plan_read``,
    priced by ``contrast.price`` and refused above the byte budget on its own, as the comparator's peer read is); a
    read ``None`` where the root holds the target. A target the root holds out of date (``contrast.TargetOutOfDate``)
    is not held: priced as a fit, its read saying so (``out_of_date``), as a round scored under another burn-in count
    is fitted again; the run refuses it without ``--overwrite`` (:class:`_Contrast`). Every target reads the same
    peers. A target hashes the term's id only for a rung that reads the term (:func:`reads_term`). ``(None, None)``
    without a contrast rung."""
    from riseup.models import experiment as ex

    rungs = [r for r in spec.rungs if is_contrast(r)]
    if not rungs:
        return None, None
    settings = spec.novelty["contrast"]
    epoch_length_s = spec.task.unit.epoch_length_s
    try:
        peer_plan = contrast_mod.plan_read(root, settings=settings, split=spec.task.split,
                                           epoch_length_s=epoch_length_s, filesystem=filesystem)
        if not peer_plan.people:
            raise ValueError(f"the split's {list(peer_plan.sets)} people hold no epoch in the store: the directional "
                             "contrast has no peer to fit its target on")
        fingerprint = runs.people_fingerprint(peer_plan.people)
        identities: dict[str, dict[str, dict[str, t.Any]]] = {}
        for rung in rungs:
            windows = window_settings(rung, spec)
            identities[rung.name] = {} if windows is None else {
                contrast_mod.window_key(w): contrast_identity(spec, rung, w, split_id=split_id,
                                                              canonical_build_id=canonical_build_id,
                                                              common_mode=_term_of(rung, common_mode),
                                                              people_fingerprint=fingerprint)
                for w in windows}
        out_of_date: dict[str, dict[str, str]] = {}

        def is_held(name: str, key: str, identity: t.Mapping[str, t.Any]) -> bool:
            try:
                return contrast_mod.read(root, identity["id"], settings=contrast_mod.settings_of(identity),
                                         filesystem=filesystem) is not None
            except contrast_mod.TargetOutOfDate as stale:
                out_of_date.setdefault(name, {})[key] = str(stale)
                return False
        held = {name: {key: is_held(name, key, identity) for key, identity in by.items()}
                for name, by in identities.items()}
    except ValueError as error:
        raise ex.ExperimentError(str(error)) from error
    n_bytes = None
    reads: dict[str, dict[str, dict[str, t.Any] | None]] = {}
    for name, by in identities.items():
        reads[name] = {}
        unknown = not by           # a search that is not a grid: its targets are priced as one read each
        for key in (list(by) or ["(each window setting its search visits)"]):
            if not unknown and held[name][key]:
                reads[name][key] = None
                continue
            if n_bytes is None:
                n_bytes = contrast_mod.price(root, peer_plan, epoch_length_s=epoch_length_s, filesystem=filesystem)
                message = budget.refusal(n_bytes, force=force_full_read, budget=byte_budget, root=root,
                                         hint="the directional contrast reads its peers once for each target it fits "
                                              "(one per rung and window setting); fewer contrast.sample_shards, or "
                                              "raise --byte-budget-gib to what one read is")
                if message is not None:
                    raise ex.BudgetRefused(message)
            reads[name][key] = {"shards": None if peer_plan.shards is None else list(peer_plan.shards),
                                "n_shards_available": peer_plan.n_shards_available,
                                "n_people": len(peer_plan.people), "bytes": n_bytes,
                                "out_of_date": out_of_date.get(name, {}).get(key)}
    return identities, reads


#: What :func:`estimate` says of a contrast rung's timing.
CONTRAST_ESTIMATE_NOTE: str = ("timed with an identity target: the dry run fits none, and computing a contrast costs "
                               "the same whatever its target holds; each target's peer read is priced in the plan")


#: What :func:`estimate` says of a comparator rung, whose scoring it does not time.
COMPARATOR_ESTIMATE_NOTE: str = ("not timed: a comparator round scores against a table the dry run does not fit; its "
                                 "peer read is priced in the plan, and its scoring reads and streams the people held "
                                 "out from pre-training as a per-person round does, without the per-window ranking")


#: How many people :func:`estimate` scores to measure a window's cost: spread over the record lengths.
ESTIMATE_SAMPLE: int = 8


def estimate(plan_, *, sample: int = ESTIMATE_SAMPLE, workers: int | None = None, filesystem=None,
             byte_budget: int | None = None, force_full_read: bool = False) -> dict[str, t.Any]:
    """The estimates for ``--dry-run``: the person-days to score, the score tables' rows and bytes, and the time.

    Reads ``daily`` (``participant_id``, ``date``) for the ``pretrain_held_out`` people, priced, to count the
    person-days and the longest record (``longest_record_days``, first to last date: the width of the record step's
    layouts); then scores ``sample`` of them -- spread over the record lengths, the longest included, since under the
    expanding window a window's cost grows with the record -- in memory, writing nothing, and measures the seconds a
    window and the parquet bytes a row. The sample is scored in each of ``workers`` processes at once
    (:func:`_score_sample`), so the seconds are measured with the machine as busy as a round keeps it: on a
    machine whose CPUs are hyperthreads, two processes share a core, and one process alone runs two to three times
    faster than each of a round's (a dry run timed in one process would say less than half of what a round's own
    parts take). Each round is priced by its own setting: one setting is measured per
    training window among a rung's grid candidates (a window's reference sets its cost; the gate hardly moves it),
    and a rung whose search is not a grid by its first setting. The time is per round over ``workers`` processes
    kept busy.
    """
    import concurrent.futures

    root = plan_.root
    people = list(plan_.novelty.people)
    files = canonical.table_files(root, "daily", filesystem=filesystem)
    fmt = canonical.resolve_format(root, None, filesystem)
    message = budget.refusal(canonical.column_bytes(files, ["participant_id", "date"], tabular_format=fmt,
                                                    filesystem=filesystem),
                             force=force_full_read, budget=byte_budget, root=root, hint="")
    if message is not None:
        raise budget_refused(message)
    daily = canonical.read_canonical_tables(root, tables=["daily"], participant_ids=people, columns=["date"],
                                            filesystem=filesystem, progress=False)["daily"]
    by_person = pd.to_datetime(daily["date"]).groupby(daily[_PID].astype(str)).agg(["size", "min", "max"])
    del daily
    per_person = by_person["size"].sort_values()
    spans = (by_person["max"] - by_person["min"]).dt.days + 1
    person_days = int(per_person.sum())
    if per_person.empty:
        return {"person_days": 0, "longest_record_days": 0, "rungs": {}}
    picks = sorted(set(per_person.index[np.linspace(0, len(per_person) - 1, min(sample, len(per_person)))
                                        .round().astype(int)]))
    tables = stream_rounds._read(root, picks, epoch_length_s=plan_.spec.task.unit.epoch_length_s,
                                 filesystem=filesystem)
    n_workers = max(1, int(workers if workers is not None else stream_rounds.default_workers()))
    sample_days = int(per_person.loc[picks].sum())
    out: dict[str, t.Any] = {"person_days": person_days, "longest_record_days": int(spans.max()),
                             "sample_people": len(picks),
                             "sample_person_days": sample_days, "workers": n_workers, "rungs": {}}
    pool = None
    if n_workers > 1:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
        # Every process started and its imports done before any copy is timed, so the copies overlap.
        list(pool.map(_warm, range(n_workers)))
    try:
        for rung in plan_.spec.rungs:
            _estimate_rung(out, plan_, rung, tables, picks, sample_days, person_days, n_workers, pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return out


def _warm(_: int) -> None:
    """A worker of :func:`estimate`'s pool, started: its imports done and held a moment, so each worker takes one."""
    import time

    from riseup.models.novelty import rounds as _rounds  # noqa: F401

    time.sleep(0.5)


def _score_sample(tables, picks, task, config, with_rows: bool) -> dict[str, t.Any]:
    """One copy of :func:`estimate`'s sample, scored: its seconds and, ``with_rows``, the windows it processed, its
    rows a person-day and its parquet bytes a row, per table."""
    import io
    import time

    started = time.perf_counter()
    scores, features = stream_rounds.score_people(tables, picks, task, config)
    out: dict[str, t.Any] = {"seconds": time.perf_counter() - started}
    if with_rows:
        output = scores["output"].astype(str)
        out["windows"] = max(1, int((output == "burn_in").sum() + (output == scorer_mod.daily_output(1)).sum()))
        out["rows"] = {"scores": len(scores), "feature_scores": len(features)}
        sizes = {}
        for name, frame in (("scores", scores), ("feature_scores", features)):
            buffer = io.BytesIO()
            frame.to_parquet(buffer, index=False)
            sizes[name] = buffer.tell() / max(len(frame), 1)
        out["sizes"] = sizes
    return out


def _estimate_rung(out, plan_, rung, tables, picks, sample_days: int, person_days: int, n_workers: int,
                   pool) -> None:
    """:func:`estimate` for one rung: one measured setting per training window among its candidates; a comparator
    rung is priced (its peer read, in the plan) and not timed (:data:`COMPARATOR_ESTIMATE_NOTE`)."""
    if is_comparator(rung):
        read = (plan_.novelty.population_reference_read or {}).get(rung.name)
        out["rungs"][rung.name] = {"rounds": 1, "note": COMPARATOR_ESTIMATE_NOTE,
                                   "reference": plan_.novelty.population_reference[rung.name]["id"],
                                   "reference_read_bytes": None if read is None else read["bytes"],
                                   "hours": None}
        return
    candidates = [{}]
    if rung.search is not None and search_mod._normalised(rung.search)["method"] == "grid":
        candidates = list(search_mod._grid(search_mod._normalised(rung.search)["space"]))
    # Timed without the common-mode term: subtracting it is one array operation a person, and the dry run fits
    # nothing (the term is fitted by the first round that needs it).
    task = _stream_task(plan_, rung, common_mode=None)
    measured: dict[str, dict[str, t.Any]] = {}
    hours = []
    for candidate in candidates:
        setting = search_mod.merge_setting({**rung.params, "direction": rung_direction(rung, plan_.spec)},
                                           candidate)
        resolved = stream_models.resolved_setting(fit_verb.resolve_params(rung.model, setting))
        window = str(resolved.get("window", rung.model))    # a model without a window is timed once, under its name
        if window not in measured:
            model = registry.MODELS.build(rung.model, **resolved)
            # A contrast is timed with an identity target (CONTRAST_ESTIMATE_NOTE): the dry run fits none.
            keywords = {"target": np.eye(len(rung.domains[0][1]))} if is_contrast(rung) else {}
            config = model.config(domains=task.domains, features=task.features,
                                  min_history_days=task.min_history_days, reset_after_days=task.reset_after_days,
                                  **keywords)
            if pool is None:
                copies = [_score_sample(tables, picks, task, config, True)]
            else:
                futures = [pool.submit(_score_sample, tables, picks, task, config, k == 0)
                           for k in range(n_workers)]
                copies = [f.result() for f in futures]
            seconds = float(np.mean([c["seconds"] for c in copies]))
            first_copy = copies[0]
            rows = {k: v / max(sample_days, 1) for k, v in first_copy["rows"].items()}
            measured[window] = {"seconds_per_window": seconds / first_copy["windows"], "rows": rows,
                                "sizes": first_copy["sizes"],
                                "hours_per_round": seconds / max(sample_days, 1) * person_days / n_workers / 3600}
        hours.append(measured[window]["hours_per_round"])
    n_rounds = len(candidates) if rung.search is None or len(candidates) > 1 else search_mod.n_candidates(rung.search)
    if len(hours) < n_rounds:
        hours = hours * n_rounds
    first = next(iter(measured.values()))
    out["rungs"][rung.name] = {
        "seconds_per_window": {w: m["seconds_per_window"] for w, m in measured.items()}, "rounds": n_rounds,
        "rows_per_round": {k: int(v * person_days) for k, v in first["rows"].items()},
        "bytes_per_round": {k: int(first["rows"][k] * person_days * first["sizes"][k]) for k in first["rows"]},
        "hours_per_round": {w: m["hours_per_round"] for w, m in measured.items()}, "hours": float(sum(hours))}
    if is_contrast(rung):
        out["rungs"][rung.name]["contrast_note"] = CONTRAST_ESTIMATE_NOTE


def budget_refused(message: str):
    from riseup.models.experiment import BudgetRefused

    return BudgetRefused(message)


def _stream_task(plan_, rung, *, common_mode: "_Term | None") -> stream_rounds.StreamTask:
    """What every round of ``rung`` reads beside its setting (``rounds.StreamTask``); ``common_mode`` the experiment's
    term (:class:`_Term`), whose adjustment is narrowed here to the rung's features, or ``None`` for none."""
    spec, task = plan_.spec, plan_.task_units
    unit = spec.task.unit
    features = rung_features(rung)
    return stream_rounds.StreamTask(
        people=plan_.novelty.people, known=task.state.events["anchors"], over=task.state.events["resumes"],
        epoch_length_s=int(unit.epoch_length_s), day_start_hour=int(unit.day_start_hour),
        min_worn_hours=int(unit.min_worn_hours), reset_after_days=int(unit.reset_after_days),
        min_history_days=int(spec.task.min_history_days), max_signal_value=spec.novelty["day"]["max_signal_value"],
        hourly_wear_rule=spec.novelty["day"]["hourly_wear_rule"], domains={d: list(fs) for d, fs in rung.domains},
        features=features, common_mode=None if common_mode is None else common_mode.adjustment(features))


def _fit_stream_job(plan_, rung, *, scoring, overwrite: bool, rescore: bool, command: str | None,
                    deadline: float | None, workers: int | None, progress: bool,
                    term: "_Term | None" = None, comparator: "_Comparator | None" = None,
                    contrast: "_Contrast | None" = None) -> dict[str, t.Any]:
    """One rung's search over its scorer settings, each trial a stream round (module docstring). ``term`` holds the
    experiment's common-mode term for a rung that reads it (``None`` otherwise), fitted or read by the first round
    that is fitted (a rescore fits none);
    ``comparator`` a population comparator rung's table, fitted or read likewise; ``contrast`` a directional
    contrast rung's targets, each fitted or read by the first round at its window setting."""
    root, filesystem = plan_.root, plan_.filesystem
    base = plan_.run_specs[(rung.name, 0)]
    key = rung.model
    params = {**rung.params, "direction": rung_direction(rung, plan_.spec)}
    people = list(plan_.novelty.people)
    tasks: dict[str, stream_rounds.StreamTask] = {}

    def stream_task_now() -> stream_rounds.StreamTask:
        if "task" not in tasks:
            tasks["task"] = _stream_task(plan_, rung, common_mode=term)
            if comparator is not None:
                tasks["task"] = dataclasses.replace(tasks["task"], population_reference=comparator.reference())
        return tasks["task"]
    fitted: dict[str, dict[str, t.Any]] = {}
    labels = {"fit": [], "select": list(plan_.novelty.selection_subsets),
              "scored": list(split_rules.TASK_SETS)}

    def setting_of(candidate: dict) -> tuple[dict, dict, str]:
        setting = search_mod.merge_setting(params, candidate)
        resolved = stream_models.resolved_setting(fit_verb.resolve_params(key, setting))
        return setting, resolved, fit_verb._setting_hash(base, resolved)

    def fit(candidate: dict) -> dict[str, t.Any]:
        """The candidate's stream round fitted (or found complete): the trial, its entry not yet read."""
        setting, resolved, setting_hash = setting_of(candidate)
        spec = fit_verb.round_spec(base, role=ROLE, fit_ids=people, params=resolved, selection=None)
        run_id = runs.find_round(root, spec, outer=OUTER, filesystem=filesystem)

        def fitter(context, resolved=resolved, run_id=run_id):
            model = registry.MODELS.build(key, **resolved)
            stream_task = stream_task_now()
            config = model.config(domains=stream_task.domains, features=stream_task.features,
                                  min_history_days=stream_task.min_history_days,
                                  reset_after_days=stream_task.reset_after_days,
                                  **({} if comparator is None else comparator.config_keywords()),
                                  **({} if contrast is None else contrast.config_keywords(resolved)))
            runs.remove_score_parts(root, run_id, filesystem=filesystem)
            levels = None if comparator is None else {}
            n_parts = stream_rounds.score_round(root, run_id, task=stream_task, config=config, filesystem=filesystem,
                                                workers=workers, progress=progress, levels=levels)
            extra = {"n_parts": n_parts, "n_scored_participants": len(people), "statement": PEOPLE_STATEMENT,
                     **stream_rounds.ROUND_MARKS}
            if comparator is not None:
                extra.update(statement=reference_mod.STATEMENT, population_reference_levels=levels)
            if contrast is not None:
                extra.update(contrast_target=contrast.identity(resolved)["id"],
                             contrast_statement=contrast_mod.STATEMENT)
            return fit_verb._RoundResult(output_kind=model.output_kind, model=model, extra=extra)

        outcome = fit_verb.fit_round(root, spec=spec, outer=OUTER, fitter=fitter, parts=labels,
                                     outputs=list(scorer_mod.SCORE_OUTPUTS), class_names=(), positive_class=None,
                                     n_fit_units=0, n_fit_participants=0, overwrite=overwrite, rescore=rescore,
                                     command=command, filesystem=filesystem)
        if outcome.state == "skipped":
            # A complete round reused only when scored as this code scores: one scored under another burn-in
            # count is refused, naming --overwrite, rather than read as current.
            stream_rounds.check_reused(outcome.manifest, outcome.run_id)
        return {"candidate": dict(candidate), "setting": setting, "resolved": resolved, "hash": setting_hash,
                "round": outcome.run_id, "state": outcome.state, "seconds": outcome.manifest.get("seconds")}

    def entry_of(run_id: str) -> dict[str, t.Any]:
        """The round's ``metrics.json`` entry under this scoring, read, or calibrated and written."""
        directory = runs.run_dir(root, run_id)
        entry = runs.read_metrics(directory, scoring=scoring.config(), filesystem=filesystem)
        if entry is None:
            entry = runs.write_metrics(directory, scoring.entry(run_id), filesystem=filesystem)
        return entry

    def evaluate(candidate: dict) -> dict[str, t.Any]:
        setting_hash = setting_of(candidate)[2]
        trial = fitted.get(setting_hash)
        if trial is None:
            trial = fit(candidate)
            fitted[setting_hash] = trial
        if "entry" not in trial:
            trial["entry"] = entry_of(trial["round"])
        return trial

    def objective(candidate: dict, context) -> dict[str, float]:
        entry = evaluate(candidate)["entry"]
        if entry["status"] != "ok":
            raise search_mod.TrialFailed(fit_verb.NOT_SCORED_ON_SELECTION.format(reason=entry["reason"]))
        return {scoring.metric: float(entry["target"]["value"]),
                **{k: float(v) for k, v in entry["metrics"].items() if v is not None and k != scoring.metric}}

    if not rescore:
        _score_grid_ahead(rung, fit=fit, entry_of=entry_of, setting_of=setting_of, fitted=fitted, deadline=deadline)
    search_id = runs.search_id(base, search=rung.search, scoring=scoring.config(),
                               roles={"rounds": [{"fit": runs.people_fingerprint(people)}]})
    record = search_mod.SearchRecord(runs.search_path(root, search_id), outer_round=0, filesystem=filesystem,
                                     fresh=overwrite)
    result = search_mod.run_search(
        rung.search, objective, target=search_mod.Target(scoring.metric, True, "metric"), seed=rung.seed,
        record=record, deadline=deadline, setting_id=lambda candidate: setting_of(candidate)[2],
        visit_extra=lambda index, candidate: ({"rounds": [fitted[setting_of(candidate)[2]]["round"]]}
                                              if setting_of(candidate)[2] in fitted else {}))
    if result.stopped_by == "paused":
        raise search_mod.SearchPaused(record.path, len(result.trials))
    if result.chosen is None:
        raise search_mod.SearchFailed(f"rung {rung.name!r}: no stream round could be scored on its selection data")
    chosen = fitted.get(setting_of(result.chosen)[2]) or evaluate(result.chosen)
    trials = []
    # Every trial's round, from the search record, so a search resumed from its record (a rescore, a run that died
    # and was started again) lists the rounds a search that ran through lists; a round's time from its manifest.
    all_rounds: list[str] = []
    for visit in result.trials:
        candidate = result.candidates[visit["trial"]]
        trial = fitted.get(setting_of(candidate)[2])
        round_ids = list(visit.get("rounds") or ([] if trial is None else [trial["round"]]))
        seconds = trial["seconds"] if trial is not None else _round_seconds(root, round_ids, filesystem)
        trials.append({"trial": int(visit["trial"]), "inner_round": 0, "params": json.dumps(candidate, sort_keys=True),
                       "score": float("nan") if visit["score"] is None else float(visit["score"]),
                       "chosen_iteration": None, "seconds": seconds,
                       "round": round_ids[0] if round_ids else None})
        all_rounds += [r for r in round_ids if r not in all_rounds]
    all_rounds += [r for r in (t_["round"] for t_ in fitted.values()) if r not in all_rounds]
    # The record reads every round here (its diagnostics read each round of the rung), and a rescore replays the
    # search record, so fit() -- which checks a round it finds complete -- runs for the chosen round alone: every
    # other is checked here, before any is read.
    checked = {t_["round"] for t_ in fitted.values()}
    for run_id in all_rounds:
        manifest = None if run_id in checked else runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem)
        if manifest is not None:
            stream_rounds.check_reused(manifest, run_id)
    chosen_record = {"params": chosen["candidate"], "trial": int(result.chosen_trial), "score": result.score,
                     "inner_iterations": None}
    if len(result.tied) > 1:
        chosen_record["tied_trials"] = list(result.tied)
    states = [t_["state"] for t_ in fitted.values()]
    return {"chosen": chosen, "trials": trials, "chosen_record": chosen_record, "search": search_id,
            "rounds": {"select": [chosen["round"]], "refit": None, ROLE: all_rounds},
            "state": "fitted" if "fitted" in states else "skipped"}


def _score_grid_ahead(rung, *, fit, entry_of, setting_of, fitted: dict, deadline: float | None) -> None:
    """A grid's rounds scored in grid order before the search reads them, each round's calibration on the selection
    data (``entry_of``, in the main process) run in a background thread while the next round is scored (in the
    worker processes), so the workers do not wait on it; the search then finds every round complete and its entry
    written, and records what it would have recorded trial by trial.

    Only for a grid without stop rules, whose trials are all known and all run: any other search scores as it
    goes. Stops at the deadline (``--search-hours``), where the search pauses. A round or a calibration that raises
    raises here, as it would in the search.
    """
    if rung.search is None:
        return
    normalised = search_mod._normalised(rung.search)
    if normalised["method"] != "grid" or normalised.get("stop"):
        return
    pending: dict[str, concurrent.futures.Future] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as background:
        for candidate in search_mod._grid(normalised["space"]):
            setting_hash = setting_of(candidate)[2]
            if setting_hash in fitted:
                continue
            if deadline is not None and time.monotonic() >= deadline:
                break
            fitted[setting_hash] = fit(candidate)
            pending[setting_hash] = background.submit(entry_of, fitted[setting_hash]["round"])
        for setting_hash, future in pending.items():
            fitted[setting_hash]["entry"] = future.result()


def _round_seconds(root, round_ids: list[str], filesystem) -> float | None:
    """The fit time a round's manifest records (``fit.fit_round``); ``None`` with no round or no record of it."""
    if not round_ids:
        return None
    manifest = runs.read_manifest(runs.run_dir(root, round_ids[0]), filesystem=filesystem) or {}
    return manifest.get("seconds")


def _keep(plan_, rung, job: dict, *, scoring, rescore: bool,
          contrast: "_Contrast | None" = None) -> dict[str, t.Any] | None:
    """The chosen round's weightless model and ``kept.json``; the record's entry for the rung. A contrast rung's
    weightless ``spec.json`` also records its target's id (``DirectionalContrastModel.weightless_facts``)."""
    from riseup.models import kept as kept_mod
    from riseup.models.io import artifacts

    root, filesystem = plan_.root, plan_.filesystem
    chosen = job["chosen"]
    round_id = chosen["round"]
    directory = runs.run_dir(root, round_id)
    models_dir = kept_mod.model_dir(root, round_id)
    if artifacts.has_model(models_dir, filesystem=filesystem) is None:
        if rescore:
            warnings.warn(f"rung {rung.name!r}: its chosen round {round_id} holds no model, and a rescore writes "
                          "nothing: no kept detector is recorded for it", UserWarning, stacklevel=2)
            return None
        model = registry.MODELS.build(rung.model, **chosen["resolved"])
        if contrast is not None:
            model = dataclasses.replace(model, target_id=contrast.identity(chosen["resolved"])["id"])
        with runs.amend_round(directory, filesystem=filesystem, command="keep a weightless detector"):
            artifacts.save_model(models_dir, model, key=rung.model, filesystem=filesystem)
    rule = scoring.decision_rule(chosen["entry"])
    manifest = runs.read_manifest(directory, filesystem=filesystem) or {}
    names = runs.split_round_id(round_id)
    spec, task = plan_.spec, plan_.spec.task
    selection_people = sorted(set(plan_.task_units.units.loc[
        plan_.task_units.units[_SUBSET].astype("string").isin(list(plan_.novelty.selection_subsets)).fillna(False),
        _PID].astype(str)))
    inputs = {"kind": "stream", **_rung_inputs(rung, spec, common_mode=plan_.novelty.common_mode,
                                               population_reference=plan_.novelty.population_reference)[0],
              "epoch_length_s": int(task.unit.epoch_length_s)}
    record = {
        "kept_id": kept_mod.kept_id(round_id),
        "task": {**task.to_dict(), "task": task.task, "states": list(task.states), "kind": task.kind},
        "inputs": inputs,
        "learner": {"model": rung.model, "directory": names["learner"], "input_kind": rung.input_kind,
                    "input_level": STREAM_LEVEL, "weighting": spec.weighting},
        "setting": {"directory": names["setting"], "params": dict(chosen["resolved"])},
        "chosen_iteration": None,
        "decision_rule": rule,
        "normalisation": None,
        "provenance": {"cohort": plan_.cohort, "split": {"name": task.split, "split_id": plan_.split_id},
                       "canonical_build_id": plan_.build_id, "code_version": runs.code_version(), "round": round_id,
                       "role": manifest.get("role"), "root": str(root), "protocol": spec.protocol, "inner": None,
                       "seed": int(rung.seed),
                       "evaluation": ("a per-person detector: re-learns each person online; its threshold was "
                                      "calibrated on " + " and ".join(plan_.novelty.selection_subsets)
                                      + ", and task_evaluate reads it"),
                       "domain": domain_mod.read_domain(root, selection_people, reads_wearables=True,
                                                        filesystem=filesystem)},
        "format": artifacts.has_model(models_dir, filesystem=filesystem),
    }
    from riseup.models.experiment import _plain

    held = kept_mod.write_kept(root, round_id, _plain(record), filesystem=filesystem)
    entry = {"round": round_id, "kept_id": held["kept_id"], "rung": rung.name, "seed": int(rung.seed),
             "format": held["format"], "role": manifest.get("role"), "decision_rule": rule}
    if not kept_mod.holds_kept_rule(held, _plain(rule)):
        # The round was kept first by another experiment (a variant reusing a primary's stream round, or the reverse):
        # its kept.json stays that experiment's, untouched, and this experiment's rule is held by its record's entry
        # and its pointer, marked so (kept.RULE_SOURCE).
        entry[kept_mod.RULE_SOURCE] = kept_mod.RULE_IN_POINTER
    return entry


def identity_fields(plan_) -> dict[str, t.Any]:
    """What a novelty experiment's id is a hash of (``analysis.io.results.compute_experiment_id``'s fields), from
    its plan: the spec as run, the task's units' record, the cohort and the canonical build read. Known before
    anything is fitted, so the experiment's id is; :func:`run` writes these same values into its record."""
    return {"spec": plan_.spec.raw, "units": plan_.task_units.record(), "matched_units": None,
            "cohort": plan_.cohort, "canonical_build_id": plan_.build_id}


def run(plan_, *, scorings, overwrite: bool = False, rescore: bool = False, command: str | None = None,
        progress: bool = True, options=None, workers: int | None = None):
    """Run a novelty experiment's stream rounds and keep each rung's detector (module docstring).

    Parameters
    ----------
    plan_ : models.experiment.ExperimentPlan
        A novelty experiment's plan (:func:`plan`).
    scorings : mapping
        Each rung's scorer by rung name, lent by ``riseup.experiments`` (``experiments.novelty.scorings``: one
        ``NoveltyScoring`` an alarm grid, shared by the rungs naming it): ``config()``, ``entry(run_id)``,
        ``decision_rule(entry)``, ``metric``.
    overwrite, rescore, command, progress, options
        As ``models.experiment.run_experiment`` takes them.
    workers : int, optional
        The processes a round scores its parts in (``rounds.score_round``); ``None`` takes ``options.workers``
        (``--workers``), else ``rounds.default_workers``.

    Returns
    -------
    models.experiment.ExperimentOutcome
        Its ``rows`` empty: the evaluation reads the rounds' scores, not scored rows.
    """
    from riseup.models import experiment as ex

    deadline = ex.search_deadline(options)
    if workers is None:
        workers = options.workers if options is not None and options.workers is not None else plan_.novelty.workers
    spec = plan_.spec
    jobs = plan_.jobs.copy()
    by_rung = {r.name: r for r in spec.rungs}
    entries: dict[str, list[dict[str, t.Any]]] = {}
    kept_entries: dict[str, dict[str, t.Any]] = {}
    states, run_ids, rounds_read = [], [], []
    term = None if plan_.novelty.common_mode is None else _Term(plan_, workers=workers, progress=progress)
    comparators = {name: _Comparator(plan_, by_rung[name], workers=workers, progress=progress)
                   for name in (plan_.novelty.population_reference or {})}
    contrasts = {r.name: _Contrast(plan_, r, term=_term_of(r, term), workers=workers, progress=progress,
                                   overwrite=overwrite)
                 for r in spec.rungs if is_contrast(r)}
    for holder in contrasts.values():
        holder.check()
    for _, job in tqdm(jobs.iterrows(), total=len(jobs), desc="rungs", unit="rung", disable=not progress):
        rung = by_rung[job["rung"]]
        comparator = comparators.get(rung.name)
        scoring = scorings[rung.name]
        done = _fit_stream_job(plan_, rung, scoring=scoring, overwrite=overwrite, rescore=rescore, command=command,
                               deadline=deadline, workers=workers, progress=progress,
                               term=None if comparator is not None else _term_of(rung, term), comparator=comparator,
                               contrast=contrasts.get(rung.name))
        states.append(done["state"])
        run_ids.append(done["chosen"]["round"])
        rounds_read.append(done["rounds"])
        entry = _keep(plan_, rung, done, scoring=scoring, rescore=rescore, contrast=contrasts.get(rung.name))
        if entry is not None:
            kept_entries[rung.base] = entry
        entries[rung.name] = [{
            "round": 0, "outer": OUTER, "evaluate_part": None, "select_part": None, "fit_parts": [],
            "subsets": dict(ex.SINGLE_SPLIT_SUBSETS), "refit": False, "inner": None,
            "run_id": done["chosen"]["round"], "rounds": done["rounds"], "state": "complete",
            "trials": done["trials"], "chosen": ex._plain(done["chosen_record"]), "search": done["search"]}]
    jobs = jobs.assign(state=states, run_id=run_ids, rounds=rounds_read)
    identity = identity_fields(plan_)
    record = {
        "spec": identity["spec"],
        "spec_source": dict(spec.source),
        "units": identity["units"],
        "matched_units": identity["matched_units"],
        "cohort": identity["cohort"],
        "runs": entries,
        "analyses": ["primary"],
        "primary_matched": None,
        "trim": None,
        "rounds": [r.record() for r in plan_.rounds],
        "canonical_build_id": identity["canonical_build_id"],
        "split_id": plan_.split_id,
        "missing_inputs": [],
        "unpredicted": [],
        "thresholds": [],
        "code_version": runs.code_version(),
        "memory_limit_bytes": None,
        "kept": kept_entries,
        "weights_estimate": {},
        # Outside the identity: what the stream rounds are and whom they score, and what chose.
        "novelty": {"people": PEOPLE_STATEMENT, "selection_data": list(plan_.novelty.selection_subsets),
                    "quiet_period_days": int(plan_.novelty.quiet_period), "n_people": len(plan_.novelty.people),
                    # Who the false alarms are counted on, checked against the matched sets (check_roles).
                    "controls": plan_.novelty.roles},
    }
    if term is not None:
        held = term.record() or {}
        entry = {"term": dict(plan_.novelty.common_mode), "statement": common_mode_statement(term.settings),
                 "rungs": [r.name for r in spec.rungs if reads_term(r)],
                 **{k: held.get(k) for k in ("shards", "n_shards_available", "n_people", "people_fingerprint",
                                             "n_cells", "n_cells_with_term", "n_cells_below_min_people", "dates")}}
        if common_mode_mod.form(term.settings) == "annual":
            strata = term.scored_strata()
            entry.update({"form": "annual", **{k: held.get(k) for k in (
                "participants_columns", "cut_points", "cut_points_from", "n_peers_by_band",
                "n_peers_without_value", "n_people_with_days", "by_stratum", "band_fallbacks")},
                "n_scored_without_value": None if strata is None else strata[1]})
        record["novelty"]["common_mode"] = entry
    if comparators:
        record["novelty"]["population_reference"] = {
            name: holder.summary(entries[name][0]["run_id"]) for name, holder in comparators.items()}
    if contrasts:
        record["novelty"]["contrast"] = {name: holder.summary() for name, holder in contrasts.items()}
    empty = pd.DataFrame(columns=schema.scored_row_columns("classes")).astype(schema.scored_row_dtypes("classes"))
    return ex.ExperimentOutcome(record=record, rows=empty, thresholds=None, jobs=jobs)

