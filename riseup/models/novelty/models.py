"""The stream models: what a ``median_forecaster``, ``median_weekend_forecaster`` or ``forecaster_ensemble`` rung is.

A **stream model** is a per-person detector: it fits
nothing across people (``registry.ModelSpec.fits_across_people`` false), so a "fit" of it is a
**setting** -- which forecasters it runs, its training window and its update gate -- and a round of
it scores each person on their own past (:mod:`.rounds`). The builders here are what
``registry.MODELS.build`` calls: they check a setting and return a :class:`StreamModel`, which
gives the scorer's configuration (:meth:`StreamModel.config`) once the task's silence settings and
the rung's domains are known.

A setting's parameters (``models.domains`` declares their domains):

- ``window`` (``expanding``, ``sliding``, ``lagged``) and ``gate`` (``vote``, ``none``): the scorer
  setting the experiment searches. Required: each decides the scores.
- ``window_days``, read by ``sliding`` and ``lagged``; ``lag_days``, read by ``lagged`` (say, the
  hit stretch); ``q_update``, read by ``vote``. Each is the spec's, fixed a priori. A setting
  that reads one needs it; one it does not read is dropped from the resolved setting
  (:func:`resolved_setting`), so an ``expanding`` round's identity holds no ``lag_days``.
- ``direction``, each one-sided feature's direction, written by the planner from the
  experiment's ``direction``, never by a rung: a scorer setting, so a change of direction is
  another round.
- ``members`` (the ensemble only): the member models whose forecasters it runs under one gate.

``directional_contrast`` is a per-person detector like the first three, its
setting theirs, run on the median forecaster: its one domain scores the contrast of the rung's features along the
experiment's direction (``models.novelty.contrast``), so its configuration (:meth:`DirectionalContrastModel.config`)
also takes the peers' target fitted for its window setting.

``population_reference`` is a stream model of another kind: the **population comparator**, which standardises
each day against the peers' same date in the person's cell (``models.novelty.population_reference``) and has no
reference, burn-in or gate, so no window, gate or search. Its one setting is the planner's ``direction``; its table's
settings are the experiment's ``population_reference`` field, which its configuration
(:meth:`PopulationReferenceModel.config`) reads beside the rung's domains and features.

``recent_change`` is a per-person detector with no forecast: it compares one feature's recent days, taken together, with
the person's usual ones (``models.novelty.recent_change``). Its setting says which days are recent and which usual, and
how the two are compared; it has no window or gate, and its configuration is a ``recent_change.Config``.
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.models.novelty import scorer as scorer_mod

__all__ = [
    "DirectionalContrastModel",
    "MEMBER_FORECASTERS",
    "PopulationReferenceModel",
    "RecentChangeModel",
    "STREAM_MODELS",
    "StreamModel",
    "directional_contrast",
    "forecaster_ensemble",
    "median_forecaster",
    "median_weekend_forecaster",
    "population_reference",
    "recent_change",
    "resolved_setting",
]

#: Each single-forecaster stream model's forecaster (``models.novelty.forecasters.FORECASTERS``).
MEMBER_FORECASTERS: dict[str, str] = {"median_forecaster": "median", "median_weekend_forecaster": "median_weekend"}

#: The stream models, by registry key: the per-person detectors, the directional contrast, the population comparator and
#: the recent change.
STREAM_MODELS: tuple[str, ...] = (*MEMBER_FORECASTERS, "forecaster_ensemble", "directional_contrast",
                                  "population_reference", "recent_change")

#: Which parameter each setting reads: a parameter read by none of its values is dropped from the resolved setting.
_READ_BY: dict[str, t.Callable[[t.Mapping[str, t.Any]], bool]] = {
    "window_days": lambda s: s.get("window") in ("sliding", "lagged"),
    "lag_days": lambda s: s.get("window") == "lagged",
    "q_update": lambda s: s.get("gate") == "vote",
    # A comparator given no recent days judges one day at a time, and is the round it was before it could be given any.
    # A recent change always has them.
    "recent_days": lambda s: s.get("recent_days") is not None,
    "min_recent": lambda s: s.get("recent_days") is not None,
}


@dataclasses.dataclass(frozen=True)
class StreamModel:
    """One stream model at one setting (module docstring). ``output_kind`` is ``novelty``: a day's unusualness."""

    key: str
    members: tuple[tuple[str, str], ...]
    window: str
    gate: str
    window_days: int | None = None
    lag_days: int | None = None
    q_update: float | None = None
    direction: t.Mapping[str, str] | None = None
    output_kind: str = "novelty"
    fits_across_people: bool = False

    def setting(self) -> dict[str, t.Any]:
        """The parameters its builder takes, as a weightless kept model records them (``artifacts.save_model``)."""
        out = resolved_setting({"window": self.window, "gate": self.gate, "window_days": self.window_days,
                                "lag_days": self.lag_days, "q_update": self.q_update,
                                "direction": dict(self.direction or {})})
        if self.key == "forecaster_ensemble":
            out["members"] = [m for m, _ in self.members]
        return out

    def config(self, *, domains: t.Mapping[str, t.Sequence[str]], features: t.Sequence[str], min_history_days: int,
               reset_after_days: int) -> scorer_mod.ScorerConfig:
        """The scorer's configuration (``scorer.ScorerConfig``) of this setting, the rung's domains and feature list
        (``models.novelty.experiment.rung_features``; required: which features are scored decides the scores) and
        the task's silence settings."""
        return scorer_mod.ScorerConfig(
            forecasters=self.members, window=self.window, window_days=int(self.window_days or 0),
            lag_days=self.lag_days, gate=self.gate, q_update=self.q_update,
            domains=tuple((name, tuple(fs)) for name, fs in domains.items()),
            direction=tuple(sorted((self.direction or {}).items())), min_history_days=int(min_history_days),
            reset_after_days=int(reset_after_days), features=tuple(features))


def resolved_setting(params: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A stream setting with every parameter its values do not read dropped (module docstring): what a round hashes."""
    return {k: v for k, v in params.items() if k not in _READ_BY or _READ_BY[k](params)}


def _check(key: str, *, window: str, gate: str, window_days, lag_days, q_update) -> None:
    if window not in scorer_mod.WINDOWS:
        raise ValueError(f"{key}: window is one of {list(scorer_mod.WINDOWS)}, got {window!r}")
    if gate not in scorer_mod.GATES:
        raise ValueError(f"{key}: gate is one of {list(scorer_mod.GATES)}, got {gate!r}")
    if window in ("sliding", "lagged") and window_days is None:
        raise ValueError(f"{key}: the {window} window reads window_days, the accepted days it holds; give it")
    if window == "lagged" and lag_days is None:
        raise ValueError(f"{key}: the lagged window reads lag_days, how old a day must be to join the reference")
    if gate == "vote" and q_update is None:
        raise ValueError(f"{key}: the vote gate reads q_update, above which a domain is unusual; give it")


def _single(key: str, *, window, gate, window_days, lag_days, q_update, direction) -> StreamModel:
    _check(key, window=window, gate=gate, window_days=window_days, lag_days=lag_days, q_update=q_update)
    return StreamModel(key=key, members=((key, MEMBER_FORECASTERS[key]),), window=window, gate=gate,
                       window_days=window_days, lag_days=lag_days, q_update=q_update, direction=direction)


def median_forecaster(*, window: str, gate: str, window_days: int | None = None, lag_days: int | None = None,
                      q_update: float | None = None, direction: dict | None = None) -> StreamModel:
    """F-a: the reference median. Parameters: the module docstring."""
    return _single("median_forecaster", window=window, gate=gate, window_days=window_days, lag_days=lag_days,
                   q_update=q_update, direction=direction)


def median_weekend_forecaster(*, window: str, gate: str, window_days: int | None = None, lag_days: int | None = None,
                              q_update: float | None = None, direction: dict | None = None) -> StreamModel:
    """F-b: the reference median plus a weekend offset on a weekend window. Parameters: the module docstring."""
    return _single("median_weekend_forecaster", window=window, gate=gate, window_days=window_days, lag_days=lag_days,
                   q_update=q_update, direction=direction)


def forecaster_ensemble(*, members: list, window: str, gate: str, window_days: int | None = None,
                        lag_days: int | None = None, q_update: float | None = None,
                        direction: dict | None = None) -> StreamModel:
    """The ensemble: its members' feature scores averaged per feature over the members ready, under one gate.

    Raises
    ------
    ValueError
        Fewer than two members, a member named twice, a member that is no single-forecaster stream model.
    """
    names = list(members)
    if len(names) < 2 or len(set(names)) != len(names) or any(m not in MEMBER_FORECASTERS for m in names):
        raise ValueError(f"forecaster_ensemble: members are two or more of {list(MEMBER_FORECASTERS)}, each once; "
                         f"got {names!r}")
    _check("forecaster_ensemble", window=window, gate=gate, window_days=window_days, lag_days=lag_days,
           q_update=q_update)
    return StreamModel(key="forecaster_ensemble", members=tuple((m, MEMBER_FORECASTERS[m]) for m in names),
                       window=window, gate=gate, window_days=window_days, lag_days=lag_days, q_update=q_update,
                       direction=direction)


@dataclasses.dataclass(frozen=True)
class DirectionalContrastModel(StreamModel):
    """The directional contrast at one setting: a per-person detector on the
    median forecaster whose one domain is the contrast (module docstring).

    ``fits_across_people`` is false although its target is fitted across people: only on the peers (the field's sets,
    ``pretrain_fit`` and ``pretrain_select``), whom a state task never scores, as the common-mode term is, so
    the selection data stay ``task_fit`` ∪ ``task_select``. ``target_id`` is the target a kept round scored with
    (``models.novelty.experiment._keep``), recorded in its weightless ``spec.json`` (:meth:`weightless_facts`); it is no
    setting, so no round hashes it.
    """

    target_id: str | None = None

    def config(self, *, domains: t.Mapping[str, t.Sequence[str]], features: t.Sequence[str], min_history_days: int,
               reset_after_days: int, target: t.Any = None) -> scorer_mod.ScorerConfig:
        """The scorer's configuration (``scorer.ScorerConfig``) with its contrast (``scorer.Contrast``): the domain's
        features as positions in ``features``, *v* from this setting's direction (``contrast.direction_vector``) and
        ``target``, the peers' *T* for this setting's window (``contrast.fit_or_reuse``).

        Raises
        ------
        ValueError
            No ``target``, or not exactly one domain: the contrast scores one domain against a target.
        """
        from riseup.models.novelty import contrast as contrast_mod

        if target is None:
            raise ValueError("a directional contrast is configured with the peers' target fitted for its window "
                             "setting")
        if len(domains) != 1:
            raise ValueError(f"a directional contrast scores one domain, got {list(domains)}")
        base = super().config(domains=domains, features=features, min_history_days=min_history_days,
                              reset_after_days=reset_after_days)
        (_, named), = domains.items()
        names = list(features)
        held = scorer_mod.Contrast(positions=tuple(names.index(f) for f in named),
                                   v=contrast_mod.direction_vector(named, dict(self.direction or {})),
                                   target=tuple(tuple(float(x) for x in row) for row in target))
        return dataclasses.replace(base, contrast=held)

    def weightless_facts(self) -> dict[str, t.Any]:
        """What a kept round's weightless ``spec.json`` records beside its setting (``artifacts.save_model``): the
        target's id, when known."""
        return {} if self.target_id is None else {"contrast_target": self.target_id}


def directional_contrast(*, window: str, gate: str, window_days: int | None = None, lag_days: int | None = None,
                         q_update: float | None = None, direction: dict | None = None) -> DirectionalContrastModel:
    """The directional contrast (module docstring): the median forecaster's setting; its contrast is configured
    from the rung's domain and the peers' target."""
    from riseup.models.novelty import contrast as contrast_mod

    _check(contrast_mod.MODEL_KEY, window=window, gate=gate, window_days=window_days, lag_days=lag_days,
           q_update=q_update)
    return DirectionalContrastModel(key=contrast_mod.MODEL_KEY, members=((contrast_mod.MODEL_KEY,
                                                                           contrast_mod.FORECASTER),),
                                    window=window, gate=gate, window_days=window_days, lag_days=lag_days,
                                    q_update=q_update, direction=direction)


@dataclasses.dataclass(frozen=True)
class PopulationReferenceModel:
    """The population comparator at one setting (module docstring). ``output_kind`` is ``novelty``.

    ``fits_across_people`` is false although its table is fitted across people: it is fitted only on the peers (the
    split's ``pretrain_fit`` and ``pretrain_select`` people), whom a state task never scores, as the common-mode term
    is, and on no ``pretrain_held_out`` person, so the selection data stay ``task_fit`` ∪ ``task_select``
    (``experiment.selection_subsets``).
    """

    key: str = "population_reference"
    direction: t.Mapping[str, str] | None = None
    recent_days: int | None = None
    min_recent: int | None = None
    output_kind: str = "novelty"
    fits_across_people: bool = False

    def setting(self) -> dict[str, t.Any]:
        """The parameters its builder takes, as a weightless kept model records them (``artifacts.save_model``): the
        recent form's two only where given, so a comparator without them keeps its record."""
        recent = {} if self.recent_days is None else {"recent_days": self.recent_days, "min_recent": self.min_recent}
        return {**recent, "direction": dict(self.direction or {})}

    def config(self, *, domains: t.Mapping[str, t.Sequence[str]], features: t.Sequence[str], min_history_days: int,
               reset_after_days: int, field: t.Mapping[str, t.Any] | None = None,
               reference_id: str | None = None):
        """The comparator's configuration (``population_reference.Config``): the rung's domains, features and this
        setting's direction under the experiment's ``population_reference`` field (``field``) and its table's id
        (``reference_id``). ``min_history_days`` and ``reset_after_days`` are read by no comparator (it has no burn-in
        and never restarts) and taken so a round configures every stream model alike.

        Raises
        ------
        ValueError
            No ``field`` or no ``reference_id``: both decide what the round scores against.
        """
        from riseup.models.novelty import population_reference as reference_mod

        if field is None or reference_id is None:
            raise ValueError("the population comparator is configured with the experiment's population_reference field "
                             "and its table's id")
        recent = None if self.recent_days is None else reference_mod.Recent(self.recent_days, self.min_recent)
        return reference_mod.configure(field, reference_id=reference_id, domains=domains, features=features,
                                       direction=self.direction, recent=recent)


def population_reference(*, recent_days: int | None = None, min_recent: int | None = None,
                         direction: dict | None = None) -> PopulationReferenceModel:
    """The comparator (module docstring): no window, gate or search; ``direction`` the planner's. With ``recent_days``
    and ``min_recent``, a person's last days taken together (``population_reference.Recent``); without them, one day at a
    time.

    Raises
    ------
    ValueError
        One of the two without the other, or days that cannot hold the valid days asked of them.
    """
    from riseup.models.novelty import population_reference as reference_mod

    if (recent_days is None) != (min_recent is None):
        raise ValueError("population_reference: recent_days and min_recent are given together, or neither is, got "
                         f"recent_days {recent_days!r} and min_recent {min_recent!r}")
    if recent_days is not None:
        reference_mod.Recent(recent_days, min_recent)
    return PopulationReferenceModel(direction=direction, recent_days=recent_days, min_recent=min_recent)


@dataclasses.dataclass(frozen=True)
class RecentChangeModel:
    """The recent change at one setting (module docstring). ``output_kind`` is ``novelty``: how far the recent days sit
    from the usual ones, in the feature's declared direction."""

    recent_days: int
    usual_ends: int
    usual_days: int | None
    min_recent: int
    min_usual: int
    compare: str
    direction: t.Mapping[str, str] | None = None
    key: str = "recent_change"
    output_kind: str = "novelty"
    fits_across_people: bool = False

    def setting(self) -> dict[str, t.Any]:
        """The parameters its builder takes, as a weightless kept model records them (``artifacts.save_model``)."""
        return {"recent_days": self.recent_days, "usual_ends": self.usual_ends, "usual_days": self.usual_days,
                "min_recent": self.min_recent, "min_usual": self.min_usual, "compare": self.compare,
                "direction": dict(self.direction or {})}

    def config(self, *, domains: t.Mapping[str, t.Sequence[str]], features: t.Sequence[str], min_history_days: int,
               reset_after_days: int):
        """The detector's configuration (``recent_change.Config``): this setting, the rung's one feature and the task's
        states. ``features`` is the rung's whole list, which every stream model is given; one of them is read.

        Raises
        ------
        ValueError
            Other than one domain of one feature with a direction (``recent_change.check_rung``).
        """
        from riseup.models.novelty import change
        from riseup.models.novelty import recent_change as recent_mod

        direction = dict(self.direction or {})
        recent_mod.check_rung(self.key, list(domains.items()), direction)
        ((domain, (feature,)),) = domains.items()
        return recent_mod.Config(
            spans=change.Spans(recent_days=self.recent_days, usual_ends=self.usual_ends, usual_days=self.usual_days,
                               min_recent=self.min_recent, min_usual=self.min_usual),
            compare=self.compare, domain=str(domain), feature=str(feature), direction=direction[feature],
            min_history_days=int(min_history_days), reset_after_days=int(reset_after_days))


def recent_change(*, recent_days: int, usual_ends: int, usual_days: int | None, min_recent: int, min_usual: int,
                  compare: str, direction: dict | None = None) -> RecentChangeModel:
    """The recent change (module docstring): which days are recent and which usual (``change.Spans``), and how the two
    are compared (``recent_change.COMPARISONS``).

    Raises
    ------
    ValueError
        Stretches that overlap or cannot hold the days asked of them; an unknown comparison.
    """
    from riseup.models.novelty import change
    from riseup.models.novelty import recent_change as recent_mod

    change.Spans(recent_days=recent_days, usual_ends=usual_ends, usual_days=usual_days, min_recent=min_recent,
                 min_usual=min_usual)
    if compare not in recent_mod.COMPARISONS:
        raise ValueError(f"recent_change: compare is one of {list(recent_mod.COMPARISONS)}, got {compare!r}")
    return RecentChangeModel(recent_days=recent_days, usual_ends=usual_ends, usual_days=usual_days,
                             min_recent=min_recent, min_usual=min_usual, compare=compare, direction=direction)
