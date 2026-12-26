"""What the Study design and Models tabs need of the registries that no other module gives them: data, never a rule.

The dashboard may not reach ``riseup.models`` through ``viz`` (``tests/dashboard/test_import_purity.py``), and the
spec builder (``compose.py``) and the record readers (``readers.py``) have jobs of their own,
so the two tabs' own readings of the registries live here.
Each is one call to the function that decides it:

- :func:`protocols` -- the experiment protocols an analysis's preset allows (``analyses.preset_for``);
- :func:`unavailable` -- why each model of a list cannot run on a root (``registry.check_fit``'s three reasons:
  ``registry.UNAVAILABLE_REASONS``), or ``None`` where it can;
- :func:`rung_role` -- what a rung in a spec being composed is (``pipeline.rung_role``, the one rule), so the
  page never re-derives it;
- :func:`candidate_settings` -- how many candidate settings one round compares: each competing rung once per trial
  of its search (``models.search.n_candidates``), so Models ① counts them as the experiment does;
- :func:`settings` -- each parameter of a model's declared domain as the settings form shows it: its default, its
  domain in words, its kind and choices, whether it may be searched, and the choice that reads it
  (``models.domains.reads``: a setting read under one choice only, which the gate refuses when set under another);
- :func:`early_stopping_choices` -- what a network's early stopping may watch
  (``models.experiment.EARLY_STOPPING_ON``);
- :func:`respects_sessions` -- whether a task's windows stay inside one recording session
  (``models.tasks.units.RESPECT_SESSIONS``), so Study design measures the windows a task places;
- :func:`circadian_families` -- the feature families the daily-rhythm checks gate
  (``models.data.tabular.CIRCADIAN_FAMILIES``), so Models offers a feature set's families it can compute;
- :func:`source_parts` -- a table rung's source as plain data, read by the source grammar's one parser
  (``models.data.tabular.parse_source``), so Models says what a model reads in words without restating the grammar;
- :func:`label_source_columns` -- the participants columns a model of a study may not read
  (``models.experiment.demographics_target_columns``), so Models leaves out of its lists what the check would refuse.
"""

from __future__ import annotations

import dataclasses
import typing as t

__all__ = ["Setting", "candidate_settings", "circadian_families", "early_stopping_choices", "is_network",
           "label_source_columns", "protocols", "respects_sessions", "rung_role", "settings", "source_parts",
           "unavailable"]


def circadian_families() -> tuple[str, ...]:
    """The feature families the daily-rhythm checks gate: ``models.data.tabular.CIRCADIAN_FAMILIES``.

    A feature set whose windows are shorter than the days the daily rhythm needs holds no value in them
    (``windowing.classical.circadian_applies``), so the page offers them only where the set computes them.
    """
    from riseup.models.data import tabular

    return tuple(tabular.CIRCADIAN_FAMILIES)


def label_source_columns(root, preset: str, labelling: str | None, *, filesystem=None) -> tuple[str, ...]:
    """The participants columns a model of this study may not read: ``models.experiment.demographics_target_columns``.

    Empty where the label catalogue cannot be read: the page is still drawn, and the experiment's check says why.
    """
    from riseup.models import experiment as ex

    try:
        return tuple(ex.demographics_target_columns(root, preset, labelling, filesystem=filesystem))
    except (FileNotFoundError, ValueError):
        return ()


def selection_prevalence(task_kind: str) -> dict[str, bool]:
    """Each score a ``task_kind`` study may choose its best model by (``compose.selection_metrics``), with whether it
    depends on how common each group is (``analysis.metrics`` ``prevalence_dependent``).

    Such a score is reported only where the study names people drawn from the population
    (``compose.reported_metrics``), and may still choose the best model elsewhere: every model is judged on the same
    mix of groups.
    """
    from riseup.analysis.metrics import get_metric
    from riseup.experiments import compose

    return {name: bool(get_metric(name, task_kind).prevalence_dependent) for name in compose.selection_metrics(task_kind)}


def source_parts(text: str) -> dict[str, t.Any]:
    """A table rung's source as plain data, read by ``models.data.tabular.parse_source``: its ``kind``, its ``name``
    (a feature set's, a night set's), its ``families`` and ``named`` columns (a feature source's), its ``roles`` (a
    demographics source's ``{role: column}``) and its ``text`` as written. A source the parser refuses gives its
    ``text`` alone, with ``kind`` ``None``. Torch-free.

    ``features:S`` names no family and reads all three, so its ``families`` are all three (the parser's reading).
    """
    from riseup.models.data import tabular

    try:
        source = tabular.parse_source(text)
    except ValueError:
        return {"kind": None, "name": None, "families": (), "named": (), "roles": {}, "text": str(text)}
    return {"kind": source.kind, "name": source.name, "families": tuple(source.families),
            "named": tuple(source.named), "roles": dict(source.columns), "text": source.text}


def respects_sessions() -> bool:
    """Whether a task's windows stay inside one recording session: ``models.tasks.units.RESPECT_SESSIONS``.

    The unit grid places its windows with it (``tasks.units.unit_grid``), so a count of a task's windows on the page
    passes the same value.
    """
    from riseup.models.tasks import units as task_units

    return bool(task_units.RESPECT_SESSIONS)


def early_stopping_choices() -> tuple[str, ...]:
    """What a network's early stopping may watch (``models.experiment.EARLY_STOPPING_ON``), the default first."""
    from riseup.models import experiment as ex

    return tuple(sorted(ex.EARLY_STOPPING_ON, key=lambda v: v != ex.DEFAULT_EARLY_STOPPING_ON))


def protocols(analysis: str) -> tuple[str, ...]:
    """The protocols an analysis's preset allows, in its order (``analyses.preset_for``, ``Preset.protocols``).

    Empty for an analysis no task spec runs (``analyses.preset_for`` gives ``None``).
    """
    from riseup.models.tasks import analyses

    preset = analyses.preset_for(analyses.ANALYSES[analysis])
    return () if preset is None else tuple(preset.protocols)


def unavailable(models: t.Iterable[str], *, channels: t.Sequence[str] | None,
                epoch_length_s: int | None) -> dict[str, str | None]:
    """Why each model cannot run on a root with these ``channels`` at this resolution: ``registry.check_fit``'s answer.

    ``None`` where it can; otherwise one of ``registry.UNAVAILABLE_REASONS`` (``input_contract``, ``licence``,
    ``weights``).
    """
    from riseup.models import registry

    return {key: registry.check_fit(registry.MODELS.get(key), channels=channels, epoch_length_s=epoch_length_s)
            for key in models}


def rung_role(body: t.Mapping[str, t.Any]) -> str:
    """What a composed rung is in the results (``experiments.pipeline.rung_role``): ``reference``, ``learner`` or
    ``control``."""
    from riseup.experiments import pipeline

    return pipeline.rung_role(str(body.get("model")), permuted=bool(body.get("permute_targets")))


def candidate_settings(rungs: t.Mapping[str, t.Mapping[str, t.Any]]) -> int | None:
    """How many candidate settings one round of an experiment holding ``rungs`` compares on the people it chooses on.

    Each rung that competes in the overall choice (every one but a permutation control, :func:`rung_role`, as
    ``pipeline.choice_rungs`` reads it) counts once per trial of its search: ``models.search.n_candidates``, as
    ``models.experiment`` counts a job's trials, and one without a search.

    Returns
    -------
    int or None
        ``None`` while no rung is a learner (a trivial baseline alone: the models are still to choose).

    Raises
    ------
    ValueError
        Where a competing rung's search cannot be read as it stands, naming the rung: the models are chosen, but
        their number of candidates is unknown until the experiment's check, which says why, passes.
    """
    from riseup.models import search as search_mod

    roles = {name: rung_role(body) for name, body in rungs.items()}
    if "learner" not in roles.values():
        return None
    total = 0
    for name, body in rungs.items():
        if roles[name] == "control":
            continue
        if body.get("search") is None:
            total += 1
            continue
        try:
            total += int(search_mod.n_candidates(body["search"]))
        except (ValueError, TypeError, KeyError) as error:  # an unfinished or refused search
            raise ValueError(f"model {name!r}'s search cannot be read as it stands: {error}") from error
    return total


@dataclasses.dataclass(frozen=True)
class Setting:
    """One parameter of a model's domain, as the settings form shows it.

    Attributes
    ----------
    name : str
    default : Any
        The domain's default; ``None`` where it has none (:attr:`required`).
    required : bool
    domain : str
        The values it may take, in words (``domains.describe_domain``).
    description : str or None
        The domain's own description of it.
    kind : str
        ``"choice"`` (a list of named values: :attr:`choices`), ``"bool"``, ``"int"``, ``"float"`` (a number, or
        nothing where the domain allows ``null``) or ``"text"`` (anything else, written as JSON).
    choices : tuple
        A ``choice`` setting's values, in the domain's order.
    searchable : bool
        Whether a search may try several values of it: its domain holds more than one value, it is not an
        early-stopping switch (``models.search.SWITCHES``) and not an array model's epoch budget
        (``models.fit.ARRAY_FIT_SETTINGS``, fixed by every experiment).
    read_when : tuple or None
        ``(choice, values)``: the parameter whose value decides whether this one is read, and the values that read
        it (``models.domains.reads``); ``None`` when it is read whatever the choices.
    """

    name: str
    default: t.Any
    required: bool
    domain: str
    description: str | None
    kind: str
    choices: tuple
    searchable: bool
    read_when: tuple | None


def _kind(prop: t.Mapping[str, t.Any]) -> tuple[str, tuple]:
    """A JSON Schema property's kind for the form, and its choices."""
    if "enum" in prop:
        return "choice", tuple(prop["enum"])
    options = [o for o in prop.get("anyOf", [prop]) if o.get("type") != "null"]
    types = {o.get("type") for o in options}
    if len(options) == 1 and "enum" in options[0]:
        return "choice", tuple(options[0]["enum"])
    if types == {"boolean"}:
        return "bool", ()
    if types == {"integer"}:
        return "int", ()
    if types <= {"number", "integer"} and types:
        return "float", ()
    return "text", ()


def settings(model: str) -> list[Setting]:
    """Each parameter of ``model``'s declared domain (``ModelSpec.params_model``) as the form shows it, in its order.

    The parameters the engine supplies (``registry.INPUT_SHAPE_KWARGS``) never appear; a model declaring no domain
    has none. Torch-free.
    """
    from riseup.experiments import compose
    from riseup.models import domains, fit, registry
    from riseup.models import search as search_mod

    declared = registry.MODELS.get(model).spec.params_model
    if declared is None:
        return []
    properties = declared.model_json_schema().get("properties") or {}
    rules = domains.reads(declared)
    out = []
    for p in compose.parameters_of(model):
        if p.name in registry.INPUT_SHAPE_KWARGS:
            continue
        prop = properties.get(p.name) or {}
        kind, choices = _kind(prop)
        out.append(Setting(
            name=p.name, default=p.default, required=p.required, domain=p.domain,
            description=prop.get("description"), kind=kind, choices=choices,
            searchable=p.searchable and p.name not in search_mod.SWITCHES and p.name not in fit.ARRAY_FIT_SETTINGS,
            read_when=rules.get(p.name)))
    return out


def is_network(model: str) -> bool:
    """Whether a model reads the recordings themselves (an array model, a network): it asks what early stopping
    watches (``registry.ModelSpec.input_kind``)."""
    from riseup.models import registry

    spec = registry.MODELS.get(model).spec
    return spec is not None and spec.input_kind == "array"
