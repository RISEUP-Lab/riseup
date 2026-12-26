"""What a form composing an experiment may offer, and what a planned experiment holds: data, never a rule.

The dashboard's Study design and Models tabs compose a task spec and an experiment spec.
It holds no rule of its
own: every choice it offers is read from the registries that decide it, and
every spec it builds is checked by the loaders before it is written
(``riseup.experiments.specs``). This module is where those readings live,
because they reach both ``riseup.models`` (the model registry, the parameter
domains, the source grammar) and ``riseup.analysis`` (the metric registry),
and only this package may join the two (``tests/experiments/test_layering.py``):

- :func:`models_for` -- the models a rung of a task kind may name: those a
  ``--supervised`` listing gives (``registry.describe_models``) whose
  ``ModelSpec.task_kinds`` declare the kind;
- :func:`parameters_of` -- a model's parameters a rung may set or search, each
  with its default and its domain in words (``models.domains``);
- :func:`selection_metrics` -- the metrics a task kind may choose on, as the
  gate reads them (``experiments.gate``: selectable, and computed from scores);
- :func:`feature_sets`, :func:`refused_feature_sets` and :func:`source_text`
  -- the feature stores whose windows are a task's units and which a model
  reads, those it refuses whatever their windows (with why), and a source
  written in the grammar ``models.data.tabular.parse_source`` reads;
- :func:`disjoint_inputs` and :func:`night_conflicts` -- two rungs whose
  sources would give a column in common, written the way the loader asks
  (one ``features`` source per family, night sets by content), only where
  they collide; and the one clash nothing composes away, a night summary
  asked from two ``min_nights``;
- :data:`DEFAULT_FLOORS` and :data:`FIXED_FIELDS` -- what a composed spec
  holds that the form does not ask (below);
- :data:`EMBEDDING_FIXED`, :func:`embedding_set`, :data:`READOUT_FIXED` and
  :func:`readout_body` -- a frozen foundation model read by a small trained
  readout: the embedding set the page declares (each
  model's own summary output; every channel as recorded) and the
  rung reading it, ``logreg`` for groups and ``ridge`` for a number,
  each searched over a fixed grid of six values;
- :func:`plan_summary` -- a planned experiment (``experiments.prepare``) as
  plain data: its rounds, its fits, its people per class on each part or
  task set, and each embedding set's run and how far it is computed. The
  experiment runner adds it to a ``--dry-run``'s outcome record, where the
  page reads it.

**The spec builder** is what the
Study design and Models tabs build a spec with:

- :func:`analyses_for` -- what a root can answer: each analysis
  (``tasks.analyses``) on each label file, as ``tasks.support.check_analyses``
  answers it, with the analysis's words;
- :func:`search_template` -- a model's settings as commented YAML, every
  parameter at its default, written from its declared domain, with a
  commented example of a search; :func:`read_search` reads it back and runs
  **the experiment loader** on the experiment composed around it, returning
  the normalised search, the fixed parameters and the loader's refusal in its
  own words (one gate: the form view and the YAML view both pass through it);
- :func:`rung_body` takes any search (``params``, ``search``), and an array
  rung's ``early_stopping_on``;
- :func:`reported_metrics` -- what a composed experiment reports: every
  metric of the task kind that reads scores, wider than the selection menu
  (:func:`selection_metrics`), so nobody picks the test metric; with more
  than two groups, the metrics at each result's most likely group
  (:func:`most_likely_group_metrics`); and, once the form says where the
  cut-off between two groups comes from (a threshold policy), every metric
  computed at that cut-off;
- :func:`threshold_refusals` and :func:`threshold_objectives` -- where the
  cut-off may come from: each
  threshold policy, and each objective a ``tuned`` cut-off may make largest
  (as ``analysis.thresholds.parse_policy`` admits it), with **the
  experiment's gate's** refusal of it for the study under the design (a
  ``tuned`` cut-off under ``nested_cv`` with ``inner: "holdout"``, a policy
  on a task that is not binary, an objective depending on how common each
  group is where no representative sample is named), run on the experiment
  composed around it (``experiments.load``); :func:`extreme_objectives`,
  those it may never make largest, on any design;
- :func:`several_labels` -- the people holding several labels, counted
  before any model is chosen by the one definition the experiment record
  uses, so the count shown before a run is the record's after it.

**What the form does not ask** (:data:`FIXED_FIELDS`) is written at fixed values
a hand-written experiment would hold --
per-person weighting, the units' mean probability (a value task's mean value)
weighted by block length, the selection level ``person``, a bootstrap of 1000
resamples with seed 0 -- and shown, read only, beside the form; a user changes
them by editing the saved spec, as the Preprocess tab's advanced settings are
changed in a terminal. Where the cut-off between groups comes from (the
experiment's ``metrics.threshold_policy``) is not among them: the form asks it
for a binary task, nothing chosen in advance, and writes none (``null``) for
any other or when the answer is that no cut-off is set. The reported metrics
are :func:`reported_metrics`' when :func:`experiment_dict` is given the task,
the target alone otherwise.

**A clustering question** (the
labels under study chosen on the page) is composed by the same means:
:func:`clustering_task_dict` (everyone, or the people holding chosen states of
a label file, as classes), :func:`clustering_models` (the clustering learners,
the fit-only ones under ``descriptive`` alone: ``registry.FIT_ONLY_MODELS``),
:func:`clustering_selection_metrics` (a metric reading classes only with a
label file), :func:`clustering_rung_body` (a rung pooled as
:data:`CLUSTERING_FIXED` says, optionally choosing its own setting by a
label-free criterion) and :func:`clustering_experiment_dict` (its groupings
any state label files the user picks, none named here; the metrics reported
those a hand-written spec would report). :func:`clustering_scored_by` says
whether a selection metric scores a model (``gate.selection_unscored``, the one
definition), so the page can say which models will not compete; what is
refused for want of a score is the loaders' to say (``gate.check_selection``).
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

__all__ = [
    "CLUSTERING_FIXED",
    "CLUSTERING_LEVELS",
    "CLUSTERING_PRESET",
    "CONTROL_DRAWS",
    "DEFAULT_FLOORS",
    "EMBEDDING_FIXED",
    "READOUT_FIXED",
    "REFUSED_EARLIER_BUILD",
    "REFUSED_UNUSABLE_SIGNAL",
    "REPEATED_METRICS",
    "FIXED_FIELDS",
    "ANALYSIS_WORD_COLUMNS",
    "LEVELS",
    "Parameter",
    "SETTINGS_KEYS",
    "TASK_PRESET",
    "analyses_for",
    "asks_clustering",
    "clustering_experiment_dict",
    "clustering_floor",
    "clustering_models",
    "clustering_report",
    "clustering_rung_body",
    "clustering_scored_by",
    "clustering_selection_metrics",
    "clustering_task_dict",
    "control_body",
    "demographics_roles",
    "disjoint_inputs",
    "embedding_set",
    "experiment_dict",
    "extreme_objectives",
    "feature_families",
    "feature_sets",
    "floors_for",
    "models_for",
    "most_likely_group_metrics",
    "NightConflict",
    "NightRoot",
    "night_choices",
    "night_conflicts",
    "night_root",
    "night_set_limits",
    "parameter_values",
    "parameters_of",
    "refused_feature_sets",
    "plan_summary",
    "read_search",
    "readout_body",
    "reported_metrics",
    "rung_body",
    "search_template",
    "selection_metrics",
    "several_labels",
    "source_text",
    "target_kind_of",
    "task_dict",
    "task_kind",
    "threshold_objectives",
    "threshold_refusals",
]

#: The chance floor a composed experiment holds unless removed: the base-rate rung for a task
#: with classes, the mean for a value task. Each reads no input (``registry.NO_INPUT_MODELS``).
DEFAULT_FLOORS: dict[str, str] = {"classes": "dummy_prior", "value": "dummy_mean"}

#: The readout a frozen foundation model's vectors are read by, per target kind,
#: with the grid it is searched over on the model-selection set, read only on the page. Both learners
#: standardise their inputs and sum their loss over rows weighted to a mean of 1 (``fit.person_weights``); logistic
#: regression minimises the summed log-loss plus ``||w||^2 / (2 C)``, ridge the summed squared error plus
#: ``alpha ||w||^2``, so ``alpha`` runs over ``1 / C``'s six decades reversed: from almost no penalty to the strong one
#: a few people and thousands of numbers per window need. The curvatures differ, so the match is by decade, not exact.
#: Every value lies in ``models.domains``' (C > 0, alpha >= 0).
READOUT_FIXED: dict[str, tuple[str, dict[str, tuple[float, ...]]]] = {
    "classes": ("logreg", {"C": (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)}),
    "value": ("ridge", {"alpha": (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)}),
}

#: Each foundation model's settings as the page writes them (``foundation.catalogue.EMBEDDERS``' keys): its own
#: summary output, Chronos-2's and Chronos-3's ``reg`` token, MOMENT's mean (its only one), Mantis's ``cls`` token with
#: each gap filled by a straight line, since Mantis takes no mask, PAT's mean over its whole patches (its only one: the
#: published embedding, global average pooling over the encoder's output; PAT has no summary token), and TimesFM's
#: last patch, the only one its causal attention has read the whole window from (it has no summary token; the usual
#: embedding read of a causal decoder), with gaps filled by its makers' rule. A test holds the keys to the catalogue's.
EMBEDDING_FIXED: dict[str, dict[str, str]] = {
    "chronos2": {"pooling": "reg"},
    "chronos3_small": {"pooling": "reg"},
    "chronos3_tiny": {"pooling": "reg"},
    "moment_small": {"pooling": "mean"},
    "moment_base": {"pooling": "mean"},
    "moment_large": {"pooling": "mean"},
    "mantis_v2": {"pooling": "cls", "gap_fill": "linear"},
    "pat_small": {"pooling": "mean"},
    "pat_medium": {"pooling": "mean"},
    "pat_large": {"pooling": "mean"},
    "timesfm_2p5": {"pooling": "last", "gap_fill": "linear"},
}

#: The experiment fields the form does not ask, per target kind, at fixed values
#: (module docstring). ``metrics.report`` is the target, set by
#: :func:`experiment_dict`. The threshold policy is not here: the form asks it for a binary task (module docstring).
FIXED_FIELDS: dict[str, dict[str, t.Any]] = {
    "classes": {"weighting": "per_person",
                "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
                "bootstrap": {"n": 1000, "seed": 0}, "selection_level": "person"},
    "value": {"weighting": "per_person",
              "level_aggregation": {"units": "mean_value", "blocks": "length_weighted"},
              "bootstrap": {"n": 1000, "seed": 0}, "selection_level": "person"},
}


def target_kind_of(task_kind: str) -> str:
    """``"value"`` for a regression task, ``"classes"`` for a binary or multiclass one."""
    from riseup.models import registry

    return "value" if task_kind in registry.REGRESSION_TASK_KINDS else "classes"


def models_for(task_kind: str) -> dict[str, dict[str, t.Any]]:
    """The models a rung of a ``task_kind`` task may name, as ``registry.describe_models`` describes them.

    Those fitted on labels (``riseup.run.learners --supervised``) whose
    ``ModelSpec.task_kinds`` declare ``task_kind`` -- the admission rule
    ``models.experiment`` refuses a rung by -- each with ``floor``: whether it
    reads no input (a chance floor, ``registry.NO_INPUT_MODELS``).
    """
    from riseup.models import registry

    out = {}
    for key, described in registry.describe_models().items():
        spec = registry.MODELS.get(key).spec
        if described["needs_labels"] and spec is not None and task_kind in spec.task_kinds:
            out[key] = {**described, "floor": key in registry.NO_INPUT_MODELS}
    return out


def floors_for(task_kind: str) -> list[str]:
    """The chance floors a ``task_kind`` task may hold (models reading no input), the default first."""
    floors = [k for k, d in models_for(task_kind).items() if d["floor"]]
    default = DEFAULT_FLOORS[target_kind_of(task_kind)]
    return sorted(floors, key=lambda k: (k != default, k))


@dataclasses.dataclass(frozen=True)
class Parameter:
    """One parameter a rung may set or search.

    Attributes
    ----------
    name : str
    default : Any
        The builder's own default (``models.domains``), ``None`` where it has none.
    required : bool
        No default: a value must be given (an array model's ``max_epochs``).
    domain : str
        The values it may take, in words (``domains.describe_domain``).
    searchable : bool
        Whether its domain holds more than one value (``domains.fixed``).
    """

    name: str
    default: t.Any
    required: bool
    domain: str
    searchable: bool


def parameters_of(model: str) -> list[Parameter]:
    """A model's parameters, from its declared domain (``ModelSpec.params_model``); none where it declares none."""
    from riseup.models import domains, registry

    declared = registry.MODELS.get(model).spec.params_model
    if declared is None:
        return []
    out = []
    for name, field in declared.model_fields.items():
        required = field.is_required()
        out.append(Parameter(name=name, default=None if required else field.default, required=required,
                             domain=domains.describe_domain(declared, name),
                             searchable=not domains.fixed(declared, name)))
    return out


def parameter_values(text: str) -> list[t.Any]:
    """The values typed for a parameter, comma-separated, each read as JSON: ``"0.01, 0.1, 1"`` -> ``[0.01, 0.1, 1]``.

    A word that is not JSON is kept as text (``lbfgs``); ``null``, ``true`` and
    ``false`` are JSON's. Whether a value fits the parameter is the loader's
    to say (its domain), never this function's.
    """
    values = []
    for item in (part.strip() for part in str(text).split(",")):
        if not item:
            continue
        try:
            values.append(json.loads(item))
        except json.JSONDecodeError:
            values.append(item)
    return values


def selection_metrics(task_kind: str) -> list[str]:
    """The metrics a ``task_kind`` task may be chosen on: selectable and computed from scores (the gate's rule)."""
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.metrics.registry import SCORES, metric_names

    out = []
    for name in metric_names(task_kind):
        metric = get_metric(name.replace("<class>", "x"), task_kind)
        if metric.selectable and metric.reads == SCORES and "<class>" not in name:
            out.append(name)
    return out


#: Why a model refuses a feature store whose windows are a task's units (``models.data.tabular.check_store``): it
#: was swept from another build of the canonical tables than the root's current one
#: (``tabular.store_from_other_build``) ...
REFUSED_EARLIER_BUILD: str = "earlier_build"
#: ... or it summarises a signal the root declares unusable (``tabular.store_unusable_signal``).
REFUSED_UNUSABLE_SIGNAL: str = "unusable_signal"


def _unit_stores(root, *, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
                 filesystem) -> dict[str, str | None]:
    """The complete feature stores whose windows are a task's units, by name, each with why a model refuses it
    (``None`` where it reads it)."""
    from riseup.models.data import tabular
    from riseup.models.tasks import units as task_units
    from riseup.preprocessing.io import features

    wanted = (epoch_length_s, length, step_size, max_gap_days, task_units.RESPECT_SESSIONS)
    out: dict[str, str | None] = {}
    for slug in features.list_feature_sets(root, filesystem=filesystem):
        config = features.read_config(root, slug, filesystem=filesystem) or {}
        if tuple(config.get(k) for k in ("epoch_length_s", "length", "step_size", "max_gap_days",
                                         "respect_sessions")) != wanted:
            continue
        if not features.is_feature_store_complete(root, slug, filesystem=filesystem):
            continue
        if tabular.store_unusable_signal(root, config, filesystem=filesystem) is not None:
            out[slug] = REFUSED_UNUSABLE_SIGNAL
        elif tabular.store_from_other_build(root, config, filesystem=filesystem) is not None:
            out[slug] = REFUSED_EARLIER_BUILD
        else:
            out[slug] = None
    return out


def feature_sets(root, *, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
                 filesystem=None) -> list[str]:
    """The complete feature stores on ``root`` whose windows are a task's units, and which a model reads.

    Matched on every window setting ``models.data.tabular.check_store`` compares: the resolution, length, step and
    gap budget, and ``respect_sessions`` equal to the task's (``models.tasks.units.RESPECT_SESSIONS``); a store it
    refuses whatever its windows (:func:`refused_feature_sets`) is left out. So a store listed here is one planning
    accepts. Read from the store listing and each store's ``config.json`` (``io.features``); a store swept over one
    set of a split is checked against the task's split when the experiment is planned.
    """
    return [slug for slug, refused in _unit_stores(
        root, epoch_length_s=epoch_length_s, length=length, step_size=step_size, max_gap_days=max_gap_days,
        filesystem=filesystem).items() if refused is None]


def refused_feature_sets(root, *, epoch_length_s: int, length: int, step_size: int, max_gap_days: int,
                         filesystem=None) -> dict[str, str]:
    """The complete feature stores whose windows are a task's units but which a model refuses, each with why.

    The windows are matched as :func:`feature_sets` matches them, and the reason is the model's own
    (``models.data.tabular.check_store``): :data:`REFUSED_UNUSABLE_SIGNAL` for a store over a signal the root declares
    unusable, else :data:`REFUSED_EARLIER_BUILD` for one swept from another build of the canonical tables than the
    root's last recorded one, finished or not (``tabular.store_from_other_build``; nothing recorded on either side is
    unknown, never out of date). A page offering feature sets marks these,
    with the reason, rather than leaving them out without a word.
    """
    return {slug: refused for slug, refused in _unit_stores(
        root, epoch_length_s=epoch_length_s, length=length, step_size=step_size, max_gap_days=max_gap_days,
        filesystem=filesystem).items() if refused is not None}


def source_text(kind: str, *, name: str | None = None, families: t.Sequence[str] = (),
                columns: t.Sequence[str] = (), roles: t.Mapping[str, str] | None = None) -> str:
    """A table rung's source, written in the grammar ``models.data.tabular.parse_source`` reads, and read back by it.

    ``features:<store>[families and columns]``, ``window_qc:<store>``,
    ``demographics[role=column,...]``, ``nights:<set>``, ``embeddings:<set>``, ``calendar``.

    Raises
    ------
    ValueError
        The parser's refusal of what was composed.
    """
    from riseup.models.data import tabular

    if kind == "features":
        picked = [*families, *columns]
        text = f"features:{name}" + (f"[{','.join(picked)}]" if picked else "")
    elif kind in ("window_qc", "nights", "embeddings"):
        text = f"{kind}:{name}"
    elif kind == "demographics":
        text = "demographics[" + ",".join(f"{role}={column}" for role, column in (roles or {}).items()) + "]"
    else:
        text = kind
    tabular.parse_source(text)
    return text


#: The task preset a composed task names: the one built (``models.tasks.presets``; ``tasks.spec.BUILT_TASKS``).
TASK_PRESET: str = "trait_supervised"

#: The levels a composed task offers, per target kind, in words: whose score is one row (person or session).
LEVELS: dict[str, dict[str, str]] = {
    "classes": {"participant": "one score per person", "session": "one score per recording session"},
    "value": {"session": "one score per recording session"},
}

#: How many draws a permutation control takes unless told otherwise: the least the reading counts as full
#: (``analysis.permutation``: fewer than 20 are marked weak), seeds 0-19.
CONTROL_DRAWS: int = 20


def task_kind(n_classes: int, target_kind: str) -> str:
    """The task kind a spec with ``n_classes`` classes of ``target_kind`` asks (``tasks.targets.task_kind``)."""
    from riseup.models.tasks import targets

    return targets.task_kind(n_classes, target_kind=target_kind)


def task_dict(
    *,
    labelling: str,
    labelling_mode: str,
    level: str,
    unit: t.Mapping[str, int],
    split: str,
    target_kind: str,
    classes: t.Mapping[str, t.Sequence[str]] | None = None,
    positive_class: str | None = None,
    representative: t.Any = None,
    mixed_participants: str | None = None,
) -> dict[str, t.Any]:
    """A task spec's content from the form's choices, as a user writes one by hand. Checked by the loader, not here.

    A value task names no class field (each is refused there); the target rule
    is the preset's (``whole_unit_in_one_state``, ``value_of_unit``), so it is
    not written.
    """
    out: dict[str, t.Any] = {"task": TASK_PRESET}
    if target_kind == "value":
        out["target_kind"] = "value"
    out.update({"labelling": labelling, "labelling_mode": labelling_mode, "level": level})
    if target_kind != "value":
        out["classes"] = {name: list(states) for name, states in (classes or {}).items()}
        if positive_class is not None:
            out["positive_class"] = positive_class
    out["unit"] = {k: int(unit[k]) for k in ("epoch_length_s", "length", "step_size", "max_gap_days")}
    out["split"] = split
    if representative is not None:
        out["representative"] = representative
    if target_kind != "value" and mixed_participants is not None:
        out["mixed_participants"] = mixed_participants
    return out


def feature_families() -> dict[str, tuple[str, ...]]:
    """The families a ``features`` source may name, and their columns (``models.data.tabular.FEATURE_FAMILIES``)."""
    from riseup.models.data import tabular

    return dict(tabular.FEATURE_FAMILIES)


def demographics_roles() -> dict[str, tuple[str, ...]]:
    """The roles a ``demographics[...]`` source names, each with the participants-column kinds it reads.

    ``tabular.DEMOGRAPHICS_KINDS``; a source names ``age`` or ``birth_year``,
    ``sex``, or one of each (``tabular.DEMOGRAPHICS_FORMS``).
    """
    from riseup.models.data import tabular

    return dict(tabular.DEMOGRAPHICS_KINDS)


def night_choices() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The ``intervals`` columns a night set may summarise and the statistics it may take (``windowing.nights``)."""
    from riseup.preprocessing.windowing import nights

    return tuple(nights.NIGHT_COLUMNS), tuple(nights.NIGHT_STATISTICS)


def night_set_limits(unit_length: int):
    """What a night set may ask of windows ``unit_length`` days long: ``models.experiment.night_set_limits``, the
    planning check's own rule (the statistics the windows cannot give, each with why, and the largest
    ``min_nights``), so a form offers nothing planning would refuse.

    Returns
    -------
    models.experiment.NightSetLimits
    """
    from riseup.models import experiment

    return experiment.night_set_limits(unit_length)


class NightRoot(t.NamedTuple):
    """What a dataset root says of the nights a night set reads (:func:`night_root`).

    ``unusable``: the ``intervals`` columns the root declares unusable, each with the reason; ``problem``: why no
    night set can be read on the root as it stands (its description file malformed, its intervals table not
    complete), in the library's words, or ``None``.
    """

    unusable: dict[str, str]
    problem: str | None


def night_root(root, *, filesystem=None) -> NightRoot:
    """The two planning refusals of a night set that are the root's, read before a form offers one: the columns it
    declares unusable (``canonical.dataset_unusable_columns``) and whether its intervals table is complete
    (``models.data.tabular.check_intervals``). Never raises: what the library refuses is ``problem``."""
    from riseup.models.data import tabular
    from riseup.preprocessing.io import canonical

    try:
        unusable = dict(canonical.dataset_unusable_columns(root, filesystem=filesystem).get("intervals", {}))
    except ValueError as error:
        return NightRoot({}, str(error))
    try:
        tabular.check_intervals(root, filesystem=filesystem)
    except ValueError as error:
        return NightRoot(unusable, str(error))
    return NightRoot(unusable, None)


def rung_body(model: str, *, sources: t.Sequence[str] = (), channels: t.Sequence[str] = (),
              values: t.Mapping[str, t.Sequence[t.Any]] | None = None, search_seed: int = 0,
              params: t.Mapping[str, t.Any] | None = None, search: t.Mapping[str, t.Any] | None = None,
              early_stopping_on: str | None = None) -> dict[str, t.Any]:
    """A rung's content, from its fixed ``params`` and any ``search``, or from typed ``values``.

    Two ways, never both:

    - ``params`` and ``search`` (:func:`read_search`'s two halves): the
      parameters fixed, and any search, normalised (``models.search.normalise``,
      what a run records) or as a search file writes it. A normalised search is
      written back as a search file (``models.search.as_written``), since the
      loader reads that form and records the normalised one;
    - ``values``: a parameter given one value is fixed,
      several are a grid search over them with ``search_seed``.

    ``early_stopping_on`` is an array rung's field
    (``models.experiment.EARLY_STOPPING_ON``), written only when given.
    Whether each value fits its parameter's domain is the loader's to say.

    Raises
    ------
    ValueError
        ``values`` given with ``params`` or ``search``.
    """
    from riseup.models import registry
    from riseup.models import search as search_mod

    if values and (params or search):
        raise ValueError("a rung's settings are typed values, or fixed params with a search: not both")
    body: dict[str, t.Any] = {"model": model}
    if registry.MODELS.get(model).spec.input_kind == "array":
        body["channels"] = list(channels)
    else:
        body["sources"] = list(sources)
    fixed = {name: list(v)[0] for name, v in (values or {}).items() if len(list(v)) == 1}
    grid = {name: {"values": list(v)} for name, v in (values or {}).items() if len(list(v)) > 1}
    fixed.update(dict(params or {}))
    if fixed:
        body["params"] = fixed
    if grid:
        body["search"] = {"method": "grid", "seed": int(search_seed), "parameters": grid}
    elif search:
        # A normalised search is written back as a search file; a search file's mapping is copied; a path is kept.
        if isinstance(search, t.Mapping):
            body["search"] = (search_mod.as_written(search) if isinstance(search.get("space"), list)
                              else json.loads(json.dumps(dict(search))))
        else:
            body["search"] = search
    if early_stopping_on is not None:
        body["early_stopping_on"] = early_stopping_on
    return body


def embedding_set(embedder: str, *, channels: t.Sequence[str]) -> dict[str, t.Any]:
    """An embedding set as the page declares it (``models.experiment.EmbeddingSet``'s fields): the model's settings
    from :data:`EMBEDDING_FIXED`, and every channel as recorded (``"raw"``), each model's reference usage. What
    happens to the scale then is each model's own: Chronos-2 and MOMENT rescale each series themselves
    (``RESCALES_INPUT``), and so does TimesFM, patch by patch with the running mean and spread before it; MantisV2
    and Chronos-3 read it as recorded, its level and spread read on purpose (each patch's for MantisV2, each series'
    for Chronos-3's frame token); PAT is standardised
    with statistics fitted on the people each job is fitted on (``FITTED_INPUT``). The loader checks it
    (``models.experiment.load_experiment``).

    Raises
    ------
    KeyError
        An embedder :data:`EMBEDDING_FIXED` does not hold.
    """
    return {"embedder": embedder, "params": dict(EMBEDDING_FIXED[embedder]), "channels": list(channels),
            "transforms": {channel: "raw" for channel in channels}}


def readout_body(target_kind: str, set_name: str) -> dict[str, t.Any]:
    """The rung reading an embedding set: :data:`READOUT_FIXED`'s learner for ``target_kind`` (``"classes"`` or
    ``"value"``), searched over its grid (a grid search, seed 0; the plan counts six trials)."""
    model, grid = READOUT_FIXED[target_kind]
    return rung_body(model, sources=[source_text("embeddings", name=set_name)],
                     values={name: list(values) for name, values in grid.items()})


class NightConflict(t.NamedTuple):
    """One summary of a night measure that two models ask from a different number of nights
    (:func:`night_conflicts`): ``asks`` is ``(model's name in the experiment, min_nights)`` per model, in the
    experiment's order."""

    column: str
    statistic: str
    asks: tuple[tuple[str, int], ...]


def _night_set_cells(body: t.Any) -> list[tuple[str, str]] | None:
    """A night set's (column, statistic) pairs in its columns' order, or ``None`` where its body is not one the
    loader would read (left for the loader to refuse)."""
    if not isinstance(body, t.Mapping):
        return None
    columns, statistics, min_nights = body.get("columns"), body.get("statistics"), body.get("min_nights")
    if (not isinstance(columns, list) or not isinstance(statistics, list) or isinstance(min_nights, bool)
            or not isinstance(min_nights, int) or not all(isinstance(v, str) for v in [*columns, *statistics])):
        return None
    return [(c, s) for c in columns for s in statistics]


def _nights_read(rungs: t.Mapping[str, t.Mapping[str, t.Any]],
                 night_sets: t.Mapping[str, t.Any] | None) -> dict[str, list[tuple[str, str]]]:
    """Each night set a rung reads (``nights:<set>``) that ``night_sets`` declares readably -> its cells."""
    out: dict[str, list[tuple[str, str]]] = {}
    for body in rungs.values():
        for text in body.get("sources") or []:
            if isinstance(text, str) and text.startswith("nights:"):
                name = text.split(":", 1)[1]
                cells = _night_set_cells((night_sets or {}).get(name))
                if cells is not None:
                    out.setdefault(name, cells)
    return out


def night_conflicts(rungs: t.Mapping[str, t.Mapping[str, t.Any]],
                    night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None) -> list[NightConflict]:
    """The summaries of a night measure that two models ask from a different ``min_nights``. **Pure.**

    Every rung's sources are assembled into one table, so ``night__TST__mean`` exists once in an experiment
    (``models.experiment._check_family_overlap``): two models asking it from the same number of nights read one
    shared set (:func:`disjoint_inputs`); from different numbers they ask two different columns under one name,
    which the library refuses and nothing here can compose away. A permutation control asks what its model asks
    and is not named.
    """
    asked: dict[tuple[str, str], dict[str, int]] = {}
    read = _nights_read(rungs, night_sets)
    for rung, body in rungs.items():
        if body.get("permute_targets"):
            continue
        for text in body.get("sources") or []:
            name = text.split(":", 1)[1] if isinstance(text, str) and text.startswith("nights:") else None
            for cell in read.get(name, ()):
                asked.setdefault(cell, {}).setdefault(rung, int(night_sets[name]["min_nights"]))
    return [NightConflict(column, statistic, tuple(by_rung.items()))
            for (column, statistic), by_rung in asked.items() if len(set(by_rung.values())) > 1]


def disjoint_inputs(rungs: t.Mapping[str, t.Mapping[str, t.Any]],
                    night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
                    ) -> tuple[dict[str, dict[str, t.Any]], dict[str, dict[str, t.Any]]]:
    """The rungs and night sets with no column given by two sources, each rung reading the columns it read. **Pure.**

    Every rung's sources are assembled into one table, so the library refuses two ``features`` sources of one
    store, or two night sets, that give a column in common (``models.experiment._check_family_overlap``), and names
    the remedy: disjoint sources, the broader rung naming several. This is that remedy, applied **only where two
    rungs collide**, so an experiment with no overlap is written exactly as its rungs give it (the same spec, the
    same experiment id):

    - **a feature set** two of whose sources (of different text) share a column: every ``features`` source of that
      store is written as one source per family, families sorted, then one per column named on its own
      (``features:S[cosinor,descriptive]`` -> ``features:S[cosinor]``, ``features:S[descriptive]``). Two rungs'
      sources of the store are then the same text, which the library reads once, or disjoint. The columns, their
      order and their values are the rung's own (each circadian column is gated by its store's ``qc_pass`` whichever
      source names it);
    - **night sets** of different names giving a column in common: each such set is written as one set per measure
      and summary, named by its content (``TST.mean.min4``: ``columns`` ``["TST"]``, ``statistics`` ``["mean"]``,
      ``min_nights`` 4), in the set's order, so two rungs asking the same summary from the same number of nights
      read one set. Asked from different numbers they still collide (:func:`night_conflicts`); that is the
      library's to refuse.

    Applied to its own output it changes nothing. A column named on its own beside its family in another rung
    (``features:S[IS]``, ``features:S[nonparametric]``), which no form composes, is left to the library.
    """
    from riseup.models.data import tabular

    def parsed(text: t.Any):
        try:
            source = tabular.parse_source(text)
        except ValueError:
            return None
        return source if source.kind == "features" else None

    by_store: dict[str, dict[str, t.Any]] = {}
    for body in rungs.values():
        for text in body.get("sources") or []:
            source = parsed(text)
            if source is not None:
                by_store.setdefault(source.name, {}).setdefault(source.text, source)
    pieces: dict[str, list[str]] = {}
    for store, sources in by_store.items():
        found = list(sources.values())
        if any(set(a.feature_columns) & set(b.feature_columns) for i, a in enumerate(found) for b in found[i + 1:]):
            for source in found:
                pieces[source.text] = [f"features:{store}[{item}]" for item in (*source.families, *source.named)]

    read = _nights_read(rungs, night_sets)
    colliding = {name for name, cells in read.items()
                 if any(other != name and set(cells) & set(theirs) for other, theirs in read.items())}
    sets = {name: dict(body) for name, body in (night_sets or {}).items() if name not in colliding}
    for name in colliding:
        k = int(night_sets[name]["min_nights"])
        pieces[f"nights:{name}"] = []
        for column, statistic in read[name]:
            piece = f"{column}.{statistic}.min{k}"
            sets[piece] = {"columns": [column], "statistics": [statistic], "min_nights": k}
            pieces[f"nights:{name}"].append(f"nights:{piece}")

    out: dict[str, dict[str, t.Any]] = {}
    for name, body in rungs.items():
        out[name] = dict(body)
        if pieces and body.get("sources"):
            out[name]["sources"] = [piece for text in body["sources"]
                                    for piece in (pieces.get(text, [text]) if isinstance(text, str) else [text])]
    return out, sets


def control_body(body: t.Mapping[str, t.Any], *, n_draws: int = CONTROL_DRAWS) -> dict[str, t.Any]:
    """A rung's permutation control: the same rung, fitted on each person's class shuffled, once per draw."""
    return {**dict(body), "permute_targets": "persons", "seeds": list(range(int(n_draws)))}


def experiment_dict(
    *,
    target_kind: str,
    protocol: str,
    inner: str | None,
    seed: int,
    metric: str,
    rungs: t.Mapping[str, t.Mapping[str, t.Any]],
    night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
    description: str | None = None,
    task: t.Mapping[str, t.Any] | None = None,
    threshold_policy: t.Mapping[str, t.Any] | None = None,
    embedding_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
) -> dict[str, t.Any]:
    """An experiment spec's content from the form's choices and :data:`FIXED_FIELDS`; its ``task`` is set on writing.

    ``metrics.report`` is :func:`reported_metrics` of ``task``, the rungs and
    ``threshold_policy`` (every metric of the task kind that reads scores,
    and with a policy every one computed at its cut-off, never a user's pick)
    when ``task`` (the task spec's content) is given; without it, the selection
    ``metric`` alone.
    ``metrics.threshold_policy`` is ``threshold_policy`` as given
    (``analysis.thresholds``' form, e.g. ``{"policy": "train_prevalence"}``),
    ``None`` when no cut-off is set. Under ``single_split`` a ``tuned`` one
    leaves ``refit`` unwritten, so the loader resolves it to ``false``.
    ``night_sets`` and ``embedding_sets`` (:func:`embedding_set`) are written
    only when given, as the rungs reading them need. Where two rungs' sources
    would give a column in common, the rungs and night sets are written
    disjoint (:func:`disjoint_inputs`); otherwise exactly as given.

    Checked by nothing here: ``riseup.experiments.specs.check_specs`` is the check.

    Raises
    ------
    ValueError
        A ``task`` its loader refuses (``tasks.spec.TaskSpecError``).
    """
    fixed = FIXED_FIELDS[target_kind]
    rungs, night_sets = disjoint_inputs(rungs, night_sets)
    policy = None if threshold_policy is None else dict(threshold_policy)
    report = [metric] if task is None else reported_metrics(task, rungs, threshold_policy=policy)
    out: dict[str, t.Any] = {}
    if description:
        out["description"] = description
    out.update({
        "task": None,
        "protocol": protocol,
        **({"inner": inner} if inner is not None else {}),
        "weighting": fixed["weighting"],
        "level_aggregation": dict(fixed["level_aggregation"]),
        "rungs": {name: dict(body) for name, body in rungs.items()},
        "selection": {"metric": metric, "level": fixed["selection_level"]},
        "metrics": {"report": report, "threshold_policy": policy},
        "bootstrap": dict(fixed["bootstrap"]),
        "seed": int(seed),
    })
    if night_sets:
        out["night_sets"] = {name: dict(body) for name, body in night_sets.items()}
    if embedding_sets:
        out["embedding_sets"] = {name: json.loads(json.dumps(dict(body))) for name, body in embedding_sets.items()}
    return out


# --- a clustering question --------------------------------------------------------------------------------------------

#: The task preset a composed clustering task names: the clustering question (``models.tasks.presets``).
CLUSTERING_PRESET: str = "trait_unsupervised"

#: The levels a composed clustering task offers, in words: whose one cluster is one row.
CLUSTERING_LEVELS: dict[str, str] = {"participant": "one cluster per person",
                                     "session": "one cluster per recording session"}

#: What a composed clustering experiment holds that the form does not ask, at fixed values: no weighting (a clustering scores each key once),
#: each key's one value, the selection level ``person``, a bootstrap of 1000 resamples with seed 0, no threshold,
#: and each rung pooling its key's units by their ``mean``.
CLUSTERING_FIXED: dict[str, t.Any] = {
    "weighting": "none",
    "level_aggregation": {"units": "key_value", "blocks": "mean"},
    "bootstrap": {"n": 1000, "seed": 0}, "selection_level": "person", "threshold_policy": None, "pool": "mean",
}


def asks_clustering(task: t.Mapping[str, t.Any]) -> bool:
    """Whether a task spec asks the clustering question, as its loader reads it (``TaskSpec.clustering``).

    Raises
    ------
    ValueError
        A task the loader refuses (``tasks.spec.TaskSpecError``).
    """
    from riseup.models.tasks import spec as task_spec

    return task_spec.load(dict(task)).clustering


def clustering_models(protocol: str | None) -> dict[str, dict[str, t.Any]]:
    """The models a clustering rung may name under ``protocol``, as ``registry.describe_models`` describes them.

    Those whose ``ModelSpec.task_kinds`` declare ``clustering``, each with
    ``floor`` (it reads no input); a model that assigns only the keys it was
    fitted on (``registry.FIT_ONLY_MODELS``: Ward) under ``descriptive`` alone,
    the protocol admitting it.
    """
    from riseup.models import registry
    from riseup.models import schema

    out = {}
    for key, described in registry.describe_models().items():
        spec = registry.MODELS.get(key).spec
        if spec is None or schema.CLUSTERING not in spec.task_kinds:
            continue
        if key in registry.FIT_ONLY_MODELS and protocol != "descriptive":
            continue
        out[key] = {**described, "floor": key in registry.NO_INPUT_MODELS}
    return out


def clustering_floor() -> str:
    """The clustering floor: the clustering model reading no input (``dummy_cluster``)."""
    (floor,) = [k for k, d in clustering_models("descriptive").items() if d["floor"]]
    return floor


def clustering_selection_metrics(*, labelled: bool) -> list[str]:
    """The metrics a clustering experiment, or a rung's own setting, may be chosen on.

    The gate's (:func:`selection_metrics`); without a label file only the
    label-free ones, which the fitted model reports (``Metric.model_reported``):
    a metric reading the classes has none to read.
    """
    from riseup.analysis.metrics import get_metric
    from riseup.models import schema

    names = selection_metrics(schema.CLUSTERING)
    return [n for n in names if labelled or get_metric(n, schema.CLUSTERING).model_reported]


def clustering_scored_by(model: str, metric: str) -> bool:
    """Whether a clustering model's fit gives ``metric`` a value to be chosen by:
    ``experiments.gate.selection_unscored``, the one definition, asked of a clustering.

    A model the metric does not score is still fitted and scored on the metrics
    it gives; it does not compete for the choice. What the loaders then refuse
    is theirs to say (``gate.check_selection``): a search with nothing to rank
    its settings by, and a metric that scores none of the models the choice is
    made among.

    Parameters
    ----------
    model : str
        A clustering model's registry key.
    metric : str
        A metric of the clustering task kind.

    Returns
    -------
    bool
    """
    from riseup.experiments import gate
    from riseup.models import schema

    return gate.selection_unscored(model, metric, task_kind=schema.CLUSTERING) is None


def clustering_report(*, labelled: bool, n_classes: int, protocol: str | None) -> list[str]:
    """The metrics a composed clustering experiment reports.

    Its label-free criteria always (``analysis.metrics.clustering.LABEL_FREE``:
    each read where its model reports it); with a label file ``ami`` and
    ``ari``; and with two classes, under a protocol that identifies the
    positive cluster on selection data (not ``descriptive``),
    ``cluster_auroc``.
    """
    from riseup.analysis.metrics import clustering as clustering_metrics

    out = []
    if labelled:
        out += ["ami", "ari"]
        if n_classes == 2 and protocol not in (None, "descriptive"):
            out.append("cluster_auroc")
    return out + list(clustering_metrics.LABEL_FREE)


def clustering_task_dict(
    *,
    labelling: str | None,
    labelling_mode: str | None,
    level: str,
    unit: t.Mapping[str, int],
    split: str | None,
    classes: t.Mapping[str, t.Sequence[str]] | None = None,
    positive_class: str | None = None,
    representative: t.Any = None,
    mixed_participants: str | None = None,
) -> dict[str, t.Any]:
    """A clustering task spec's content from the form's choices. Checked by the loader, not here.

    ``labelling`` ``None`` asks of everyone with recordings (every result
    unvalidated); a label file and its classes ask of the people holding those
    states, the clusters then read against the classes.
    """
    out: dict[str, t.Any] = {"task": CLUSTERING_PRESET, "labelling": labelling}
    if labelling is not None:
        out["labelling_mode"] = labelling_mode
    out["level"] = level
    if labelling is not None:
        out["classes"] = {name: list(states) for name, states in (classes or {}).items()}
        if positive_class is not None:
            out["positive_class"] = positive_class
    out["unit"] = {k: int(unit[k]) for k in ("epoch_length_s", "length", "step_size", "max_gap_days")}
    out["split"] = split
    if labelling is not None:
        if mixed_participants is not None:
            out["mixed_participants"] = mixed_participants
        if representative is not None:
            out["representative"] = representative
    return out


def clustering_rung_body(model: str, *, sources: t.Sequence[str] = (),
                         values: t.Mapping[str, t.Sequence[t.Any]] | None = None, search_seed: int = 0,
                         chosen_by: str | None = None, params: t.Mapping[str, t.Any] | None = None,
                         search: t.Mapping[str, t.Any] | None = None) -> dict[str, t.Any]:
    """A clustering rung's content: :func:`rung_body`'s, its units pooled as :data:`CLUSTERING_FIXED` says.

    ``chosen_by`` names a label-free criterion choosing this rung's own setting;
    the experiment's selection otherwise. A floor reads no input, so it
    pools nothing. ``params`` and ``search`` as :func:`rung_body` takes them.
    """
    body = rung_body(model, sources=sources, values=values, search_seed=search_seed, params=params, search=search)
    if body.get("sources"):
        body = {"model": body["model"], "sources": body["sources"], "pool": CLUSTERING_FIXED["pool"],
                **{k: v for k, v in body.items() if k not in ("model", "sources")}}
    else:
        body.pop("sources", None)
    if chosen_by is not None:
        body["selection"] = {"metric": chosen_by}
    return body


def clustering_experiment_dict(
    *,
    protocol: str,
    inner: str | None,
    seed: int,
    metric: str | None,
    rungs: t.Mapping[str, t.Mapping[str, t.Any]],
    groupings: t.Sequence[str] = (),
    labelled: bool,
    n_classes: int,
    description: str | None = None,
) -> dict[str, t.Any]:
    """A clustering experiment spec's content: the form's choices and :data:`CLUSTERING_FIXED`. Checked elsewhere.

    ``metric`` is the experiment's selection (``None`` under ``descriptive``,
    which chooses nothing); ``groupings`` the state label files the clusters
    are read against, whichever the user picked.
    """
    fixed = CLUSTERING_FIXED
    rungs, _ = disjoint_inputs(rungs)
    out: dict[str, t.Any] = {}
    if description:
        out["description"] = description
    out.update({"task": None, "protocol": protocol, **({"inner": inner} if inner is not None else {}),
                "weighting": fixed["weighting"], "level_aggregation": dict(fixed["level_aggregation"]),
                "rungs": {name: dict(body) for name, body in rungs.items()}})
    if metric is not None:
        out["selection"] = {"metric": metric, "level": fixed["selection_level"]}
    out["metrics"] = {"report": clustering_report(labelled=labelled, n_classes=n_classes, protocol=protocol),
                      "threshold_policy": fixed["threshold_policy"]}
    out.update({"bootstrap": dict(fixed["bootstrap"]), "seed": int(seed)})
    if groupings:
        out["groupings"] = list(groupings)
    return out


def plan_summary(plan) -> dict[str, t.Any]:
    """A planned experiment (``experiments.prepare``) as plain data, for a reader who does not code.

    Exact counts (no floor: a record kept on this machine; the dashboard shows
    every count exactly).

    Returns
    -------
    dict
        ``protocol``, ``inner``; ``rounds`` (the outer rounds) and
        ``final_round`` (whether a final round fits the kept model on every
        part); ``classes`` (``[]`` for a value task); ``units`` (per class:
        units and people, or one entry ``{"class": None, ...}``); ``people``
        (per part or task set and class: the people scored, chosen on or
        fitted there; ``where`` names the part or subset); ``rungs`` (per rung:
        model, role, inputs, model fits, trials per round and the search
        method, ``None`` without one); ``n_fits``; ``states`` (the jobs by
        state: ``runs.run_state``'s word for a job's rounds already in the run
        tree, ``models.experiment.UNRESOLVED`` for those named only as the run
        goes, a nested cross-validation's final round and a searched model's,
        even when they are on disk); ``reads`` (bytes per input,
        ``None`` unpriced); ``several_states`` (the people kept in more than
        one state, all of them, with the warning:
        ``models.experiment.several_states_record``; ``None`` when nobody is);
        ``embeddings`` (per embedding set: its run, embedder, channels, state,
        windows, width, parts done, estimated size and, once complete, the
        windows given no vector: ``models.experiment.ExperimentPlan.embeddings``;
        ``{}`` without one) and ``embed_command`` (the command computing the
        sets not complete, ``None`` when every one is: ``models.experiment.embed_command``).
    """
    from riseup.experiments import pipeline
    from riseup.models import experiment as ex
    from riseup.models.tasks import units as task_units

    spec = plan.spec
    task = plan.task_units
    units = task.units
    if getattr(spec, "novelty", None) is not None:
        # A novelty experiment: its people, starts and cold years per subset, its rungs.
        return {"protocol": spec.protocol, "inner": None, "rounds": 1, "final_round": False,
                "classes": list(spec.task.class_names), "novelty": True,
                "subsets": plan.novelty.counts.astype(object).where(plan.novelty.counts.notna(), None)
                .to_dict(orient="records"),
                "selection_data": list(plan.novelty.selection_subsets),
                "rungs": [{"rung": r.name, "base": r.base, "model": r.model, "role": "learner",
                           "inputs": [d for d, _ in r.domains],
                           "n_fits": int(plan.jobs.loc[plan.jobs["rung"] == r.name, "n_fits"].sum()),
                           "trials": int(plan.jobs.loc[plan.jobs["rung"] == r.name, "n_trials"].max()),
                           "search": None if r.search is None else r.search["method"]} for r in spec.rungs],
                "n_fits": int(plan.jobs["n_fits"].sum()),
                "states": {str(k): int(v) for k, v in plan.jobs["state"].value_counts().items()},
                "reads": {str(k): (None if v is None else int(v)) for k, v in plan.priced.items()}}
    classes = list(spec.task.class_names)
    if classes:
        by_class = task.counts.groupby("target", observed=True)[["n_units", "n_participants"]].sum()
        unit_counts = [{"class": str(c), "n_units": int(r["n_units"]), "n_participants": int(r["n_participants"])}
                       for c, r in by_class.iterrows()]
    else:
        unit_counts = [{"class": None, "n_units": int(task.counts["n_units"].sum()),
                        "n_participants": int(task.counts["n_participants"].sum())}]
    people: list[dict[str, t.Any]] = []
    if spec.protocol == "single_split":
        column, places = task_units.TASK_SET_COLUMN, list(plan.rounds[0].subsets.values())
    elif spec.protocol == "nested_cv":
        column, places = "outer_fold", sorted(int(p) for p in units["outer_fold"].dropna().unique())
    else:
        column, places = None, []
    if column is not None:
        keep = ["participant_id", column] + (["target"] if classes else [])
        held = units[keep].drop_duplicates()
        for place in places:
            mine = held.loc[(held[column] == place).to_numpy(dtype=bool)]
            if classes:
                counts = mine["target"].astype(str).value_counts()
                people.extend({"where": place, "class": c, "n_participants": int(counts.get(c, 0))} for c in classes)
            else:
                people.append({"where": place, "class": None, "n_participants": int(mine["participant_id"].nunique())})
    jobs = plan.jobs
    rungs = []
    for rung in spec.rungs:
        mine = jobs.loc[jobs["rung"] == rung.name]
        outer = mine.loc[mine["outer"] != ex.FINAL_ROUND]
        rungs.append({
            "rung": rung.name, "base": rung.base, "model": rung.model,
            "role": pipeline.rung_role(rung.model, permuted=rung.permute_targets is not None),
            "inputs": list(rung.sources or rung.channels), "n_fits": int(mine["n_fits"].sum()),
            "n_rounds": int(len(outer)),
            "search": None if rung.search is None else rung.search["method"],
            "n_trials": None if rung.search is None else int(mine["n_trials"].max()),
        })
    return {
        "protocol": spec.protocol, "inner": spec.inner,
        "rounds": int(len([r for r in plan.rounds if str(getattr(r, "outer", "")) != ex.FINAL_ROUND])),
        "final_round": bool((jobs["outer"] == ex.FINAL_ROUND).any()),
        "classes": classes, "units": unit_counts, "people": people, "rungs": rungs,
        "n_fits": int(jobs["n_fits"].sum()),
        "states": {str(k): int(v) for k, v in jobs["state"].value_counts().items()},
        "reads": {str(k): (None if v is None else int(v)) for k, v in plan.priced.items()},
        "several_states": ex.several_states_record(task),
        "embeddings": json.loads(json.dumps(getattr(plan, "embeddings", {}) or {})),
        "embed_command": _embed_command(plan),
    }


def _embed_command(plan) -> str | None:
    """The command computing ``plan``'s embedding sets not complete yet, or ``None`` when there is none."""
    from riseup.models import experiment as ex

    pending = [name for name, entry in (getattr(plan, "embeddings", {}) or {}).items() if entry["state"] != "complete"]
    return ex.embed_command(plan, pending) if pending else None


# --- the spec builder -----------------------------------------------------------------------------------------------


#: The metrics a composed experiment never reports, each with the metric whose number it repeats:
#: per-class recall at each unit's most probable class, averaged over the classes, is balanced accuracy
#: there (``sklearn.metrics.balanced_accuracy_score``).
REPEATED_METRICS: dict[str, str] = {"recall_macro": "balanced_accuracy"}


def _decision_reported(name: str, metric, *, threshold_policy: t.Mapping[str, t.Any] | None) -> bool:
    """Whether a metric reading a decision (``reads == DECISIONS``) is among what a composed experiment reports: one
    computed at a cut-off where the threshold policy says where the cut-off comes from; one at each unit's most likely
    group (a multiclass task's, ``needs_threshold`` false) always, but one of :data:`REPEATED_METRICS`."""
    if name in REPEATED_METRICS:
        return False
    return threshold_policy is not None or not metric.needs_threshold


def reported_metrics(task: t.Mapping[str, t.Any], rungs: t.Mapping[str, t.Mapping[str, t.Any]], *,
                     threshold_policy: t.Mapping[str, t.Any] | None = None) -> list[str]:
    """What a composed experiment reports: every metric of the task's kind that reads scores, with more than two
    groups those at each result's most likely group, and with a threshold policy every one computed at its cut-off.

    The threshold-free set, read from the metric registry
    (``analysis.metrics.registry``: ``reads == SCORES``), each per-class family
    (``auroc_ovr:<class>``) once per class of the task, in the registry's
    order; never a user's pick, so nobody chooses the test metric that looks
    best. Wider than the selection menu (:func:`selection_metrics`, the
    ``selectable`` ones). A multiclass task's metrics reading each unit's most
    probable class (``reads == DECISIONS``, no threshold: accuracy, balanced
    accuracy, macro F1 and precision) are reported too, in the same order, but
    those of :data:`REPEATED_METRICS`. With
    ``threshold_policy`` (where the cut-off between the two groups comes from),
    the metrics computed at a threshold
    (``needs_threshold``: sensitivity, specificity, ...) too. A metric this
    experiment could not report is left out, each by a fact the metric declares
    and the gate refuses on (``riseup.experiments.check_scoring``):

    - one that depends on the share of positives (``prevalence_dependent``)
      when the task names no representative sample;
    - one read against a reference model's predictions (``reference_model``,
      ``skill`` against ``dummy_mean``) when no rung, a permutation control
      aside, holds that model;
    - one whose family a rung's output does not admit
      (``models.schema.metrics_apply_to``: a probability's on a rung giving
      uncalibrated scores).

    Raises
    ------
    ValueError
        A task its loader refuses (``tasks.spec.TaskSpecError``).
    """
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.metrics.registry import ONE_VS_REST_SEPARATOR, SCORES, metric_names
    from riseup.models import schema
    from riseup.models.tasks import spec as task_spec

    loaded = task_spec.load(dict(task))
    kind = loaded.kind
    models = {str(body.get("model")) for body in rungs.values() if not body.get("permute_targets")}
    admitted = None
    for body in rungs.values():
        output_kind = _output_kind_of(body)
        if output_kind is not None:
            families = set(schema.metrics_apply_to(output_kind))
            admitted = families if admitted is None else admitted & families
    out = []
    for name in metric_names(kind):
        family, _, per_class = name.partition(ONE_VS_REST_SEPARATOR)
        names = [f"{family}{ONE_VS_REST_SEPARATOR}{c}" for c in loaded.class_names] if per_class else [name]
        for each in names:
            metric = get_metric(each, kind)
            if metric.reads != SCORES and not _decision_reported(each, metric, threshold_policy=threshold_policy):
                continue
            if metric.prevalence_dependent and loaded.representative is None:
                continue
            if metric.reference_model is not None and metric.reference_model not in models:
                continue
            if admitted is not None and metric.family not in admitted:
                continue
            out.append(each)
    return out


def most_likely_group_metrics(task_kind: str) -> dict[str, bool]:
    """The metrics a composed experiment of ``task_kind`` may report at each result's most likely group, each with
    whether it depends on how common each group is.

    Those of :func:`reported_metrics` that read a decision with no threshold (``reads == DECISIONS``,
    ``needs_threshold`` false: a multiclass task's accuracy, balanced accuracy, macro F1 and precision; none for a
    binary task, whose decisions are made at a cut-off), in the registry's order. The flag is the metric's
    ``prevalence_dependent``: :func:`reported_metrics` reports such a metric only where the task names a
    representative sample.

    Returns
    -------
    dict
        ``{metric: prevalence_dependent}``.
    """
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.metrics.registry import SCORES, metric_names

    out = {}
    for name in metric_names(task_kind):
        metric = get_metric(name, task_kind)
        if metric.reads != SCORES and not metric.needs_threshold \
                and _decision_reported(name, metric, threshold_policy=None):
            out[name] = bool(metric.prevalence_dependent)
    return out


#: One example of each threshold policy (``models.schema.THRESHOLD_POLICIES``), as :func:`threshold_refusals` asks the
#: gate about it: a policy's refusal depends on its name and the design; an objective's, which
#: :func:`threshold_objectives` asks, on the task too.
_POLICY_EXAMPLES: dict[str, dict[str, t.Any]] = {
    "fixed": {"policy": "fixed", "value": 0.5},
    "train_prevalence": {"policy": "train_prevalence"},
    "tuned": {"policy": "tuned", "objective": "youden"},
}


def _inners(protocol: str, inner: str | None) -> list[str | None]:
    """The inners a refusal is asked under: every one the protocol takes (``models.experiment.INNERS``) under
    ``nested_cv`` with ``inner`` not chosen yet, ``inner`` alone otherwise."""
    from riseup.models import experiment as ex

    return list(ex.INNERS) if protocol == "nested_cv" and inner is None else [inner]


def _gate_refusal(task: t.Mapping[str, t.Any], policy: t.Mapping[str, t.Any] | None, *, protocol: str,
                  inner: str | None) -> str | None:
    """**The experiment's gate's** refusal of ``policy`` for ``task`` under the design, ``None`` where accepted: the
    experiment composed around the task (its floor, :data:`DEFAULT_FLOORS`, its one rung; the first metric it may be
    chosen on; the metrics it reports, :func:`reported_metrics`) with the policy, read by ``experiments.load`` (the
    loader, then ``check_scoring`` and ``gate.check_selection``), as a spec written to disk is."""
    from riseup.experiments import pipeline
    from riseup.models.tasks import spec as task_spec

    loaded = task_spec.load(dict(task))
    floor = DEFAULT_FLOORS[loaded.target_kind]
    experiment = experiment_dict(target_kind=loaded.target_kind, protocol=protocol, inner=inner, seed=0,
                                 metric=selection_metrics(loaded.kind)[0], rungs={floor: rung_body(floor)},
                                 threshold_policy=policy, task=task)
    experiment["task"] = dict(task)
    try:
        pipeline.load(experiment)
    except pipeline.SpecRefused as error:
        return str(error)
    return None


def _gate_refusals(task: t.Mapping[str, t.Any], policies: t.Mapping[str, t.Mapping[str, t.Any]], *, protocol: str,
                   inners: t.Sequence[str | None]) -> dict[str, str | None]:
    """Each of ``policies`` with :func:`_gate_refusal` of it: refused only where every one of ``inners`` refuses it, the
    refusal under the first; where the experiment is refused with no policy at all under every one, none is said
    refused, as :func:`threshold_refusals` says."""
    if all(_gate_refusal(task, None, protocol=protocol, inner=each) is not None for each in inners):
        return {name: None for name in policies}
    out: dict[str, str | None] = {}
    for name, policy in policies.items():
        found = [_gate_refusal(task, policy, protocol=protocol, inner=each) for each in inners]
        out[name] = None if any(f is None for f in found) else found[0]
    return out


def threshold_refusals(task: t.Mapping[str, t.Any], *, protocol: str, inner: str | None) -> dict[str, str | None]:
    """Each threshold policy, with the experiment's gate's refusal of it for ``task`` under the design; ``None`` where
    it is accepted.

    **The gate decides, nothing here**: as :func:`read_search` does, the
    experiment is composed around the task (its floor, :data:`DEFAULT_FLOORS`,
    its one rung; the first metric it may be chosen on) with each policy, and
    ``experiments.load`` reads it (``models.experiment.load_experiment``, then
    ``experiments.check_scoring``). Its refusal is returned in its own words:
    a ``tuned`` cut-off under ``nested_cv`` with ``inner: "holdout"``,
    any policy on a task that is not binary. ``tuned`` is
    asked about with Youden's J, which every study may make largest; which
    other objectives it may is :func:`threshold_objectives`'.
    Under ``nested_cv`` with ``inner`` not chosen yet (``None``), a policy is
    refused only where every inner the protocol takes
    (``models.experiment.INNERS``) refuses it, the refusal under the first.
    Where the experiment is refused without any policy (the task or the
    design is refused), nothing tells the policies apart and none is said
    refused: the check of the whole experiment says why.

    Parameters
    ----------
    task : mapping
        A classification or regression task spec's content (``task_dict``).
    protocol : str
        ``single_split`` or ``nested_cv``.
    inner : str or None
        Under ``nested_cv``, ``holdout`` or ``cv``; ``None`` otherwise, or while not chosen.

    Returns
    -------
    dict
        ``{policy: refusal or None}`` over ``models.schema.THRESHOLD_POLICIES``.
    """
    from riseup.models import schema

    return _gate_refusals(task, {name: _POLICY_EXAMPLES[name] for name in schema.THRESHOLD_POLICIES},
                          protocol=protocol, inners=_inners(protocol, inner))


def extreme_objectives() -> list[str]:
    """What a ``tuned`` cut-off may never make largest, on any design: ``analysis.thresholds.EXTREME_OBJECTIVES``, in
    its order, each largest alone at an extreme cut-off (sensitivity, specificity, precision).
    :func:`threshold_objectives` leaves them out, so Models ③ names them from this list."""
    from riseup.analysis import thresholds

    return list(thresholds.EXTREME_OBJECTIVES)


def threshold_objectives(task: t.Mapping[str, t.Any], *, protocol: str,
                         inner: str | None) -> dict[str, dict[str, t.Any]]:
    """What a ``tuned`` cut-off may make largest for ``task`` under the design: each objective, with whether its value
    depends on how common each group is and the gate's refusal of it for this study.

    **The threshold parser and the gate decide, nothing here**. The
    objectives are those ``analysis.thresholds.parse_policy`` admits: Youden's
    J (``analysis.thresholds.YOUDEN``, sensitivity + specificity − 1), then
    each binary metric of the registry, in its order, computed at a threshold
    with its larger value better, none of
    ``analysis.thresholds.EXTREME_OBJECTIVES``. The flag is
    ``analysis.thresholds.prevalence_dependent``. The refusal is the gate's
    (:func:`threshold_refusals`' reading, with the policy ``tuned`` making that
    objective largest), asked under the inners that take a ``tuned`` cut-off
    where the inner is not chosen yet: one depending on how common each group
    is is refused where the task names no representative sample
    (``experiments.check_scoring``), and every one where
    the design refuses a ``tuned`` cut-off.

    Returns
    -------
    dict
        ``{objective: {"prevalence_dependent": bool, "refusal": str or None}}``.
    """
    from riseup.analysis import thresholds
    from riseup.analysis.metrics.registry import metric_names
    from riseup.models import schema

    names = [thresholds.YOUDEN]
    for name in metric_names(schema.BINARY):
        try:
            thresholds.parse_policy({"policy": "tuned", "objective": name})
        except schema.SchemaError:
            continue
        names.append(name)
    # Asked under the inners that take a tuned cut-off at all, so an objective's own refusal is not hidden behind the
    # design's while the inner is not chosen yet; under none, every objective carries the design's refusal.
    inners = _inners(protocol, inner)
    open_ = [each for each in inners
             if _gate_refusal(task, _POLICY_EXAMPLES["tuned"], protocol=protocol, inner=each) is None]
    refusals = _gate_refusals(task, {name: {"policy": "tuned", "objective": name} for name in names},
                              protocol=protocol, inners=open_ or inners)
    return {name: {"prevalence_dependent": thresholds.prevalence_dependent(name), "refusal": refusals[name]}
            for name in names}


def _output_kind_of(body: t.Mapping[str, t.Any]) -> str | None:
    """A rung's output kind: its model's declared one (``ModelSpec.output_kind``), or, where the model reads it from
    what it is built with (the generic ``sklearn`` rung), the built model's; ``None`` when it cannot be told here
    (the loader refuses such a rung with its reason)."""
    from riseup.models import registry

    try:
        entry = registry.MODELS.get(str(body.get("model")))
    except KeyError:
        return None
    if entry.spec is None:
        return None
    if entry.spec.output_kind is not None or entry.spec.input_kind != "table":
        return entry.spec.output_kind
    try:
        return registry.MODELS.build(str(body["model"]), **dict(body.get("params") or {})).output_kind
    except Exception:  # noqa: BLE001 -- a rung that cannot be built is the loader's to refuse, with its reason
        return None


#: The keys of a model's settings as :func:`search_template` writes them and :func:`read_search` reads them: the
#: rung's own fields, its fixed parameters and its search (a search file, ``models.search``).
SETTINGS_KEYS: tuple[str, ...] = ("params", "search")


def _text(value: t.Any) -> str:
    """One value as YAML reads it back: JSON, a subset of YAML 1.2's flow style."""
    return json.dumps(value)


def _declared(model_key: str):
    from riseup.models import registry

    spec = registry.MODELS.get(model_key).spec
    declared = None if spec is None else spec.params_model
    if declared is None:
        raise ValueError(f"model {model_key!r} declares no parameter domains (ModelSpec.params_model): it has no "
                         "settings to write")
    return declared


def _example_range(model_key: str) -> tuple[str, dict[str, t.Any]] | None:
    """A searchable parameter of the model and a range around its default inside its domain, for the template's
    commented example: the first, in the declared order, read whatever the choices (no ``read_when``), whose default
    is a positive number and whose domain takes a range of its kind (``domains.kind_adapter``). ``None`` when no
    parameter has one."""
    from pydantic import ValidationError

    from riseup.models import domains

    declared = _declared(model_key)
    for p in parameters_of(model_key):
        default = p.default
        if p.required or not p.searchable or isinstance(default, bool) or not isinstance(default, (int, float)) \
                or default <= 0 or p.name in domains.reads(declared):
            continue
        kind = "int" if isinstance(default, int) else "float"
        adapter = domains.kind_adapter(declared, p.name, kind)
        if adapter is None:
            continue
        if kind == "float":
            ends = [(default / 10, default * 10), (default / 10, default), (default, default * 10)]
            ends = [(float(f"{lo:.6g}"), float(f"{hi:.6g}")) for lo, hi in ends]
            distribution = "log_uniform_values"
        else:
            ends = [(max(1, default // 2), default * 2), (max(1, default // 2), default), (default, default * 2)]
            distribution = "int_uniform"
        for low, high in ends:
            try:
                adapter.validate_python(low)
                adapter.validate_python(high)
            except ValidationError:
                continue
            if low < high:
                return p.name, {"distribution": distribution, "min": low, "max": high}
    return None


def _search_lines(written: t.Mapping[str, t.Any]) -> list[str]:
    """A search file's lines under ``search:``, in the order the format lists its fields (``models.search``)."""
    lines = ["search:"]
    for key in ("method", "seed", "n_trials", "stop"):
        if key in written:
            lines.append(f"  {key}: {_text(written[key])}")
    if written.get("parameters"):
        lines.append("  parameters:")
        lines += [f"    {name}: {_text(entry)}" for name, entry in written["parameters"].items()]
    if written.get("one_of"):
        lines.append("  one_of:")
        lines += [f"    - {_text(alternative)}" for alternative in written["one_of"]]
    return lines


def search_template(model_key: str, *, params: t.Mapping[str, t.Any] | None = None,
                    search: t.Mapping[str, t.Any] | None = None) -> str:
    """A model's settings as YAML with comments: what the page's "Write them in YAML" answer starts from.

    Written from the model's declared domain (``ModelSpec.params_model``,
    through :func:`parameters_of`), so a model's new parameter appears with no
    change here. ``params:`` holds every parameter at its default, each with a
    comment giving its domain in words and its description; a parameter with
    no default (an array model's ``max_epochs``, a clustering model's
    ``n_clusters``) is left blank, marked required. A setting read under one
    choice only (its JSON Schema's ``read_when``, collected by
    ``models.domains.reads``: a network's ``momentum`` under ``sgd``) is written
    where the choice as written, else its default, reads it, and commented out
    otherwise, saying which choice reads it: set and unread, the domain would
    refuse it (``domains.unread``). ``max_epochs`` is always
    fixed: an experiment cannot search it (``fit.resolve_params`` requires it
    among the fixed parameters, and ``models.search.check_domains`` refuses a
    name both fixed and searched). Parameters the engine supplies
    (``registry.INPUT_SHAPE_KWARGS``) never appear. Below, a commented example
    of a search (method, seed, ``n_trials``, one range), or why the model has
    nothing to search (``registry.search_refusal``).

    Parameters
    ----------
    model_key : str
        A key of ``registry.MODELS`` declaring a domain.
    params : mapping, optional
        Values to write in place of the defaults (what :func:`read_search`
        returned), so the page's form and its YAML view show one setting.
    search : mapping, optional
        A search, normalised or as a search file writes it, written
        uncommented in place of the example.

    Returns
    -------
    str
        YAML that :func:`read_search` reads back: ``read_search`` of the
        template returns no search and, beside the required parameters, no
        fixed value (each default is the default, written or not), and
        ``search_template(model_key, params=..., search=...)`` of what it
        returned is the text it read.

    Raises
    ------
    ValueError
        A model that declares no domain.
    """
    from riseup.models import domains, registry
    from riseup.models import search as search_mod

    declared = _declared(model_key)
    descriptions = {name: (body or {}).get("description")
                    for name, body in (declared.model_json_schema().get("properties") or {}).items()}
    given = dict(params or {})
    entry = registry.MODELS.get(model_key)
    lines = [f"# {model_key}: {entry.summary}".rstrip(),
             "# Each value under params is fixed. To try several, move the hyperparameter into search (out of params).",
             "# A value at its default is the default, written or not; a blank one is required. A hyperparameter read",
             "# only under another choice is commented out: set that choice, then uncomment it."]
    shown = [p for p in parameters_of(model_key) if p.name not in registry.INPUT_SHAPE_KWARGS]
    if not shown and not given:
        lines.append("params: {}  # this model takes no hyperparameter")
    else:
        lines.append("params:")
    conditional = domains.reads(declared)
    # A default that depends on a count (an LSTM's dropout on its layers) is offered commented out, so a count set
    # here takes its own default and a written value never stands in for it.
    by_count = set(domains.count_defaults(declared, {}))
    for p in shown:
        if p.name in given:
            value = _text(given[p.name])
        else:
            value = "" if p.required else _text(p.default)
        words = p.domain + ("; required, no default" if p.required else "")
        if p.name in search_mod.SWITCHES:
            words += "; set here, never searched"
        if p.name in conditional:
            choice, readers = conditional[p.name]
            words += f"; read when {choice} is {' or '.join(map(str, readers))}"
        if descriptions.get(p.name):
            words += f". {descriptions[p.name]}"
        # A setting its choice (as written, else its default) does not read is offered commented out: set, it would
        # be refused (domains.unread), and left at its default it says nothing.
        offered = p.name in given or (p.name not in by_count and _read_here(declared, p.name, given))
        lines.append(("" if offered else "#") + f"  {p.name}: {value}".rstrip() + f"  # {words}")
    for name in sorted(set(given) - {p.name for p in shown}):
        lines.append(f"  {name}: {_text(given[name])}")  # not the model's: the gate refuses it by name
    if search:
        written = search_mod.as_written(search) if isinstance(search.get("space"), list) else dict(search)
        lines += _search_lines(written)
        return "\n".join(lines) + "\n"
    refusal = registry.search_refusal(model_key)
    if refusal is not None:
        lines.append(f"# search: none ({refusal})")
        return "\n".join(lines) + "\n"
    example = _example_range(model_key)
    lines += ["# To search, write a search block like this one (a search file, as the docs describe):",
              "# search:",
              "#   method: random    # grid (every combination of listed values), random, or bayes",
              "#   seed: 0           # which combinations are tried",
              "#   n_trials: 20      # random and bayes: how many combinations; grid: leave it out",
              "#   parameters:"]
    if example is not None:
        lines.append(f"#     {example[0]}: {_text(example[1])}")
    else:
        lines.append("#     <name>: {\"values\": [<value>, <value>]}")
    return "\n".join(lines) + "\n"


def _read_here(declared, name: str, given: t.Mapping[str, t.Any]) -> bool:
    """Whether a setting is read under the choices as ``given`` (each choosing parameter's default where not
    given): ``domains.reads``' declaration, the one rule; a setting read whatever the choices is read."""
    from riseup.models import domains

    rule = domains.reads(declared).get(name)
    if rule is None:
        return True
    choice, readers = rule
    current = given[choice] if choice in given else declared.model_fields[choice].get_default(
        call_default_factory=True)
    return current in readers


def _given(model_key: str, params: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The fixed values that say something: one at its default is dropped (the same question written or not, so
    the template's defaults never read as set), and a required one left blank is dropped (so the gate says it is
    missing). A name the model does not take is kept, for the gate to refuse by name."""
    from pydantic import ValidationError

    from riseup.models import domains

    declared = _declared(model_key)
    # A default that depends on a count is the one for the count as written (an LSTM's dropout: 0 with one layer,
    # 0.1 above), so a 0 written beside two layers says something and is kept.
    by_count = domains.count_defaults(declared, {name: value for name, value in params.items()
                                                 if name not in domains.count_defaults(declared, {})})
    out = {}
    for name, value in params.items():
        field = declared.model_fields.get(name)
        if field is None:
            out[name] = value
            continue
        if field.is_required():
            if value is not None:
                out[name] = value
            continue
        default = by_count[name] if name in by_count else field.default
        try:
            cast = domains.adapter(declared, name).validate_python
            same = json.dumps(cast(value), sort_keys=True) == json.dumps(cast(default), sort_keys=True)
        except (ValidationError, TypeError, ValueError):
            same = False
        if not same:
            out[name] = value
    return out


def read_search(
    model_key: str,
    text: str,
    *,
    task: t.Mapping[str, t.Any] | None = None,
    protocol: str = "single_split",
    inner: str | None = None,
    sources: t.Sequence[str] = (),
    channels: t.Sequence[str] = (),
    metric: str | None = None,
    early_stopping_on: str | None = None,
    night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
) -> tuple[dict | None, dict, str | None]:
    """A model's settings read from YAML (:func:`search_template`'s form) and checked by the experiment's own gate.

    The text is parsed (YAML 1.2, as ``models.search`` reads a search file),
    the experiment is composed from the page's state with this model as its one
    rung (:func:`rung_body`, :func:`experiment_dict`; their clustering forms
    for a clustering task), and **the experiment loader runs on it**
    (``models.experiment.load_experiment``: the search gate, the domains, and
    the rung-and-protocol refusals it holds -- an array rung under ``inner:
    "cv"``, a Bayesian search on an array rung under ``nested_cv``). A refusal
    is returned in the loader's own words; no rule is restated here.

    Parameters
    ----------
    model_key : str
        The rung's model.
    text : str
        The settings: a mapping of :data:`SETTINGS_KEYS`.
    task : mapping, optional
        The task spec's content. Without it only the model's own part of the
        gate runs (``fit.resolve_params``, ``models.search.check_domains`` and
        ``check_search``): the refusals that need the protocol do not.
    protocol, inner : str
        The experiment's protocol and, under ``nested_cv``, its inner.
    sources, channels : sequence of str
        The rung's inputs (a table model's sources, an array model's channels).
    metric : str, optional
        The selection metric; the first the task kind offers
        (:func:`selection_metrics`) while none is chosen, which no refusal of
        a rung's settings depends on.
    early_stopping_on : str, optional
        An array rung's field (``models.experiment.EARLY_STOPPING_ON``).
    night_sets : mapping, optional
        The night sets the rung's ``nights:<set>`` sources name
        (:func:`experiment_dict`'s), declared in the one-rung experiment so
        the loader finds each; a rung reading nights alone cannot be checked
        without its set.

    Returns
    -------
    tuple
        ``(search, params, refusal)``: the search normalised and checked
        (``models.search.check_search``'s form, what a run records), or
        ``None`` without one; the fixed parameters, those at their default
        dropped (:func:`search_template`); ``None``, or the refusal in the
        gate's words, then with the search ``None``.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    from riseup.experiments import specs
    from riseup.models import experiment as ex
    from riseup.models import fit, openmp, registry
    from riseup.models import search as search_mod
    from riseup.models.tasks import spec as task_spec

    try:
        parsed = YAML(typ="safe", pure=True).load(text)
    except YAMLError as error:
        return None, {}, f"the settings are not valid YAML: {str(error).splitlines()[0]}"
    parsed = {} if parsed is None else parsed
    if not isinstance(parsed, dict) or not set(parsed) <= set(SETTINGS_KEYS):
        keys = sorted(map(str, parsed)) if isinstance(parsed, dict) else type(parsed).__name__
        return None, {}, f"the settings are a mapping of {list(SETTINGS_KEYS)}, got {keys}"
    params = parsed.get("params") or {}
    if not isinstance(params, dict):
        return None, {}, f"params maps each parameter to its value, got {params!r}"
    params = _given(model_key, params)
    search = parsed.get("search")
    if registry.needs_torch({"rungs": {model_key: {"model": model_key}}}):
        openmp.load_torch_first()
    if task is None:
        try:
            fit.resolve_params(model_key, params)
            search_mod.check_domains(None, model=model_key, params=params)
            checked = None if search is None else search_mod.check_search(search, model=model_key, params=params)
        except ValueError as error:
            return None, params, str(error)
        return checked, params, None
    try:
        loaded = task_spec.load(dict(task))
    except task_spec.TaskSpecError as error:
        return None, params, f"task: {error}"
    try:
        if loaded.clustering:
            body = clustering_rung_body(model_key, sources=sources, params=params, search=search)
            chosen = None if protocol == "descriptive" else (
                metric or clustering_selection_metrics(labelled=loaded.labelled)[0])
            experiment = clustering_experiment_dict(
                protocol=protocol, inner=inner, seed=0, metric=chosen, rungs={model_key: body},
                labelled=loaded.labelled, n_classes=len(loaded.class_names))
        else:
            body = rung_body(model_key, sources=sources, channels=channels, params=params, search=search,
                             early_stopping_on=early_stopping_on)
            experiment = experiment_dict(
                target_kind=loaded.target_kind, protocol=protocol, inner=inner, seed=0,
                metric=metric or selection_metrics(loaded.kind)[0], rungs={model_key: body},
                night_sets=night_sets)
    except (ValueError, AttributeError, TypeError) as error:
        return None, params, str(error)
    experiment["task"] = dict(task)
    specs._load_torch_if_needed(experiment)
    try:
        spec = ex.load_experiment(experiment)
    except ex.ExperimentError as error:
        return None, params, str(error)
    rung = spec.rungs[0]
    return (None if rung.search is None else dict(rung.search)), dict(rung.params), None


def several_labels(root, task: t.Mapping[str, t.Any], *, filesystem=None,
                   byte_budget: int | None = None) -> tuple[dict | None, str | None]:
    """The people holding several labels in a task, counted before any model is chosen.

    The task's units are built as an experiment's plan builds them
    (``tasks.support.build_task`` on the task spec with ``matched`` false,
    ``models.experiment.plan_experiment``), and counted by the one definition
    the experiment record uses (``models.experiment.several_states_record``,
    over ``tasks.units.people_in_several_states``): the count shown before a
    run is the record's after it.

    Parameters
    ----------
    root : Path or str
    task : mapping
        The task spec's content.
    filesystem, byte_budget
        As for every priced read (the label file, the split, the coverage table).

    Returns
    -------
    tuple
        ``(record, refusal)``: the record's ``several_states`` (``None`` when
        nobody holds several states), and ``None``; or ``None`` and the
        refusal, in its own words, where the task cannot be built on this root
        (``tasks.support.NotSupported``: per person, with people in several
        states, among others) or its loader refuses it (prefixed ``task:``).
    """
    from riseup.models import experiment as ex
    from riseup.models.tasks import spec as task_spec
    from riseup.models.tasks import support

    try:
        loaded = task_spec.load(dict(task))
    except task_spec.TaskSpecError as error:
        return None, f"task: {error}"
    try:
        built = support.build_task(root, dataclasses.replace(loaded, matched=False), filesystem=filesystem,
                                   byte_budget=byte_budget)
    except support.NotSupported as error:
        return None, str(error)
    return ex.several_states_record(built), None


#: :func:`analyses_for`'s columns beyond ``support.ANALYSIS_SUPPORT_COLUMNS``: each analysis's own words and axes
#: (``models.tasks.analyses.Analysis``), in the order its fields are declared.
ANALYSIS_WORD_COLUMNS: tuple[str, ...] = ("name", "asks", "why", "status", "docs", "label_use", "question",
                                          "task_kinds", "labels", "several_labels", "unit_aggregation")


def analyses_for(root, *, filesystem=None):
    """Each analysis a researcher may ask of the root: ``support.check_analyses``, plus its words.

    One row per (analysis, label file), as ``tasks.support.check_analyses``
    answers it (supported or not, validated or not, the one thing that would
    let it), each row joined to its analysis's declaration
    (``tasks.analyses.ANALYSES``): its name, what it does, why it matters and
    how it uses labels, in the page's words, its status (a ``command_line`` or ``planned`` one is listed, never
    run), its docs page, and the axes the page builds its task from. Nothing is
    decided here.

    Returns
    -------
    pandas.DataFrame
        ``support.ANALYSIS_SUPPORT_COLUMNS`` then :data:`ANALYSIS_WORD_COLUMNS`,
        in ``check_analyses``' order. ``task_kinds`` holds a tuple per row; the
        other new columns are ``string``.
    """
    import pandas as pd

    from riseup.models.tasks import analyses, support

    frame = support.check_analyses(root, filesystem=filesystem)
    declared = [analyses.ANALYSES[str(key)] for key in frame["analysis"]]
    out = frame.copy()
    for column in ANALYSIS_WORD_COLUMNS:
        values = [getattr(a, column) for a in declared]
        out[column] = pd.Series(values, index=out.index, dtype=object if column == "task_kinds" else "string")
    return out[[*support.ANALYSIS_SUPPORT_COLUMNS, *ANALYSIS_WORD_COLUMNS]]
