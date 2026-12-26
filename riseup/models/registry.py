"""The registries -- every part of a run is named by key, and the key is what the manifest records.

One mechanism, six instances: :data:`MODELS`,
:data:`OBJECTIVES`, :data:`OPTIMISERS`, :data:`SCHEDULERS`, and the supervised array
networks' training menus, :data:`TRAINING_LOSSES`
and :data:`EPOCH_SCHEDULERS`. A run configuration names its parts by key plus
parameters; nothing else in the package constructs a model or an optimiser directly,
so what a manifest records is what ran.

**This module is pure data and imports no torch.** A builder is a
``"module:attribute"`` string resolved on :meth:`Registry.build`, so listing
what exists costs no heavy import, and a missing dependency surfaces as
*unavailable, because ...* (:meth:`Registry.availability`) instead of an
``ImportError`` at package import.

🛑 **The no-torch rule is load-bearing, not tidiness.** Three things depend on
it: the dashboard's Models tab must answer *which models can I run here?* from
a root's capabilities (``viz``'s job) and these declarations (``models``' job),
and ``viz`` may not import ``models``, let alone a torch stack -- so the
dashboard hands ``viz`` the specs *as data*; listing the registry must cost
nothing; and the capability matrix has to be computable where the model
itself cannot run.

The matrix, and why its empty cells matter
------------------------------------------

A (model x cohort) cell is empty for one of exactly **three** reasons
(:data:`UNAVAILABLE_REASONS`), and :func:`check_fit` says which: the **input
contract** does not fit, the **licence** does not permit it, or the
**weights** -- the builder's dependencies -- are not obtainable here. The empty
cells are structural, not missing work: a raw-acceleration model can never run
on All of Us, which has no raw signal. "Unavailable" with no reason breaks the
dashboard's own rule that a blocked capability names the thing that would
unlock it.

What an entry declares
----------------------

- ``requires``: the importable modules its builder needs, **torch included**
  where it is needed. Torch is a requirement of an entry, never of the
  registry, so a torch-free model (gradient boosting, trained by the same
  verb) is not reported unavailable for torch's absence.
- ``params``: the hyperparameters the builder accepts beyond the input shape
  the engine supplies (:data:`INPUT_SHAPE_KWARGS`). 🛑 This is the one list the
  run spec hashes, so a flag a model ignores cannot change its identity: two
  ``dummy`` runs differing only in ``--d-model`` are the same run. A test holds
  it against the builder's signature.
- ``spec.params_model``: what each of those parameters may be -- a Pydantic
  model of ``models/domains.py`` (types, bounds, choices, nullability), which
  the search gate reads and whose JSON Schema the dashboard will.
  Pydantic is the one import this module adds, and it is not torch.
- ``spec.task_kinds``: the task kinds a supervised model serves.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
import typing as t

from riseup.models import domains

#: How a model joins the suite. **native** -- ours.
#: **vendored** -- architecture copied under a permissive licence, trained by
#: our engine. **loaded** -- a released checkpoint behind our adapter.
#: **external** -- a tool the *user* installs, run in its own environment,
#: whose embeddings we import; nothing of it is copied or redistributed.
INTEGRATION_MODES: tuple[str, ...] = ("native", "vendored", "loaded", "external")

#: The three reasons a capability cell may be empty. A fourth
#: would mean the taxonomy is wrong, not that a new string is needed.
UNAVAILABLE_REASONS: tuple[str, ...] = ("input_contract", "licence", "weights")

#: What the engine supplies to every model builder: the input shape. A builder
#: takes these as keyword arguments and its own hyperparameters
#: (:attr:`Entry.params`) beside them, and nothing else.
INPUT_SHAPE_KWARGS: tuple[str, ...] = ("n_channels", "epochs_per_day", "window_len")

#: What a model reads. **array** -- a unit's hourly
#: data, ``(L, epochs_per_day, channels)`` plus its mask. **table** -- one row of
#: named columns per unit.
#: **stream** -- one person's streamed days, read online, one at a time (a per-person detector of novelty
#: detection).
INPUT_KINDS: tuple[str, ...] = ("array", "table", "stream")

#: What one prediction covers. **unit** -- one
#: window. **sequence** -- all of a person's units within one coverage block.
#: **key** -- all of a scoring key's units, pooled into one vector (a clustering
#: model): one prediction per person, session or
#: occasion, keyed by its first unit's start and last unit's end.
#: **stream** -- every day of a person, each scored on that person's own past (novelty detection): one
#: score per person and day.
MODEL_LEVELS: tuple[str, ...] = ("unit", "sequence", "key", "stream")

#: The task kinds a supervised classifier of this package serves: every one of them fits a
#: binary and a multiclass task (``fit.output_names``). The words are
#: ``models.schema.TASK_KINDS``'s, written out because this module may not import
#: ``models.schema`` (it imports ``riseup.preprocessing``); a test holds them there.
SUPERVISED_TASK_KINDS: tuple[str, ...] = ("binary", "multiclass")

#: The task kinds a regressor serves (``models.schema.REGRESSION``, written out for the
#: same reason; a test holds it there): a value target.
REGRESSION_TASK_KINDS: tuple[str, ...] = ("regression",)

#: The task kinds a clustering model serves (``models.schema.CLUSTERING``, written out for the same reason; a
#: test holds it there): the ``trait_unsupervised`` task, labelled or not.
CLUSTERING_TASK_KINDS: tuple[str, ...] = ("clustering",)

#: The task kinds a stream model serves (``models.schema.NOVELTY``, written out for the same reason; a test holds it
#: there): the ``state`` task, online novelty detection.
NOVELTY_TASK_KINDS: tuple[str, ...] = ("novelty",)

#: The task kinds each training loss serves (``TRAINING_LOSSES``): a supervised array classifier is trained on a
#: loss of classes, a regressor on a loss of values. A model's ``loss`` must serve every task kind the model does
#: (``supervised/base.py``); the domains offer each model exactly these (``models/domains.py``, a test holds both).
TRAINING_LOSS_TASK_KINDS: dict[str, tuple[str, ...]] = {
    "cross_entropy": SUPERVISED_TASK_KINDS,
    "focal": SUPERVISED_TASK_KINDS,
    "mse": REGRESSION_TASK_KINDS,
    "mae": REGRESSION_TASK_KINDS,
    "huber": REGRESSION_TASK_KINDS,
}

#: The epoch schedulers (``EPOCH_SCHEDULERS``) that read the score early stopping reads each epoch: their builder is
#: also given that score's direction (``greater_is_better``), and a fit without a tuning fold refuses them unless it
#: replays a select round's rates (``supervised/base.py``).
SCORE_SCHEDULERS: tuple[str, ...] = ("plateau",)

#: What the caller supplies to a builder of each input kind, beside the entry's
#: own :attr:`Entry.params`. A table model's builder takes its hyperparameters
#: only: the columns it reads are decided at fit time.
SUPPLIED_KWARGS: dict[str, tuple[str, ...]] = {
    "array": INPUT_SHAPE_KWARGS,
    "table": (),
    "stream": (),
}


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """What a model assumes of its input and under what terms it may be used. Pure data.

    One declaration doing two jobs: it feeds the model, and it fills the
    capability matrix.

    Attributes
    ----------
    objectives : tuple of str
        Keys of :data:`OBJECTIVES` the model can be trained under. What a model
        *does* is its objective; the supervised tasks are ``models.tasks``'.
    channels : tuple of str or None
        Required epoch columns. ``None`` means *any declared channel set*,
        which is true of our own models and of the generic time-series ones.
    epoch_length_s : int or None
        The grid the model assumes. ``None`` means any. 🛑 A model pretrained at
        seconds-to-30 s epochs cannot be fed hourly data by upsampling --
        a coarser grain is never upsampled onto a finer grid.
    window_days : int or None
        Window length in whole days, where the architecture fixes one.
    transforms : dict
        Per-channel transform the model expects, by column name. Data for the
        input adapter; not checked by :func:`check_fit`.
    needs_labels : bool
        Whether training it requires a label source. The *condition* is a
        property of the labelling, not of the task, so this says only whether
        labels are needed at all.
    integration : str
        One of :data:`INTEGRATION_MODES`.
    licence : str
        Of the architecture's code, or of the checkpoint for a loaded model.
        🛑 Per model and **not uniform across a family**: OpenMHC's checkpoints
        are ``openrail`` on LSM-2 and ``cc-by-4.0`` on WBM, and an OpenRAIL
        fine-tune cannot be released under RISE UP's own licence.
        Filled from the model card, never assumed from a repository README.
        Default: ``CC-BY-4.0``, RISE UP's own, for an architecture written here.
    licence_notes : str
        What the licence actually restricts, where that bears on use.
    layout : str
        The input tensor it is fed, for the artifact's spec.
    input_kind : str
        One of :data:`INPUT_KINDS`: what the model reads.
    level : str
        One of :data:`MODEL_LEVELS`: what one prediction covers, and so which
        arrays ``models/data/arrays.assemble`` builds for it.
    accepts_weights : bool or None
        Whether fitting takes per-row weights. A
        model that does not is **refused** for a weighted fit, never fitted
        unweighted in silence. ``None`` means not declared here: a pre-training
        model, an array model (its weighted loss), or a generic entry
        (``sklearn``, ``sklearn_regressor``), which reads its estimator's
        ``fit`` when built.
    params_model : type or None
        A ``pydantic.BaseModel`` subclass of ``models/domains.py`` declaring
        what each of the entry's ``params`` may be; its fields are
        the entry's ``params``, plus ``max_epochs`` for a supervised array
        model. ``None``: not declared (a foundation embedder).
    task_kinds : tuple of str
        The task kinds the model serves (``models.schema.TASK_KINDS``'s words);
        empty for a model no experiment rung names (a pre-training model, an
        embedder). The admission rule of a rung (``models.experiment``): a
        model serves exactly the kinds it declares.
    output_kind : str or None
        What one of its predictions is (``models.schema.SCORED_OUTPUT_KINDS``):
        ``"probability"`` (a classifier), ``"regression"`` (a point prediction
        in the target's units); ``"novelty"`` for a stream model's daily score
        (``models.schema.OUTPUT_KINDS``). Declared, never defaulted: ``None``
        only where it is read from the model when built (the generic
        ``sklearn`` entry: ``TableModel.output_kind``) or where no rung reads
        it (a pre-training model). Not part of any run's identity.
    fits_across_people : bool
        Whether fitting it learns from several people:
        true for every population model, false for a per-person
        detector, which learns each person from their own past only. It
        decides what an experiment chooses on: ``task_select`` for a model
        fitted across people, ``task_fit`` ∪ ``task_select`` when every rung's
        fits nothing across people. Default true, so no earlier entry changes.
    reports_curve : bool
        Whether a fit of it may report a training curve, so a round of it may hold
        TensorBoard's event file (``train/logging/recording.py``; the run store's
        ``runs.event_file_name``): true for the boosting table models, which
        report their per-iteration losses once a fit has early stopping
        (``tabular.models.BOOSTING`` is read from this flag), and for every
        supervised array network, which reports each epoch
        (``supervised.base.SupervisedArrayModel.fit``). What a check of a
        round's path length counts (``runs.longest_round_path``). Default false.
    """

    objectives: tuple[str, ...]
    channels: tuple[str, ...] | None = None
    epoch_length_s: int | None = None
    window_days: int | None = None
    transforms: dict[str, str] = dataclasses.field(default_factory=dict, hash=False)
    needs_labels: bool = False
    integration: str = "native"
    licence: str = "CC-BY-4.0"
    licence_notes: str = ""
    layout: str = "(batch, days, epochs_per_day, channels) + a same-shape observed mask"
    input_kind: str = "array"
    level: str = "unit"
    accepts_weights: bool | None = None
    params_model: type | None = None
    task_kinds: tuple[str, ...] = ()
    output_kind: str | None = None
    fits_across_people: bool = True
    reports_curve: bool = False

    def __post_init__(self) -> None:
        if self.input_kind not in INPUT_KINDS:
            raise ValueError(f"input_kind must be one of {INPUT_KINDS}, got {self.input_kind!r}")
        if self.level not in MODEL_LEVELS:
            raise ValueError(f"level must be one of {MODEL_LEVELS}, got {self.level!r}")
        if self.integration not in INTEGRATION_MODES:
            raise ValueError(
                f"integration must be one of {INTEGRATION_MODES}, got {self.integration!r}"
            )
        if not self.licence:
            raise ValueError("a model declares its licence; an empty one is not a declaration")


@dataclasses.dataclass(frozen=True)
class Entry:
    """One registered part: its key, where its builder lives, and what it needs.

    Attributes
    ----------
    key : str
        What a run config names and what the manifest records -- a key, never
        a class path, so a refactor does not invalidate a run.
    builder : str
        ``"module:attribute"``, imported on :meth:`Registry.build`.
    summary : str
        One line, for a listing.
    spec : ModelSpec or None
        The input contract and terms; models only.
    requires : tuple of str
        Importable module names the builder needs (``torch``, ``mamba_ssm``).
    params : tuple of str
        The hyperparameters the builder accepts beyond :data:`INPUT_SHAPE_KWARGS`
        (models) or beyond what the engine supplies (an optimiser's ``model``,
        a scheduler's ``optimiser`` and ``total_steps``, an epoch scheduler's
        ``optimiser`` and, for one of :data:`SCORE_SCHEDULERS`, the score's
        direction ``greater_is_better``; a training loss is supplied nothing).
        What the run spec hashes, and what the command line may set.
    """

    key: str
    builder: str
    summary: str
    spec: ModelSpec | None = None
    requires: tuple[str, ...] = ()
    params: tuple[str, ...] = ()


class Registry:
    """Key -> :class:`Entry`, with lazy construction."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, Entry] = {}

    def register(self, entry: Entry) -> Entry:
        """Add an entry, refusing a duplicate key: two parts answering to one
        name would leave a manifest recording that name ambiguous."""
        if entry.key in self._entries:
            raise ValueError(f"{self.kind} {entry.key!r} is already registered")
        self._entries[entry.key] = entry
        return entry

    def keys(self) -> list[str]:
        return sorted(self._entries)

    def get(self, key: str) -> Entry:
        if key not in self._entries:
            raise KeyError(f"unknown {self.kind} {key!r}; known: {self.keys()}")
        return self._entries[key]

    def availability(self, key: str) -> tuple[bool, str | None]:
        """Whether ``key`` can be built here, and the one thing missing when it cannot.

        Checks the entry's own ``requires`` and nothing else: an entry that
        needs no torch is available without it.
        """
        for module in self.get(key).requires:
            if importlib.util.find_spec(module) is None:
                return False, f"the Python package {module!r} is not installed"
        return True, None

    def consumed(self, key: str, params: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
        """The subset of ``params`` the entry declares it consumes.

        A command line offers every model's flags to every model; this is where
        the ones a model ignores are dropped, before they reach the builder or
        the run spec.
        """
        accepted = set(self.get(key).params)
        return {name: value for name, value in params.items() if name in accepted}

    def resolve(self, key: str) -> t.Any:
        """The builder itself, imported but not called: what a caller reads declarations off (an
        objective's ``statistic`` and ``needs_flags``) before it builds anything."""
        available, reason = self.availability(key)
        if not available:
            raise RuntimeError(f"{self.kind} {key!r} is unavailable: {reason}")
        return self._import(key)

    def _import(self, key: str) -> t.Any:
        module_name, _, attribute = self.get(key).builder.partition(":")
        return getattr(importlib.import_module(module_name), attribute)

    def defaults(self, key: str) -> dict[str, t.Any]:
        """The builder's own default of each declared parameter that has one.

        What a caller records for a parameter it was not given, so a run's identity is the values it ran
        with: a builder default that changes re-identifies every run that took it. Read off the builder's
        signature without checking ``requires``, which a builder imports lazily, so the record is the same
        on a machine that cannot build it; an ``ImportError`` says the module itself cannot load.
        """
        signature = inspect.signature(self._import(key))
        return {name: signature.parameters[name].default for name in self.get(key).params
                if name in signature.parameters
                and signature.parameters[name].default is not inspect.Parameter.empty}

    def build(self, key: str, **params: t.Any) -> t.Any:
        """Import the builder and call it with ``params``."""
        return self.resolve(key)(**params)


def check_fit(
    entry: Entry,
    *,
    channels: t.Sequence[str] | None = None,
    epoch_length_s: int | None = None,
    objective: str | None = None,
    permit_licences: t.Collection[str] | None = None,
) -> str | None:
    """Why one model cannot run in a given context, or ``None`` if it can.

    Checked in the order a user would want to hear about them: a licence that
    forbids use is worth saying before a missing dependency, because installing
    the dependency would not help.

    Parameters
    ----------
    entry : Entry
        A model entry; one with no spec fits any input.
    channels : sequence of str, optional
        What the root's epoch table actually carries.
    epoch_length_s : int, optional
        The root's canonical resolution.
    objective : str, optional
        Restrict to models trainable under this objective.
    permit_licences : collection of str, optional
        Licences acceptable in this context. ``None`` permits all. A commercial
        user of the platform cannot use an academic-use-only model, and the
        matrix should say so rather than hiding it.

    Returns
    -------
    str or None
        One of :data:`UNAVAILABLE_REASONS`, or ``None``.
    """
    spec = entry.spec
    if spec is not None:
        if permit_licences is not None and spec.licence not in permit_licences:
            return "licence"
        if objective is not None and objective not in spec.objectives:
            return "input_contract"
        if spec.channels is not None and channels is not None:
            if not set(spec.channels).issubset(set(channels)):
                return "input_contract"
        if (
            spec.epoch_length_s is not None
            and epoch_length_s is not None
            and spec.epoch_length_s != epoch_length_s
        ):
            return "input_contract"
    for module in entry.requires:
        if importlib.util.find_spec(module) is None:
            return "weights"
    return None


def capability(
    registry: "Registry | None" = None,
    *,
    channels: t.Sequence[str] | None = None,
    epoch_length_s: int | None = None,
    objective: str | None = None,
    permit_licences: t.Collection[str] | None = None,
) -> dict[str, str | None]:
    """The capability matrix for one root: ``{key: reason or None}``.

    ``None`` means the model can run here. A string is one of
    :data:`UNAVAILABLE_REASONS`, so the caller can say *why* rather than merely
    omitting the model. Over :data:`MODELS` unless another registry is given.
    """
    registry = MODELS if registry is None else registry
    return {
        key: check_fit(
            registry.get(key),
            channels=channels,
            epoch_length_s=epoch_length_s,
            objective=objective,
            permit_licences=permit_licences,
        )
        for key in registry.keys()
    }


def search_refusal(key: str, registry: "Registry | None" = None) -> str | None:
    """Why an experiment rung may not search this model's hyperparameters, or ``None`` when it may.

    The one definition ``models.search.check_search`` refuses with and
    :func:`describe_models` reports: a search is built for every supervised
    model with hyperparameters to set, table and array alike; a model with
    no parameter, or none whose domain holds more than one value
    (``domains.fixed``: the ``dummy`` floors, ``dummy_random``'s draw rule),
    has nothing to search. A chance floor (:data:`NO_INPUT_MODELS`) is never
    searched either, whatever its domain: it reads no input, so its settings
    differ only in which random draw they make, and a search would keep the
    draw that happened to score best on the selection data, a floor no longer
    at chance. Its setting is written in ``params`` (``dummy_cluster``'s
    ``n_clusters``, as many clusters as the models it is the floor of).
    """
    entry = (MODELS if registry is None else registry).get(key)
    if entry.spec is None or not entry.spec.task_kinds:
        # A model serving no task kind (a pre-training model, an embedder) is no rung (the admission rule); a
        # clustering model needs no labels and is searched like any rung.
        return f"model {key!r} serves no task kind, so no experiment rung names it and nothing searches it"
    declared = entry.spec.params_model
    searchable = [name for name in entry.params
                  if declared is None or name not in declared.model_fields or not domains.fixed(declared, name)]
    if not searchable:
        return f"model {key!r} has nothing to search"
    if key in NO_INPUT_MODELS:
        return (f"model {key!r} is a chance floor, which reads no input: its settings differ only in the random draw "
                "they make, so a search would keep the draw that scored best on the selection data by chance. Write "
                "its settings in params")
    return None


def describe_models(registry: "Registry | None" = None) -> dict[str, dict[str, t.Any]]:
    """What each model reads and how it is fitted, as data, for a listing or the dashboard.

    Returns
    -------
    dict
        ``{key: {"input_kind", "level", "needs_labels", "accepts_weights",
        "searches", "objectives", "task_kinds", "fits_across_people"}}`` over :data:`MODELS` unless
        another registry is given; ``searches`` says whether an experiment rung
        may search its hyperparameters (:func:`search_refusal`); ``task_kinds``
        the task kinds a rung of it serves (empty: no rung). An entry with no
        spec is reported as an array model with no objective.
    """
    registry = MODELS if registry is None else registry
    out: dict[str, dict[str, t.Any]] = {}
    for key in registry.keys():
        spec = registry.get(key).spec or ModelSpec(objectives=())
        out[key] = {
            "input_kind": spec.input_kind,
            "level": spec.level,
            "needs_labels": spec.needs_labels,
            "accepts_weights": spec.accepts_weights,
            "searches": search_refusal(key, registry) is None,
            "objectives": list(spec.objectives),
            "task_kinds": list(spec.task_kinds),
            "fits_across_people": spec.fits_across_people,
        }
    return out


def rung_keys(task_kind: str | None = None, registry: "Registry | None" = None) -> list[str]:
    """The models an experiment rung may name: those serving some task kind (``ModelSpec.task_kinds``), or
    ``task_kind`` when given. Classifiers, regressors and the clustering models (which read no labels)
    alike; a pre-training model or an embedder serves none."""
    registry = MODELS if registry is None else registry
    out = []
    for key in registry.keys():
        spec = registry.get(key).spec
        if spec is None or not spec.task_kinds:
            continue
        if task_kind is not None and task_kind not in spec.task_kinds:
            continue
        out.append(key)
    return out


def supervised_keys(registry: "Registry | None" = None, *, input_kind: str | None = None) -> list[str]:
    """The models that read labels (``ModelSpec.needs_labels``), optionally of one input kind.

    Classifiers and regressors alike: which of them a rung may name is the task kinds each declares
    (``ModelSpec.task_kinds``, the admission rule of ``models.experiment``).
    """
    registry = MODELS if registry is None else registry
    keys = []
    for key in registry.keys():
        spec = registry.get(key).spec
        if spec is None or not spec.needs_labels:
            continue
        if input_kind is not None and spec.input_kind != input_kind:
            continue
        keys.append(key)
    return keys


def needs_torch(experiment: t.Any, registry: "Registry | None" = None) -> bool:
    """Whether an experiment spec, as written, may run a model on torch: an ``apply`` spec, or an array rung.

    An ``apply`` rung names a kept model rather than a model key, and a kept
    model may be a network, so every ``apply`` spec counts. Otherwise only the
    rungs' ``model`` keys are read: a spec that is no mapping, or a key not
    registered, counts as no torch here and is refused by the loader with its
    reason. Its callers load torch first on ``True``
    (``models.openmp.load_torch_first``) and leave it unloaded otherwise, so
    a table-only experiment's XGBoost rungs run multi-threaded on macOS.
    """
    if not isinstance(experiment, t.Mapping):
        return False
    if experiment.get("protocol") == "apply":
        return True
    rungs = experiment.get("rungs")
    registry = MODELS if registry is None else registry
    for body in rungs.values() if isinstance(rungs, t.Mapping) else ():
        try:
            spec = registry.get(body.get("model") if isinstance(body, t.Mapping) else None).spec
        except (KeyError, TypeError):
            continue
        if spec is not None and spec.input_kind == "array":
            return True
    return False


MODELS = Registry("model")
OBJECTIVES = Registry("objective")
OPTIMISERS = Registry("optimiser")
SCHEDULERS = Registry("scheduler")
#: The losses a supervised array network is trained on (``models/train/losses.py``); not ``LOSSES``, a name
#: ``models.search`` already gives the search's targets. Each builder returns the weighted loss function.
TRAINING_LOSSES = Registry("loss")
#: The schedulers stepped once per epoch (``models/train/schedule.py``), a supervised array network's only: kept
#: apart from :data:`SCHEDULERS`, which pre-training's ``--scheduler`` lists and whose loop counts steps.
EPOCH_SCHEDULERS = Registry("epoch scheduler")

TRANSFORMER_PARAMS: tuple[str, ...] = ("d_model", "n_layers", "n_heads", "dropout")

MODELS.register(
    Entry(
        key="causal_transformer",
        builder="riseup.models.backbones.causal_transformer:CausalTransformer",
        summary="Decoder-only transformer over epoch tokens; predicts the next slot. A placeholder.",
        spec=ModelSpec(objectives=("next_token",), params_model=domains.CausalTransformer),
        requires=("torch",),
        params=TRANSFORMER_PARAMS,
    )
)
MODELS.register(
    Entry(
        key="masked_encoder",
        builder="riseup.models.backbones.masked_encoder:MaskedEncoder",
        summary="Bidirectional transformer encoder; reconstructs hidden slots. A placeholder.",
        spec=ModelSpec(objectives=("masked_reconstruction",), params_model=domains.MaskedEncoder),
        requires=("torch",),
        params=TRANSFORMER_PARAMS,
    )
)
MODELS.register(
    Entry(
        key="day_tokeniser",
        builder="riseup.models.backbones.day_tokeniser:DayTokeniser",
        summary="One hourly day of steps, heart rate and wear into one day token, trained by masked-block "
                "reconstruction.",
        # Two channels, steps then hr_avg, beside the wear flag the objective reads (needs_flags); one
        # hourly day per window, as the builder checks.
        spec=ModelSpec(objectives=("day_reconstruction",), channels=("steps", "hr_avg", "wear_flag"),
                       epoch_length_s=3600, window_days=1, params_model=domains.DayTokeniser,
                       layout="(batch, 1, 24, 2) + its mask, the wear flag (batch, 1, 24, 1) and in_span (batch, 1, 24)"),
        requires=("torch",),
        params=TRANSFORMER_PARAMS + ("n_queries", "d_day", "d_head"),
    )
)

MODELS.register(
    Entry(
        key="dummy",
        builder="riseup.models.backbones.dummy:DummyBaseline",
        summary="Predicts the channel mean. The floor every result must clear.",
        # No channel or resolution requirement: it is cohort-agnostic by
        # construction, which is what makes it the right first model
        # -- no GPU, no weights, no approval, no labelling.
        spec=ModelSpec(objectives=("next_token", "masked_reconstruction", "forecast"),
                       params_model=domains.NoParameters),
        requires=("torch",),
    )
)
MODELS.register(
    Entry(
        key="seasonal_naive",
        builder="riseup.models.backbones.seasonal_naive:SeasonalNaive",
        summary="Same weekday last week. The naive forecaster; a control, not a model.",
        spec=ModelSpec(
            objectives=("forecast",),
            params_model=domains.SeasonalNaive,
            licence_notes=(
                "Not offered within a window: the same-weekday reference of a slot lies a "
                "period earlier, outside a window of one period, and a reconstruction of the "
                "window by itself scores zero and every skill score comes out nan."
            ),
        ),
        requires=("torch",),
        params=("period_days",),
    )
)

# --- supervised array models (layer 3) ----------------------------------------------------
#
# Classifiers fitted on labelled units by ``models/supervised/base.SupervisedArrayModel``,
# and their regressors (``SupervisedArrayRegressor``),
# not trained under a pre-training objective (``objectives=()``). Each builder is
# the model class itself: ``registry.MODELS.build(key, n_channels=..., epochs_per_day=...,
# window_len=..., **params)`` returns an unfitted model with ``fit`` and ``predict_proba``
# (a classifier) or ``predict`` (a regressor). ``level`` says which arrays it reads
# (``models/data/arrays.assemble``).

#: The training settings every supervised array model takes, beside its sizes.
SUPERVISED_TRAINING_PARAMS: tuple[str, ...] = ("lr", "weight_decay", "batch_size", "patience")

#: The training menus' settings every supervised array model takes after :data:`SUPERVISED_TRAINING_PARAMS`:
#: its optimiser (a key of :data:`OPTIMISERS`) and that optimiser's settings,
#: its scheduler (a key of :data:`SCHEDULERS` or :data:`EPOCH_SCHEDULERS`) and that scheduler's. Flat, so a search
#: ranges over each as a number; which choice reads which setting is the domain's ``read_when``
#: (``models/domains.py``), and how each becomes a builder's argument ``supervised/base.BUILDER_ARGUMENTS``.
NETWORK_TRAINING_PARAMS: tuple[str, ...] = (
    "optimiser", "beta1", "beta2", "momentum", "nesterov",
    "scheduler", "warmup_fraction", "final_fraction", "step_epochs", "gamma", "plateau_factor", "plateau_patience",
)

#: What an array classifier takes last (``SupervisedArrayModel``): its loss (a key of :data:`TRAINING_LOSSES` serving
#: classes) and focal's focusing parameter.
ARRAY_CLASSIFICATION_PARAMS: tuple[str, ...] = ("loss", "focal_gamma")

#: What an array regressor takes last (``SupervisedArrayRegressor``): its loss (a key of :data:`TRAINING_LOSSES`
#: serving values) and where Huber's loss turns linear.
ARRAY_REGRESSION_PARAMS: tuple[str, ...] = ("loss", "huber_delta")

#: Every supervised array model's parameters after its sizes, by what it predicts: its ``Entry.params`` are its sizes
#: and then these.
_ARRAY_SETTINGS: dict[str, tuple[str, ...]] = {
    "probability": SUPERVISED_TRAINING_PARAMS + NETWORK_TRAINING_PARAMS + ARRAY_CLASSIFICATION_PARAMS,
    "regression": SUPERVISED_TRAINING_PARAMS + NETWORK_TRAINING_PARAMS + ARRAY_REGRESSION_PARAMS,
}


def _supervised(key: str, attribute: str, summary: str, level: str, sizes: tuple[str, ...],
                params_model: type, *, task_kinds: tuple[str, ...] = SUPERVISED_TASK_KINDS,
                output_kind: str = "probability") -> Entry:
    """Register one supervised array model: its sizes, then the training settings and its loss's
    (:data:`_ARRAY_SETTINGS`). ``task_kinds`` and ``output_kind`` default to a classifier's, so every classifier's
    ``ModelSpec`` is as it was before regressors were added (add, never widen)."""
    return MODELS.register(
        Entry(
            key=key,
            builder=f"riseup.models.supervised.models:{attribute}",
            summary=summary,
            spec=ModelSpec(objectives=(), needs_labels=True, input_kind="array", level=level,
                           params_model=params_model, task_kinds=task_kinds, output_kind=output_kind,
                           reports_curve=True),
            requires=("torch",),
            params=sizes + _ARRAY_SETTINGS[output_kind],
        )
    )


def _array_regressor(classifier: str, attribute: str, params_model: type) -> Entry:
    """Register ``<classifier>_regressor``: the classifier's entry with a regressor's class, its domain (the
    classifier's sizes and training settings, a loss of values and ``huber_delta``), ``REGRESSION_TASK_KINDS`` and
    ``output_kind="regression"``."""
    entry = MODELS.get(classifier)
    sizes = entry.params[:len(entry.params) - len(_ARRAY_SETTINGS["probability"])]
    return _supervised(f"{classifier}_regressor", attribute,
                       f"Regression: {classifier}'s network with one linear output, trained on the standardised "
                       "target (MSE, MAE or Huber).",
                       entry.spec.level, sizes, params_model,
                       task_kinds=REGRESSION_TASK_KINDS, output_kind="regression")


_supervised("mlp", "MLPClassifier", "A unit's flattened window and mask through two hidden layers.",
            "unit", ("hidden_dim", "dropout"), domains.MLP)
_supervised("cnn", "CNNClassifier", "1-D convolutions over a unit's hourly timeline, mean-pooled.",
            "unit", ("n_filters", "kernel_size", "n_layers", "dropout"), domains.CNN)
_supervised("lstm", "LSTMClassifier", "An LSTM over a unit's hour tokens.",
            "unit", ("hidden_dim", "n_layers", "dropout", "patch_len"), domains.LSTM)
_supervised("transformer", "TransformerClassifier", "A Transformer encoder over a unit's hour tokens.",
            "unit", ("d_model", "n_layers", "n_heads", "dropout", "patch_len"), domains.Transformer)
_supervised("seq_lstm", "SequenceLSTMClassifier",
            "A CNN per unit, then an LSTM across a person's units in one coverage block.",
            "sequence", ("trunk_filters", "trunk_layers", "kernel_size", "d_model", "seq_layers", "dropout"),
            domains.SequenceLSTM)
_supervised("seq_transformer", "SequenceTransformerClassifier",
            "A CNN per unit, then a Transformer across a block's units, positions by day offset.",
            "sequence", ("trunk_filters", "trunk_layers", "kernel_size", "d_model", "seq_layers", "n_heads",
                         "dropout"), domains.SequenceTransformer)

# Each unit-level classifier's regressor: its sizes and level read from the classifier's entry, so the two cannot
# drift. The sequence models have none: ``data.arrays.attach_targets`` gives a sequence a class only (models.py).
_array_regressor("mlp", "MLPRegressor", domains.MLPRegressor)
_array_regressor("cnn", "CNNRegressor", domains.CNNRegressor)
_array_regressor("lstm", "LSTMRegressor", domains.LSTMRegressor)
_array_regressor("transformer", "TransformerRegressor", domains.TransformerRegressor)

# --- end of the supervised array models ----------------------------------------------

# --- table models -----------------------------------------------------------------------
# Fitted by models/fit.py on one row per unit; none needs torch. Keys are
# provisional. The random-scores floor is `dummy_random`, not `dummy`: that key
# is the pre-training floor above, and two parts may not answer to one name.

_TABLE_LAYOUT = "one row of named columns per unit (models/data/tabular.py)"


def _table_spec(*, accepts_weights: bool | None, params_model: type, licence: str = "BSD-3-Clause",
                notes: str = "", task_kinds: tuple[str, ...] = SUPERVISED_TASK_KINDS,
                output_kind: str | None = "probability", reports_curve: bool = False) -> ModelSpec:
    return ModelSpec(
        objectives=(), needs_labels=True, input_kind="table", level="unit",
        accepts_weights=accepts_weights, licence=licence, licence_notes=notes, layout=_TABLE_LAYOUT,
        params_model=params_model, task_kinds=task_kinds, output_kind=output_kind, reports_curve=reports_curve,
    )


MODELS.register(
    Entry(
        key="dummy_random",
        builder="riseup.models.tabular.models:dummy_random",
        summary="A chance baseline: a uniform random score for each window, fixed by the seed. Reads no column.",
        spec=_table_spec(accepts_weights=True, params_model=domains.DummyRandom, licence="CC-BY-4.0"),
        requires=(),
        params=("draw",),
    )
)
MODELS.register(
    Entry(
        key="dummy_prior",
        builder="riseup.models.tabular.models:dummy_prior",
        summary="The base rate: every row scores the share of cases it was fitted on, weighted as the fit is. "
                "Reads no column.",
        spec=_table_spec(accepts_weights=True, params_model=domains.NoParameters),
        requires=("sklearn",),
    )
)

MODELS.register(
    Entry(
        key="dummy_mean",
        builder="riseup.models.tabular.models:dummy_mean",
        summary="A chance baseline for a number: the mean of the numbers it was fitted on, weighted as the fit is "
                "(each person once under per_person); skill is read against it. Reads no column.",
        spec=_table_spec(accepts_weights=True, params_model=domains.NoParameters,
                         task_kinds=REGRESSION_TASK_KINDS, output_kind="regression"),
        requires=("sklearn",),
    )
)
MODELS.register(
    Entry(
        key="dummy_median",
        builder="riseup.models.tabular.models:dummy_median",
        summary="A chance baseline for a number: the weighted median of the numbers it was fitted on, the one "
                "mean absolute error is read against. Reads no column.",
        spec=_table_spec(accepts_weights=True, params_model=domains.NoParameters,
                         task_kinds=REGRESSION_TASK_KINDS, output_kind="regression"),
        requires=("sklearn",),
    )
)

#: The table models that read no column: a rung naming one gives it no source, and every
#: other table rung names at least one (``models.experiment.load_experiment``). Each is a
#: chance floor (leaderboard (b)'s ``reference`` role, ``experiments.pipeline.rung_role``):
#: the classification floors, the regression floors, and the clustering
#: floor.
NO_INPUT_MODELS: tuple[str, ...] = ("dummy_random", "dummy_prior", "dummy_mean", "dummy_median", "dummy_cluster")

MODELS.register(
    Entry(
        key="logreg",
        builder="riseup.models.tabular.models:logreg",
        summary="Logistic regression after median imputation and scaling; also the probe on embeddings.",
        spec=_table_spec(accepts_weights=True, params_model=domains.LogReg),
        requires=("sklearn",),
        params=("C", "max_iter"),
    )
)
MODELS.register(
    Entry(
        key="random_forest",
        builder="riseup.models.tabular.models:random_forest",
        summary="scikit-learn random forest after median imputation, bounded in depth and leaf size.",
        spec=_table_spec(accepts_weights=True, params_model=domains.RandomForest),
        requires=("sklearn",),
        params=("n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs"),
    )
)
MODELS.register(
    Entry(
        key="hgb",
        builder="riseup.models.tabular.models:hgb",
        summary="scikit-learn HistGradientBoostingClassifier, missing values native: the default classical model.",
        spec=_table_spec(accepts_weights=True, params_model=domains.HGB, reports_curve=True),
        requires=("sklearn",),
        params=("learning_rate", "max_iter", "max_leaf_nodes", "max_depth", "min_samples_leaf",
                "l2_regularization", "early_stopping", "n_iter_no_change"),
    )
)
MODELS.register(
    Entry(
        key="xgboost",
        builder="riseup.models.tabular.models:xgboost",
        summary="XGBoost gradient boosting (the optional extra riseup[xgboost]); early stopping on a tuning fold.",
        spec=_table_spec(accepts_weights=True, params_model=domains.XGBoost, licence="Apache-2.0",
                         reports_curve=True),
        requires=("sklearn", "xgboost"),
        params=("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample",
                "colsample_bytree", "reg_lambda", "early_stopping_rounds", "n_jobs"),
    )
)
MODELS.register(
    Entry(
        key="hgb_regressor",
        builder="riseup.models.tabular.models:hgb_regressor",
        summary="scikit-learn HistGradientBoostingRegressor, missing values native: the regression twin of hgb.",
        spec=_table_spec(accepts_weights=True, params_model=domains.HGB, task_kinds=REGRESSION_TASK_KINDS,
                         output_kind="regression", reports_curve=True),
        requires=("sklearn",),
        params=("learning_rate", "max_iter", "max_leaf_nodes", "max_depth", "min_samples_leaf",
                "l2_regularization", "early_stopping", "n_iter_no_change"),
    )
)
MODELS.register(
    Entry(
        key="ridge",
        builder="riseup.models.tabular.models:ridge",
        summary="Ridge regression after median imputation and scaling: the regression probe on embeddings.",
        spec=_table_spec(accepts_weights=True, params_model=domains.Ridge, task_kinds=REGRESSION_TASK_KINDS,
                         output_kind="regression"),
        requires=("sklearn",),
        params=("alpha",),
    )
)
MODELS.register(
    Entry(
        key="sklearn",
        builder="riseup.models.tabular.models:sklearn_estimator",
        summary="Any scikit-learn classifier by import path, after median imputation.",
        spec=_table_spec(
            accepts_weights=None,
            output_kind=None,
            params_model=domains.SklearnEstimator,
            notes="Whether it takes weights, and whether it gives probabilities or scores, is read "
                  "from the estimator when it is built.",
        ),
        requires=("sklearn",),
        params=("estimator", "estimator_params", "scale"),
    )
)

# --- the table regressors: each its classifier's twin -----------------------------------------------------------------
# A key of its own, never a widened classifier's entry: the classifier's parameters (and domain), the
# regression task kind, a point prediction in the target's units.

MODELS.register(
    Entry(
        key="random_forest_regressor",
        builder="riseup.models.tabular.models:random_forest_regressor",
        summary="scikit-learn RandomForestRegressor after median imputation, random_forest's bounds: the regression "
                "twin of random_forest.",
        spec=_table_spec(accepts_weights=True, params_model=domains.RandomForest, task_kinds=REGRESSION_TASK_KINDS,
                         output_kind="regression"),
        requires=("sklearn",),
        params=("n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs"),
    )
)
MODELS.register(
    Entry(
        key="xgboost_regressor",
        builder="riseup.models.tabular.models:xgboost_regressor",
        summary="XGBoost XGBRegressor (the optional extra riseup[xgboost]); early stopping on a tuning fold: the "
                "regression twin of xgboost.",
        spec=_table_spec(accepts_weights=True, params_model=domains.XGBoost, licence="Apache-2.0",
                         task_kinds=REGRESSION_TASK_KINDS, output_kind="regression", reports_curve=True),
        requires=("sklearn", "xgboost"),
        params=("n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample",
                "colsample_bytree", "reg_lambda", "early_stopping_rounds", "n_jobs"),
    )
)
MODELS.register(
    Entry(
        key="sklearn_regressor",
        builder="riseup.models.tabular.models:sklearn_regressor_estimator",
        summary="Any scikit-learn regressor by import path, after median imputation: the regression twin of sklearn.",
        spec=_table_spec(
            accepts_weights=None,
            params_model=domains.SklearnRegressorEstimator,
            task_kinds=REGRESSION_TASK_KINDS,
            output_kind="regression",
            notes="Whether it takes weights is read from the estimator when it is built.",
        ),
        requires=("sklearn",),
        params=("estimator", "estimator_params", "scale"),
    )
)


# --- the clustering models: a key-level table model each, reading no labels -----------------------------------------------
# Fitted by models/fit.py on one pooled row per scoring key (models/data/tabular.pool); no weights (each key counts
# once); their outputs an assignment and a score per cluster (models.schema.clustering_outputs).

_CLUSTER_LAYOUT = "one pooled row of named columns per scoring key (models/data/tabular.pool)"


def _cluster_spec(*, params_model: type, licence: str = "BSD-3-Clause", notes: str = "") -> ModelSpec:
    return ModelSpec(
        objectives=(), needs_labels=False, input_kind="table", level="key", accepts_weights=False,
        licence=licence, licence_notes=notes, layout=_CLUSTER_LAYOUT, params_model=params_model,
        task_kinds=CLUSTERING_TASK_KINDS, output_kind="assignment",
    )


MODELS.register(
    Entry(
        key="dummy_cluster",
        builder="riseup.models.tabular.models:dummy_cluster",
        summary="Uniform random clusters, drawn per scoring key from the round's seed and the key: the clustering "
                "floor. Reads no column.",
        spec=_cluster_spec(params_model=domains.DummyCluster, licence="CC-BY-4.0"),
        requires=(),
        params=("n_clusters",),
    )
)
MODELS.register(
    Entry(
        key="kmeans",
        builder="riseup.models.tabular.models:kmeans",
        summary="scikit-learn KMeans after median imputation and scaling; a cluster's score is minus the squared "
                "distance to its centre.",
        spec=_cluster_spec(params_model=domains.KMeans),
        requires=("sklearn",),
        params=("n_clusters", "n_init", "max_iter"),
    )
)
MODELS.register(
    Entry(
        key="gaussian_mixture",
        builder="riseup.models.tabular.models:gaussian_mixture",
        summary="scikit-learn GaussianMixture after median imputation and scaling; a cluster's score is its "
                "posterior.",
        spec=_cluster_spec(params_model=domains.GaussianMixture),
        requires=("sklearn",),
        params=("n_clusters", "covariance_type", "n_init", "max_iter"),
    )
)
MODELS.register(
    Entry(
        key="ward",
        builder="riseup.models.tabular.models:ward",
        summary="scikit-learn Ward agglomerative clustering after median imputation and scaling: assigns the keys "
                "it is fitted on and no other, so the descriptive mode only.",
        spec=_cluster_spec(params_model=domains.Ward,
                           notes="Assigns no new key (no predict): admitted under the descriptive protocol only."),
        requires=("sklearn",),
        params=("n_clusters",),
    )
)

# --- the stream models: per-person detectors, reading no labels -------------------------------------------------------------
# Each scores every person on their own past only, so it fits nothing across people; a round of it is one setting
# over a split's pretrain_held_out people (models.novelty.rounds). Their outputs are daily scores (output kind
# "novelty").

_STREAM_LAYOUT = "one person's streamed days, read online one at a time (preprocessing.windowing.stream)"
_STREAM_PARAMS = ("window", "gate", "window_days", "lag_days", "q_update", "direction")


def _stream_spec(params_model: type) -> ModelSpec:
    return ModelSpec(
        objectives=(), needs_labels=False, input_kind="stream", level="stream", accepts_weights=False,
        licence="CC-BY-4.0", layout=_STREAM_LAYOUT, params_model=params_model, task_kinds=NOVELTY_TASK_KINDS,
        output_kind="novelty", fits_across_people=False,
    )


MODELS.register(
    Entry(
        key="median_forecaster",
        builder="riseup.models.novelty.models:median_forecaster",
        summary="Per-person detector: each feature forecast by the median of the person's reference days; a "
                "day's score its residual's rank among their past residuals.",
        spec=_stream_spec(domains.MedianForecaster),
        requires=("scipy",),
        params=_STREAM_PARAMS,
    )
)
MODELS.register(
    Entry(
        key="median_weekend_forecaster",
        builder="riseup.models.novelty.models:median_weekend_forecaster",
        summary="Per-person detector: the reference median plus a weekend offset on a weekend window.",
        spec=_stream_spec(domains.MedianWeekendForecaster),
        requires=("scipy",),
        params=_STREAM_PARAMS,
    )
)
MODELS.register(
    Entry(
        key="forecaster_ensemble",
        builder="riseup.models.novelty.models:forecaster_ensemble",
        summary="Per-person detector: its member forecasters' feature scores averaged, the members run under one "
                "update gate.",
        spec=_stream_spec(domains.ForecasterEnsemble),
        requires=("scipy",),
        params=("members", *_STREAM_PARAMS),
    )
)

MODELS.register(
    Entry(
        key="directional_contrast",
        builder="riseup.models.novelty.models:directional_contrast",
        summary="Per-person detector: the median forecaster's residuals on a few features read jointly along a "
                "direction declared in advance, weighted by the person's correlation shrunk toward the peers'.",
        # Fits nothing on a pretrain_held_out person: its target is fitted on the split's pretrain_fit and
        # pretrain_select people, never scored in a state task, as the common-mode term is, so the
        # selection data stay task_fit and task_select.
        spec=_stream_spec(domains.DirectionalContrast),
        requires=("scipy",),
        params=_STREAM_PARAMS,
    )
)

MODELS.register(
    Entry(
        key="population_reference",
        builder="riseup.models.novelty.models:population_reference",
        summary="Population comparator: each day's features, domain and daily scores standardised against "
                "the peers' same date in the person's cell (median and MAD), one day at a time or the last days "
                "averaged; no personal baseline, no burn-in.",
        # Fits nothing on a pretrain_held_out person: its table is fitted on the split's pretrain_fit and
        # pretrain_select people, never scored in a state task, as the common-mode term is, so the
        # selection data stay task_fit and task_select.
        spec=_stream_spec(domains.PopulationReference),
        requires=("scipy",),
        params=("recent_days", "min_recent", "direction"),
    )
)

MODELS.register(
    Entry(
        key="recent_change",
        builder="riseup.models.novelty.models:recent_change",
        summary="Per-person detector: one feature's last few days, or weeks, taken together and compared with the "
                "person's usual days, a stretch that ended some time ago.",
        spec=_stream_spec(domains.RecentChange),
        requires=("scipy",),
        params=("recent_days", "usual_ends", "usual_days", "min_recent", "min_usual", "compare", "direction"),
    )
)

#: The clustering models that assign the keys they were fitted on only (no ``predict``):
#: admitted under the ``descriptive`` protocol alone (``models.experiment``).
FIT_ONLY_MODELS: tuple[str, ...] = ("ward",)
#: The clustering models that give an assignment and no score per cluster: no
#: metric reading cluster scores (``cluster_auroc``) applies to them (``experiments.gate``). Each one's
#: ``ClusterModel.has_scores`` is false; a test holds the two equal.
UNSCORED_MODELS: tuple[str, ...] = ("ward",)

#: The label-free criteria a clustering rung's own ``selection`` may name (``models.experiment``), each with the
#: models that report it (``None``: every clustering model reading columns): the silhouette, and a mixture's
#: held-out mean log-likelihood. The Davies-Bouldin and Calinski-Harabasz indices are tracked, never targets
#: (``analysis.metrics.registry``: not selectable); every clustering model reading columns reports them.
RUNG_SELECTION_CRITERIA: dict[str, tuple[str, ...] | None] = {
    "silhouette": None,
    "log_likelihood": ("gaussian_mixture",),
}

#: Why a metric gives a model no score on its selection data (:func:`selection_unscored`). ``output_kind``: the
#: metric cannot be computed on what the model outputs -- a configuration mismatch, refused at planning
#: (``experiments.gate.check_selection``). ``not_reported``: a model-reported criterion the model does not report
#: -- the floor reads no column and reports none -- fitted and scored as any model, it never competes.
UNSCORED_OUTPUT_KIND: str = "output_kind"
UNSCORED_NOT_REPORTED: str = "not_reported"
UNSCORED_REASONS: tuple[str, ...] = (UNSCORED_OUTPUT_KIND, UNSCORED_NOT_REPORTED)


def output_read(model: str, family: str, *, output_kind: str | None = None,
                registry: "Registry | None" = None) -> str:
    """The output a metric of ``family`` reads on ``model``'s predictions: the one rule.

    A clustering model writes its assignment and, where it has them, its cluster scores, so a metric reading
    cluster scores (family ``discrimination``) reads its scores -- its assignment where it gives none (a model of
    :data:`UNSCORED_MODELS`) -- and every other clustering metric its assignment. Any other model's is its
    ``output_kind`` (``experiments.gate.output_kind_of``: the generic ``sklearn`` rung reads its estimator).

    Raises
    ------
    ValueError
        No ``output_kind`` for a model that is not a clustering model.
    """
    registry = MODELS if registry is None else registry
    spec = registry.get(model).spec
    if spec is not None and spec.level == "key":
        return "score" if family == "discrimination" and model not in UNSCORED_MODELS else "assignment"
    if output_kind is None:
        raise ValueError(f"model {model!r}: the output a metric reads on it is its output kind, and none was given")
    return str(output_kind)


def selection_unscored(model: str, metric: str, *, family: str, model_reported: bool, output_kind: str | None = None,
                       registry: "Registry | None" = None) -> str | None:
    """Whether ``metric`` gives ``model`` a score on its selection data, and if not, why: the one definition.

    The metric's facts come from the metric registry, which ``riseup.models`` may not import: ``family`` its
    ``Metric.family``, ``model_reported`` its ``Metric.model_reported`` (``experiments.gate.selection_unscored``
    looks them up). Two reasons a metric scores no model:

    - :data:`UNSCORED_OUTPUT_KIND` -- the output the metric reads on the model (:func:`output_read`) does not
      admit the metric's family (``models.schema.metrics_apply_to``, the one applicability list): a probability
      metric on a model giving uncalibrated scores, a metric reading cluster scores on Ward, which assigns only.
    - :data:`UNSCORED_NOT_REPORTED` -- a model-reported criterion (a clustering's label-free criteria,
      ``tabular.models.LABEL_FREE_CRITERIA``) is reported by clustering models reading columns only: never by a
      model of :data:`NO_INPUT_MODELS`, and only by the models
      :data:`RUNG_SELECTION_CRITERIA` names for it where it names some (``log_likelihood``: the Gaussian
      mixture).

    Parameters
    ----------
    model : str
        A model's registry key.
    metric : str
        A metric of the task's kind.
    family : str
        The metric's family.
    model_reported : bool
        Whether the fitted model reports the metric, rather than the scorer computing it from predictions.
    output_kind : str, optional
        What the rung's model outputs; required for a model that is not a clustering model (:func:`output_read`).
    registry : Registry, optional
        :data:`MODELS` by default.

    Returns
    -------
    str or None
        ``None`` when the metric scores the model; else one of :data:`UNSCORED_REASONS`.

    Raises
    ------
    ValueError
        No ``output_kind`` for a model that is not a clustering model.
    """
    from riseup.models import schema

    registry = MODELS if registry is None else registry
    if family not in schema.metrics_apply_to(output_read(model, family, output_kind=output_kind, registry=registry)):
        return UNSCORED_OUTPUT_KIND
    if model_reported:
        spec = registry.get(model).spec
        reporters = RUNG_SELECTION_CRITERIA.get(metric)
        if (spec is None or spec.level != "key" or model in NO_INPUT_MODELS
                or (reporters is not None and model not in reporters)):
            return UNSCORED_NOT_REPORTED
    return None


OBJECTIVES.register(
    Entry(
        key="next_token",
        builder="riseup.models.objectives:NextToken",
        summary="Regress slot t+1 from slots <= t; scored on observed targets only.",
        requires=("torch",),
        params=("loss",),
    )
)
OBJECTIVES.register(
    Entry(
        key="masked_reconstruction",
        builder="riseup.models.objectives:MaskedReconstruction",
        summary="Hide a fraction of observed slots and regress them; scored on hidden slots only.",
        requires=("torch",),
        params=("mask_ratio", "loss"),
    )
)
OBJECTIVES.register(
    Entry(
        key="forecast",
        builder="riseup.models.objectives:Forecast",
        summary="Predict the reader's target span after the window; scored on observed target slots only.",
        requires=("torch",),
        params=("loss",),
    )
)
OBJECTIVES.register(
    Entry(
        key="day_reconstruction",
        builder="riseup.models.day_reconstruction:DayReconstruction",
        summary="Hide blocks of each day and score every hour's wear, steps and heart rate by their likelihood "
                "under the day token.",
        requires=("torch",),
        params=("hidden_fraction", "min_block_hours", "max_block_hours", "p_night", "min_visible_worn_hours",
                "min_worn_hours", "wear_weight", "steps_weight", "hr_weight"),
    )
)

OPTIMISERS.register(
    Entry(
        key="adamw",
        builder="riseup.models.train.optim:build_adamw",
        summary="AdamW; no weight decay on norms, biases and embeddings.",
        requires=("torch",),
        params=("lr", "weight_decay", "betas", "lr_multipliers"),
    )
)
OPTIMISERS.register(
    Entry(
        key="adam",
        builder="riseup.models.train.optim:build_adam",
        summary="Adam, weight decay as an L2 penalty; none on norms, biases and embeddings.",
        requires=("torch",),
        params=("lr", "weight_decay", "betas", "lr_multipliers"),
    )
)
OPTIMISERS.register(
    Entry(
        key="sgd",
        builder="riseup.models.train.optim:build_sgd",
        summary="Stochastic gradient descent with momentum (optionally Nesterov's); none on norms, biases and "
                "embeddings.",
        requires=("torch",),
        params=("lr", "weight_decay", "momentum", "nesterov", "lr_multipliers"),
    )
)

SCHEDULERS.register(
    Entry(
        key="warmup_cosine",
        builder="riseup.models.train.schedule:warmup_cosine",
        summary="Linear warmup then cosine decay, by optimiser step.",
        requires=("torch",),
        params=("warmup_fraction", "final_fraction"),
    )
)
SCHEDULERS.register(
    Entry(
        key="constant",
        builder="riseup.models.train.schedule:constant",
        summary="Linear warmup then a constant rate, by optimiser step.",
        requires=("torch",),
        params=("warmup_fraction",),
    )
)

EPOCH_SCHEDULERS.register(
    Entry(
        key="step",
        builder="riseup.models.train.schedule:step_decay",
        summary="Multiply the rate by gamma every step_epochs epochs.",
        requires=("torch",),
        params=("step_epochs", "gamma"),
    )
)
EPOCH_SCHEDULERS.register(
    Entry(
        key="plateau",
        builder="riseup.models.train.schedule:plateau",
        summary="Multiply the rate by factor when the score early stopping reads stops improving; needs a tuning fold.",
        requires=("torch",),
        params=("factor", "patience"),
    )
)

TRAINING_LOSSES.register(
    Entry(
        key="cross_entropy",
        builder="riseup.models.train.losses:cross_entropy",
        summary="The weighted cross-entropy of the classes.",
        requires=("torch",),
    )
)
TRAINING_LOSSES.register(
    Entry(
        key="focal",
        builder="riseup.models.train.losses:focal",
        summary="The weighted focal loss: the cross-entropy times (1 - p)^gamma, rows fitted well counting less.",
        requires=("torch",),
        params=("gamma",),
    )
)
TRAINING_LOSSES.register(
    Entry(
        key="mse",
        builder="riseup.models.train.losses:mse",
        summary="The weighted squared error of the standardised target.",
        requires=("torch",),
    )
)
TRAINING_LOSSES.register(
    Entry(
        key="mae",
        builder="riseup.models.train.losses:mae",
        summary="The weighted absolute error of the standardised target.",
        requires=("torch",),
    )
)
TRAINING_LOSSES.register(
    Entry(
        key="huber",
        builder="riseup.models.train.losses:huber",
        summary="The weighted Huber loss of the standardised target: squared within delta, absolute beyond.",
        requires=("torch",),
        params=("delta",),
    )
)

__all__ = [
    "ARRAY_CLASSIFICATION_PARAMS",
    "ARRAY_REGRESSION_PARAMS",
    "CLUSTERING_TASK_KINDS",
    "EPOCH_SCHEDULERS",
    "NOVELTY_TASK_KINDS",
    "FIT_ONLY_MODELS",
    "INPUT_KINDS",
    "INPUT_SHAPE_KWARGS",
    "INTEGRATION_MODES",
    "MODELS",
    "MODEL_LEVELS",
    "NETWORK_TRAINING_PARAMS",
    "NO_INPUT_MODELS",
    "OBJECTIVES",
    "OPTIMISERS",
    "SCHEDULERS",
    "SCORE_SCHEDULERS",
    "REGRESSION_TASK_KINDS",
    "RUNG_SELECTION_CRITERIA",
    "SUPERVISED_TASK_KINDS",
    "SUPERVISED_TRAINING_PARAMS",
    "TRAINING_LOSSES",
    "TRAINING_LOSS_TASK_KINDS",
    "SUPPLIED_KWARGS",
    "UNAVAILABLE_REASONS",
    "UNSCORED_MODELS",
    "UNSCORED_NOT_REPORTED",
    "UNSCORED_OUTPUT_KIND",
    "UNSCORED_REASONS",
    "Entry",
    "ModelSpec",
    "Registry",
    "capability",
    "check_fit",
    "describe_models",
    "needs_torch",
    "output_read",
    "selection_unscored",
    "rung_keys",
    "search_refusal",
    "supervised_keys",
]
