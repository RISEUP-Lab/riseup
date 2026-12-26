"""``pretrain`` -- the first of the three verbs. Needs no label and no task.

Three functions, because a runner must be able to say what a run will read,
and what it *is*, before it reads anything:

- :func:`plan` resolves the store, the cohort, the split and the shards -- from
  the shard **index** only, no epoch row.
- :func:`build_run_spec` turns the configurations and the plan into the
  :class:`~riseup.models.io.runs.RunSpec` whose hash is the run's id.
- :func:`pretrain` fits or loads the normalisation, builds the parts from the
  registries, trains, and writes the run directory and the artifact.

**A run is addressed by what it is.** The same configuration on the same cohort
hashes to the same directory, so running it twice is not a new run: a complete
one is refused (:class:`RunComplete`, exit 3 in the runner) unless
``overwrite_run`` discards it (under the run marker), a crashed or stopped one is
resumed from its latest checkpoint, its record kept up to the checkpoint's step
(one that wrote none trains from step 0, the scalar record and event files it
left removed), and a live one is a conflict the run marker reports.

**The people held out from pre-training (``pretrain_held_out``) are never
read**: not by the normalisation pass, not by the training or validation
loaders. A model pre-trained on them would make every downstream number
transductive.
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.models import objectives
from riseup.models import registry
from riseup.models.data import normalise
from riseup.models.data import reader
from riseup.models.io import artifacts, runs
from riseup.models.train.config import TrainConfig
from riseup.preprocessing.io import canonical, paths, run_marker
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing import dense

if t.TYPE_CHECKING:
    import pandas as pd

TRAINED_SPLITS: tuple[str, ...] = (split_rules.PRETRAIN_FIT, split_rules.PRETRAIN_SELECT)


class RunComplete(RuntimeError):
    """The run this spec names is already complete; refusing to redo it silently."""

    def __init__(self, run_id: str, directory: paths.StorePath, code_version: str | None) -> None:
        self.run_id, self.directory, self.code_version = run_id, directory, code_version
        super().__init__(
            f"run {run_id} is already complete at {directory}"
            + (f" (code version {code_version})" if code_version else "")
            + ". Refusing rather than silently redoing it: the result a comparison may be "
            "pointing at would be destroyed. Pass overwrite_run to discard it."
        )


@dataclasses.dataclass(frozen=True)
class Plan:
    """What a run will touch, settled before anything is read."""

    root: paths.StorePath
    filesystem: t.Any
    regime: str | None
    #: The dataset's declared acronym (``runs.require_cohort``) -- the run spec's ``cohort``.
    cohort: str
    #: The canonical build read, or ``None``: unknown, never out of date.
    build_id: str | None
    shard_index: "pd.DataFrame"
    parts: dict[str, list[str]]
    split: dict[str, t.Any]
    #: The run spec's ``split_id`` (``reader.ResolvedSplit``).
    split_id: str
    transforms: tuple[str, ...]
    norm_shards: list[int]
    norm_present: bool
    #: Which statistics standardise the channels (``normalise.STATISTICS``), as the objective declares.
    statistic: str
    n_shards: int
    shards_per_split: dict[str, int]
    #: The shards the validation sample reads, once per run
    #: (``reader.ValidationSample``); empty when there is no validation.
    val_shards: list[int] = dataclasses.field(default_factory=list)


def _split_words(description: t.Mapping[str, t.Any]) -> str:
    """The split a run reads, in a few words, for a refusal: its name or rule, and its set sizes."""
    which = (f"frozen split {description.get('name')!r}" if description.get("strategy") == "frozen"
             else f"{description.get('strategy')} split")
    sizes = ", ".join(f"{name} {int(n):,}" for name, n in (description.get("n") or {}).items())
    return f"{which}: {sizes}" if sizes else which


def dataset_reads(planned: Plan) -> dict[str, t.Any]:
    """What a run of ``planned`` reads of its dataset, for its registration (``run_marker.reading``).

    The canonical tables, and the frozen split it is drawn from, by name; a split drawn by a rule reads no split file
    (``models.experiment.dataset_reads``, the one list every model runner registers from).
    """
    from riseup.models import experiment as experiment_mod

    split = planned.split
    return experiment_mod.dataset_reads(splits=[split.get("name")] if split.get("strategy") == "frozen" else ())


def plan(
    reader_config: reader.ReaderConfig,
    *,
    norm_shards: int,
    channel_transforms: t.Mapping[str, str] | None = None,
    val_shards: int | None = None,
    statistic: str = "moments",
) -> Plan:
    """Resolve the store, draw the split and choose the shards. Reads the index only.

    ``val_shards`` bounds the validation sample (``TrainConfig.val_shards``;
    ``0`` for every shard holding a ``pretrain_select`` participant). ``None`` plans no
    validation, which is what ``predict`` wants. ``statistic`` names the
    statistics the run's objective reads (``normalise.STATISTICS``; its class's
    ``statistic``), which decide which normalisation file the plan looks for.

    A root declaring no ``Acronym`` is refused first, before the index is read
    (``runs.require_cohort`` raises ``runs.NoCohort``, a ``ValueError``): the
    run records its cohort. So is an epochs table still being built
    (``canonical.unfinished_epochs``), unless the reader allows one, and a store
    with no epochs table, as a stopped rebuild can leave it.
    """
    root, filesystem = paths.resolve(reader_config.data_root)
    # The run records its cohort; a root declaring none is refused before any read.
    cohort = runs.require_cohort(root, filesystem=filesystem)
    unfinished = canonical.unfinished_epochs(root, epoch_length_s=reader_config.epoch_length_s, filesystem=filesystem)
    if reader_config.require_complete and unfinished is not None:
        raise ValueError(unfinished)
    try:
        shard_index = reader.cohort_shards(
            root, epoch_length_s=reader_config.epoch_length_s, filesystem=filesystem
        )
    except FileNotFoundError as error:  # no epochs table at this resolution
        raise ValueError(str(error)) from error
    shard_index = shard_index.assign(participant_id=shard_index["participant_id"].astype(str))
    resolved = reader.resolve_split(
        reader_config, shard_index["participant_id"].tolist(), root=root, filesystem=filesystem
    )
    parts = resolved.parts
    if not parts[split_rules.PRETRAIN_FIT]:
        # Said by name here, before anything is priced, rather than as
        # "no shard holds any of these participants" from the normalisation plan.
        raise ValueError(
            f"the split puts nobody in pretrain_fit, the pre-training set ({_split_words(resolved.description)}): "
            "pre-training fits on that set, so this split has nothing to pre-train on. A split drawn with "
            "--pretrain-held-out-fraction 1, or supplied in a file without a pretrain_set column, reserves nobody "
            "for pre-training and is for the supervised tasks only; pre-train with a split that keeps a "
            "pre-training set"
        )
    n_shards = int(shard_index["shard_idx"].nunique())

    shards_per_split = {}
    for name in TRAINED_SPLITS:
        held = shard_index.loc[shard_index["participant_id"].isin(set(parts[name])), "shard_idx"]
        shards_per_split[name] = min(int(held.nunique()), reader_config.max_shards or n_shards)

    slug = normalise.slug_for(
        epoch_length_s=reader_config.epoch_length_s, channels=reader_config.channels, statistic=statistic
    )
    return Plan(
        root=root,
        filesystem=filesystem,
        regime=canonical.dataset_deployment_regime(root, filesystem=filesystem),
        # The identity, not the path: a bucket and a local copy hold one cohort.
        cohort=cohort,
        build_id=canonical.complete_build_id(root, filesystem=filesystem),
        shard_index=shard_index,
        parts=parts,
        split=resolved.description,
        split_id=resolved.split_id,
        transforms=normalise.resolve_transforms(reader_config.channels, channel_transforms),
        norm_shards=normalise.plan_shards(shard_index, parts[split_rules.PRETRAIN_FIT], norm_shards),
        norm_present=normalise.read_record(root, slug, filesystem=filesystem) is not None,
        statistic=statistic,
        n_shards=n_shards,
        shards_per_split=shards_per_split,
        val_shards=(
            normalise.plan_shards(shard_index, parts[split_rules.PRETRAIN_SELECT], val_shards)
            if val_shards is not None and parts[split_rules.PRETRAIN_SELECT]
            else []
        ),
    )


def data_description(reader_config: reader.ReaderConfig, *, batch_size: int) -> dict[str, t.Any]:
    """The reader's configuration **without its location** -- safe to send to a tracker."""
    described = dataclasses.asdict(reader_config)
    described.pop("data_root")
    described["channels"] = list(described["channels"])
    described["batch_size"] = batch_size
    return described


def spec_data(reader_config: reader.ReaderConfig, transforms: t.Sequence[str]) -> dict[str, t.Any]:
    """The window shape the run spec hashes: what decides which numbers a window holds.

    The split's own settings are hashed through ``split_id`` and the location
    through nothing; ``require_complete`` is a safety flag, not a shape.
    """
    return {
        "epoch_length_s": int(reader_config.epoch_length_s),
        "channels": list(reader_config.channels),
        "transforms": list(transforms),
        "window_len": int(reader_config.window_len),
        "step_size": int(reader_config.step_size),
        "max_gap_days": int(reader_config.max_gap_days),
        "day_start_hour": int(reader_config.day_start_hour),
        "respect_sessions": bool(reader_config.respect_sessions),
        "target_gap_days": reader_config.target_gap_days,
        "target_horizon_days": reader_config.target_horizon_days,
        "flag_channels": list(reader_config.flag_channels),
        "max_shards": reader_config.max_shards,
    }


def _keyed(registry_: registry.Registry, key: str, params: t.Mapping[str, t.Any]) -> dict:
    return {"key": key, **registry_.consumed(key, params)}


def build_run_spec(
    reader_config: reader.ReaderConfig, train_config: TrainConfig, planned: Plan
) -> runs.RunSpec:
    """The run's identity, as opposed to how it ran.

    Each part carries only the parameters its registry entry declares it
    consumes, so a flag a model ignores cannot change the id.
    """
    return runs.RunSpec(
        verb="pretrain",
        model=_keyed(registry.MODELS, train_config.model, train_config.model_params),
        objective=_keyed(registry.OBJECTIVES, train_config.objective, train_config.objective_params),
        optimiser=_keyed(registry.OPTIMISERS, train_config.optimiser, train_config.optimiser_params),
        scheduler=_keyed(registry.SCHEDULERS, train_config.scheduler, train_config.scheduler_params),
        max_steps=train_config.max_steps,
        grad_clip=train_config.grad_clip,
        seed=train_config.seed,
        data=spec_data(reader_config, planned.transforms),
        normalisation={
            "slug": normalise.slug_for(
                epoch_length_s=reader_config.epoch_length_s, channels=reader_config.channels,
                statistic=planned.statistic,
            ),
            "shards": [int(s) for s in planned.norm_shards],
        },
        split_id=planned.split_id,
        cohort=planned.cohort,
        # Unsupervised: the model never sees a label. None rather than a
        # placeholder, so a supervised run is distinguishable from this one.
        labelling_id=None,
        canonical_build_id=planned.build_id,
        feature_config=None,
        selection=selection_spec(train_config, planned),
    )


def selection_spec(train_config: TrainConfig, planned: Plan) -> dict[str, t.Any] | None:
    """The validation settings the run id hashes (``RunSpec.selection``), or ``None``.

    Once the best-validation weights ship and validation may end the run, these
    decide what a run produces. ``log_every`` and ``checkpoint_every`` stay out:
    resume is exact, so they change nothing a run computes.
    """
    if not planned.val_shards:
        return None
    return {
        "val_every": int(train_config.val_every),
        "val_shards": [int(s) for s in planned.val_shards],
        "val_windows_per_participant": int(train_config.val_windows_per_participant),
        "patience": train_config.patience,
        "min_delta": float(train_config.min_delta),
        "aggregate": "participant",
    }


def _run_complete(run_id: str, directory: paths.StorePath, filesystem) -> RunComplete:
    """The refusal of a complete run without ``overwrite_run``, naming the code version its manifest records."""
    existing = runs.read_manifest(directory, filesystem=filesystem) or {}
    return RunComplete(run_id, directory, existing.get("code_version"))


def _ship_best(model, trainer, directory, *, filesystem) -> dict[str, t.Any]:
    """Load the best-validation weights into ``model`` when there are any; say which ship.

    The artifact is the best-validation weights whenever the run validated,
    and the last weights otherwise. The last
    weights stay in ``latest.pt`` either way, for ``predict --checkpoint last``.
    """
    from riseup.models.train import checkpoint

    if trainer.best_step is not None:
        best = checkpoint.load(directory, checkpoint.BEST, filesystem=filesystem)
        if best is not None:
            model.load_state_dict(best["model"])
            return {
                "checkpoint": "best",
                "step": trainer.best_step,
                "epoch": trainer.best_epoch,
                "val_loss": trainer.best_val,
            }
    return {"checkpoint": "last", "step": trainer.step, "epoch": trainer.epoch, "val_loss": None}


def make_validation(
    reader_config: reader.ReaderConfig,
    train_config: TrainConfig,
    planned: Plan,
    *,
    batch_size: int,
) -> "reader.ValidationSample | None":
    """The run's fixed validation sample, or ``None`` when the plan has none."""
    if not planned.val_shards:
        return None
    return reader.ValidationSample(
        reader_config,
        planned.parts[split_rules.PRETRAIN_SELECT],
        root=planned.root,
        filesystem=planned.filesystem,
        shard_index=planned.shard_index,
        deployment_regime=planned.regime,
        shards=planned.val_shards,
        windows_per_participant=train_config.val_windows_per_participant,
        batch_size=batch_size,
    )


def make_loader(reader_config, ids, planned: Plan, *, batch_size, num_workers, pin_memory):
    """A ``DataLoader`` over ``ids`` of the planned store -- the one way a split is read."""
    from torch.utils.data import DataLoader

    dataset = reader.CanonicalWindowDataset(
        reader_config,
        ids,
        root=planned.root,
        filesystem=planned.filesystem,
        shard_index=planned.shard_index,
        deployment_regime=planned.regime,
    )
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory
    )


def _build_objective(train_config: TrainConfig) -> t.Any:
    """The run's objective, built from the registry with the parameters it consumes."""
    return registry.OBJECTIVES.build(
        train_config.objective,
        **registry.OBJECTIVES.consumed(train_config.objective, train_config.objective_params),
    )


def check_configuration(reader_config: reader.ReaderConfig, train_config: TrainConfig, planned: Plan) -> None:
    """Refuse a model, objective, reader and plan that do not fit together, before anything is read.

    Every rule reads the configurations and the plan alone, so ``riseup.run.pretrain``
    asks it right after planning, its dry run included (bad configuration, exit 2),
    and :func:`pretrain` asks it first; a dry run never names a run the real one
    would refuse. The rules:

    - the model is trained under the objective (its registry declaration's
      ``objectives``);
    - an objective that forecasts a target (``needs_target``) has one configured
      (``target_gap_days``, ``target_horizon_days``), and a target is configured only
      for such an objective: the reader drops every window without a target, so
      one nothing reads would drop windows for nothing;
    - ``patience`` only with a validation sample (``pretrain_select`` participants)
      to be patient about;
    - with a validation sample, an objective that emits a per-window error
      (``objectives.per_window_error``), which the validation loss is averaged from;
    - the statistics the objective reads (``statistic``) are the ones planned, and
      the flag columns it reads (``needs_flags``) the ones the reader carries;
    - a model declaring a window length (``window_days``) gets windows of that length.

    Raises
    ------
    ValueError
        The rule broken, naming the model or the objective.
    """
    spec_ = registry.MODELS.get(train_config.model).spec
    if spec_ is not None and train_config.objective not in spec_.objectives:
        raise ValueError(
            f"model {train_config.model!r} is not trained under objective "
            f"{train_config.objective!r}; it supports {list(spec_.objectives)}"
        )
    objective = _build_objective(train_config)
    # A target changes what the reader yields -- a window without one is dropped
    # -- so an objective and the reader must agree on whether there is one.
    needs_target = bool(getattr(objective, "needs_target", False))
    if needs_target and not reader_config.has_target:
        raise ValueError(
            f"objective {train_config.objective!r} forecasts a target and none is configured; "
            "set target_gap_days and target_horizon_days"
        )
    if train_config.patience is not None and not planned.val_shards:
        raise ValueError(
            "patience is set but there is no validation sample to be patient about; "
            "early stopping needs pretrain_select participants (the pre-training selection set)"
        )
    if planned.val_shards and objectives.per_window_error(objective) is None:
        raise ValueError(
            f"objective {train_config.objective!r} emits no per-window error, and the validation "
            "loss is averaged from one (per participant); it cannot be validated"
        )
    if reader_config.has_target and not needs_target:
        raise ValueError(
            f"a forecasting target is configured but objective {train_config.objective!r} ignores "
            "it, and every window without a target would be dropped for nothing"
        )
    # Which statistics standardise the channels, and which flag columns the batch carries, are both the
    # objective's to declare (on its class), and both must agree with what was planned and configured.
    statistic = getattr(objective, "statistic", "moments")
    if statistic != planned.statistic:
        raise ValueError(
            f"objective {train_config.objective!r} reads the {statistic!r} statistics, and the plan looked "
            f"for {planned.statistic!r}; plan with statistic={statistic!r}"
        )
    needs_flags = tuple(getattr(objective, "needs_flags", ()))
    if set(needs_flags) != set(reader_config.flag_channels):
        raise ValueError(
            f"objective {train_config.objective!r} reads the flag columns {list(needs_flags)}, and the reader "
            f"carries {list(reader_config.flag_channels)}: a flag no objective reads, or one it reads and "
            "the batch lacks, is refused"
        )
    spec_window = spec_.window_days if spec_ is not None else None
    if spec_window is not None and spec_window != reader_config.window_len:
        raise ValueError(
            f"model {train_config.model!r} reads windows of {spec_window} day(s), and the reader is "
            f"configured for {reader_config.window_len}"
        )


def pretrain(
    reader_config: reader.ReaderConfig,
    train_config: TrainConfig,
    planned: Plan,
    *,
    batch_size: int,
    num_workers: int = 0,
    output_dir: paths.StorePath | None = None,
    resume_run_id: str | None = None,
    overwrite_run: bool = False,
    overwrite_normalisation: bool = False,
    tensorboard: bool = True,
    wandb: t.Mapping[str, t.Any] | None = None,
    command: str | None = None,
    progress: bool = True,
    byte_budget: int | None = None,
    context: t.Any = None,
) -> dict[str, t.Any]:
    """Pre-train one model and write its run directory and artifact.

    Parameters
    ----------
    planned : Plan
        :func:`plan`'s result for the same ``reader_config``.
    output_dir : Path or str, optional
        Where ``runs/`` goes. Defaults to the dataset root, so on the Workbench
        a run lands in the bucket beside the data it was computed from.
    resume_run_id : str, optional
        The id the caller expects this configuration to hash to, read from an
        existing run's manifest. A mismatch is refused: the configuration no
        longer describes that run. Resuming needs no flag otherwise -- a
        resumable directory of the same spec is continued from ``latest.pt``.
    overwrite_run : bool
        Discard a complete run of this spec and redo it. Without it, a
        complete run raises :class:`RunComplete`. The run is discarded only
        once this call holds the run marker, after the normalisation, and
        only if the directory still holds a complete run then: a refusal or
        failure before that point leaves it whole.
    wandb : mapping, optional
        ``{"project": ..., "group": ...}`` to also export scalars, each over at
        least 20 participants (``train/logging/wandb_sink.py``). Off when ``None``.
    byte_budget : int, optional
        The byte budget the run was allowed (``io/budget.budget_in_force``),
        ``None`` when it was lifted. Recorded in the manifest as
        ``byte_budget_bytes``; not hashed, since it bounds what may be read
        rather than what a run computes.
    context : TrialContext, optional
        Handed to the engine, which reports every optimiser step to it
        (``train/context.py``; a search's trial context, for one). ``None``:
        nothing reported. Hashed nowhere: it watches, it changes nothing.

    Returns
    -------
    dict
        The finished manifest, plus ``"run_dir"``.

    Raises
    ------
    ValueError
        A configuration :func:`check_configuration` refuses, checked first.
    RunComplete
        The run exists and is complete, and ``overwrite_run`` is False.
    run_marker.RunInProgress
        A live run holds the directory, or one on another machine does.
    """
    from riseup.models.train import checkpoint
    from riseup.models.train import device as devices
    from riseup.models.train.engine import Trainer
    from riseup.models.train.logging.local import LocalLogger

    check_configuration(reader_config, train_config, planned)
    spec_ = registry.MODELS.get(train_config.model).spec
    objective = _build_objective(train_config)
    statistic = getattr(objective, "statistic", "moments")

    root, filesystem = planned.root, planned.filesystem
    if output_dir is None:
        base, base_filesystem = root, filesystem
    else:
        base, base_filesystem = paths.resolve(output_dir)

    # -- the identity, before anything is read ------------------------------
    spec = build_run_spec(reader_config, train_config, planned)
    run_id = runs.compute_run_id(spec)
    if resume_run_id is not None and resume_run_id != run_id:
        raise ValueError(
            f"the configuration read from run {resume_run_id!r} hashes to {run_id!r}; the "
            "record no longer describes the run it came from, so it is not resumed"
        )
    directory = runs.run_dir(base, run_id)
    if runs.run_state(directory, filesystem=base_filesystem) == "complete" and not overwrite_run:
        raise _run_complete(run_id, directory, base_filesystem)

    # Before the run directory is touched: a refused normalisation leaves nothing behind, a complete run included.
    load_or_fit = normalise.load_or_fit
    statistic_settings = {}
    if statistic == "robust":
        load_or_fit = normalise.load_or_fit_robust
        statistic_settings = {"worn_column": objective.worn_column}
    transform, norm_record, fitted = load_or_fit(
        root,
        epoch_length_s=reader_config.epoch_length_s,
        channels=reader_config.channels,
        transforms=planned.transforms,
        train_ids=planned.parts[split_rules.PRETRAIN_FIT],
        split=planned.split,
        shard_index=planned.shard_index,
        shards=planned.norm_shards,
        filesystem=filesystem,
        overwrite=overwrite_normalisation,
        require_complete=reader_config.require_complete,
        progress=progress,
        **statistic_settings,
    )

    data = data_description(reader_config, batch_size=batch_size)
    paths.mkdir(directory, base_filesystem)

    with run_marker.hold(directory, command=command or "pretrain", filesystem=base_filesystem):
        # Read again under the marker, which no other run can now hold: what the directory holds now decides, so a
        # complete run is discarded only by the run holding the marker, never while another run writes it.
        state = runs.recorded_state(directory, filesystem=base_filesystem)
        if state == "complete" and not overwrite_run:
            raise _run_complete(run_id, directory, base_filesystem)
        if state != "resumable":
            # A complete run is discarded; one with no manifest holds at most what a clear killed midway left, and a
            # checkpoint among it would be resumed from, were this run stopped before its own first one.
            runs.clear_run_dir(directory, filesystem=base_filesystem)
        resume = state == "resumable"
        device = devices.resolve_device(train_config.device)
        precision = devices.resolve_precision(train_config.precision, device)
        devices.seed_everything(train_config.seed, deterministic=train_config.deterministic)

        epochs_per_day = dense.epochs_per_day(reader_config.epoch_length_s)
        model_params = registry.MODELS.consumed(train_config.model, train_config.model_params)
        model = registry.MODELS.build(
            train_config.model,
            n_channels=len(reader_config.channels),
            epochs_per_day=epochs_per_day,
            window_len=reader_config.window_len,
            **model_params,
        ).to(device)
        optimiser = registry.OPTIMISERS.build(
            train_config.optimiser,
            model=model,
            **registry.OPTIMISERS.consumed(train_config.optimiser, train_config.optimiser_params),
        )
        scheduler = registry.SCHEDULERS.build(
            train_config.scheduler,
            optimiser=optimiser,
            total_steps=train_config.max_steps,
            **registry.SCHEDULERS.consumed(train_config.scheduler, train_config.scheduler_params),
        )

        loader_kwargs = dict(
            batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == "cuda"
        )
        train_loader = make_loader(reader_config, planned.parts[split_rules.PRETRAIN_FIT], planned, **loader_kwargs)
        validation = make_validation(reader_config, train_config, planned, batch_size=batch_size)

        if resume and not checkpoint.exists(directory, filesystem=base_filesystem):
            # Nothing to continue from, so the run trains from step 0: the record an attempt
            # that failed before its first checkpoint left would read as this run's first steps.
            paths.remove_file(paths.join(directory, runs.SCALARS_NAME), base_filesystem)
            paths.remove_tree(paths.join(directory, runs.TENSORBOARD_DIRNAME), base_filesystem)
        loggers: list = [
            LocalLogger(directory, filesystem=base_filesystem, tensorboard=tensorboard)
        ]
        if progress and base_filesystem is not None:
            # The bucket copy is published at checkpoints; this is the live one.
            print(f"live logs        : {loggers[0].directory}  (tensorboard --logdir)")
        if wandb is not None:
            from riseup.models.train.logging import wandb_sink

            loggers.append(
                wandb_sink.WandbSink(
                    project=wandb["project"],
                    group=wandb.get("group"),
                    name=run_id,
                    config={
                        "train": train_config.to_dict(),
                        "data": data,
                        "root_kind": "local" if filesystem is None else "remote",
                    },
                    # One rule for every caller of the sink: only a value over more than 20 participants,
                    # on any root (wandb_sink.floor_for_root). Hashed nowhere: a run's id does not move with it.
                    floor=wandb_sink.floor_for_root(root, filesystem=filesystem),
                )
            )

        # What the artifact expects as input: everything a second cohort, or a
        # second person, needs to run these weights. Written by io/artifacts.
        input_spec = {
            "run_id": run_id,
            "model": train_config.model,
            "model_params": model_params,
            "objective": train_config.objective,
            "channels": list(reader_config.channels),
            "epoch_length_s": reader_config.epoch_length_s,
            "epochs_per_day": epochs_per_day,
            "window_len": reader_config.window_len,
            "day_start_hour": reader_config.day_start_hour,
            "layout": spec_.layout if spec_ is not None else None,
            "normalisation": transform.state_dict(),
        }
        trainer = Trainer(
            model=model,
            objective=objective,
            transform=transform,
            optimiser=optimiser,
            scheduler=scheduler,
            train_loader=train_loader,
            validation=validation,
            config=train_config,
            device=device,
            precision=precision,
            run_dir=directory,
            filesystem=base_filesystem,
            loggers=loggers,
            extra_state={"data": data, "split": planned.split, "input_spec": input_spec},
            progress=progress,
            context=context,
        )
        resumed = resume and trainer.resume()
        if resumed:
            # The steps after the checkpoint are trained and logged again: the record continues from it.
            loggers[0].continue_from(trainer.step)

        manifest = runs.start_manifest(
            spec=spec,
            command=command,
            data_root=str(root),
            train_config=train_config.to_dict(),
            data=data,
            split=planned.split,
            normalisation={
                "slug": spec.normalisation["slug"],
                "fitted_this_run": fitted,
                # The build the statistics were fitted on, beside the run's own canonical_build_id.
                "canonical_build_id": norm_record.get("canonical_build_id"),
                "statistics": norm_record["statistics"],
                "n_participants": norm_record["n_participants"],
                "shards": norm_record["shards"],
            },
            canonical_build_id=planned.build_id,
            deployment_regime=planned.regime,
            n_parameters=sum(p.numel() for p in model.parameters()),
            resumed_from_step=trainer.step if resumed else None,
            input_spec=input_spec,
            byte_budget_bytes=byte_budget,
        )
        runs.write_manifest(directory, manifest, filesystem=base_filesystem)

        status, exit_code = "failed", 1
        artifact_from = None
        try:
            trainer.fit()
            artifact_from = _ship_best(model, trainer, directory, filesystem=base_filesystem)
            artifacts.save_artifact(
                directory, spec=input_spec, state_dict=model.state_dict(), filesystem=base_filesystem
            )
            status, exit_code = "complete", 0
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            manifest = runs.finish_manifest(
                manifest,
                status=status,
                exit_code=exit_code,
                steps=trainer.step,
                epochs_completed=trainer.epoch,
                stop_reason=trainer.stop_reason,
                artifact_from=artifact_from,
                best_val_loss=trainer.best_val,
                ledger=trainer.ledger.summary(),
                wandb_withheld=sum(getattr(l, "n_withheld", 0) for l in loggers),
            )
            runs.write_manifest(directory, manifest, filesystem=base_filesystem)
            for logger in loggers:
                logger.close(exit_code)

    return {**manifest, "run_dir": str(directory)}


__all__ = [
    "Plan",
    "RunComplete",
    "TRAINED_SPLITS",
    "build_run_spec",
    "check_configuration",
    "data_description",
    "make_loader",
    "make_validation",
    "plan",
    "pretrain",
    "selection_spec",
    "spec_data",
]
