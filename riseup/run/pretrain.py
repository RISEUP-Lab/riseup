"""Pre-train a model on a canonical store -- self-supervised, no labels.

    python -m riseup.run.pretrain --data-root data/my_study --max-gap-days 7 --day-start-hour 0 --model causal_transformer \\
        --objective next_token --max-steps 500

Reads the canonical ``epochs`` table through ``riseup/models/data/reader.py``,
trains through
``riseup/models/train/`` and writes ``<root>/runs/<run_id>/``: a manifest, a
scalar log, TensorBoard events, checkpoints and the artifact -- the
best-validation weights when the run validated, the last otherwise -- with the
input spec that makes them usable. ``--data-root`` is required (the platform
has no default bucket); on the Workbench it is the study's bucket and the run
lands beside it -- a checkpoint is bulk and persistent, so it never goes to the
VM disk.

Examples
--------

    # What would be read and written, reading nothing.
    python -m riseup.run.pretrain --data-root data/my_study --max-gap-days 7 --day-start-hour 0 --model masked_encoder \\
        --objective masked_reconstruction --dry-run

    # BERT-style masked reconstruction on Apple silicon, with W&B.
    python -m riseup.run.pretrain --data-root data/my_study --max-gap-days 7 --day-start-hour 0 --model masked_encoder \\
        --objective masked_reconstruction --device mps --wandb

    # The day tokeniser: one-day windows from noon to noon, under a frozen split.
    python -m riseup.run.pretrain --data-root data/my_study --max-gap-days 7 --day-start-hour 12 \\
        --model day_tokeniser --objective day_reconstruction --window-len 1 \\
        --split-strategy frozen --split-name my_split

    # Continue a stopped run from its latest checkpoint.
    python -m riseup.run.pretrain --data-root data/my_study --resume <run_id>

    # A bounded Workbench smoke run.
    python -m riseup.run.pretrain --data-root gs://<training-bucket> --max-gap-days 7 --day-start-hour 0 \\
        --model causal_transformer --objective next_token \\
        --max-shards 2 --norm-shards 2 --max-steps 200

    tensorboard --logdir data/my_study/runs

Why it counts bytes
-------------------

One pass over the training data reads every shard holding a training
participant, whole. The runner states that volume -- plus the
normalisation pass, when the statistics are not on disk yet -- before the first
read, and refuses above the byte budget (``--byte-budget-gib``, 3 GiB by
default; ``--force-full-read`` lifts it). ``--max-shards`` and ``--norm-shards``
bound a run. The validation sample (``--val-shards`` spread shards,
``--val-windows-per-participant`` windows per person) is read once and held
fixed, so validation costs one read, not one per evaluation or per pass.

When it stops, and what it ships
--------------------------------

At ``--max-steps``, or earlier with ``--patience N``: N validations in a row
without ``val/loss`` falling below the best by more than ``--min-delta``. An
early-stopped run is **complete**, not resumable. The artifact is the
best-validation weights; ``predict --checkpoint last`` applies the last ones.

What a run is, and the two OVERWRITE guards
--------------------------------------------

A run is addressed by a content hash of what it is -- the model and the
parameters it consumes, the objective, the optimiser and schedule, the run
length, the seed, the window shape, the normalisation inputs, the split rule,
the cohort, the build and the validation settings that choose the shipped
weights. The same
command therefore names the same directory, and the runner says which state it
found: a **complete** run is refused with exit 3 (``--overwrite-run`` discards
it), a crashed or stopped one is **resumed** from its latest checkpoint with no
flag, and a live one is refused with exit 4 by the run marker, as is any run
while another run writes the tables or the split it reads. ``--resume
<run_id>`` is the explicit form: the configuration is read back from that run's
manifest and must still hash to it.

The other thing a run can overwrite is the root's **normalisation file**. It is
reused when present and its settings agree, refused when they disagree or it
was fitted on another build of the canonical tables, and refitted only under
``--overwrite``.

What it does not do
-------------------

It computes no scientific metric: the logged scalars are model-selection
devices. It reads no label, and it never reads a participant held out from
pre-training (``pretrain_held_out``). It does not hold the dataset's run
marker -- it changes nothing in the store -- but it holds one on its own run
directory.
"""

from __future__ import annotations

import argparse
import sys

# isort: off
from riseup.models import openmp

openmp.load_torch_first()  # before riseup.preprocessing, which loads skdh
# isort: on

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths, run_marker, workbench
from riseup.run import _entry

resolve = workbench.resolve_data_root
human = budget.human

WANDB_DEFAULT_PROJECT = "riseup-pretrain"


def _pretrainable_models() -> list[str]:
    from riseup.models import registry  # torch-free: the listing costs nothing

    return [k for k in registry.MODELS.keys()
            if registry.MODELS.get(k).spec is None or registry.MODELS.get(k).spec.objectives]


#: The models ``--model`` offers: those trainable under a pre-training objective.
#: A supervised classifier (``objectives=()``, ``models/supervised/``) is fitted
#: per round by an experiment, never pre-trained.
PRETRAINABLE_MODELS: list[str] = _pretrainable_models()

#: The model and objective parameters the command line offers, by name (each ``--<name>``). Every one is
#: unset by default, so a part takes its builder's own default (:func:`_given`).
MODEL_FLAGS: tuple[str, ...] = ("d_model", "n_layers", "n_heads", "dropout", "n_queries", "d_day", "d_head",
                                "period_days")
OBJECTIVE_FLAGS: tuple[str, ...] = ("loss", "mask_ratio", "hidden_fraction", "min_block_hours", "max_block_hours",
                                    "p_night", "min_visible_worn_hours", "min_worn_hours", "wear_weight",
                                    "steps_weight", "hr_weight")


def _given(registry_, key: str, offered: dict) -> dict:
    """The parameters ``key`` consumes, a flag left unset taking the builder's own default.

    Recorded explicitly either way, so the run's identity is the values it ran with: the day tokeniser
    takes its 128-wide encoder while a placeholder keeps its 64, from one set of flags.
    """
    consumed = registry_.consumed(key, offered)
    unset = [name for name, value in consumed.items() if value is None]
    defaults = registry_.defaults(key) if unset else {}
    return {name: defaults[name] if value is None else value for name, value in consumed.items()
            if value is not None or name in defaults}


def _transform_pair(text: str) -> tuple[str, str]:
    channel, separator, transform = text.partition("=")
    if not separator or not channel or not transform:
        raise argparse.ArgumentTypeError(f"expected <channel>=<transform>, got {text!r}")
    return channel, transform


def _minimum(text: str) -> tuple[str, float]:
    column, separator, value = text.partition("=")
    try:
        number = float(value)
    except ValueError:
        number = None
    if not separator or not column or number is None:
        raise argparse.ArgumentTypeError(f"expected <column>=<number>, got {text!r}")
    return column, number


def _configs(args: argparse.Namespace, root):
    """``(ReaderConfig, TrainConfig, batch_size)`` from the command line."""
    from riseup.models.data import reader
    from riseup.models.train.config import TrainConfig

    reader_config = reader.ReaderConfig(
        data_root=root,
        epoch_length_s=args.epoch_length_s,
        channels=tuple(args.channels),
        window_len=args.window_len,
        step_size=args.step_size,
        max_gap_days=args.max_gap_days,
        day_start_hour=args.day_start_hour,
        respect_sessions=not args.no_respect_sessions,
        target_gap_days=args.target_gap_days,
        target_horizon_days=args.target_horizon_days,
        pretrain_select_fraction=args.pretrain_select_fraction,
        pretrain_held_out_fraction=args.pretrain_held_out_fraction,
        split_strategy=args.split_strategy,
        split_name=args.split_name,
        split_min=tuple(args.split_min or ()),
        seed=args.seed,
        max_shards=args.max_shards,
    )
    from riseup.models import registry

    # The command line offers every part's flags; each part keeps only the ones
    # its registry entry declares it consumes, so a flag a model ignores
    # reaches neither the builder nor the run's identity.
    offered = {
        "model": {name: getattr(args, name) for name in MODEL_FLAGS},
        "objective": {name: getattr(args, name) for name in OBJECTIVE_FLAGS},
        "optimiser": {"lr": args.lr, "weight_decay": args.weight_decay},
        "scheduler": {"warmup_fraction": args.warmup_fraction},
    }
    train_config = TrainConfig(
        model=args.model,
        objective=args.objective,
        optimiser=args.optimiser,
        scheduler=args.scheduler,
        model_params=_given(registry.MODELS, args.model, offered["model"]),
        objective_params=_given(registry.OBJECTIVES, args.objective, offered["objective"]),
        optimiser_params=registry.OPTIMISERS.consumed(args.optimiser, offered["optimiser"]),
        scheduler_params=registry.SCHEDULERS.consumed(args.scheduler, offered["scheduler"]),
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        grad_clip=None if args.grad_clip <= 0 else args.grad_clip,
        log_every=args.log_every,
        val_every=args.val_every,
        val_shards=args.val_shards,
        val_windows_per_participant=args.val_windows_per_participant,
        patience=args.patience,
        min_delta=args.min_delta,
        checkpoint_every=args.checkpoint_every,
        keep_checkpoints=args.keep_checkpoints,
        precision=args.precision,
        device=args.device,
        compile=args.compile,
        deterministic=args.deterministic,
        seed=args.seed,
    )
    return reader_config, train_config, args.batch_size


def _configs_from_manifest(manifest: dict, root):
    """A resumed run's configurations, read back from its own record."""
    from riseup.models.data import reader
    from riseup.models.train.config import TrainConfig

    data = dict(manifest["data"])
    if "day_start_hour" not in data:
        raise ValueError(
            "the run's record predates day_start_hour, so the hours its windows held are not "
            "recorded; it cannot be resumed. Start it afresh with --day-start-hour 0, which reproduces "
            "its calendar-day windows"
        )
    batch_size = data.pop("batch_size")
    data["channels"] = tuple(data["channels"])
    return (
        reader.ReaderConfig(data_root=root, **data),
        TrainConfig.from_dict(manifest["train_config"]),
        batch_size,
    )


def run(args: argparse.Namespace) -> int:
    from riseup.models import registry
    from riseup.preprocessing.outcomes import splits

    if not args.resume and (not args.model or not args.objective):
        print("--model and --objective are required (or --resume <run_id>)", file=sys.stderr)
        return 2
    if not args.resume and args.max_gap_days is None:
        print(
            "--max-gap-days is required (or --resume <run_id>): it decides which windows exist, "
            "so it has no default. The DL path's recommended value is 7.",
            file=sys.stderr,
        )
        return 2
    if not args.resume and args.day_start_hour is None:
        print(
            "--day-start-hour is required (or --resume <run_id>): it decides which hours a window "
            "holds, so it has no default. 0 gives calendar days; 12 gives noon-to-noon days, so a "
            "night is never split across two days.",
            file=sys.stderr,
        )
        return 2

    try:
        root, filesystem = resolve(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing

    from riseup.models import pretrain as verb
    from riseup.models.io import runs

    if args.output_dir:
        base, base_filesystem = paths.resolve(args.output_dir)
    else:
        base, base_filesystem = root, filesystem

    channel_transforms = dict(args.channel_transform or [])
    if args.resume:
        try:
            resumed_dir = runs.run_dir(base, args.resume)
        except ValueError as error:
            print(f"bad --resume: {error}", file=sys.stderr)
            return 2
        manifest = runs.read_manifest(resumed_dir, filesystem=base_filesystem)
        if manifest is None:
            print(f"no run {args.resume!r} under {runs.runs_dir(base)}", file=sys.stderr)
            return 2
        try:
            reader_config, train_config, batch_size = _configs_from_manifest(manifest, root)
        except ValueError as error:
            print(f"cannot resume {args.resume}: {error}", file=sys.stderr)
            return 2
        channel_transforms = dict(
            zip(
                manifest["input_spec"]["channels"],
                manifest["input_spec"]["normalisation"]["transforms"],
            )
        )
        print(f"resuming         : {args.resume} (configuration read from its manifest)")
    else:
        try:
            reader_config, train_config, batch_size = _configs(args, root)
        except ValueError as error:
            print(f"bad configuration: {error}", file=sys.stderr)
            return 2

    # What the objective reads, declared on its class: which statistics standardise the channels, and
    # which flag columns the batch carries beside them (a resumed run's are in its own record).
    objective_class = registry.OBJECTIVES.resolve(train_config.objective)
    statistic = getattr(objective_class, "statistic", "moments")
    if not args.resume:
        import dataclasses

        reader_config = dataclasses.replace(
            reader_config, flag_channels=tuple(getattr(objective_class, "needs_flags", ()))
        )
    try:
        planned = verb.plan(
            reader_config,
            norm_shards=args.norm_shards,
            channel_transforms=channel_transforms,
            val_shards=train_config.val_shards,
            statistic=statistic,
        )
    except ValueError as error:
        print(f"bad configuration: {error}", file=sys.stderr)
        return 2
    if args.resume:
        # The shards the statistics were fitted over are part of what is compared,
        # so a resumed run asks for the ones its first half used.
        import dataclasses

        planned = dataclasses.replace(
            planned, norm_shards=[int(s) for s in manifest["normalisation"]["shards"]]
        )
    # The model, the objective, the reader and the plan must fit together; refused here, the dry run
    # included, so a dry run never names a run the real one would refuse.
    try:
        verb.check_configuration(reader_config, train_config, planned)
    except ValueError as error:
        print(f"bad configuration: {error}", file=sys.stderr)
        return 2

    entry = registry.MODELS.get(train_config.model)
    available, reason = registry.MODELS.availability(train_config.model)
    spec = verb.build_run_spec(reader_config, train_config, planned)
    run_id = runs.compute_run_id(spec)
    directory = runs.run_dir(base, run_id)
    state = runs.run_state(directory, filesystem=base_filesystem)

    def counted(n: int) -> str:
        return f"{n:,}"

    print(f"dataset folder   : {root}")
    print(f"reading          : {'local root' if filesystem is None else 'remote store'}")
    print(f"deployment regime: {planned.regime or '(undeclared)'}")
    scaled = ("median/IQR-scaled over the pre-training set's worn hours" if planned.statistic == "robust"
              else "z-scored")
    print(f"channels         : {list(reader_config.channels)} -> {list(planned.transforms)}, {scaled}"
          + (f"; flags {list(reader_config.flag_channels)}, never normalised" if reader_config.flag_channels else ""))
    print(
        f"windows          : length={reader_config.window_len}d step={reader_config.step_size}d "
        f"max_gap_days={reader_config.max_gap_days} day_start_hour={reader_config.day_start_hour}"
        + (
            f"; target gap={reader_config.target_gap_days}d "
            f"horizon={reader_config.target_horizon_days}d (windows without one are dropped)"
            if reader_config.has_target
            else ""
        )
    )
    print(f"model            : {train_config.model} {train_config.model_params} -- {entry.summary}")
    print(f"objective        : {train_config.objective} {train_config.objective_params}")
    print(
        f"cohort           : {spec.cohort} -- {counted(len(planned.shard_index))} participants, "
        f"{planned.n_shards} shard(s); split '{planned.split.get('name', planned.split['strategy'])}' "
        + "  ".join(f"{k}={counted(v)}" for k, v in planned.split["n"].items())
        + "  (pretrain_held_out, the people held out from pre-training, is never read)"
    )
    print(
        f"run              : {run_id}  ({state}"
        + {
            "absent": ")",
            "complete": "; --overwrite-run discards it)",
            "resumable": "; continues from its latest checkpoint)",
            "running": "; held by a live process)",
        }[state]
    )
    if not available:
        print(f"\nmodel {train_config.model!r} is unavailable: {reason}", file=sys.stderr)
        return 1
    if state == "complete" and not args.overwrite_run and not args.dry_run:
        existing = runs.read_manifest(directory, filesystem=base_filesystem) or {}
        print(
            f"\nrun {run_id} is already complete at {directory}"
            + (f" (code version {existing.get('code_version')})" if existing.get("code_version") else "")
            + ".\nRefusing rather than silently redoing it: the result a comparison may be "
            "pointing at would be destroyed. Pass --overwrite-run to discard it.",
            file=sys.stderr,
        )
        return _entry.EXIT_ALREADY_COMPLETE

    # -- the byte statement, before anything is read -------------------------
    fits = args.overwrite or not planned.norm_present
    # Training re-reads its shards every pass; the validation sample and the
    # normalisation fit read theirs once per run.
    per_pass = planned.shards_per_split[splits.PRETRAIN_FIT]
    n_read = per_pass + len(planned.val_shards) + (len(planned.norm_shards) if fits else 0)
    to_read = budget.estimate_read_bytes(
        root, n_selected=n_read, n_total=planned.n_shards, table="epochs", filesystem=filesystem
    )
    print(
        f"normalisation    : "
        + (
            f"to be fitted over {len(planned.norm_shards)} shard(s) of the pre-training set's participants"
            if fits
            else "on disk; reused if its settings and build agree, refused if not"
        )
    )
    print(
        f"epochs read      : {'unpriced' if to_read is None else '~' + human(to_read)} -- "
        f"{per_pass} training shard read(s) per pass over the data, plus "
        f"{len(planned.val_shards)} for the validation sample"
        + (f" and {len(planned.norm_shards)} for the normalisation" if fits else "")
        + ", each once. A long run makes several passes."
    )
    refused = budget.refusal(
        to_read,
        force=args.force_full_read,
        budget=budget.budget_from_args(args),
        hint="python -m riseup.run.pretrain ... --max-shards 2 --norm-shards 2",
        root=root,
    )
    if refused:
        print(f"\n{refused}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"\n--dry-run: nothing read, nothing written. The run would go to {directory}.")
        return 0

    wandb = None
    if args.wandb:
        wandb = {"project": args.wandb_project, "group": args.wandb_group}
        from riseup.models.train.logging import wandb_sink

        # The sink's floor, on every root: nothing over 20 participants or fewer (wandb_sink.floor_for_root).
        print(
            f"tracking         : W&B project {args.wandb_project!r} -- scalars over more than "
            f"{wandb_sink.floor_for_root(root, filesystem=filesystem)} participants only; the full record stays "
            "in the run directory"
        )

    try:
        # Registered as reading the dataset for the whole run (io/run_marker): exit 4 while a run writes what it
        # reads, and no such run starts meanwhile.
        with run_marker.reading(root, command=_entry.command_line("pretrain"), run_directory=directory,
                                reads=verb.dataset_reads(planned), filesystem=filesystem):
            manifest = verb.pretrain(
                reader_config,
                train_config,
                planned,
                batch_size=batch_size,
                num_workers=args.num_workers,
                output_dir=args.output_dir,
                resume_run_id=args.resume,
                overwrite_run=args.overwrite_run,
                overwrite_normalisation=args.overwrite,
                tensorboard=not args.no_tensorboard,
                wandb=wandb,
                command=_entry.command_line("pretrain"),
                byte_budget=budget.budget_in_force(args),
            )
    except verb.RunComplete as error:  # the state changed between the check above and the run
        print(f"\n{error}", file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE
    except ValueError as error:  # a refused normalisation, a resumed record that no longer hashes to its run
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1

    ledger = manifest["ledger"]
    print(
        f"\nrun              : {manifest['run_id']}  ({manifest['status']})"
        f"\nwritten to       : {manifest['run_dir']}"
        f"\nsteps            : {manifest['steps']:,} in {ledger['wall_seconds']:.0f} s on "
        f"{ledger['device']} ({ledger['precision']}), {ledger['windows']:,} windows"
        f"\nbest val loss    : {manifest['best_val_loss']}"
        f"\nstopped because  : {'early stopping' if manifest.get('stop_reason') == 'early_stop' else 'the step budget'}"
        f"; {manifest.get('epochs_completed', 0)} full pass(es) over the training data"
    )
    shipped = manifest.get("artifact_from") or {}
    if shipped:
        print(
            f"artifact         : the {'best-validation' if shipped['checkpoint'] == 'best' else 'last'} "
            f"weights, from step {shipped['step']:,}"
        )
    if manifest.get("wandb_withheld"):
        from riseup.models.train.logging import wandb_sink

        print(
            f"W&B              : {manifest['wandb_withheld']} value(s) withheld -- computed over "
            f"{wandb_sink.floor_for_root(root, filesystem=filesystem)} participants or fewer; they are in "
            "scalars.jsonl"
        )
    _entry.report(
        run_id=manifest["run_id"], run_dir=manifest["run_dir"], steps=manifest["steps"],
        best_val_loss=manifest["best_val_loss"], status=manifest["status"],
    )
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be read and written; reads nothing.
  python -m riseup.run.pretrain --data-root data/my_study --max-gap-days 7 --day-start-hour 0 \\
      --model masked_encoder --objective masked_reconstruction --dry-run

  # Continue a stopped run from its latest checkpoint.
  python -m riseup.run.pretrain --data-root data/my_study --resume <run_id>"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models import objectives, registry
    from riseup.models.train.config import DEVICES, PRECISIONS, TrainConfig
    from riseup.preprocessing.outcomes import splits

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=HELP_EXAMPLES,
        formatter_class=_entry.ExamplesHelpFormatter,
    )
    store = parser.add_argument_group("store")
    store.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="The dataset folder: a local path or a gs:// URI.",
    )
    store.add_argument("--epoch-length-s", type=int, default=3600)
    store.add_argument(
        "--channels", nargs="+", default=["steps", "hr_avg"],
        help="Epoch columns to carry, in order. The channel axis is declared, never discovered.",
    )
    store.add_argument(
        "--channel-transform", action="append", type=_transform_pair, metavar="CHANNEL=TRANSFORM",
        help="Transform applied before the z-score (log1p, log_mg_plus_1, raw). Default: "
        "log1p for steps, log_mg_plus_1 for enmo, raw otherwise.",
    )

    windows = parser.add_argument_group("windows")
    windows.add_argument("--window-len", type=int, default=7, help="Window length, in days.")
    windows.add_argument("--step-size", type=int, default=1, help="Stride, in days.")
    windows.add_argument(
        "--max-gap-days", type=int, default=None,
        help="Longest run of missing days bridged rather than broken on. Required (but for "
        "--resume, which reads it from the run): it decides which windows exist. The DL path's "
        "recommended value is 7; the classical sweep uses 1.",
    )
    windows.add_argument(
        "--day-start-hour", type=int, default=None,
        help="The hour a window's days start at, 0 to 23. Required (but for --resume, which reads "
        "it from the run): it decides which hours a window holds. 0 gives calendar days; 12 gives "
        "noon-to-noon days, so a night is never split across two days.",
    )
    windows.add_argument("--no-respect-sessions", action="store_true")
    windows.add_argument(
        "--target-gap-days", type=int, default=None,
        help="Days between a window's end and its forecasting target. Required by, and only by, "
        "the forecast objective; a window without a target is dropped.",
    )
    windows.add_argument(
        "--target-horizon-days", type=int, default=None,
        help="Length of the forecasting target, in days. Required by, and only by, the forecast "
        "objective.",
    )

    split = parser.add_argument_group("split")
    split.add_argument(
        "--pretrain-select-fraction", type=float, default=0.15,
        help="Share of the cohort's participants a hash or permutation draw puts in pretrain_select, the "
        "pre-training selection set early stopping and checkpoints choose on (riseup.run.split's default is 0).",
    )
    split.add_argument(
        "--pretrain-held-out-fraction", type=float, default=0.15,
        help="Share of the cohort's participants a hash or permutation draw puts in pretrain_held_out, the people "
        "held out from pre-training and never read by it (riseup.run.split's default is 1). The rest are "
        "pretrain_fit, the pre-training set.",
    )
    split.add_argument(
        "--split-strategy", default=splits.DEFAULT_STRATEGY, choices=list(splits.STRATEGY_NAMES),
        help="hash or permutation draw the split from --pretrain-select-fraction, --pretrain-held-out-fraction and "
        "--seed; frozen reads <root>/splits/<--split-name>.parquet, which must be frozen (riseup.run.split writes "
        "<name>.frozen.json).",
    )
    split.add_argument(
        "--split-name", default=None,
        help="The frozen split to read, e.g. my_split. Required by, and only by, --split-strategy frozen.",
    )
    split.add_argument(
        "--split-min", type=_minimum, action="append", metavar="COLUMN=VALUE", default=None,
        help="Frozen split only, repeatable: read a participant only where this numeric column of the "
        "split file is at least VALUE (e.g. my_column=10). Moves nobody between sets; part of the "
        "run's identity.",
    )
    split.add_argument(
        "--seed", type=int, default=TrainConfig.seed, help="Seeds the split, the data order and the model."
    )

    loader = parser.add_argument_group("loader")
    loader.add_argument("--batch-size", type=int, default=64)
    loader.add_argument(
        "--num-workers", type=int, default=0,
        help="DataLoader workers. With workers a resume restarts the interrupted pass.",
    )
    loader.add_argument(
        "--max-shards", type=int, default=None,
        help="Read at most this many shards per split. A smoke bound, not a sampling strategy.",
    )

    norm = parser.add_argument_group("normalisation")
    norm.add_argument(
        "--norm-shards", type=int, default=8,
        help="Shards the normalisation pass reads, spread across the store. 0 = all.",
    )
    norm.add_argument("--overwrite", action="store_true", help="Refit the root's normalisation file.")

    model = parser.add_argument_group("model")
    model.add_argument("--model", choices=PRETRAINABLE_MODELS, default=None)
    model.add_argument("--objective", choices=registry.OBJECTIVES.keys(), default=None)
    # Unset by default: each model and objective takes its builder's own default (_given).
    model.add_argument("--d-model", type=int, default=None)
    model.add_argument("--n-layers", type=int, default=None)
    model.add_argument("--n-heads", type=int, default=None)
    model.add_argument("--dropout", type=float, default=None)
    model.add_argument("--n-queries", type=int, default=None, help="day_tokeniser only: the pooling queries, K.")
    model.add_argument("--d-day", type=int, default=None, help="day_tokeniser only: the day token's width.")
    model.add_argument("--d-head", type=int, default=None, help="day_tokeniser only: the head's width.")
    model.add_argument(
        "--period-days", type=int, default=None,
        help="seasonal_naive only: the seasonal period, in days.",
    )
    model.add_argument("--mask-ratio", type=float, default=None, help="masked_reconstruction only.")
    model.add_argument("--loss", choices=list(objectives.LOSSES), default=None)
    day = parser.add_argument_group("day_reconstruction",
                                    "Each one left unset takes the day_reconstruction objective's own default.")
    day.add_argument("--hidden-fraction", type=float, default=None,
                     help="The share of a day's in-span hours the mask hides, rho.")
    day.add_argument("--min-block-hours", type=int, default=None, help="Shortest hidden block.")
    day.add_argument("--max-block-hours", type=int, default=None, help="Longest hidden block.")
    day.add_argument("--p-night", type=float, default=None,
                     help="Probability the first block is forced onto the night.")
    day.add_argument("--min-visible-worn-hours", type=int, default=None,
                     help="Worn hours a mask leaves visible, V_min.")
    day.add_argument("--min-worn-hours", type=int, default=None,
                     help="Worn hours a day needs to be scored, H_min.")
    day.add_argument("--wear-weight", type=float, default=None, help="Weight of the wear term.")
    day.add_argument("--steps-weight", type=float, default=None, help="Weight of the steps term.")
    day.add_argument("--hr-weight", type=float, default=None, help="Weight of the heart-rate term.")

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--optimiser", choices=registry.OPTIMISERS.keys(), default=TrainConfig.optimiser)
    optim.add_argument("--scheduler", choices=registry.SCHEDULERS.keys(), default=TrainConfig.scheduler)
    optim.add_argument("--lr", type=float, default=3e-4)
    optim.add_argument("--weight-decay", type=float, default=0.05)
    optim.add_argument("--warmup-fraction", type=float, default=0.05)
    optim.add_argument("--max-steps", type=int, default=TrainConfig.max_steps, help="Optimiser steps.")
    optim.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum)
    optim.add_argument(
        "--grad-clip", type=float, default=TrainConfig.grad_clip, help="Max gradient norm; 0 disables."
    )
    optim.add_argument("--precision", choices=list(PRECISIONS), default=TrainConfig.precision)
    optim.add_argument("--device", choices=list(DEVICES), default=TrainConfig.device)
    optim.add_argument("--compile", action="store_true", help="torch.compile the model.")
    optim.add_argument("--deterministic", action="store_true")

    run_group = parser.add_argument_group("run")
    run_group.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    run_group.add_argument("--val-every", type=int, default=TrainConfig.val_every)
    run_group.add_argument(
        "--val-shards", type=int, default=TrainConfig.val_shards,
        help="Shards the fixed validation sample reads, once, spread across the store. "
        "0 = every shard holding a participant of the pre-training selection set (pretrain_select).",
    )
    run_group.add_argument(
        "--val-windows-per-participant", type=int, default=TrainConfig.val_windows_per_participant,
        help="Windows drawn per participant of the pre-training selection set (pretrain_select), without "
        "overlapping spans. 0 = every window.",
    )
    run_group.add_argument(
        "--patience", type=int, default=None,
        help="Early stopping: end the run after this many validations in a row without "
        "improvement. Default: never stop early.",
    )
    run_group.add_argument(
        "--min-delta", type=float, default=TrainConfig.min_delta,
        help="For patience only: an improvement is val/loss more than this below the last "
        "improvement. best.pt is always the lowest val/loss. Default 0.",
    )
    run_group.add_argument("--checkpoint-every", type=int, default=TrainConfig.checkpoint_every)
    run_group.add_argument("--keep-checkpoints", type=int, default=TrainConfig.keep_checkpoints)
    run_group.add_argument(
        "--output-dir", default=None,
        help="Where runs/ goes: a path or a gs:// URI. Default: the dataset root.",
    )
    run_group.add_argument(
        "--resume", default=None, metavar="RUN_ID",
        help="Continue this run, its configuration read back from its manifest. Without it, the "
        "same command resumes a crashed or stopped run of the same specification anyway.",
    )
    run_group.add_argument(
        "--overwrite-run", action="store_true",
        help="Discard a complete run of this specification and redo it. Without it, a complete "
        "run is refused with exit 3.",
    )
    run_group.add_argument("--no-tensorboard", action="store_true")
    run_group.add_argument("--dry-run", action="store_true", help="Plan and price the run; read nothing.")
    budget.add_budget_arguments(run_group)

    tracking = parser.add_argument_group("tracking")
    tracking.add_argument(
        "--wandb", action="store_true",
        help="Also export scalars to Weights & Biases: finite floats, nothing else, each over more than "
        f"{schema.DISCLOSURE_FLOOR} participants on any root (or the higher DisclosureFloor a root declares; "
        f"wandb_sink.floor_for_root), {_entry.WANDB_LOGIN}.",
    )
    tracking.add_argument("--wandb-project", default=WANDB_DEFAULT_PROJECT)
    tracking.add_argument("--wandb-group", default=None)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return _entry.run_main("pretrain", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
