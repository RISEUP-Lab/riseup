"""``predict`` -- the third verb: a fitted artifact, applied to a split.

``pretrain`` writes an artifact and never reads a participant held out from pre-training;
``predict`` is what does, and what turns a model into the table ``analysis``
scores. It reads one run's artifact -- weights, input spec, the fitted
normalisation -- and one named split of the same cohort, runs the run's own
objective step over every window with no gradient, and writes
``predictions.parquet`` (``models/schema.py``) into a run directory of its own,
``runs/predict-<hash>/``, whose spec names the source run, the split and the
checkpoint.

**What a row is.** One row per (window, output): the objective's named
per-window outputs (``StepOutput.per_window``), which for the three
self-supervised objectives is one, ``surprise`` -- the masked mean error over
the window's scored entries, in normalised units, with ``output_kind``
``"error"``. What the number means is declared once, in the manifest, never
implied by a column.

🛑 **A window with nothing scored gets no row.** An all-gap window is
enumerable under a generous gap budget; writing a surprise of zero for it
would be a computed-nothing that reads as data. Such windows
are counted in the manifest instead.

🛑 **A per-window forecast is not a predictions table.** ``(1, 24, 2)`` per
window is 48 numbers, and one row each would run to billions of rows at
cohort scale; the run writes the scalar the task is about. The read is priced
before it is made, as every cohort-scale read is.

The window key is the **input** window; for a forecast the target span sits
``target_gap_days`` after ``window_end`` and is recoverable from the
manifest's ``data``.
"""

from __future__ import annotations

import dataclasses
import time
import typing as t

import pandas as pd

from riseup.models import pretrain as pretrain_verb
from riseup.models import registry, schema
from riseup.models.data import normalise, reader
from riseup.models.io import artifacts, runs
from riseup.models.train import checkpoint as checkpoints
from riseup.preprocessing.io import paths, run_marker
from riseup.preprocessing.outcomes import splits as split_rules

#: The sets a run may be applied to: the split's pre-training sets (one definition, ``outcomes.splits``).
PRETRAIN_SETS: tuple[str, ...] = split_rules.PRETRAIN_SETS
#: Which weights to apply. ``artifact`` is what the run shipped -- its
#: best-validation weights when it validated;
#: ``last`` is the weights it ended on, from ``latest.pt``. The default is
#: ``artifact``: predicting from a run means using what it shipped.
CHECKPOINTS: tuple[str, ...] = ("artifact", "last")


class SourceNotComplete(RuntimeError):
    """The run whose artifact was asked for did not finish."""


@dataclasses.dataclass(frozen=True)
class PredictPlan:
    """What a prediction run will read and write, settled before anything is read."""

    source_run_id: str
    source_dir: paths.StorePath
    source_manifest: dict
    input_spec: dict
    reader_config: reader.ReaderConfig
    planned: pretrain_verb.Plan
    split: str
    checkpoint: str
    spec: runs.RunSpec
    run_id: str
    #: Shards holding a participant of the split, for pricing the read.
    n_shards_read: int


def reader_config_from_manifest(manifest: t.Mapping[str, t.Any], root) -> reader.ReaderConfig:
    """The source run's reader configuration, with this root in place of its location.

    Raises
    ------
    ValueError
        A source run whose record predates ``day_start_hour``: the hours
        its windows held are not recorded, so nothing applied to it could say
        which hours it scored.
    """
    data = dict(manifest["data"])
    if "day_start_hour" not in data:
        raise ValueError(
            f"run {manifest.get('run_id')!r} predates day_start_hour: its record does not say "
            "which hours a window held, so it is not applied. Pre-train it again with --day-start-hour"
        )
    data.pop("batch_size", None)
    data["channels"] = tuple(data["channels"])
    return reader.ReaderConfig(data_root=root, **data)


def build_predict_spec(
    source_manifest: t.Mapping[str, t.Any], *, split: str, checkpoint: str, canonical_build_id: str | None
) -> runs.RunSpec:
    """A predict run's identity: the source run's, plus what it is applied to, and the build it reads.

    ``canonical_build_id`` is the build of the canonical tables the predictions
    read (``canonical.complete_build_id`` of the root), in place of the source
    run's: on a root rebuilt since the source run, the predictions are another
    run, not one found complete. On the build the source read, the id is the
    one it always was.
    """
    source = runs.RunSpec.from_payload(source_manifest["spec"])
    if split not in PRETRAIN_SETS:
        raise ValueError(f"split must be one of {PRETRAIN_SETS}, got {split!r}")
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint must be one of {CHECKPOINTS}, got {checkpoint!r}")
    return dataclasses.replace(
        source,
        verb="predict",
        optimiser={},
        scheduler={},
        max_steps=None,
        grad_clip=None,
        selection=None,
        source={"run_id": source_manifest["run_id"], "split": split, "checkpoint": checkpoint},
        canonical_build_id=canonical_build_id,
    )


def plan(
    data_root,
    source_run_id: str,
    *,
    split: str,
    checkpoint: str,
    output_dir: paths.StorePath | None = None,
) -> PredictPlan:
    """Read the source run's record and the shard index; read no epoch row.

    Raises
    ------
    FileNotFoundError
        No such run under the base.
    SourceNotComplete
        The source run's manifest says it did not finish.
    """
    root, filesystem = paths.resolve(data_root)
    base, base_filesystem = (root, filesystem) if output_dir is None else paths.resolve(output_dir)
    source_dir = runs.run_dir(base, source_run_id)
    manifest = runs.read_manifest(source_dir, filesystem=base_filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no run {source_run_id!r} under {runs.runs_dir(base)}")
    if manifest.get("status") != "complete":
        raise SourceNotComplete(
            f"run {source_run_id} is {manifest.get('status')!r}, not complete; there is no "
            "artifact to apply"
        )
    input_spec = artifacts.read_spec(source_dir, filesystem=base_filesystem)
    reader_config = reader_config_from_manifest(manifest, root)
    planned = pretrain_verb.plan(
        reader_config,
        norm_shards=0,
        channel_transforms=dict(
            zip(input_spec["channels"], input_spec["normalisation"]["transforms"])
        ),
    )
    spec = build_predict_spec(manifest, split=split, checkpoint=checkpoint, canonical_build_id=planned.build_id)
    held = planned.shard_index.loc[
        planned.shard_index["participant_id"].isin(set(planned.parts[split])), "shard_idx"
    ]
    return PredictPlan(
        source_run_id=source_run_id,
        source_dir=source_dir,
        source_manifest=manifest,
        input_spec=input_spec,
        reader_config=reader_config,
        planned=planned,
        split=split,
        checkpoint=checkpoint,
        spec=spec,
        run_id=runs.compute_run_id(spec),
        n_shards_read=min(int(held.nunique()), reader_config.max_shards or planned.n_shards),
    )


def _load_model(plan_: PredictPlan, *, device, base_filesystem):
    spec = plan_.input_spec
    model = registry.MODELS.build(
        spec["model"],
        n_channels=len(spec["channels"]),
        epochs_per_day=spec["epochs_per_day"],
        window_len=spec["window_len"],
        **spec["model_params"],
    )
    if plan_.checkpoint == "artifact":
        state = artifacts.load_weights(plan_.source_dir, filesystem=base_filesystem)
    else:
        loaded = checkpoints.load(plan_.source_dir, checkpoints.LATEST, filesystem=base_filesystem)
        if loaded is None:
            raise FileNotFoundError(
                f"run {plan_.source_run_id} has no {checkpoints.LATEST}: there are no last "
                "weights to apply"
            )
        state = loaded["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


def predict(
    plan_: PredictPlan,
    *,
    batch_size: int,
    num_workers: int = 0,
    device: str = "auto",
    output_dir: paths.StorePath | None = None,
    overwrite_run: bool = False,
    command: str | None = None,
    progress: bool = True,
    byte_budget: int | None = None,
) -> dict[str, t.Any]:
    """Apply the artifact to the split and write the predictions run.

    ``byte_budget`` is the budget the run was allowed, ``None`` when it was
    lifted; recorded as ``byte_budget_bytes``, not hashed.

    ``overwrite_run`` discards a complete prediction of this plan and redoes it, but only once this call holds the
    run marker, and only if the directory still holds a complete run then (``runs.recorded_state``, re-read under
    the marker; ``runs.clear_run_dir``): a refusal before that point, or another run taking the marker first, leaves
    it whole.

    Returns
    -------
    dict
        The finished manifest, plus ``"run_dir"``.

    Raises
    ------
    pretrain.RunComplete
        This prediction already exists and ``overwrite_run`` is False.
    run_marker.RunInProgress
        A live run holds the directory, or one on another machine does.
    """
    import torch
    from tqdm.auto import tqdm

    from riseup.models.train import device as devices

    root, filesystem = plan_.planned.root, plan_.planned.filesystem
    base, base_filesystem = (root, filesystem) if output_dir is None else paths.resolve(output_dir)
    directory = runs.run_dir(base, plan_.run_id)
    if runs.run_state(directory, filesystem=base_filesystem) == "complete" and not overwrite_run:
        raise pretrain_verb._run_complete(plan_.run_id, directory, base_filesystem)

    train_config = plan_.source_manifest["train_config"]
    objective = registry.OBJECTIVES.build(train_config["objective"], **train_config["objective_params"])
    outputs = tuple(getattr(objective, "outputs", ()))
    output_kind = getattr(objective, "output_kind", None)
    if not outputs or output_kind not in schema.OUTPUT_KINDS:
        raise ValueError(
            f"objective {train_config['objective']!r} declares no per-window outputs with a kind "
            f"in {sorted(schema.OUTPUT_KINDS)}; it trains but cannot be predicted from"
        )
    transform = normalise.transform_from_state_dict(plan_.input_spec["normalisation"])
    paths.mkdir(directory, base_filesystem)

    with run_marker.hold(directory, command=command or "predict", filesystem=base_filesystem):
        # Read again under the marker, which no other run can now hold: a complete prediction is discarded only by
        # the run holding the marker, never while another run writes it, nor by a run refused before this point.
        state = runs.recorded_state(directory, filesystem=base_filesystem)
        if state == "complete" and not overwrite_run:
            raise pretrain_verb._run_complete(plan_.run_id, directory, base_filesystem)
        if state != "resumable":
            # With no manifest, at most what a clear killed midway left: the clear is finished.
            runs.clear_run_dir(directory, filesystem=base_filesystem)
        resolved = devices.resolve_device(device)
        model = _load_model(plan_, device=resolved, base_filesystem=base_filesystem)
        loader = pretrain_verb.make_loader(
            plan_.reader_config,
            plan_.planned.parts[plan_.split],
            plan_.planned,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=resolved.type == "cuda",
        )
        manifest = runs.start_manifest(
            spec=plan_.spec,
            command=command,
            data_root=str(root),
            source=plan_.spec.source,
            train_config=train_config,
            data=plan_.source_manifest["data"],
            split=plan_.planned.split,
            input_spec=plan_.input_spec,
            output_kind=output_kind,
            outputs=list(outputs),
            canonical_build_id=plan_.planned.build_id,
            byte_budget_bytes=byte_budget,
        )
        runs.write_manifest(directory, manifest, filesystem=base_filesystem)

        started = time.perf_counter()
        window_days = pd.Timedelta(plan_.reader_config.window_len, "D")
        frames: list[pd.DataFrame] = []
        n_windows = n_unscored = 0
        status, exit_code = "failed", 1
        try:
            # Re-seeded once: the same slots are hidden for every window, so a
            # masked objective's surprise is a property of the window, not of the draw.
            generator = torch.Generator().manual_seed(int(train_config["seed"]) + 2)
            with torch.no_grad():
                for batch in tqdm(loader, desc="predict", unit="batch", disable=not progress):
                    output = objective.step(
                        model, batch, transform, device=resolved, generator=generator
                    )
                    starts = pd.to_datetime(batch["window_start_ns"].numpy(), unit="ns")
                    for name in outputs:
                        values = output.per_window[name].detach().float().cpu().numpy()
                        frames.append(
                            pd.DataFrame(
                                {
                                    "run_id": plan_.run_id,
                                    "participant_id": list(batch["participant_id"]),
                                    "window_start": starts,
                                    "window_end": starts + window_days,
                                    "output": name,
                                    "value": values,
                                }
                            )
                        )
                    n_windows += len(batch["participant_id"])
            table = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=schema.PREDICTION_COLUMNS)
            )
            unscored = table["value"].isna()
            n_unscored = int(unscored.sum()) // max(len(outputs), 1)
            table = table.loc[~unscored].reset_index(drop=True).astype(schema.PREDICTION_DTYPES)
            table = table[schema.PREDICTION_COLUMNS]
            runs.write_predictions(base, plan_.run_id, table, filesystem=base_filesystem)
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
                n_windows=n_windows,
                n_windows_unscored=n_unscored,
                n_rows=int(n_windows - n_unscored) * len(outputs) if status == "complete" else None,
                wall_seconds=time.perf_counter() - started,
                device=devices.device_name(resolved),
            )
            runs.write_manifest(directory, manifest, filesystem=base_filesystem)

    return {**manifest, "run_dir": str(directory)}


__all__ = [
    "CHECKPOINTS",
    "PredictPlan",
    "PRETRAIN_SETS",
    "SourceNotComplete",
    "build_predict_spec",
    "plan",
    "predict",
    "reader_config_from_manifest",
]
