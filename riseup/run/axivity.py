#!/usr/bin/env python
"""
Preprocess Axivity recordings end to end: raw ``.cwa`` files (AX3, AX6) -> the canonical tables.

**This script stops at the canonical tables.** It produces the representation of
the data and nothing downstream of it: no rolling
window, no circadian or descriptive features, no segmentation. Those are
*analysis products*, parameterised by a window configuration the analysis
chooses, and they live behind ``--with-features`` for when you want them.

    fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
        -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
        -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
        -> intervals (one row/night) -> wearables/intervals.parquet
        -> daily (one row/day) ------> wearables/daily.parquet

The fourth canonical table, ``participants``, is **not** written here. It is
supplied by the dataset owner and is the label source ``labeling.py`` joins
*from*; this script only checks it, non-fatally, at the end of the run
(``tables/participants.py``). Preprocessing has no privileged knowledge of a
person's clinical status to add.

Reads the ``.cwa`` **directly** via the Axivity adapter -- no intermediate
layout is written or read.

**Batched and resumable**, through the loop the E4 and EmbracePlus runners share
(``io/batch_run.run_batches``): ``--batch-size`` participants are written as a
shard at a time, and the shards are folded back into the single files above when
the run completes. A killed run resumes when re-run without ``--overwrite``. A
participant that crashes leaves its whole batch unwritten and the store pending
until a re-run succeeds.

Also written, alongside the tables but not as one of them:

    <data-root>/wearables/qc/<participant_id>_qc_summary.json
        Per-*recording* QC: raw-signal plausibility, the resampling
        provenance, wear fraction, calibration status, and the per-night QC
        bounds those night_qc_flags were evaluated against. Inside the store,
        because it is only interpretable next to the tables it describes; not
        a canonical table, because its shape is dataset-specific -- a vendor
        run has no calibration status. ``io/canonical.qc_path`` owns the path.

    <data-root>/features/E60_L5_S1_enmo/...        (only with --with-features)
        The derived tables: windowed features, window QC, one directory per
        window configuration (io/features.py). Outside
        ``wearables/`` because they are analysis products -- many per dataset,
        one set per window configuration.

``participant_id`` **is** the ``sub-XX`` label: the canonical identifier is a
string, so the recording's own folder name is the canonical id and there is no
mapping step.

Usage:
    python -m riseup.run.axivity --data-root <root>
    python -m riseup.run.axivity --data-root <root> --subjects sub-001 --overwrite
    python -m riseup.run.axivity --data-root <root> --overwrite --with-features --max-gap-days 0 --cosinor-transform log_mg_plus_1
"""

import argparse
import functools
import json
import sys
import typing as t
import warnings
from pathlib import Path

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.axivity import fetch as axivity_fetch
from riseup.preprocessing import build_cost
from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import agreed_value
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors_extraction import (
    ACCELEROMETER_SWEEP_RULES,
    extract_subject_features,
)
from riseup.preprocessing.tables.daily import (
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
)
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features.circadian import cosinor

#: An Axivity recording has no HR or steps, so ENMO feeds both the daily validity rule and (with
#: --with-features) cosinor and NPAR. "Cosinor from HR, NPAR from steps" is
#: scoped to vendor sources.
DEFAULT_SIGNAL_COLUMN = "enmo"


# --- discovery --------------------------------------------------------------


def discover_subjects(data_root: Path) -> list[str]:
    """Every ``sub-XX`` under ``data_root/sourcedata/``."""
    return axivity_fetch.list_subjects(data_root)


def recording_timezone(data_root: Path, subjects: list[str]) -> str | None:
    """The ``RecordingTimezone`` every session's ``meta.json`` agrees on, else ``None``.

    Recorded on the feature store's ``config.json`` as provenance. Read from the
    sidecars alone -- no ``.cwa`` is opened -- because the config is written with
    the first shard, before any recording has been processed.
    """
    sidecars = [
        json.loads(Path(session["sidecar_path"]).read_text(encoding="utf-8"))
        for subject in subjects
        for session in axivity_fetch.find_sessions(data_root, subject)
    ]
    zone = agreed_value(sidecars, "RecordingTimezone")
    return None if zone is None else str(zone)


# --- per subject --------------------------------------------------------------


def process_subject(
    data_root: Path,
    subject_id: str,
    *,
    source: str | None,
    epoch_length_s: int,
    metrics: tuple[str, ...],
    wear_method: str,
    day_window: tuple[int, int],
    resample_hz: float | str | None,
    signal_column: str,
    aggregate_to: int | None,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
) -> dict:
    """One subject, raw ``.cwa`` to its share of every canonical table.

    ``extract_canonical_tables`` runs fetch() -> adapt() -> resample -> calibrate ->
    non-wear + gap-fill -> epoch (ENMO/MAD inline) -> HDCZA + Cole-Kripke ->
    epoch-level staging -> the gate, then builds ``intervals`` (one row per night
    with a detected sleep window) and ``daily`` from those epochs, and the coarser
    epoch table if asked. What is this pathway's here is the arguments.
    """
    return extract_canonical_tables(
        data_root,
        subject_id,
        participant_id=subject_id,
        dataset="axivity",
        signal_column=signal_column,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        aggregate_to=aggregate_to,
        source=source,
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        wear_method=wear_method,
        day_window=day_window,
        resample_hz=resample_hz,
    )


def describe(subject: dict, features: dict | None) -> list[str]:
    """Warn on what an Axivity run can get wrong quietly: failing nights, and a sweep
    in which no window passed circadian QC."""
    intervals = subject["intervals"]
    n_nights_fail = int((~intervals["night_qc_pass"]).sum())
    if n_nights_fail:
        warnings.warn(
            f"{subject['participant_id']}: {n_nights_fail} of {len(intervals)} nights failed "
            "plausibility QC -- see night_qc_flags on the interval rows.",
            UserWarning,
            stacklevel=1,
        )
    # A run producing no QC-passing window still exits 0, so this warning is what
    # makes empty circadian columns visible.
    if features is not None and len(features["features"]) and not int(features["qc"]["qc_pass"].sum()):
        warnings.warn(
            f"{subject['participant_id']}: {len(features['features'])} windows swept but none "
            "passed circadian QC -- every circadian column will be NaN. Check the window_qc "
            "table's qc_fail_reasons for which criterion fired (CIRCADIAN_NOT_APPLICABLE means "
            "the window is too short for the question, not that the recording is bad).",
            UserWarning,
            stacklevel=1,
        )
    return []


# --- orchestration -----------------------------------------------------------


def _process(participant: str, *, data_root: Path, **settings: t.Any) -> dict:
    """:func:`process_subject` for one participant, with the run's settings bound by ``functools.partial``.

    A module-level function, so a build on several cores can send it to its worker processes
    (``io/batch_run.run_batches``' ``workers``). ``process_subject`` is looked up when called, so a test can
    substitute it.
    """
    return process_subject(data_root, participant, **settings)


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    if args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    # Checked before any work: --max-gap-days decides which windows exist, and
    # there is no defensible default. Required only alongside
    # --with-features, so a plain canonical-store run is unaffected.
    if args.with_features and args.max_gap_days is None:
        print(
            "--with-features requires --max-gap-days: the longest run of missing days a "
            "window may bridge.\nIt is cohort-specific and has no default -- choose it from "
            "the gaps between the cohort's recorded days.\nAn Axivity recording is one continuous "
            "file, so 0 is correct there and costs nothing.",
            file=sys.stderr,
        )
        return 2
    # The cosinor transform decides what the circadian values mean, so it is
    # stated rather than defaulted, and one whose unit the swept column does
    # not have is refused here -- before any work -- rather than by every
    # participant's sweep in turn.
    if args.with_features:
        if args.cosinor_transform is None:
            print(
                "--with-features requires --cosinor-transform: log_mg_plus_1 for enmo, "
                "log1p for a count, or raw. No default -- it decides what the circadian "
                "values mean.",
                file=sys.stderr,
            )
            return 2
        try:
            cosinor.check_transform_applies(args.cosinor_transform, args.signal_column)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    # The input gate before anything is read: every reason this root does not
    # fit the pathway, named at once, rather than one per crash.
    compliance = get_root_check("axivity")(args.data_root)
    print(compliance.format())
    if not compliance.ok:
        return 1

    subjects = args.subjects or discover_subjects(args.data_root)
    if not subjects:
        print(f"no sub-XX/ directories found under {args.data_root / 'sourcedata'}", file=sys.stderr)
        return 1

    aggregate_to = None if args.aggregate_to == NO_AGGREGATE else int(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)
    # Shards first: a run killed while coalescing has both representations, and it
    # must resume rather than be refused as already complete.
    resuming = batch_run.store_is_partial(args.data_root, resolutions)
    if (
        not resuming
        and batch_run.store_is_complete(args.data_root, args.epoch_length_s)
        and not args.overwrite
    ):
        print(
            f"{canonical.table_dir(args.data_root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(args.data_root, subjects, recorded="subjects")
        )
        return _entry.EXIT_ALREADY_COMPLETE

    # The store is dataset-level: one epoch table holding every participant.
    # Rebuilding it from a subset therefore *replaces* it with that subset -- a
    # store that looks like the whole dataset but is not is exactly the
    # "absence looks like data" failure this package keeps guarding against.
    if args.subjects and args.overwrite:
        warnings.warn(
            f"--subjects was given, so the canonical store will be REPLACED by these "
            f"{len(subjects)} subject(s) only: {list(subjects)}. The store is "
            "dataset-level, rerun without --subjects to rebuild it whole.",
            UserWarning,
            stacklevel=1,
        )

    plan = canonical.plan_shards(subjects, persons_per_shard=args.batch_size)

    sweep = feature_slug = feature_config = None
    if args.with_features:
        feature_slug = features_io.config_slug(
            epoch_length_s=args.epoch_length_s,
            length=args.window_length,
            step_size=args.window_step_size,
            signal_column=args.signal_column,
        )
        feature_config = features_io.store_config(
            # The resolution of the epochs swept -- NOT `--aggregate-to`, whose
            # coarser table is written to the store and never passed through the sweep.
            epoch_length_s=args.epoch_length_s,
            length=args.window_length,
            step_size=args.window_step_size,
            signal_column=args.signal_column,
            min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
            min_valid_hours_per_day=args.min_valid_hours_per_day,
            min_valid_days_per_window=args.min_valid_days_per_window,
            min_populated_profile_bins=args.min_populated_profile_bins,
            cosinor_transform=args.cosinor_transform,
            max_gap_days=args.max_gap_days,
            **ACCELEROMETER_SWEEP_RULES,
            # The recordings' own declared zone, which is what enables the sweep's
            # DST-transition QC.
            timezone=recording_timezone(args.data_root, subjects),
            # Provenance only: this runner has no --no-respect-sessions.
            deployment_regime=canonical.dataset_deployment_regime(args.data_root),
        )
        sweep = functools.partial(
            extract_subject_features,
            signal_column=args.signal_column,
            length=args.window_length,
            step_size=args.window_step_size,
            max_gap_days=args.max_gap_days,
            cosinor_transform=args.cosinor_transform,
            min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
            min_valid_hours_per_day=args.min_valid_hours_per_day,
            min_valid_days_per_window=args.min_valid_days_per_window,
            min_populated_profile_bins=args.min_populated_profile_bins,
        )

    process = functools.partial(
        _process,
        data_root=args.data_root,
        source=args.source,
        epoch_length_s=args.epoch_length_s,
        metrics=tuple(args.metrics),
        wear_method=args.wear_method,
        day_window=(args.day_window_base, args.day_window_period),
        resample_hz=args.resample_hz,
        signal_column=args.signal_column,
        aggregate_to=aggregate_to,
        min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
        min_valid_hours_per_day=args.min_valid_hours_per_day,
    )

    result = batch_run.run_batches(
        args.data_root,
        plan,
        process=process,
        epoch_length_s=args.epoch_length_s,
        aggregate_to=aggregate_to,
        overwrite=args.overwrite,
        command=_entry.command_line('axivity'),
        build_settings=_entry.build_settings('axivity', args),
        workers=args.workers,
        # Fewer at once beside the largest recordings, so a build fits in the memory free (build_cost).
        memory_bytes=(build_cost.memory_for_build(args.data_root, "axivity", vars(args))
                      if args.workers > 1 else None),
        sweep=sweep,
        feature_slug=feature_slug,
        feature_config=feature_config,
        describe=describe,
        desc="Preprocessing Axivity (batches)",
    )
    batch_run.print_result(result, args.data_root)
    _entry.report_batches(result)
    batch_run.report_participants_file(args.data_root)
    return result.exit_code


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-root", type=_entry.dataset_root_path, required=True,
                   help="The dataset's folder (required): sourcedata/ holds the .cwa recordings.")
    p.add_argument(
        "--subjects", nargs="*", default=None,
        help="Subject ids to process, e.g. sub-001 sub-002. Default: every sub-XX/ under "
        "--data-root/sourcedata/. NOTE: the canonical store is dataset-level, so combining "
        "this with --overwrite replaces the store with just these subjects (it warns). "
        + _entry.SUBSET_STORE_HELP,
    )
    p.add_argument(
        "--source", default=None,
        help="Provenance string stamped on every canonical row. Default: derived by the "
        "adapter as <Acronym>_<ManufacturersModelName>, e.g. 'mystudy_AX6' -- the study "
        "acronym from dataset_description.json and the device model from the session's "
        "meta.json. Pass a value only to override that.",
    )
    p.add_argument(
        "--epoch-length-s", type=int, default=60,
        choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S),
        help="Raw-accelerometer epoch resolution. Coarser resolutions are reached by "
             "aggregating afterwards (--aggregate-to), not by epoching the raw signal "
             "hourly, which would destroy the sub-minute structure ENMO/MAD summarise.",
    )
    p.add_argument(
        "--aggregate-to", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE],
        help="Also write a coarser epoch table, produced by tables/epochs.aggregate_epochs(): "
             "enmo is averaged over worn minutes, n_valid_minutes records the worn minutes and "
             "wear_flag is re-derived from them at --min-wear-fraction-per-hour, so an hourly "
             "table carries the hourly values the sweep reads from the finer one. 'off' writes "
             "only the raw-epoched resolution.",
    )
    p.add_argument(
        "--metrics", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"],
        help="Which epoch-level signal metrics to compute.",
    )
    p.add_argument(
        "--wear-method", default="accel_threshold", choices=["accel_threshold", "detach"],
        help="Non-wear backend. The default van Hees SD+range rule (as in GGIR) judges from "
        "movement alone and suits any device. 'detach' (Vert et al. 2022) also reads "
        "temperature and was built for skin-temperature devices; an Axivity's channel is the "
        "device's own temperature, and DETACH can misfire on it (accelerometer/nonwear).",
    )
    p.add_argument(
        "--resample-hz", default="nominal",
        help="Grid frequency for the uniform-clock re-grid applied before calibration "
        "(sensors/accelerometer/resampling.py). 'nominal' (default) uses each recording's "
        "own SamplingFrequency; a number overrides it; 'off' disables resampling and passes "
        "the recorded, non-uniform axis straight through.",
    )
    p.add_argument(
        "--day-window-base", type=int, default=12,
        help="HDCZA day_window base: the hour (0-23) each 24-hour sleep-search window starts.",
    )
    p.add_argument(
        "--day-window-period", type=int, default=24,
        help="HDCZA day_window period, hours. Must be 24 (sleep_window.check_day_window): a "
        "shorter window leaves part of every day outside all windows, and is refused.",
    )
    p.add_argument(
        "--signal-column", default=DEFAULT_SIGNAL_COLUMN,
        help="Epoch column which --with-features sweeps. daily checks that it exists and reads hour/day "
        "validity from wear_flag (the pinned 'flag' wear rule), so the column cannot change daily.",
    )
    p.add_argument(
        "--min-wear-fraction-per-hour", type=float, default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        help="Share of an hour that must be worn for the hour to count as valid in daily, and "
        "for an epoch of the coarser table (--aggregate-to) to count as worn.",
    )
    p.add_argument(
        "--min-valid-hours-per-day", type=int, default=DEFAULT_MIN_VALID_HOURS_PER_DAY,
        help="Hours of wear time (worn epochs x epoch length) a day needs for daily's "
        "is_valid_day (GGIR's usual 16).",
    )
    p.add_argument(
        "--batch-size", type=int, default=5,
        help="Participants processed before their tables are written as a shard and the "
        "frames dropped: the RESUME granularity, not a memory knob. The shards are folded "
        "back into one file per table when the run completes, so the finished store looks "
        "the same whatever value you pass.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true", help="Rebuild even if the store exists.")
    features = p.add_argument_group(
        "derived tables (off by default)",
        "Everything downstream of the canonical tables. Not preprocessing: these are "
        "analysis products, one set per window configuration.",
    )
    features.add_argument(
        "--with-features", action="store_true",
        help="Also sweep the epoch table into windowed circadian/descriptive features and "
        "their QC table, written to features/ at the dataset root.",
    )
    features.add_argument(
        "--window-length", type=int, default=5,
        help="Rolling-window length, in days ([1, 28]). Defaults to 5 rather than the "
        "package's own 7-day standard because an Axivity recording typically spans about a "
        "week, so at length=7 the sweep yields no window for most recordings. "
        "A cohort-specific relaxation, not a change to the standard -- "
        "riseup.preprocessing's own defaults stay 7/7.",
    )
    features.add_argument("--window-step-size", type=int, default=1, help="Rolling-window stride, in days.")
    features.add_argument(
        "--max-gap-days", type=int, default=None,
        help="REQUIRED with --with-features, no default. Longest run of missing days a "
             "window may bridge; wider holes break the window rather than being swept "
             "across. Cohort-specific -- choose it from the gaps between the cohort's recorded days.",
    )
    features.add_argument(
        "--min-valid-days-per-window", type=int, default=5,
        help="Valid days a window needs to pass circadian QC. Defaults to the project floor "
        "of 5 here (the package default is 7) for the recording-length reason given under "
        "--window-length. Values below 5 are rejected by sweep_windows.",
    )
    features.add_argument(
        "--min-populated-profile-bins", type=int,
        default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS,
        help="Hour-of-day bins (of 24) the window's mean diurnal profile must populate to "
        "pass circadian QC. Default 16 = ceil(2/3 * 24), from GGIR's includecrit.part6.",
    )
    features.add_argument(
        "--cosinor-transform", default=None, choices=list(cosinor.TRANSFORMS),
        help="REQUIRED with --with-features, no default. Input transform for cosinor only "
        "(never NPAR/descriptive): log_mg_plus_1 is GGIR's rule for enmo in g, log1p is for "
        "a count, raw leaves values unchanged. Refused before any work when --signal-column "
        "does not have the unit it assumes (cosinor.TRANSFORM_SIGNALS).",
    )

    return p


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _entry.refuse_unbuildable(parser, args)
    if args.resample_hz == "off":
        args.resample_hz = None
    elif args.resample_hz != "nominal":
        args.resample_hz = float(args.resample_hz)
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('axivity', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
