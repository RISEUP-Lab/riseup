#!/usr/bin/env python
"""Process a folder of Axivity recordings (AX3, AX6) into the canonical tables.

Reads the .cwa file of each session under sourcedata/, which holds a folder
for each participant, and writes the canonical tables (epochs, coverage,
intervals, daily) under wearables/, with a quality record for each participant
in wearables/qc/. A participants file is optional, since the folder names say
whose each recording is; one supplied is checked before any recording is read.
A session set aside or a participant refused is named in the output, with the
reason. A stopped run resumes when the same command is run again, without
--overwrite.

examples:
  # Build the canonical tables.
  python -m riseup.run.axivity --data-root my-study

  # Build them again, for two participants only.
  python -m riseup.run.axivity --data-root my-study --participants sub-001 sub-002 --overwrite

  # Build them again, with windowed features.
  python -m riseup.run.axivity --data-root my-study --overwrite --with-features --max-gap-days 0 --cosinor-transform log_mg_plus_1
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# **This script stops at the canonical tables.** It produces the representation of
# the data and nothing downstream of it: no rolling window, no circadian or
# descriptive features, no segmentation. Those are *analysis products*,
# parameterised by a window configuration the analysis chooses, and they live
# behind ``--with-features`` for when you want them.
#
#     fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
#         -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
#         -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
#         -> coverage @60s, @3600s ---> wearables/coverage/coverage_<n>s.parquet
#         -> intervals (one row/night) -> wearables/intervals.parquet
#         -> daily (one row/day) ------> wearables/daily.parquet
#
# The participants file is **not** written here, and is not one of the four
# canonical tables: it is supplied by the dataset owner, and is the label source
# ``labeling.py`` joins *from*. Processing does not need it (the folder names say
# whose each recording is); one supplied is checked by the folder check, before
# any recording is read, and a file that fails the check stops the run (exit 1).
# Preprocessing has no privileged knowledge of a person's clinical status to add.
#
# Reads the ``.cwa`` **directly** via the Axivity adapter -- no intermediate
# layout is written or read.
#
# **Batched and resumable**, through the loop the E4 and EmbracePlus runners share
# (``io/batch_run.run_batches``): ``--batch-size`` participants are written as a
# shard at a time, and the shards are folded back into the single files above when
# the run completes. A killed run resumes when re-run without ``--overwrite``. A
# participant that crashes leaves its whole batch unwritten and the tables
# unfinished until a re-run succeeds.
#
# Also written, alongside the tables but not as one of them:
#
#     <data-root>/wearables/qc/<participant_id>_qc_summary.json
#         The participant's quality record: raw-signal plausibility, the
#         resampling provenance, wear fraction, calibration status, the sessions
#         set aside and why, and the per-night QC bounds those night_qc_flags
#         were evaluated against. Beside the tables, because it is only
#         interpretable next to them; not a canonical table, because its shape
#         is dataset-specific -- a consumer device's run has no calibration
#         status. ``io/canonical.qc_path`` owns the path.
#
#     <data-root>/features/E60_L5_S1_enmo/...        (only with --with-features)
#         The derived tables: windowed features, window QC, one directory per
#         window configuration (io/features.py). Outside ``wearables/`` because
#         they are analysis products -- many per dataset, one set per window
#         configuration.
#
# ``participant_id`` **is** the ``sub-XX`` label: the canonical identifier is a
# string, so the recording's own folder name is the canonical id and there is no
# mapping step.
#
# A session is set aside, named in a warning and in the quality record, when it
# is too short to fill one epoch, under either wear method, or shorter than the
# window the non-wear method judges wear over (60 minutes by default, five
# under ``--wear-method detach``). A participant is refused
# when none of its sessions is left, when a session's meta.json declares an
# accelRange that its .cwa file contradicts, or when two of its sessions overlap
# in time or meet inside one minute, which is found before any of its signal is
# read and named first by the folder check, as a warning. A refused participant
# is named in the output and in the build record, and left out, and the others
# are built.

import argparse
import functools
import json
import os
import sys
import typing as t
import warnings
from pathlib import Path

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.axivity import adapt as axivity_adapt, compliance as axivity_compliance
from riseup.preprocessing.datasets.axivity import fetch as axivity_fetch
from riseup.preprocessing import build_cost
from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import agreed_value
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors.accelerometer import calibration
from riseup.preprocessing.sensors_extraction import (
    ACCELEROMETER_SWEEP_RULES,
    extract_subject_features,
)
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.tables.daily import (
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
)
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.preprocessing.tables.epochs import aggregate_seconds
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features.circadian import cosinor

#: How a study leaves an Axivity recording out: this command processes every recording under
#: ``sourcedata/``, whatever the participants file lists.
LEAVE_OUT_FOLDER: str = "move its folder out of sourcedata/ and build again with --overwrite"

#: An Axivity recording has no HR or steps, so ENMO feeds both the daily validity rule and (with
#: --with-features) cosinor and NPAR. "Cosinor from HR, NPAR from steps" is
#: scoped to vendor sources.
DEFAULT_SIGNAL_COLUMN = "enmo"

#: What ``--participants`` was called, on the command line and as :func:`build`'s keyword (``merge_old_name``). The
#: name is the one ``_entry.UNHASHED_SETTINGS`` lists, so it can never enter a build's fingerprint.
OLD_PARTICIPANTS_OPTION: str = "--subjects"
OLD_PARTICIPANTS_NAME: str = "subjects"


# --- discovery --------------------------------------------------------------


def discover_subjects(data_root: Path) -> list[str]:
    """Every ``sub-XX`` under ``data_root/sourcedata/``."""
    return axivity_fetch.list_subjects(data_root)


def unknown_subjects(data_root: Path, subjects: list[str] | None) -> list[str]:
    """The names in ``subjects`` (``--participants``) that are no ``sub-*`` folder under ``sourcedata/``, sorted."""
    return sorted(set(subjects or ()) - set(discover_subjects(data_root)))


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


def participants_file_supplied(data_root: Path) -> bool:
    """Whether the dataset folder holds a participants file (``participants.{tsv,csv,parquet}``), usable or not."""
    try:
        participants_table.find_participants_file(data_root)
    except FileNotFoundError:
        return False
    except ValueError:  # several: supplied, and the report says what is wrong
        return True
    return True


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
    calibration_min_hours: float,
    aggregate_to: int | None,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
) -> dict:
    """One subject, raw ``.cwa`` to its share of every canonical table.

    ``extract_canonical_tables`` runs fetch() -> adapt() -> resample -> calibrate ->
    non-wear + gap-fill -> epoch (ENMO/MAD inline) -> HDCZA + Cole-Kripke ->
    epoch-level staging -> the gate, then builds ``intervals`` (one row per night
    with a detected sleep window) and ``daily`` from those epochs, and the coarser
    epoch table if asked. What is this adapter's here is the arguments.
    """
    return extract_canonical_tables(
        data_root,
        subject_id,
        participant_id=subject_id,
        dataset="axivity",
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        aggregate_to=aggregate_to,
        source=source,
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        wear_method=wear_method,
        day_window=day_window,
        resample_hz=resample_hz,
        calibration_kwargs={"min_hours": calibration_min_hours},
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
        print(f"error: --batch-size: must be 1 or more, not {args.batch_size}", file=sys.stderr)
        return 2
    # Checked before any work: --max-gap-days decides which windows exist, and
    # there is no defensible default. Required only alongside
    # --with-features, so a plain canonical-store run is unaffected.
    if args.with_features and args.max_gap_days is None:
        print(
            "error: --with-features: needs --max-gap-days, the longest run of missing days a window may bridge, "
            "which depends on the cohort and has no default. Choose it from the gaps between the cohort's "
            "recorded days. An Axivity recording is one continuous file, so 0 is correct here and costs nothing.",
            file=sys.stderr,
        )
        return 2
    # The cosinor transform decides what the circadian values mean, so it is
    # stated rather than defaulted. It, and every other sweep setting that would
    # fail every participant (a window length or step out of range, a QC
    # threshold below its floor), is refused here -- before any work -- by the
    # sweep's own check, rather than by every participant's sweep in turn. The
    # timezone is each recording's own, checked when the recording is read.
    if args.with_features:
        if args.cosinor_transform is None:
            print(
                "error: --with-features: needs --cosinor-transform: log_mg_plus_1 for enmo, "
                "log1p for a count, or raw. It has no default, since it decides what the circadian "
                "values mean.",
                file=sys.stderr,
            )
            return 2
        try:
            classical.check_sweep_settings(
                length=args.window_length, step_size=args.window_step_size, signal_column=args.signal_column,
                max_gap_days=args.max_gap_days, min_valid_days_per_window=args.min_valid_days_per_window,
                min_populated_profile_bins=args.min_populated_profile_bins, timezone=None,
                cosinor_transform=args.cosinor_transform, **ACCELEROMETER_SWEEP_RULES,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    missing = _entry.refuse_missing_folder(args.data_root)
    if missing is not None:
        return missing

    # The folder check before anything is read: every reason this dataset folder
    # does not fit the adapter, named at once, rather than one per crash.
    compliance = get_root_check("axivity")(args.data_root, source=args.source)
    print(compliance.format())
    if not compliance.ok:
        return 1

    subjects = args.participants or discover_subjects(args.data_root)
    if not subjects:
        print(f"\nNo usable participant in {args.data_root}: no sub-* folder under sourcedata/. Nothing to do.",
              file=sys.stderr)
        return 1
    # A name --participants gives that is no participant's folder is refused here, before anything is read or cleared,
    # rather than met as a failed participant that holds the tables unfinished.
    unknown = unknown_subjects(args.data_root, args.participants)
    if unknown:
        print(
            f"\nREFUSED: --participants names {len(unknown)} participant(s) with no folder under "
            f"{args.data_root / 'sourcedata'}, so there is nothing to process for them:\n  - " + "\n  - ".join(unknown)
            + "\nName participants by their sub-* folders, or leave --participants out to process everyone.",
            file=sys.stderr,
        )
        return 1

    aggregate_to = aggregate_seconds(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)
    build_settings = _entry.build_settings('axivity', args, constants={
        **calibration.BUILD_SETTINGS, **_entry.device_settings(axivity_compliance.PATHWAY, axivity_adapt.TEMPERATURE_KIND)})
    # Shards first (canonical.store_is_written): a run killed while coalescing has both representations, and it
    # must resume rather than be refused as already complete.
    if canonical.store_is_written(args.data_root, resolutions) and not args.overwrite:
        print(
            f"{canonical.table_dir(args.data_root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(args.data_root, subjects, recorded="participants")
        )
        _entry.close_written_build(args.data_root, resolutions, command=_entry.command_line('axivity'),
                                   settings=build_settings, rates=batch_run.recorded_rates)
        return _entry.EXIT_ALREADY_COMPLETE

    # The store is dataset-level: one epoch table holding every participant.
    # Rebuilding it from a subset therefore *replaces* it with that subset -- a
    # store that looks like the whole dataset but is not is exactly the
    # "absence looks like data" failure this package keeps guarding against.
    if args.participants and args.overwrite:
        warnings.warn(
            f"the canonical tables will be REPLACED by these {len(subjects)} participant(s) alone: "
            f"{', '.join(subjects)}. They hold the whole dataset folder: run again without --participants to build them "
            "for everyone.",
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
        calibration_min_hours=args.calibration_min_hours,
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
        build_settings=build_settings,
        workers=args.workers,
        # Fewer at once beside the largest recordings, so a build fits in the memory free (build_cost).
        memory_bytes=(build_cost.memory_for_build(args.data_root, "axivity", vars(args))
                      if args.workers > 1 else None),
        sweep=sweep,
        feature_slug=feature_slug,
        feature_config=feature_config,
        describe=describe,
        desc="Preprocessing Axivity (batches)",
        subset_options=("--participants",),
    )
    batch_run.print_result(result, args.data_root)
    _entry.report_batches(result)
    # Processing needs no participants file, as the folder check said: one supplied is checked as a label
    # source, and none is not reported a second time.
    if participants_file_supplied(args.data_root):
        batch_run.report_participants_file(args.data_root)
    batch_run.report_clipped_recordings(result, args.data_root, leave_out=LEAVE_OUT_FOLDER)
    return result.exit_code


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    p = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "axivity"), formatter_class=_entry.CommandHelpFormatter
    )
    p.add_argument("--data-root", metavar="FOLDER", type=_entry.dataset_root_path, required=True,
                   help="The dataset folder (required), whose sourcedata/ holds a folder for each participant, "
                   "sub-001 say, with the .cwa recordings.")
    p.add_argument(
        "--participants", metavar="ID", nargs="*", default=None,
        help="Process only these participants, by their folders under sourcedata/, such as sub-001 sub-002; by "
        "default every sub-* folder there. A name with no such folder is refused before anything is read. With "
        "--overwrite the tables are rebuilt for these participants only, and a warning says so. "
        + _entry.SUBSET_STORE_HELP,
    )
    # The option's old name: hidden, still accepted, and merged into --participants as the command line is read
    # (`merge_old_name`). An option of its own and not a second spelling of --participants, because the page and
    # `_entry.options_argv` write an option by its last spelling and would write the old name.
    p.add_argument(OLD_PARTICIPANTS_OPTION, dest=OLD_PARTICIPANTS_NAME, nargs="*", default=None,
                   help=argparse.SUPPRESS)
    p.add_argument(
        "--source", metavar="TEXT", default=None,
        help="The source written on every row; by default the study's Acronym, from dataset_description.json, and "
        "the device model each session's meta.json records, <Acronym>_<ManufacturersModelName>, such as "
        "mystudy_AX6.",
    )
    # Coarser lengths come from --aggregate-to, never from epoching the raw signal hourly, which would lose the
    # sub-minute structure enmo and mad summarise.
    p.add_argument(
        "--epoch-length-s", metavar="S", type=int, default=60,
        choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S),
        help=f"The epoch length, in seconds: one of {', '.join(map(str, ALLOWED_RAW_ACC_EPOCH_LENGTHS_S))}. "
        "Longer epochs are written by --aggregate-to.",
    )
    # Written by tables/epochs.aggregate_epochs(), so an hourly table carries the hourly values the sweep reads
    # from the finer one.
    p.add_argument(
        "--aggregate-to", metavar="S", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE],
        help="Also write the epochs averaged to S seconds (one of "
        f"{', '.join(map(str, ALLOWED_EPOCH_LENGTHS_S))}, and longer than --epoch-length-s): enmo is averaged over "
        "worn minutes only; n_valid_minutes counts the worn minutes and wear_flag is worked out "
        f"again from them at --min-wear-fraction-per-hour. '{NO_AGGREGATE}' writes no such table.",
    )
    p.add_argument(
        "--metrics", metavar="NAME", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"],
        help="The movement measures computed for each epoch: enmo, mad, or both.",
    )
    # Whether DETACH's thresholds suit an Axivity's device temperature: sensors/accelerometer/nonwear.py.
    p.add_argument(
        "--wear-method", metavar="NAME", default="accel_threshold", choices=["accel_threshold", "detach"],
        help="How non-wear is detected: accel_threshold (van Hees, from movement alone, as in GGIR; it suits any "
        "device) or detach (Vert et al. 2022, from movement and temperature). detach's 26 and 30 degree "
        "thresholds were set on another device's skin-adjacent sensor, the GENEActiv's, while an Axivity reads "
        "its own temperature, so whether they suit it is for the study to judge.",
    )
    # sensors/accelerometer/resampling.py: 'off' passes the recorded, non-uniform time axis straight through.
    p.add_argument(
        "--resample-hz", metavar="HZ", default="nominal",
        help="The sampling grid the accelerometer is aligned to before calibration: 'nominal', each session's own "
        "rate; a number, in Hz, above 0; or 'off', which keeps the times as recorded, unevenly spaced.",
    )
    # One default on every device (calibration.DEFAULT_MIN_HOURS); a shorter session of at least 12 hours is fitted on
    # all its data.
    p.add_argument(
        "--calibration-min-hours", metavar="H", type=float, default=calibration.DEFAULT_MIN_HOURS,
        dest="calibration_min_hours",
        help="The hours of data the accelerometer's calibration fits first, from the start of each session, rounded "
        "up to a whole multiple of 12, with 12 the least. The default is the method's (van Hees et al. 2014) and "
        "scikit-digital-health's. A session holding less than this, but at least 12 hours, is fitted on all its "
        "data; a session holding less than 12 hours is used as recorded. The quality record says whether each "
        "session was calibrated.",
    )
    p.add_argument(
        "--day-window-base", metavar="HOUR", type=int, default=12,
        help="The hour of day (0 to 23) at which each 24-hour search for sleep starts.",
    )
    # sleep_window.check_day_window: a shorter window leaves part of every day outside all windows.
    p.add_argument(
        "--day-window-period", metavar="HOURS", type=int, default=24,
        help="The length of each search for sleep, in hours. Must be 24.",
    )
    p.add_argument(
        "--signal-column", metavar="NAME", default=DEFAULT_SIGNAL_COLUMN,
        help="The epoch column --with-features sweeps.",
    )
    p.add_argument(
        "--min-wear-fraction-per-hour", metavar="F", type=float, default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        help="The share of an hour that must be worn for the hour to count as worn in daily's n_valid_hours, "
        "and for an epoch of the --aggregate-to table to count as worn.",
    )
    p.add_argument(
        "--min-valid-hours-per-day", metavar="H", type=_entry.min_valid_hours_per_day,
        default=DEFAULT_MIN_VALID_HOURS_PER_DAY,
        help="Hours of wear (worn epochs times the epoch length) a day needs for daily's is_valid_day; GGIR's "
        "usual 16. A whole number from 1 to 24: daily keeps a row with no wear for each day between two "
        "sessions, which would count as valid at 0.",
    )
    # The batches are written as shards and folded back into one file per table when the run completes.
    p.add_argument(
        "--batch-size", metavar="N", type=int, default=5,
        help="Participants written together: a stopped run loses at most one batch, so this is how a run "
        "resumes, not how much memory it uses. A resumed run must use the value the run started with. The "
        "finished tables are the same whatever the value.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true",
                   help="Build the tables again, even though the folder already holds them.")
    features = p.add_argument_group("windowed features (off by default)")
    features.add_argument(
        "--with-features", action="store_true",
        help="Also compute windowed features into features/.",
    )
    # A cohort-specific relaxation, not a change to the standard: riseup.preprocessing's own defaults stay 7/7.
    features.add_argument(
        "--window-length", metavar="DAYS", type=int, default=5,
        help="The window length, in days, from 1 to 28. Five, where python -m riseup.run.windowing takes 7 by "
        "default, because an Axivity recording usually spans about a week, so a 7-day window would leave most "
        "recordings with none.",
    )
    features.add_argument("--window-step-size", metavar="DAYS", type=int, default=1,
                          help="The step between windows, in days.")
    features.add_argument(
        "--max-gap-days", metavar="N", type=int, default=None,
        help="The longest run of missing days a window may span. Required with --with-features, with no "
             "default: it decides which windows exist. 0 lets no window span a missing day, and suits a study "
             "with one continuous recording per participant.",
    )
    features.add_argument(
        "--min-valid-days-per-window", metavar="N", type=int, default=5,
        help="Valid days a window needs for its measures of the daily rhythm; never fewer than 5. Five, where the "
        "package's own default is 7, for the reason given under --window-length.",
    )
    # ceil(2/3 * 24), after GGIR's includecrit.part6 (windowing/classical.py says how the two differ).
    features.add_argument(
        "--min-populated-profile-bins", metavar="N", type=int,
        default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS,
        help="Hours of the day (of 24) a window's average daily profile must cover.",
    )
    # cosinor.TRANSFORM_SIGNALS says which unit each transform assumes.
    features.add_argument(
        "--cosinor-transform", metavar="NAME", default=None, choices=list(cosinor.TRANSFORMS),
        help="How the signal is transformed before the cosinor fit, and only for it: log_mg_plus_1 (GGIR's rule "
        "for enmo in g), log1p (for a count) or raw. Required with --with-features, with no default: it decides "
        "what the rhythm's values mean. Refused before any work when --signal-column does not have the unit it "
        "assumes.",
    )

    return p


def merge_old_name(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Move what the option's old name (:data:`OLD_PARTICIPANTS_OPTION`) was given into ``args.participants``.

    The old name leaves ``args`` altogether, so the rest of the run, the build record among it, knows one name. A
    command that gives it is warned, and one that gives both is refused as bad arguments, since they may disagree.
    """
    old = getattr(args, OLD_PARTICIPANTS_NAME)
    delattr(args, OLD_PARTICIPANTS_NAME)
    if old is None:
        return
    if args.participants is not None:
        parser.error(f"{OLD_PARTICIPANTS_OPTION}: is the old name of --participants; give --participants only")
    warnings.warn(f"{OLD_PARTICIPANTS_OPTION} is now called --participants, as in the other devices' commands. The "
                  "old name still works, and a later release will drop it.", FutureWarning, stacklevel=2)
    args.participants = old


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    merge_old_name(parser, args)
    _entry.refuse_unbuildable(parser, args)
    _entry.resolve_resample_hz(parser, args)
    return args


def build(data_root: str | os.PathLike[str], **options: t.Any) -> dict[str, t.Any]:
    """Process a folder of Axivity recordings into the canonical tables, from Python.

    This is the command ``python -m riseup.run.axivity`` run from Python,
    for a notebook or a script that should not have to open a terminal to
    process a study. It does what the command does, in the same order. It
    checks that the dataset folder is laid out as the Axivity adapter
    expects (the *adapter* is the code that knows the device's files):
    under ``sourcedata/``, a folder for each participant, and in it one
    ``.cwa`` file, the format an AX3 or AX6 records in, for each session
    (a *session* is one recording: one period over which a participant
    wore a device). It then turns each participant's movement signal into
    one row per minute (an *epoch*), detects non-wear and sleep, and writes
    the canonical tables (``epochs``, ``coverage``, ``intervals`` and
    ``daily``) under the folder's ``wearables/`` directory, with a record
    of the settings that built them. Everything the command prints is
    printed as it runs, and the call returns a summary of the run.

    In a terminal, a command says how it ended with an *exit code*, a small
    number that is 0 when all went well. From Python, the summary holds
    that number when the run finished (0, or 3 when there was nothing to
    build), and a run that did not finish raises
    ``riseup.run.CommandError``, which holds it too.

    The command and this function check the same things and write the same
    files, so use whichever suits where you work. To read the tables
    afterwards, use ``riseup.preprocessing.read_canonical_tables``.

    Parameters
    ----------
    data_root : str or pathlib.Path
        The dataset folder: the one that holds ``dataset_description.json``
        and the Axivity recordings under ``sourcedata/``. It is the
        command's ``--data-root``.
    **options
        The command's options, as keyword arguments. Each has the name it
        has on the command line, without the leading dashes and with the
        other dashes as underscores, and the command's default:
        ``--epoch-length-s 30`` is ``epoch_length_s=30``. How a value is
        given depends on the option:

        - an option that takes one value takes a number or a string
          (``workers=4``, ``wear_method="detach"``);
        - an option that takes several values takes a list, a tuple or any
          other collection of them, or one string for a single value
          (``participants=["sub-001", "sub-002"]``);
        - an option that is on or off takes ``True`` or ``False``
          (``--overwrite`` is ``overwrite=True``);
        - ``None`` means "not given", and is accepted only for an option
          that has no default value (``participants=None``).

        The options given most often are described below. The command's
        reference page describes all of them, each with its default, and
        ``python -m riseup.run.axivity --help`` lists them.

    Other Parameters
    ----------------
    participants : list of str, optional
        Process only these participants, named by their folders under
        ``sourcedata/`` (``"sub-001"``). By default, every ``sub-*`` folder
        there. A name with no such folder is refused before anything is
        read. This option was called ``subjects``; the old name still works,
        with a ``FutureWarning``, and a later release will drop it.
    overwrite : bool, default False
        ``True`` builds the tables again when the folder already holds
        them; by default they are left as they are, and the call returns
        exit code 3. With ``participants``, the tables are replaced by those
        participants' alone, and a warning says so.
    workers : int, default 1
        How many participants are processed at once, each in a process of
        its own; one at a time by default. More is faster and uses more
        memory; the tables are the same. In a script, see Notes.

    Returns
    -------
    dict
        A summary of the run, with these keys:

        - ``exit_code``: 0 when the run finished, and 3 when the folder
          already held the tables, so that nothing was built
          (``overwrite=True`` builds them again);
        - ``command``: the same run as a command line, to keep with your
          results or to run in a terminal;
        - ``runner`` (``"axivity"``), ``finished_utc`` (when the run ended,
          in UTC, as text) and ``peak_rss_bytes`` (the most memory your
          Python process has held since it started, in bytes, with the
          worker processes not counted; ``None`` where the system cannot
          say).

        A summary with exit code 3 holds these five keys only. When the
        tables were built, it also holds:

        - ``n_written``: how many participants this call wrote to the
          tables. After a resume (see Notes), that is fewer than the tables
          hold;
        - ``refused``: a list with one ``{"participant_id", "reason"}`` for
          each participant the adapter left out by design in this run, for a
          reason another run would not change; the build record keeps those
          of every run of the build (``participants_refused``);
        - ``n_batches``: participants are written to the tables in
          *batches*, groups of five unless ``batch_size`` says otherwise,
          and this is how many batches the call had to write, or found
          written;
        - ``failed`` (an empty list), ``complete`` (``True``) and
          ``n_batches_pending`` (0). These three say that all went well.
          They differ only for a run that failed, where they are read from
          the error's ``outcome``.

    Raises
    ------
    TypeError
        If an option is not one of the command's (the message lists those
        it has), or its value is of the wrong kind: neither ``True`` nor
        ``False`` for an on/off option, a collection for an option that
        takes one value, or ``None`` for an option that has a default. Also
        if both ``participants`` and its old name, ``subjects``, are given.
    riseup.run.CommandError
        If the run does not finish. Its ``exit_code`` says how:

        - 1: the run was refused, or it stopped before the end. The folder
          does not fit the layout; it holds no participant's folder;
          ``participants`` names a folder it does not hold; a participant's
          processing failed; every participant was left out by design; or a
          build being resumed was started with other settings or other
          versions of the software.
        - 2: the options were refused. ``data_root`` is not a folder; a
          value is not one the command accepts; an option that another one
          needs was left out
          (``with_features=True`` needs ``max_gap_days`` and
          ``cosinor_transform``); or a script asks for several ``workers``
          outside ``if __name__ == "__main__":`` (see Notes).
        - 4: another run is writing the folder.
        - 6: the computer ran out of memory, while a participant was
          processed or while the tables were written, or a worker process
          ended without finishing, which most often has the same cause.
          The same call resumes the build.

        The error's message quotes the lines the command printed last,
        which say why (in the last case under 2 nothing ran, and the
        message says what to change). An error the command did not expect
        is raised as itself, not as a ``CommandError``:
        ``KeyboardInterrupt``, for one, when you interrupt the run.

    See Also
    --------
    - ``riseup.run.CommandError``: the error a run that does not finish
      raises, and what it carries.
    - ``riseup.preprocessing.read_canonical_tables``: read the tables this
      function writes.
    - ``riseup.run.e4.build``: the same for Empatica E4 recordings, with an
      example of a build from start to finish.
    - ``riseup.run.eplus.build``: the same for Empatica EmbracePlus
      recordings.

    Notes
    -----
    A build that stopped part of the way (the notebook was interrupted, a
    participant failed, the computer ran out of memory) is resumed by
    making the same call again, without ``overwrite``: the batches already
    written are kept, and the others are processed. Give the options as
    they were: a resume with other settings is refused, and so is one with
    another ``batch_size`` or with other ``participants``, since
    its batches would not be the ones already written and the build could
    end as finished without some of the participants. The refusal is a
    ``CommandError`` (exit code 1) naming each difference, and nothing is
    processed. Only ``workers`` may change.
    A build that holds no participant (it wrote no batch, or every
    participant it processed was refused) left nothing to mix with, and the
    next call starts it again with its own options and participants.

    Tables built for some participants only count as complete. A later
    call that asks for more people builds nothing and returns exit code 3;
    ``overwrite=True`` builds the tables again for the people it names.

    With ``workers`` above 1, each worker process starts by running your
    script again (on macOS and Windows, and on Linux from Python 3.14), so
    a script must make the call under ``if __name__ == "__main__":``; a
    call outside it is refused before anything runs. ``workers`` is 1
    unless you set it, so a plain call needs no such care, and neither
    does a notebook.

    Examples
    --------
    On a study's folder the call is ``axivity.build("my-study")``, with
    options as needed. The demo datasets hold no Axivity recordings, so a
    build cannot be shown from start to finish here; ``riseup.run.e4.build``
    shows one, for another device. What can be shown is the first thing a
    build does, which is to check the folder. The example uses the demo
    dataset of Empatica E4 recordings. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    Asked to process it as a folder of Axivity recordings, the command
    lists what such a folder must hold, marks each requirement as met
    (``ok``) or not (``FAIL``), and refuses: the four session folders hold
    no ``.cwa`` file. Nothing is written. The call raises
    ``riseup.run.CommandError``, caught here to read its exit code. The
    output is shortened where a folder's path is printed, one line for each
    of the four folders:

    >>> from riseup.run import CommandError, axivity
    >>> try:
    ...     axivity.build("riseup-demo-sessions")
    ... except CommandError as error:
    ...     print("exit code:", error.exit_code)
    Checking riseup-demo-sessions against the Axivity adapter: FAILS (1 problem(s))
      [ok  ] dataset_description.json: declares Acronym "demo_sessions", TabularFileFormat "parquet" and DeploymentRegime "episodic".
      [ok  ] subjects: 4 sub-* folder(s).
      [FAIL] session layout: each session needs sub-XX/[ses-YY/]wearable/ holding exactly one .cwa file.
               - expected exactly one .cwa file in …, found 0
               …
      [ok  ] participants file: 4 row(s), conformant.
    exit code: 1
    """
    if OLD_PARTICIPANTS_NAME in options:
        old = options.pop(OLD_PARTICIPANTS_NAME)
        if old is not None and options.get("participants") is not None:
            raise TypeError(f"{OLD_PARTICIPANTS_NAME} is the old name of participants: give participants only")
        warnings.warn(f"{OLD_PARTICIPANTS_NAME}= is now called participants=, as in the other devices' build functions. "
                      "The old name still works, and a later release will drop it.", FutureWarning, stacklevel=2)
        if old is not None:
            options["participants"] = old
    return _entry.call('axivity', run, get_args, build_parser, {"data_root": data_root, **options})


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('axivity', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
