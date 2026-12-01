"""The per-recording QC summary -- one JSON per participant, inside the store.

Recording-grain QC has no row to live on: raw-signal
plausibility fractions, resampling provenance, calibration status and the
per-night QC *bounds* describe a recording, not a row. So it ships beside the
canonical tables as ``wearables/qc/<participant_id>_qc_summary.json``, at the
path ``io/canonical.qc_path`` owns.

Why this is a package module and not a script helper
----------------------------------------------------
The file lands *inside* the store, so it is store output, and store output has
one owner: a second runner carrying its own writer would let two cohorts' QC
records drift apart with nothing enforcing that a consumer can read both with
one parser.

What is fixed here, and what is not
-----------------------------------
:data:`QC_SUMMARY_KEYS` is the key set every raw-sensor runner emits, and a test
pins it. **The content under each key is deliberately not a contract** --
``io/canonical.py``'s docstring records why: an accelerometer run reports
saturation fractions and a calibration status a vendor run has no equivalent
of. A cohort adds keys through ``extra`` (E4's ``adapter_sessions``,
``sensors``, ``modalities``) and never removes one; :func:`summarise_modalities`
builds the ``modalities`` roll-up both Empatica runners add. A vendor pathway
builds a different, vendor-shaped record on purpose, and writes it through
:func:`write_qc_summary` with its tally from :func:`night_qc_flag_counts`.

Pure builder, one writer. :func:`build_qc_summary` touches nothing outside its
arguments, which is what makes the shape testable with no data access;
:func:`write_qc_summary` is the I/O half and goes through ``io/paths`` so a
bucket root works exactly as a local one does.
"""

from __future__ import annotations

import json

import pandas as pd

from riseup.preprocessing.io import paths
from riseup.preprocessing.io.paths import StorePath
from riseup.preprocessing.sensors.accelerometer import sleep_episodes as features_sleep

#: The keys every raw-sensor runner's QC summary carries, in the order they are
#: written. A cohort may add keys through ``build_qc_summary(extra=...)``; it
#: may not drop one.
QC_SUMMARY_KEYS: tuple[str, ...] = (
    "participant_id",
    "subject_id",
    "dataset",
    "raw_signal_qc",
    "time_axis",
    "fs",
    "wear_method",
    "timezone",
    "single_timezone_assumed",
    "resampling",
    "n_sessions",
    "n_sessions_calibrated",
    "n_sessions_without_night",
    "sessions",
    "sleep_nights",
    "days",
)


def night_qc_bounds() -> dict:
    """The bounds ``sleep_episodes.attach_night_qc`` checks a night against, by default.

    Recorded once per recording, as ``sleep_nights.bounds``, rather than on every
    interval row: ``night_qc_pass`` and ``night_qc_flags`` carry the verdict and
    not the bounds behind it, so a store built under other bounds would read the
    same. Every pathway's record carries this block, from this one definition;
    no runner passes ``attach_night_qc`` other bounds.

    Returns
    -------
    dict
        ``min_tso_duration_min``, ``max_tso_duration_min``,
        ``min_night_coverage_fraction`` and ``sleep_efficiency_bounds`` (a list).
    """
    return {
        "min_tso_duration_min": features_sleep.DEFAULT_MIN_TSO_DURATION_MIN,
        "max_tso_duration_min": features_sleep.DEFAULT_MAX_TSO_DURATION_MIN,
        "min_night_coverage_fraction": features_sleep.DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
        "sleep_efficiency_bounds": list(features_sleep.SLEEP_EFFICIENCY_BOUNDS),
    }


def night_qc_flag_counts(intervals: pd.DataFrame) -> dict[str, int]:
    """Tally of which ``night_qc_flags`` codes fired, over one recording's nights.

    A tally, not a list of nights: which night carries which flag is already on
    the interval rows. ``""`` (no flag fired) contributes nothing.

    Parameters
    ----------
    intervals : pd.DataFrame
        The recording's canonical interval table.

    Returns
    -------
    dict
        ``code -> count``, in first-seen order.
    """
    counts: dict[str, int] = {}
    for flags in intervals["night_qc_flags"].fillna(""):
        for code in (c for c in str(flags).split(",") if c):
            counts[code] = counts.get(code, 0) + 1
    return counts


def build_qc_summary(
    *,
    subject_id: str,
    participant_id: str,
    provenance: dict,
    intervals: pd.DataFrame,
    daily: pd.DataFrame,
    extra: dict | None = None,
) -> dict:
    """Assemble one recording's QC record. **Pure.**

    Parameters
    ----------
    subject_id : str
        The study's own label for the recording. On the Axivity and E4 pathways it equals
        ``participant_id``; it is carried so a cohort whose sourcedata is keyed
        by session shows the difference here rather than nowhere.
    participant_id : str
        The key every canonical table joins on, and the key the file is named by.
    provenance : dict
        ``extract_epochs``'s ``"provenance"`` output for the subject.
    intervals, daily : pd.DataFrame
        The subject's canonical interval and daily tables.
    extra : dict, optional
        Cohort-specific keys appended **after** :data:`QC_SUMMARY_KEYS`. May not
        shadow one of them -- a cohort adds to the shape, it does not redefine it.

    Returns
    -------
    dict
        Keys :data:`QC_SUMMARY_KEYS`, then ``extra``'s.

    Raises
    ------
    ValueError
        If ``extra`` names a key in :data:`QC_SUMMARY_KEYS`.
    """
    extra = dict(extra or {})
    shadowed = sorted(set(extra) & set(QC_SUMMARY_KEYS))
    if shadowed:
        raise ValueError(
            f"extra may not redefine the shared QC summary keys {shadowed}; a cohort "
            "adds keys to the record and never replaces one"
        )

    summary = {
        # participant_id is the key every canonical table joins on, and the key
        # this file is named by. subject_id rides along -- identical on the Axivity and
        # E4 pathways, different for a cohort whose sourcedata is keyed by session.
        "participant_id": str(participant_id),
        "subject_id": subject_id,
        # Which adapter produced these tables -- a derivative that cannot say
        # how it was made is one nobody can audit later.
        "dataset": provenance["dataset"],
        "raw_signal_qc": provenance["qc"],
        "time_axis": provenance["time_axis"],
        "fs": provenance["fs"],
        "wear_method": provenance["wear_method"],
        "timezone": provenance["timezone"],
        "single_timezone_assumed": provenance["single_timezone_assumed"],
        "resampling": provenance["resampling"],
        # Per-deployment, because several of these facts do not roll up. A
        # subject whose four sessions include one that failed to autocalibrate
        # is neither "calibrated" nor "not calibrated"; n_sessions_calibrated
        # is the honest scalar and `sessions` says which one it was.
        "n_sessions": provenance["n_sessions"],
        "n_sessions_calibrated": provenance["n_sessions_calibrated"],
        "n_sessions_without_night": provenance["n_sessions_without_night"],
        "sessions": provenance["sessions"],
        "sleep_nights": {
            "n_nights": int(len(intervals)),
            "n_nights_qc_fail": int((~intervals["night_qc_pass"]).sum()),
            "night_qc_flag_counts": night_qc_flag_counts(intervals),
            # The per-night QC BOUNDS are recorded once here rather than on
            # every interval row -- unlike the window QC table, which records
            # its thresholds per row because a consumer audits individual
            # qc_pass decisions there.
            "bounds": night_qc_bounds(),
        },
        "days": {
            "n_days": int(len(daily)),
            "n_valid_days": int(daily["is_valid_day"].sum()) if len(daily) else 0,
        },
    }
    summary.update(extra)
    return summary


def write_qc_summary(
    path: StorePath, summary: dict, *, filesystem=None
) -> StorePath:
    """Persist one recording's QC record as JSON at ``path``.

    The one writer. ``path`` comes from ``io/canonical.qc_path``, so the layout
    cannot drift between runners; ``io/paths.write_text`` creates the parent
    locally and streams to a bucket when ``filesystem`` is given.

    Parameters
    ----------
    path : Path or str
        From ``io/canonical.qc_path``.
    summary : dict
        From :func:`build_qc_summary`.
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.

    Returns
    -------
    Path or str
        ``path``, unchanged.
    """
    paths.write_text(path, json.dumps(summary, indent=2, default=str), filesystem)
    return path


def summarise_modalities(sessions: list[dict]) -> dict:
    """Sample-weighted roll-up of the per-session EDA and BVP reports. **Pure.**

    The per-session detail stays on the record's ``sessions``; this is the scalar
    view across a participant's deployments, one entry per modality that ran.

    Parameters
    ----------
    sessions : list of dict
        ``extract_epochs``' ``provenance["sessions"]``, each carrying a
        ``modalities`` mapping.

    Returns
    -------
    dict
        ``modality -> summary``: session and sample counts, sample-weighted
        fractions, summed event counts, the recording holes found
        (``n_breaks``/``break_seconds``), the nocturnal PRV counts, Kleckner's
        rule fractions, the number of sessions whose stream held no samples, and
        the detection parameters.
    """
    out: dict[str, dict] = {}
    for name in sorted({m for s in sessions for m in s.get("modalities", {})}):
        reports = [
            (s["modalities"][name], s["modalities"][name].get("n_samples", 0))
            for s in sessions
            if name in s.get("modalities", {})
        ]
        total = float(sum(n for _, n in reports)) or 1.0
        summary: dict = {
            "n_sessions": len(reports),
            "n_samples": int(sum(n for _, n in reports)),
            "epochs_unmatched": int(sum(r.get("epochs_unmatched", 0) for r, _ in reports)),
        }
        for field in ("valid_fraction", "analysable_fraction"):
            values = [(r[field], n) for r, n in reports if r.get(field) is not None]
            if values:
                summary[field] = sum(v * n for v, n in values) / total
        for field in ("n_scr", "n_peaks", "n_beats_used", "n_implausible_intervals", "n_breaks",
                      "n_samples_unfiltered", "n_peaks_flagged", "n_intervals_across_breaks"):
            if any(field in r for r, _ in reports):
                summary[field] = int(sum(r.get(field, 0) for r, _ in reports))
        # Recording holes, summed across the participant's deployments: how many
        # and how much wall clock they span. Summed rather than sample-weighted,
        # because a hole is precisely where there are no samples to weight by.
        if any("break_seconds" in r for r, _ in reports):
            summary["break_seconds"] = float(sum(r.get("break_seconds", 0.0) for r, _ in reports))
        # Nocturnal PRV, summed. `n_nights_measured` against `n_nights` is the number
        # to read: "the pulse was too corrupted to measure" and "stable PRV" must not
        # look the same downstream.
        prv_reports = [r["prv"] for r, _ in reports if "prv" in r]
        if prv_reports:
            summary["prv"] = {
                field: int(sum(p.get(field, 0) for p in prv_reports))
                for field in ("n_nights", "n_nights_measured", "n_windows_valid", "n_windows_total")
            }
            summary["prv"]["parameters"] = prv_reports[0].get("parameters", {})
        # Kleckner's four rules individually, so EDA can be judged by WHICH rule
        # rejected it rather than only by how much survived.
        rule_reports = [(r["rule_fractions"], n) for r, n in reports if "rule_fractions" in r]
        if rule_reports:
            rules = {}
            for rule in rule_reports[0][0]:
                values = [(f[rule], n) for f, n in rule_reports if f.get(rule) is not None]
                rules[rule] = sum(v * n for v, n in values) / total if values else None
            summary["rule_fractions"] = rules
        # A session whose stream held no samples carries no parameters, so the
        # run-level constants come from the first session that ran the pipeline.
        summary["n_sessions_skipped"] = sum(1 for r, _ in reports if "skipped" in r)
        summary["parameters"] = next((r["parameters"] for r, _ in reports if "parameters" in r), None)
        out[name] = summary
    return out
