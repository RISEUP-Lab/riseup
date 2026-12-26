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
import typing as t

import pandas as pd

from riseup.preprocessing import rawsignal
from riseup.preprocessing.io import canonical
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
    "n_sessions_calibrated_above_target",
    "n_sessions_without_night",
    "sessions",
    "sleep_nights",
    "days",
)


def night_qc_bounds(*, day_windows: bool = False) -> dict:
    """The bounds ``sleep_episodes.attach_night_qc`` checks a night against, by default.

    Recorded once per recording, as ``sleep_nights.bounds``, rather than on every
    interval row: ``night_qc_pass`` and ``night_qc_flags`` carry the verdict and
    not the bounds behind it, so a store built under other bounds would read the
    same. Every pathway's record carries this block, from this one definition;
    no runner passes ``attach_night_qc`` other bounds.

    Parameters
    ----------
    day_windows : bool, default False
        Whether the nights were found in day windows of a recording, as RISE UP's
        own sleep step finds them. Only then is a night's day checked for its
        valid hours, so only then is that bound recorded: a source's own nights
        (All of Us) are not checked against it, and their record must not say so.

    Returns
    -------
    dict
        ``min_tso_duration_min``, ``max_tso_duration_min``,
        ``min_night_coverage_fraction`` and ``sleep_efficiency_bounds`` (a list),
        and, with ``day_windows``, ``min_night_valid_hours``.
    """
    bounds = {
        "min_tso_duration_min": features_sleep.DEFAULT_MIN_TSO_DURATION_MIN,
        "max_tso_duration_min": features_sleep.DEFAULT_MAX_TSO_DURATION_MIN,
        "min_night_coverage_fraction": features_sleep.DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
        "sleep_efficiency_bounds": list(features_sleep.SLEEP_EFFICIENCY_BOUNDS),
    }
    if day_windows:
        bounds["min_night_valid_hours"] = features_sleep.DEFAULT_MIN_NIGHT_VALID_HOURS
    return bounds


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
    """Assemble one participant's quality record. **Pure.**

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
        # Of those, the ones calibrated by a last fit short of the target: the
        # participant's calibration_target_met loses them whenever another
        # session had no fit applied.
        "n_sessions_calibrated_above_target": provenance["n_sessions_calibrated_above_target"],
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
            "bounds": night_qc_bounds(day_windows=True),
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
    """Persist one participant's quality record as JSON at ``path``.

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
        rule fractions, each over the samples of the sessions its rule ran in,
        with the number of sessions rule 3 (skin temperature) ran in
        (``n_sessions_rule_3``), the number of sessions whose stream held no samples
        (``n_sessions_skipped``), each of those sessions with why
        (``sessions_skipped``: ``{session_id: reason}``, the reason one of
        ``rawsignal.NO_SAMPLE_REASONS``), whether that was every session
        (``every_session_skipped``), and the detection parameters.
    """
    out: dict[str, dict] = {}
    for name in sorted({m for s in sessions for m in s.get("modalities", {})}):
        named = [(s, s["modalities"][name]) for s in sessions if name in s.get("modalities", {})]
        reports = [(report, report.get("n_samples", 0)) for _, report in named]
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
        # rejected it rather than only by how much survived. A session a rule did not run in
        # (rule 3, where there is no temperature) has no share for it, and its samples are left out
        # of the division: counted, they would make the rule look milder than it was where it ran.
        rule_reports = [(r["rule_fractions"], n) for r, n in reports if "rule_fractions" in r]
        if rule_reports:
            rules = {}
            for rule in rule_reports[0][0]:
                values = [(f[rule], n) for f, n in rule_reports if f.get(rule) is not None]
                judged = float(sum(n for _, n in values)) or 1.0
                rules[rule] = sum(v * n for v, n in values) / judged if values else None
            summary["rule_fractions"] = rules
            summary["n_sessions_rule_3"] = sum(1 for f, _ in rule_reports if f.get("temperature") is not None)
        # A session whose stream held no samples carries no parameters, so the
        # run-level constants come from the first session that ran the pipeline.
        summary["n_sessions_skipped"] = sum(1 for r, _ in reports if "skipped" in r)
        # Which sessions held no sample, and why (the adapter's reason, which the pipeline wrote into the session's
        # report); a report from before the reason was recorded held no samples, which is all it said.
        summary["sessions_skipped"] = {
            _session_name(session): report.get("skipped_reason") or rawsignal.NO_SAMPLES
            for session, report in named if "skipped" in report
        }
        summary["every_session_skipped"] = (
            _lacking(summary["n_sessions_skipped"], summary["n_sessions"]) == canonical.IN_EVERY_SESSION)
        summary["parameters"] = next((r["parameters"] for r, _ in reports if "parameters" in r), None)
        out[name] = summary
    return out


def _session_name(session: t.Mapping) -> str:
    """A session's name as a key of the record: its ``session_id``, ``<no session>`` for a dataset without sessions."""
    session_id = session.get("session_id")
    return "<no session>" if session_id is None else str(session_id)


def _lacking(n_skipped: t.Any, n_sessions: t.Any) -> str | None:
    """The rule: a sensor no session held a sample of is lacking in every session, one some sessions held none of in
    some; ``None`` when every session held a sample, or the counts are not numbers."""
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in (n_skipped, n_sessions)) or n_skipped <= 0:
        return None
    return canonical.IN_EVERY_SESSION if n_skipped >= n_sessions else canonical.IN_SOME_SESSIONS


def sensors_lacking(record: t.Mapping) -> dict[str, str]:
    """The sensors a participant was built without, in every session or in some, from their quality record. **Pure.**

    The one rule the build record's ``participants_without_sensors`` (``canonical.record_without_sensors``), the
    end-of-build summary and the dashboard read: a sensor the participant's sessions held no sample of in every
    session (``modalities.<sensor>.n_sessions_skipped`` equal to its ``n_sessions``) is
    ``canonical.IN_EVERY_SESSION``, one some sessions held none of ``canonical.IN_SOME_SESSIONS``. Read from those two
    counts, which every quality record of a skin conductance or pulse build holds, so a record written before the
    reasons were recorded gives the same answer. A sensor the run did not ask for has no entry, and is not lacking.

    Parameters
    ----------
    record : mapping
        A quality record, as :func:`build_qc_summary` builds it.

    Returns
    -------
    dict
        ``{sensor: group}``, only for the sensors lacking somewhere, sorted by sensor.

    Examples
    --------
    >>> sensors_lacking({"modalities": {"eda": {"n_sessions": 2, "n_sessions_skipped": 2},
    ...                                 "bvp": {"n_sessions": 2, "n_sessions_skipped": 1}}})
    {'bvp': 'some_sessions', 'eda': 'every_session'}
    >>> sensors_lacking({"modalities": {"eda": {"n_sessions": 2, "n_sessions_skipped": 0}}})
    {}
    """
    found = {}
    for sensor, summary in sorted((record.get("modalities") or {}).items()):
        if isinstance(summary, t.Mapping):
            group = _lacking(summary.get("n_sessions_skipped"), summary.get("n_sessions"))
            if group is not None:
                found[str(sensor)] = group
    return found


def _number(value: t.Any) -> float | None:
    """``value`` as a rate in Hz, or ``None`` where it is not a number (``None``, a flag, text)."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


#: The key of the adapter's per-session record (a quality record's ``adapter_sessions``) holding the nominal rate, the
#: rate the device was set to record at, of each sensor that has no grid of its own: the E4's and the EmbracePlus's
#: skin conductance and pulse. The E4's files state it; the EmbracePlus adapter infers it from the rates its files
#: give for each block (``datasets.eplus.adapt.nominal_rate``).
DECLARED_RATE_KEYS: dict[str, str] = {rawsignal.MODALITY_EDA: "EdaSamplingFrequency",
                                      rawsignal.MODALITY_BVP: "BvpSamplingFrequency"}

#: The keys that name the session an entry of ``adapter_sessions`` describes, matched with a session's
#: ``session_id``: the E4's ``SessionCode``, the EmbracePlus's ``DeploymentId``.
ADAPTER_SESSION_KEYS: tuple[str, ...] = ("SessionCode", "DeploymentId")


def _declared_by_session(record: t.Mapping) -> dict[str, t.Mapping]:
    """The record's ``adapter_sessions``, by the session each describes (:data:`ADAPTER_SESSION_KEYS`)."""
    found: dict[str, t.Mapping] = {}
    for entry in record.get("adapter_sessions") or ():
        named = next((entry[key] for key in ADAPTER_SESSION_KEYS if entry.get(key) is not None), None)
        if named is not None:
            found[str(named)] = entry
    return found


def _rates(
    records: t.Iterable[t.Mapping], accelerometer: t.Callable[[t.Mapping], float | None]
) -> dict[str, list[float]]:
    """Per sensor, the distinct rates of the sessions ``records`` describe: the accelerometer's as ``accelerometer``
    reads a session; skin conductance's and the pulse's as their nominal rates (:data:`DECLARED_RATE_KEYS`),
    for each session whose stream was processed (``modalities.<sensor>`` present, and not ``skipped`` for want of a
    sample), never as measured from the samples' times."""
    found: dict[str, set[float]] = {}
    for record in records:
        declared = _declared_by_session(record)
        for session in record.get("sessions") or ():
            modalities = session.get("modalities") or {}
            entry = declared.get(str(session.get("session_id"))) or {}
            processed = [name for name in DECLARED_RATE_KEYS
                         if isinstance(modalities.get(name), t.Mapping) and "skipped" not in modalities[name]]
            for sensor, rate in ((rawsignal.MODALITY_ACCELEROMETER, accelerometer(session)),
                                 *((name, _number(entry.get(DECLARED_RATE_KEYS[name]))) for name in processed)):
                if rate is not None:
                    found.setdefault(sensor, set()).add(rate)
    order = (rawsignal.MODALITY_ACCELEROMETER, rawsignal.MODALITY_EDA, rawsignal.MODALITY_BVP)
    return {sensor: sorted(found[sensor]) for sensor in order if sensor in found}


def sampling_rates(records: t.Iterable[t.Mapping]) -> dict[str, list[float]]:
    """Per sensor, the distinct rates the signals of the sessions the quality ``records`` describe were processed at,
    in Hz. **Pure.**

    What a raw-sensor build records as ``sampling_rates_hz`` when it finishes (``io/batch_run.run_batches``), read
    from the quality records of every participant it holds, so a resumed build counts those written before it
    stopped. The accelerometer's rate is each session's ``fs``, the rate of the uniform grid its signal was placed
    on: the session's nominal rate, the rate the device was set to record at, under ``resample_hz="nominal"``, the
    number given otherwise. Where no grid was used (``resample_hz=None``) it is the nominal rate, ``device_fs``, at
    which the signal was processed as recorded. Skin conductance's and the pulse's are the session's nominal rates,
    which the adapter keeps in the record's ``adapter_sessions`` (:data:`DECLARED_RATE_KEYS`, matched to
    the session by :data:`ADAPTER_SESSION_KEYS`), for each session whose stream was processed: a stream that held
    no sample (``modalities.<sensor>.skipped``) is left out. Never ``modalities.<sensor>.fs``, which may be a rate
    measured from the samples' times (3.999 Hz for a 4 Hz stream), a measurement that stays in the quality record.
    A sensor no session holds is absent; a rate not recorded (``None``, or a record from another kind of build) is
    left out.

    Parameters
    ----------
    records : iterable of mapping
        Quality records, as :func:`build_qc_summary` writes them.

    Returns
    -------
    dict
        ``{"accelerometer": [...], "eda": [...], "bvp": [...]}``, each sorted ascending, in that order.

    See Also
    --------
    device_sampling_rates : the nominal rates, whatever the grid.

    Examples
    --------
    >>> adapter = [{"SessionCode": "ses-01", "EdaSamplingFrequency": 4.0, "BvpSamplingFrequency": 64.0}]
    >>> session = {"session_id": "ses-01", "fs": 32.0, "device_fs": 32.0,
    ...            "modalities": {"eda": {"fs": 3.999}, "bvp": {"fs": 64.0}}}
    >>> sampling_rates([{"adapter_sessions": adapter, "sessions": [session, {**session, "fs": 64.0}]}])
    {'accelerometer': [32.0, 64.0], 'eda': [4.0], 'bvp': [64.0]}
    >>> sampling_rates([{"adapter_sessions": adapter, "sessions": [{**session, "fs": None}]}])
    {'accelerometer': [32.0], 'eda': [4.0], 'bvp': [64.0]}
    """
    def grid_or_device(session: t.Mapping) -> float | None:
        grid = _number(session.get("fs"))
        return grid if grid is not None else _number(session.get("device_fs"))

    return _rates(records, grid_or_device)


def device_sampling_rates(records: t.Iterable[t.Mapping]) -> dict[str, list[float]]:
    """Per sensor, the distinct nominal rates of the sessions the quality ``records`` describe, in Hz. **Pure.**

    What a raw-sensor build records as ``device_sampling_rates_hz`` beside :func:`sampling_rates`' when it finishes:
    the accelerometer's is each session's ``device_fs``, the rate the device was set to record at, whatever grid
    ``resample_hz`` placed it on; skin conductance's and the pulse's are the same as :func:`sampling_rates`', their
    nominal rates. A quality record written before sessions recorded ``device_fs`` gives no accelerometer rate.

    Parameters
    ----------
    records : iterable of mapping
        Quality records, as :func:`build_qc_summary` writes them.

    Returns
    -------
    dict
        ``{"accelerometer": [...], "eda": [...], "bvp": [...]}``, each sorted ascending, in that order.

    Examples
    --------
    >>> record = {"adapter_sessions": [{"DeploymentId": "d1", "EdaSamplingFrequency": 4.0}],
    ...           "sessions": [{"session_id": "d1", "fs": 50.0, "device_fs": 32.0, "modalities": {"eda": {"fs": 4.0}}}]}
    >>> device_sampling_rates([record]), sampling_rates([record])
    ({'accelerometer': [32.0], 'eda': [4.0]}, {'accelerometer': [50.0], 'eda': [4.0]})
    """
    return _rates(records, lambda session: _number(session.get("device_fs")))
