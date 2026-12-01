"""One recording's QC record, ``wearables/qc/<participant_id>_qc_summary.json``, in words.

Recording-grain QC has no row to live on, so it ships beside the tables as one
JSON per recording (``io/qc_summary.py``). **Its content is deliberately not a
contract**: the raw-sensor runners write :data:`qc_summary.QC_SUMMARY_KEYS`
plus cohort extras, and the AoU runner writes a different, vendor-shaped
record. So this view is keyed on the package's *own* key names (the way
:data:`recording.CHANNEL_LABELS` is keyed on its own columns), never on a
cohort's; a key it has no words for is shown under its own name, and the
whole file is always one expander away.

**It passes no verdict the pipeline did not make.** A saturation fraction is a
number, not a traffic light we invented. Only values that already *are*
verdicts carry one: no calibration fit applied (``calibrated`` false) or one
attempted and rejected (``calibration_rejected``), nights that failed the
night checks, deployments refused. An applied fit is a fact, not evidence of
a good one -- ``skdh`` accepts fits that shrink every axis -- so
"Calibrated: yes" carries no tick, and each session's applied fit is shown as
its scale on each axis, with no threshold: the
fit is applied as ``skdh`` accepts it and nothing flags it.

**The headline counts recorded days from the epochs**, not the record's
``days.n_days``: that is the calendar from the first recording to the last,
days with no recording included (far more than the recorded days, for a
participant recorded in two sessions months apart), and it is shown in the
detail under exactly that name.

**Codes are said in words** (:data:`VALUE_WORDS`): ``accel_threshold`` is the
Preprocess pane's "Movement only (van Hees)", ``e4`` its "Empatica E4", a row's
``source`` its device (``recording.device_words``). A method named after its
authors or a library keeps the name (Elgendi, NeuroKit, Kubios). A share is a
percentage.

**Settings that live nowhere else are shown as such.** The SCR threshold and
the PRV quality gate are recorded here and not on any row, so the modality
sections say "Settings used (these are not stored with the values)".
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

import pandas as pd

from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.io.qc_summary import QC_SUMMARY_KEYS
from riseup.preprocessing.windowing import segments
from riseup.viz import docs
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import sleep as sleep_view

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: A verdict the record itself carries, and how the page marks it.
GOOD = "good"
BAD = "bad"

# --------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------

#: Top-level keys, in words, in the order their sections appear. Every
#: :data:`QC_SUMMARY_KEYS` entry and every key the AoU runner writes is here;
#: a test holds the first, the synthetic AoU root the second.
SECTION_TITLES: dict[str, str] = {
    "raw_signal_qc": "Movement sensor",
    "sleep_nights": "Nights",
    "days": "Days",
    "modalities": "Other sensors",
    "sessions": "Sessions",
    "adapter_sessions": "Device, per session",
    "adapter": "Recording periods",
    "resampling": "Resampling",
}

#: Every key, by its dotted path from the top of the record (``modalities.<x>``
#: paths are matched with the modality name replaced by ``*``). Unknown keys
#: are shown under their own names.
KEY_WORDS: dict[str, str] = {
    # identity and recording
    "participant_id": "Participant",
    "subject_id": "The study's own label for the recording",
    "dataset": "Dataset",
    "source": "Device",
    "time_axis": "Time stamps",
    "fs": "Sampling rate",
    "wear_method": "How wear was decided",
    "timezone": "Time zone",
    "single_timezone_assumed": "One time zone assumed for the whole recording",
    "n_sessions": "Sessions",
    "n_sessions_calibrated": "Sessions calibrated",
    "n_sessions_without_night": "Sessions with no night detected",
    "sensors": "Sensors processed",
    # a vendor pathway's record
    "epoch_length_s": "Epoch length",
    "wear_rule": "Wear rule",
    "wear_min_valid_minutes": "Minutes of pulse rate for an hour to count as worn",
    "n_epochs": "Epochs",
    "wear_fraction": "Worn, of the time the device could tell",
    "wear_determined_fraction": "Time the device could tell whether it was worn",
    "coverage_measured_fraction": "Epochs with a measured coverage",
    "n_days": "Calendar days from first to last recording, days with no recording included",
    "n_valid_days": "Valid days",
    "n_nights": "Nights with a sleep window",
    "n_nights_qc_pass": "Nights that passed the night checks",
    "night_qc_flag_counts": "Nights flagged",
    "first_epoch": "First epoch",
    "last_epoch": "Last epoch",
    # raw signal
    "raw_signal_qc.n_timestamp_violations": "Time stamps out of order",
    "raw_signal_qc.accel_range_g": "Range",
    "raw_signal_qc.accel_rails_g": "Lowest and highest reading the device can record",
    "raw_signal_qc.accel_lsb_g": "Smallest step between two readings",
    "raw_signal_qc.frac_accel_axis_saturated": "Samples at the range limit",
    "raw_signal_qc.accel_magnitude_max_g": "Largest acceleration",
    "raw_signal_qc.frac_accel_out_of_range": "Samples outside the range",
    "raw_signal_qc.temperature_range_c": "Plausible temperature",
    "raw_signal_qc.frac_temperature_out_of_range": "Temperature outside the plausible range",
    "raw_signal_qc.has_temperature": "Has a temperature sensor",
    "raw_signal_qc.read_errors": "Corrupt blocks left out of the recording",
    "raw_signal_qc.temperature_conversion": "Temperature conversion from the device's reading",
    "raw_signal_qc.wear_fraction": "Worn, of the whole span (gaps count as not worn)",
    "raw_signal_qc.wear_fraction_recorded": "Worn, of the time recorded",
    "raw_signal_qc.calibrated": "Calibrated",
    "raw_signal_qc.calibration_rejected": "Calibration fit rejected, signal left as recorded",
    "raw_signal_qc.calibration_temperature_term": "Calibration corrected for the sensor's temperature",
    "raw_signal_qc.n_nightly_rows": "Days examined for a night",
    "raw_signal_qc.skin_temperature_range_c": "Skin temperature expected when worn",
    "raw_signal_qc.n_epochs_temperature_checked": "Epochs with temperature checked",
    "raw_signal_qc.n_epochs_nonwear": "Epochs not worn",
    "raw_signal_qc.n_epochs_nonwear_warm": "Epochs not worn but warm",
    "raw_signal_qc.n_epochs_worn": "Epochs worn",
    "raw_signal_qc.n_epochs_worn_cold": "Epochs worn but cold",
    # resampling
    "resampling.backend": "Method",
    "resampling.target_hz": "Target rate",
    "resampling.match_tolerance": "Match tolerance",
    "resampling.n_samples_in": "Samples in",
    "resampling.n_samples_out": "Samples out",
    "resampling.n_grid_ticks": "Points on the target grid",
    "resampling.n_unmatched": "Grid points with no sample nearby (dropped)",
    "resampling.achieved_hz_in": "Rate the device actually achieved",
    "resampling.drop_unmatched": "A grid point with no sample nearby is",
    # nights and days
    "sleep_nights.n_nights": "Nights with a sleep window",
    "sleep_nights.n_nights_qc_fail": "Nights that failed the night checks",
    "sleep_nights.night_qc_flag_counts": "Nights flagged",
    "sleep_nights.bounds.min_tso_duration_min": "Shortest sleep window accepted",
    "sleep_nights.bounds.max_tso_duration_min": "Longest sleep window accepted",
    "sleep_nights.bounds.min_night_coverage_fraction": "Least share of the window worn",
    "sleep_nights.bounds.sleep_efficiency_bounds": "Sleep efficiency accepted",
    "days.n_days": "Calendar days from first to last recording, days with no recording included",
    "days.n_valid_days": "Valid days",
    # recording periods (EmbracePlus)
    "adapter.n_deployments": "Recording periods",
    "adapter.n_deployments_refused": "Recording periods refused",
    "adapter.refused": "Refused",
    "adapter.n_blocks_dropped": "Short blocks dropped",
    "adapter.utc_offsets_s": "UTC offsets seen",
    # modalities
    "modalities.*.n_sessions": "Sessions",
    "modalities.*.n_samples": "Samples",
    "modalities.*.epochs_unmatched": "Epochs with no movement epoch to join",
    "modalities.*.n_sessions_skipped": "Sessions skipped",
    "modalities.*.n_breaks": "Breaks in the recording",
    "modalities.*.break_seconds": "Time inside breaks",
    "modalities.*.valid_fraction": "Usable signal",
    "modalities.*.analysable_fraction": "Analysable signal",
    "modalities.*.n_scr": "Skin conductance responses",
    "modalities.*.n_samples_unfiltered": "Samples quality-checked without the spike filter first",
    "modalities.*.rule_3_skipped_reason": "Why skin temperature was not used to check the signal",
    "modalities.*.rule_fractions": "Signal removed",
    "modalities.*.rule_fractions.out_of_range": "level outside the plausible range",
    "modalities.*.rule_fractions.slew": "changing implausibly fast",
    "modalities.*.rule_fractions.temperature": "skin temperature outside its range",
    "modalities.*.rule_fractions.missing": "no reading",
    "modalities.*.n_peaks": "Pulse peaks found",
    "modalities.*.n_beats_used": "Beats used",
    "modalities.*.n_implausible_intervals": "Implausible beat intervals",
    "modalities.*.prv.n_nights": "PRV: nights",
    "modalities.*.prv.n_nights_measured": "PRV: nights measured",
    "modalities.*.prv.n_windows_valid": "PRV: windows passing the pulse check",
    "modalities.*.prv.n_windows_total": "PRV: windows in the sleep windows",
}

#: The modalities, in words: EDA and BVP as the Preprocess pane names them.
MODALITY_WORDS: dict[str, str] = {
    "eda": preprocess_view.SECTION_EDA,
    "bvp": preprocess_view.SECTION_PULSE,
    "accelerometer": "Movement",
    "temperature": "Temperature",
}

#: The recorded settings of the EDA, BVP and PRV steps, in words. A setting
#: with no entry is shown under its own name.
SETTING_WORDS: dict[str, str] = {
    "eda_range_us": "Plausible skin conductance",
    "max_slew_us_per_s": "Largest plausible change",
    "temperature_range_c": "Skin temperature for usable skin conductance",
    "dilation_s": "Margin removed around unusable signal",
    "min_segment_s": "Shortest usable stretch",
    "max_gap_s": "Largest gap inside a stretch",
    "scr_amplitude_min_us": "Smallest skin conductance response counted",
    "min_eda_coverage": "Least usable signal for an epoch value",
    "phasic_method": "Method separating responses from the level",
    "peak_method": "Peak detection method",
    "eda_cleaned": "Signal cleaned first",
    "despike": "Spike filter before the quality rules (Kleckner et al. 2018)",
    "hr_range_bpm": "Plausible pulse rate",
    "clean_method": "Cleaning method",
    "quality_method": "Pulse quality method",
    "peak_refinement": "Peak timing refinement",
    "window_length_s": "Window length",
    "min_window_quality": "Least pulse quality for a window",
    "max_artefact_fraction": "Most artefacts allowed in a window",
    "min_beat_coverage": "Least share of a window covered by beats",
    "peak_correction": "Beat correction",
    "artefact_count": "Beats counted as artefacts",
}

#: Coded values in words, by the last part of the key that holds them. The
#: pathway and the non-wear method are worded as the Preprocess tab words them.
VALUE_WORDS: dict[str, dict[str, str]] = {
    "dataset": {key: pathway.label for key, pathway in preprocess_view.PATHWAYS.items()},
    "sensors": preprocess_view.CHOICE_WORDS["sensors"],
    "wear_method": preprocess_view.CHOICE_WORDS["wear_method"],
    "wear_rule": {"hr_coverage": "Pulse-rate coverage",
                  "hr_or_steps": "Pulse-rate coverage, or any step"},
    "backend": {"actipy.processing.resample": "actipy's resampler",
                "riseup.nearest_regrid": "RISE UP's nearest-neighbour re-grid"},
    "temperature_conversion": {"raw * 75 / 256 - 50": "Axivity's own: reading × 75 / 256 − 50 °C"},
    "clean_method": {"elgendi": "Elgendi"},
    "peak_method": {"elgendi": "Elgendi", "neurokit": "NeuroKit"},
    "quality_method": {"templatematch": "template matching"},
    "peak_refinement": {"parabolic": "parabolic interpolation"},
    "peak_correction": {"kubios": "Kubios"},
    "phasic_method": {"highpass": "high-pass filter"},
    "artefact_count": {"kubios_first_pass": "those the Kubios correction's first pass flags"},
}

#: Settings that are shares although their names do not say so.
_SHARE_KEYS: frozenset[str] = frozenset({"min_eda_coverage", "min_beat_coverage"})

#: Settings whose unit their names do not say.
_UNIT_KEYS: dict[str, str] = {"sleep_efficiency_bounds": "%"}

#: Under the skin conductance section: the two shares that sound alike.
EDA_NOTE: str = (
    "**Usable signal** is the share of samples that pass the quality rules (Kleckner et al. "
    "2018): a plausible level, no implausibly fast change, skin temperature in its range, and a "
    "margin around anything that fails. The skin conductance level is the mean of these samples. "
    "**Analysable signal** is the share inside an unbroken usable stretch at least as long as the "
    "shortest usable stretch (in the settings). Skin conductance responses are looked for only "
    "there, so elsewhere no response count is given. Each rule's share of signal removed is "
    "counted on its own: a sample can fail several, so the shares do not add up."
)

#: The columns of the per-session tables, by their path inside one entry.
#: The rest of each entry is in the full record, one expander away.
SESSION_COLUMNS: dict[str, str] = {
    "session_id": "Session",
    "n_samples": "Samples",
    "fs": "Sampling rate",
    "resampling.achieved_hz_in": "Rate the device achieved",
    "resampling.n_unmatched": "Grid points with no sample nearby (dropped)",
    "qc.calibrated": "Calibrated",
    "calibration_scale": "Calibration scale (x, y, z)",
    "qc.calibration_rejected": "Calibration fit rejected",
    "qc.wear_fraction_recorded": "Worn, of the time recorded",
    "modalities.eda.rule_3_skipped_reason": "Skin temperature check of skin conductance",
}
DEVICE_COLUMNS: dict[str, str] = {
    "SessionCode": "Session",
    "DeploymentId": "Recording period",
    "StartTime": "Started",
    "DurationHours": "Hours",
    "ManufacturersModelName": "Model",
    "DeviceID": "Device ID",
    "FirmwareVersion": "Firmware",
    "SamplingFrequency": "Sampling rate (Hz)",
    "AchievedSamplingFrequency": "Achieved rate (Hz)",
    "TimeAxis": "Time stamps",
    "RecordingTimezone": "Time zone",
    "accelRange": "Range (g)",
    "Refused": "Refused",
}

#: Where the calibration scale is explained: the accelerometer methods page's
#: autocalibration section, which describes the degenerate fits skdh accepts.
CALIBRATION_PAGE: str = "preprocessing/user-guide/methods/accelerometer.md#4-autocalibration"


def calibration_scale_words(fit: t.Mapping[str, t.Any] | None) -> str:
    """An applied calibration fit as the factor on each axis: ``"1.01, 0.995, 1"``.

    ``None`` (``calibration_applied_fit`` when no fit was applied) is said so.
    Three significant figures, so a degenerate scale of 0.004 is not rounded
    to nothing.
    """
    if not fit or not fit.get("scale"):
        return "no fit applied"
    return ", ".join(f"{float(v):.3g}" for v in fit["scale"])


def calibration_note() -> str:
    """Under the sessions table: what the scale is, and where reading it is explained."""
    more = docs.markdown_link(CALIBRATION_PAGE, "the accelerometer methods, autocalibration")
    return ("Calibration scale is the factor the applied calibration fit multiplied each axis's "
            "reading by; 1 leaves the axis as recorded." + (f" How to read it: {more}." if more else ""))


#: The settings sub-dictionaries: recorded here and nowhere else.
SETTINGS_NOTE = "Settings used (these are not stored with the values)"

#: Keys whose value is itself a verdict: ``key -> value -> GOOD/BAD``.
VERDICTS: dict[str, t.Callable[[t.Any], str | None]] = {
    # False: no fit was applied (too little data, or a fit skdh rejected, which
    # calibration_rejected marks). True is a fact, not a good fit: no tick.
    "raw_signal_qc.calibrated": lambda v: BAD if v is False else None,
    "raw_signal_qc.calibration_rejected": lambda v: BAD if v else None,
    "sleep_nights.n_nights_qc_fail": lambda v: None if v is None else (GOOD if v == 0 else BAD),
    "adapter.n_deployments_refused": lambda v: None if v is None else (GOOD if v == 0 else BAD),
}

_UNIT_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_us_per_s", "µS/s"),
    ("_bpm", "bpm"),
    ("_hz", "Hz"),
    ("_us", "µS"),
    ("_g", "g"),
    ("_c", "°C"),
    ("_min", "min"),
    ("_s", "s"),
)


def _unit(key: str) -> str:
    last = key.split(".")[-1]
    if last in _UNIT_KEYS:
        return _UNIT_KEYS[last]
    if last == "fs" or "hz" in last.lower().split("_"):
        return "Hz"
    for suffix, unit in _UNIT_SUFFIXES:
        if last.endswith(suffix):
            return unit
    return ""


def _is_fraction(key: str) -> bool:
    parts = key.split(".")
    last = parts[-1]
    return (last.startswith("frac_") or last.endswith("_recorded") or last in _SHARE_KEYS
            or any(p.endswith("_fraction") or p.endswith("_fractions") for p in parts))


def duration(seconds: float) -> str:
    """``23802.7`` -> ``"6 h 37 min"``."""
    total = float(seconds)
    if total < 60:
        return f"{total:g} s"
    minutes = int(round(total / 60))
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def percent(value: float) -> str:
    """A share as a percentage a reader can take in: ``6.7e-07`` -> ``"less than 0.001 %"``."""
    p = float(value) * 100
    if p == 0:
        return "0 %"
    if abs(p) < 0.001:
        return "less than 0.001 %"
    if abs(p) < 1:
        return f"{p:.3g} %"
    return f"{p:.1f} %".replace(".0 %", " %")


#: The minus sign a negative number is written with, as the page writes it in prose (*from −1 to 1*): a hyphen
#: beside a dash between two numbers reads as a range of its own.
MINUS: str = "\u2212"


def number_words(value: float) -> str:
    """A recorded number as a reader takes it in: a whole number whole, any other to four significant digits, a
    negative one with :data:`MINUS`. ``-2.0`` is ``"−2"``, ``1.984375`` is ``"1.984"``."""
    value = float(value)
    text = f"{int(value):,}" if value.is_integer() else f"{value:,.4g}"
    return text.replace("-", MINUS)


def range_words(low: float, high: float, unit: str = "") -> str:
    """A recorded pair of bounds as *low to high*, each with its unit: ``(-2, 1.984375, "g")`` is
    ``"−2 g to 1.984 g"``. Never a dash between them, which beside a negative number reads as a second minus."""
    said = [number_words(v) + (f" {unit}" if unit else "") for v in (low, high)]
    return f"{said[0]} to {said[1]}"


def format_value(key: str, value: t.Any) -> str:
    """One recorded value in words, its unit read off the key's name."""
    last = key.split(".")[-1]
    if last == "rule_3_skipped_reason":
        # None is the pipeline's own answer here: rule 3 ran.
        return "used" if value is None else f"not used: {value}"
    if value is None:
        return "not recorded"
    if last == "drop_unmatched" and isinstance(value, bool):
        return "dropped, leaving a gap" if value else "kept, with no value"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str) and last in VALUE_WORDS:
        return VALUE_WORDS[last].get(value, value)
    if last == "match_tolerance" and isinstance(value, str):
        return _offset_words(value)
    if last == "despike" and isinstance(value, dict):
        return _despike_words(value)
    unit = _unit(key)
    if last in ("min_tso_duration_min", "max_tso_duration_min"):
        return f"{float(value) / 60:g} h"
    if last.endswith("_seconds") and isinstance(value, (int, float)):
        return duration(value)
    if last == "epoch_length_s" and isinstance(value, (int, float)):
        return recording_view.resolution_label(int(value))
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            return range_words(value[0], value[1], unit)
        words = VALUE_WORDS.get(last, {})
        return ", ".join(words.get(str(v), str(v)) for v in value) if value else "none"
    if isinstance(value, float):
        if _is_fraction(key):
            return percent(value)
        text = f"{value:,.4g}"
    elif isinstance(value, int):
        text = f"{value:,}"
    else:
        text = str(value)
    if last == "time_axis":
        return {"recorded": "recorded by the device",
                "reconstructed": "rebuilt from the start time and sampling rate"}.get(text, text)
    return f"{text} {unit}" if unit else text


def _offset_words(text: str) -> str:
    """A pandas offset as written: ``"1s"`` -> ``"1 s"``; anything else unchanged."""
    import re

    found = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|min|h)", text.strip())
    return f"{found.group(1)} {found.group(2)}" if found else text


def _despike_words(design: t.Mapping[str, t.Any]) -> str:
    """The EDA despiking filter's recorded design in one line: ``"257-tap FIR low-pass, 0.35 Hz, at 4 Hz"``."""
    if not design.get("applied"):
        return "not applied"
    try:
        return (f"{int(design['numtaps'])}-tap FIR low-pass, {float(design['cutoff_hz']):g} Hz, "
                f"at {float(design['fs']):g} Hz")
    except (KeyError, TypeError, ValueError):
        return "applied"


def key_words(path: str) -> str:
    """A key's words, by its dotted path; the key's own name when it has none."""
    if path in KEY_WORDS:
        return KEY_WORDS[path]
    parts = path.split(".")
    if len(parts) >= 3 and parts[0] == "modalities":
        star = ".".join(["modalities", "*", *parts[2:]])
        if star in KEY_WORDS:
            return KEY_WORDS[star]
    if len(parts) > 1 and parts[-1] in KEY_WORDS:
        return KEY_WORDS[parts[-1]]
    return parts[-1]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


#: :attr:`RecordFile.problem` of a record that is not there.
MISSING: str = "missing"


@dataclasses.dataclass(frozen=True)
class RecordFile:
    """The record as read: its contents, where it is, or why it could not be read.

    ``last_build`` and ``n_records`` are read only for a record that is
    :data:`MISSING`: whether RISE UP built the store (``canonical.last_build``),
    and how many recordings' records the store holds (``canonical.qc_records``,
    a listing), say why it is missing (:func:`missing_words`).
    """

    record: dict | None
    path: paths.StorePath | None
    problem: str | None
    last_build: canonical.LastBuild | None = None
    n_records: int | None = None


def read_qc_record(
    root: paths.StorePath,
    participant_id: str,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> RecordFile:
    """Read one recording's QC record. A missing or unreadable one is said, not raised."""
    root = paths.location(root, filesystem)
    try:
        path = canonical.qc_path(root, participant_id)
    except ValueError as exc:
        return RecordFile(None, None, str(exc))
    if not paths.exists(path, filesystem):
        try:
            last = canonical.last_build(root, filesystem=filesystem)
        except (OSError, ValueError):
            last = None
        try:
            n_records = len(canonical.qc_records(root, filesystem=filesystem))
        except OSError:
            n_records = None
        return RecordFile(None, path, MISSING, last, n_records)
    try:
        record = json.loads(paths.read_text(path, filesystem))
    except (OSError, ValueError) as exc:
        return RecordFile(None, path, f"it could not be read ({type(exc).__name__})")
    if not isinstance(record, dict):
        return RecordFile(None, path, "it does not hold a record")
    return RecordFile(record, path, None)


def missing_words(participant_id: str, where: str, last: canonical.LastBuild | None,
                  n_records: int | None) -> str:
    """What Quality checks says of a recording with no QC record, ``where`` naming its path. **Pure.**

    A record says how one recording's original signal was processed and
    checked (``io/qc_summary``): a build that processes original recordings
    writes one for every recording it processes, and a build that makes the
    tables any other way writes none. What the store holds tells the cases
    apart, never what the dataset is called. **No build record** (or none could
    be read): the tables were brought ready-made, which usually have none. **A
    finished build and no record for any recording** (``n_records`` 0): that
    build wrote none, so nothing is missing and there is nothing to rebuild.
    **Otherwise**, a build record and records for others: this one is missing,
    most likely because a build did not finish, and the words say what the
    record says of the last build and what to do.
    """
    head = f"This dataset has no quality record for {participant_id}{where}."
    if last is None or last.state == canonical.BUILD_UNRECORDED:
        return (f"{head} Records are written when the tables are built from the original recordings; tables "
                "brought ready-made usually have none.")
    if last.state == canonical.BUILD_FINISHED and n_records == 0:
        return (f"{head} RISE UP built these tables and wrote no quality record for any recording, so nothing is "
                "missing: a record says how a recording's original signal was processed and checked, and a build "
                "that does not process original recordings, or is asked not to write records, writes none. The "
                "settings the tables were built with are under **Settings used** on the **Preprocess** tab.")
    built = (" RISE UP built these tables, and a build writes a record for every recording it processes, so "
             "this one is")
    if last.state == canonical.BUILD_RUNNING:
        return (f"{head}{built} missing: the last build has not finished, and a run is writing this dataset now. "
                "Look again when it ends.")
    if last.state == canonical.BUILD_STOPPED:
        return (f"{head}{built} missing: the last build did not finish, so these tables may be from an earlier "
                "build. Rebuild them on the **Preprocess** tab.")
    return (f"{head}{built} missing, which most likely means a build did not finish. Rebuild the tables on the "
            "**Preprocess** tab to write it.")


def night_bounds(record: t.Mapping[str, t.Any] | None) -> dict | None:
    """The night-check bounds a record carries, for the Sleep view; ``None`` if none."""
    if not record:
        return None
    bounds = (record.get("sleep_nights") or {}).get("bounds")
    return dict(bounds) if isinstance(bounds, dict) else None


# --------------------------------------------------------------------------
# The view model
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Row:
    """One recorded fact: words, value, and the record's own verdict if it has one."""

    label: str
    value: str
    verdict: str | None = None


@dataclasses.dataclass(frozen=True)
class Section:
    """A titled group of facts, optionally with a table and a settings block."""

    title: str
    rows: tuple[Row, ...] = ()
    table: pd.DataFrame | None = None
    settings: tuple[Row, ...] = ()
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class QcReport:
    """What the Quality checks view shows."""

    participant_id: str
    headline: tuple[Row, ...]
    sections: tuple[Section, ...]
    record: dict


def _rows(
    prefix: str,
    mapping: t.Mapping[str, t.Any],
    *,
    skip: t.Container[str] = (),
    bounds: t.Mapping[str, t.Any] | None = None,
) -> list[Row]:
    out: list[Row] = []
    for key, value in mapping.items():
        if key in skip or key == "parameters":
            continue
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if key in ("night_qc_flag_counts",):
                # A row per reason, as every group of values: one cell would be cut off.
                if not value:
                    out.append(Row(key_words(path), "none"))
                for code, n in value.items():
                    out.append(Row(f"{key_words(path)}: {sleep_view.flag_words(code, bounds)}",
                                   format_value(path, n)))
                continue
            if all(not isinstance(v, (dict, list)) for v in value.values()):
                # One row per entry, never one long cell the table cuts off.
                if not value:
                    out.append(Row(key_words(path), "none"))
                for k, v in value.items():
                    child = key_words(f"{path}.{k}")
                    # A sensor's code (a per-sensor count) is named as its section is.
                    child = MODALITY_WORDS.get(str(k), child) if child == str(k) else child
                    out.append(Row(f"{key_words(path)}: {child}", format_value(f"{path}.{k}", v)))
                continue
            out.extend(_rows(path, value, bounds=bounds))
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            continue  # tables are built by the caller
        verdict = VERDICTS.get(path, lambda v: None)(value)
        out.append(Row(key_words(path), format_value(path, value), verdict))
    return out


def _several(counts: t.Mapping[str, t.Any], n_flagged: int) -> str:
    """Said when the reasons outnumber the nights flagged, so the rows below do not look wrong."""
    return (", some for more than one reason"
            if sum(int(v) for v in counts.values()) > n_flagged else "")


def _flag_rows(counts: t.Mapping[str, t.Any], bounds: t.Mapping[str, t.Any] | None) -> list[Row]:
    """The headline's nights flagged, a row per reason (a night may carry several)."""
    return [Row(f"Flagged: {sleep_view.flag_words(code, bounds)}", f"{int(n):,}")
            for code, n in counts.items()]


def _flatten(prefix: str, value: t.Any) -> dict[str, t.Any]:
    if isinstance(value, dict):
        out: dict[str, t.Any] = {}
        for k, v in value.items():
            out.update(_flatten(f"{prefix}.{k}" if prefix else str(k), v))
        return out
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        return {prefix: f"{len(value)} entries"}
    return {prefix: value}


def _table(
    entries: t.Sequence[t.Mapping[str, t.Any]], columns: t.Mapping[str, str] | None = None
) -> pd.DataFrame:
    """A list of dicts as one row each, nested keys flattened, values in words.

    With ``columns`` (``path -> words``), only those present are kept, in that
    order; without, every key is kept under its own name.
    """
    rows = []
    for entry in entries:
        flat = _flatten("", entry)
        if columns is None:
            rows.append({k: format_value(k, v) for k, v in flat.items()})
        else:
            rows.append({words: format_value(k, flat[k]) for k, words in columns.items()
                         if k in flat})
    return pd.DataFrame(rows)


def zone_words(record: t.Mapping[str, t.Any]) -> str:
    """The record's time zone in words, the same in the headline and the Recording section.

    No zone with ``single_timezone_assumed`` false means the sessions declared
    different zones (``sensors_extraction``), each localised in its own.
    """
    tz, assumed = record.get("timezone"), record.get("single_timezone_assumed")
    if tz and assumed:
        return f"{tz} (one zone assumed for the whole recording)"
    if tz:
        return str(tz)
    if assumed is False:
        where = " (see Device, per session)" if record.get("adapter_sessions") else ""
        return f"per session, and the sessions differ{where}"
    return "not stated in the record"


def _headline(record: t.Mapping[str, t.Any], rec: recording_view.Recording | None) -> list[Row]:
    out: list[Row] = []
    if rec is not None and len(rec.epochs):
        days = segments.recorded_days_from_epochs(rec.epochs)
        n_days = int(pd.to_datetime(days["date"]).nunique())
        sessions = recording_view.named_sessions(rec)
        span = f"{rec.first_date:%d %b %Y} – {rec.last_date:%d %b %Y}"
        in_sessions = f" in {len(sessions)} sessions" if len(sessions) > 1 else ""
        out.append(Row("Recorded", f"{n_days:,} day{'s' if n_days != 1 else ''}{in_sessions}, {span}"))
    if "timezone" in record:
        out.append(Row("Time zone", zone_words(record)))
    raw = record.get("raw_signal_qc") or {}
    if "wear_fraction_recorded" in raw and raw["wear_fraction_recorded"] is not None:
        out.append(Row("Worn", f"{percent(raw['wear_fraction_recorded'])} of the time recorded"))
    elif "wear_determined_fraction" in record:
        worn, told = record.get("wear_fraction"), record.get("wear_determined_fraction")
        if worn is None:
            text = "the device could not tell at any time"
        else:
            text = (f"{percent(worn)} of the time the device could tell. It could tell for "
                    f"{percent(told)} of the time recorded")
        out.append(Row("Worn", text))
    nights = record.get("sleep_nights")
    if isinstance(nights, dict) and "n_nights" in nights:
        n, fail = int(nights.get("n_nights") or 0), nights.get("n_nights_qc_fail")
        text = f"{n:,} detected"
        counts = nights.get("night_qc_flag_counts") or {}
        if fail is not None:
            text += f" · {int(fail):,} flagged" + _several(counts, int(fail))
        out.append(Row("Nights", text))
        out.extend(_flag_rows(counts, nights.get("bounds")))
    elif "n_nights" in record:
        n = int(record.get("n_nights") or 0)
        passed = record.get("n_nights_qc_pass")
        text = f"{n:,} with a sleep window"
        counts = record.get("night_qc_flag_counts") or {}
        if passed is not None:
            text += f" · {n - int(passed):,} flagged" + _several(counts, n - int(passed))
        out.append(Row("Nights", text))
        out.extend(_flag_rows(counts, night_bounds(record)))
    valid = (record.get("days") or {}).get("n_valid_days", record.get("n_valid_days"))
    if valid is not None:
        out.append(Row("Valid days", f"{int(valid):,}"))
    return out


def qc_report(record: t.Mapping[str, t.Any], rec: recording_view.Recording | None) -> QcReport:
    """Arrange a QC record for reading.

    Parameters
    ----------
    record : mapping
        The parsed JSON.
    rec : Recording or None
        The same participant's recording, for the recorded days; ``None``
        leaves that line out.
    """
    record = dict(record)
    sections: list[Section] = []
    top_scalars = {k: v for k, v in record.items()
                   if k not in ("participant_id",) and k not in SECTION_TITLES
                   and k not in ("raw_signal_qc", "modalities")
                   and (not isinstance(v, (dict, list))
                        or (isinstance(v, dict)
                            and all(not isinstance(x, (dict, list)) for x in v.values())))}
    top_lists = {k: v for k, v in record.items()
                 if isinstance(v, list) and not (v and isinstance(v[0], dict))}
    # Two values the record cannot word on its own: the zone reads the sessions
    # beside it, and a row's ``source`` needs the root's acronym to name a device.
    if "timezone" in top_scalars:
        top_scalars["timezone"] = zone_words(record)
    if isinstance(top_scalars.get("source"), str):
        acronym = rec.acronym if rec is not None else None
        top_scalars["source"] = recording_view.device_words([top_scalars["source"]], acronym)[0]
    sections.append(Section("Recording", tuple(
        _rows("", {**top_scalars, **top_lists}, bounds=night_bounds(record))
    )))

    for key in ("raw_signal_qc", "resampling", "sleep_nights", "days"):
        if isinstance(record.get(key), dict):
            sections.append(Section(SECTION_TITLES[key], tuple(
                _rows(key, record[key], bounds=night_bounds(record))
            )))

    for name, block in (record.get("modalities") or {}).items():
        if not isinstance(block, dict):
            continue
        path = f"modalities.{name}"
        rows = _rows(path, block, skip=("parameters",))
        settings: list[Row] = []
        for sub in ("parameters",):
            if isinstance(block.get(sub), dict):
                settings.extend(Row(SETTING_WORDS.get(k, k), format_value(k, v))
                                for k, v in block[sub].items())
        prv = block.get("prv")
        if isinstance(prv, dict) and isinstance(prv.get("parameters"), dict):
            settings.extend(Row("PRV: " + SETTING_WORDS.get(k, k), format_value(k, v))
                            for k, v in prv["parameters"].items())
        note = EDA_NOTE if name == "eda" and ("valid_fraction" in block
                                               or "analysable_fraction" in block) else None
        sections.append(Section(MODALITY_WORDS.get(name, name), tuple(rows),
                                settings=tuple(settings), note=note))

    if isinstance(record.get("sessions"), list) and record["sessions"]:
        entries = [
            {**entry, "calibration_scale": calibration_scale_words(entry["calibration_applied_fit"])}
            if isinstance(entry, dict) and "calibration_applied_fit" in entry else entry
            for entry in record["sessions"]
        ]
        fitted = any(isinstance(e, dict) and "calibration_scale" in e for e in entries)
        sections.append(Section(SECTION_TITLES["sessions"],
                                table=_table(entries, SESSION_COLUMNS),
                                note=calibration_note() if fitted else None))
    if isinstance(record.get("adapter"), dict):
        sections.append(Section(SECTION_TITLES["adapter"], tuple(_rows("adapter", record["adapter"]))))
    if isinstance(record.get("adapter_sessions"), list) and record["adapter_sessions"]:
        sections.append(Section(SECTION_TITLES["adapter_sessions"],
                                table=_table(record["adapter_sessions"], DEVICE_COLUMNS)))
    known = set(SECTION_TITLES) | {"raw_signal_qc", "modalities"}
    for key, value in record.items():
        if key in known or key in top_scalars or key in top_lists:
            continue
        if isinstance(value, dict):
            sections.append(Section(key, tuple(_rows(key, value))))
        elif isinstance(value, list):
            sections.append(Section(key, table=_table(value)))

    return QcReport(
        participant_id=str(record.get("participant_id", rec.participant_id if rec else "")),
        headline=tuple(_headline(record, rec)),
        sections=tuple(s for s in sections if s.rows or s.table is not None or s.settings),
        record=record,
    )


__all__ = [
    "BAD",
    "CALIBRATION_PAGE",
    "GOOD",
    "KEY_WORDS",
    "MINUS",
    "MISSING",
    "MODALITY_WORDS",
    "QC_SUMMARY_KEYS",
    "QcReport",
    "RecordFile",
    "Row",
    "SECTION_TITLES",
    "SESSION_COLUMNS",
    "DEVICE_COLUMNS",
    "EDA_NOTE",
    "SETTINGS_NOTE",
    "SETTING_WORDS",
    "calibration_note",
    "calibration_scale_words",
    "duration",
    "Section",
    "VALUE_WORDS",
    "VERDICTS",
    "format_value",
    "key_words",
    "missing_words",
    "night_bounds",
    "number_words",
    "percent",
    "qc_report",
    "range_words",
    "read_qc_record",
    "zone_words",
]
