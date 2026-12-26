"""One participant's quality record, ``wearables/qc/<participant_id>_qc_summary.json``, in words.

What is said of a participant's recordings as a whole has no row to live on, so
it ships beside the tables as one JSON per participant (``io/qc_summary.py``). **Its content is deliberately not a
contract**: the raw-sensor runners write :data:`qc_summary.QC_SUMMARY_KEYS`
plus cohort extras, and the AoU runner writes a different, vendor-shaped
record. So this view is keyed on the package's *own* key names (the way
:data:`recording.CHANNEL_LABELS` is keyed on its own columns), never on a
cohort's; a key it has no words for is shown under its own name, and the
whole file is always one expander away.

**It passes no verdict the pipeline did not make.** A saturation fraction is a
number, not a traffic light we invented. Only values that already *are*
verdicts carry one: no calibration fit applied (``calibrated`` false), one
attempted and rejected (``calibration_rejected``), an applied fit that missed
its target with its error at or above 0.01 g (``calibration_target_met``
false, read from the sessions: :func:`short_of_target_marked`), nights that failed the
night checks, deployments refused, and **a session over the clipped limit**:
the pipeline's own rule on its recorded share (``axis_checks.clipped_sessions``,
``axis_checks.exceeds_clipped_limit``), asked when the record is read. An
applied fit is a fact, not evidence of a good one -- a fit is applied for its
error and for gains near 1, which is not proof -- so "Calibrated: yes" carries
no tick, and each session's applied fit is shown as its scale on each axis,
beside the fit's error before and after. A fit applied short of its target
(the last fit, applied because it did not raise the error:
``calibration.APPLY_FIT_ABOVE_TARGET``) is said as such, with how it fell
short (:func:`target_met_words`). The counts of clipped, stuck and flat
stretches (``axis_checks.axis_report``) are numbers too, and carry no verdict.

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

from riseup.preprocessing import timebase
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.io.qc_summary import QC_SUMMARY_KEYS
from riseup.preprocessing.sensors.accelerometer import axis_checks
from riseup.preprocessing.sensors.accelerometer import calibration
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

#: The sessions a run set aside, each with the cause (``raw_signal_qc.sessions_set_aside``).
SET_ASIDE_TITLE: str = "Sessions set aside"
SET_ASIDE_COLUMNS: dict[str, str] = {"session_id": "Session", "reason": "Why"}

#: The length in seconds of the windows the calibration and the axis checks
#: judge, for the words below.
_STILL_S: int = calibration.STILL_WINDOW_S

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
    "n_sessions_calibrated_above_target": "Sessions calibrated by a last fit that missed its target",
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
    "raw_signal_qc.temperature_range_c": "Range of the sensor-fault check",
    "raw_signal_qc.frac_temperature_out_of_range": "Readings outside the sensor-fault range",
    "raw_signal_qc.has_temperature": "Has a temperature sensor",
    "raw_signal_qc.temp_avg_range_c": "Temperatures averaged into each epoch",
    "raw_signal_qc.n_sessions_without_temperature": "Sessions with no temperature",
    "raw_signal_qc.sessions_set_aside": "Sessions set aside",
    "raw_signal_qc.read_errors": "Corrupt blocks left out of the recording",
    "raw_signal_qc.temperature_conversion": "Temperature conversion from the device's reading",
    "raw_signal_qc.wear_fraction": "Worn, of the whole span (gaps count as not worn)",
    "raw_signal_qc.wear_fraction_recorded": "Worn, of the time recorded",
    "raw_signal_qc.calibrated": "Calibrated",
    "raw_signal_qc.calibration_target_met": "Calibration fit met its target (error below 0.01 g and lower than before)",
    "raw_signal_qc.calibration_rejected": "Calibration fit rejected, signal left as recorded",
    "raw_signal_qc.calibration_temperature_term": "Calibration corrected for the sensor's temperature",
    "raw_signal_qc.calibration_gravity_band_g": "Size of a still reading for the calibration to use it",
    "raw_signal_qc.calibration_max_gain_difference": "Furthest from 1 a calibration fit's scale may be",
    "raw_signal_qc.calibration_apply_fit_above_target": "Apply a last calibration fit that missed its target",
    "raw_signal_qc.frac_windows_clipping": f"{axis_checks.GGIR_CLIPPING_WINDOW_S // 60}-minute stretches with readings near the range limit (GGIR's rule)",
    "raw_signal_qc.frac_windows_axis_stuck": f"{_STILL_S}-second stretches with an axis stuck beyond {axis_checks.UKB_STUCK_MEAN_G:g} g (UK Biobank's rule)",
    "raw_signal_qc.frac_windows_axis_flat_while_moving": f"{_STILL_S}-second stretches with one axis flat while another moves",
    "raw_signal_qc.n_still_windows": f"Still {_STILL_S}-second stretches",
    "raw_signal_qc.n_still_windows_below_gravity_band": f"Still {_STILL_S}-second stretches reading far below 1 g",
    "raw_signal_qc.n_still_windows_above_gravity_band": f"Still {_STILL_S}-second stretches reading far above 1 g",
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
    "resampling.n_unmatched": "Grid points minus samples out",
    "resampling.achieved_hz_in": "Rate the device actually achieved",
    "resampling.drop_unmatched": "A grid point with no sample nearby is",
    # nights and days
    "sleep_nights.n_nights": "Nights with a sleep window",
    "sleep_nights.n_nights_qc_fail": "Nights that failed the night checks",
    "sleep_nights.night_qc_flag_counts": "Nights flagged",
    "sleep_nights.bounds.min_tso_duration_min": "Shortest sleep window accepted",
    "sleep_nights.bounds.max_tso_duration_min": "Longest sleep window accepted",
    "sleep_nights.bounds.min_night_coverage_fraction": "Least share of the window worn",
    "sleep_nights.bounds.min_night_valid_hours": "Fewest valid hours accepted in the night's day",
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
    "modalities.*.sessions_skipped": "Sessions skipped, and why",
    "modalities.*.every_session_skipped": "Missing in every session",
    "modalities.*.n_breaks": "Breaks in the recording",
    "modalities.*.break_seconds": "Time inside breaks",
    "modalities.*.valid_fraction": "Usable signal",
    "modalities.*.analysable_fraction": "Analysable signal",
    "modalities.*.n_scr": "Skin conductance responses",
    "modalities.*.n_samples_unfiltered": "Samples quality-checked without the spike filter first",
    "modalities.*.rule_3_skipped_reason": "Why skin temperature was not used to check the signal",
    "modalities.*.n_sessions_rule_3": "Sessions checked against skin temperature",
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
    # A tolerance given is applied with the margin a clock running slow is allowed; the default takes none.
    "max_gap_s": f"Largest gap inside a stretch (a value set is applied with "
                 f"{timebase.GAP_TOLERANCE_MARGIN * 100:g} % to spare)",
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
    "calibration_rejected_reason": {
        calibration.REJECTED_SPHERE: "the device did not lie still in enough positions",
        calibration.REJECTED_ERROR: "it would have moved the still readings further from 1 g",
        calibration.REJECTED_GAIN: "it would have changed an axis's scale by more than "
                                   f"{calibration.MAX_GAIN_DIFFERENCE:g}",
    },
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
_UNIT_KEYS: dict[str, str] = {"sleep_efficiency_bounds": "%", "hours_used": "h",
                              "min_night_valid_hours": "h"}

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

#: What the note adds for a record that counts the sessions the temperature rule ran in; an older record's share is
#: over every session, so the sentence would be untrue of it.
EDA_TEMPERATURE_NOTE: str = (
    " The share for skin temperature is over the sessions that have a temperature to check."
)

#: The columns of the per-session tables, by their path inside one entry.
#: The rest of each entry is in the full record, one expander away.
SESSION_COLUMNS: dict[str, str] = {
    "session_id": "Session",
    "n_samples": "Samples",
    "fs": "Sampling rate",
    "resampling.achieved_hz_in": "Rate the device achieved",
    "resampling.n_unmatched": "Grid points minus samples out",
    "clipped": "Samples at the range limit",
    "qc.calibrated": "Calibrated",
    "qc.calibration_target_met": "Calibration fit met its target",
    "calibration_scale": "Calibration scale (x, y, z)",
    "qc.calibration_rejected": "Calibration fit rejected",
    "calibration_rejected_reason": "Why a calibration fit was rejected",
    "calibration_fit_report.hours_used": "Hours the calibration fit read",
    "calibration_fit_report.n_still_windows": f"Still {_STILL_S}-second stretches the fit used",
    "calibration_fit_report.n_still_windows_outside_band_in_fit": "Still stretches the fit left out, too far from 1 g",
    "calibration_fit_report.error_before_g": "Calibration error before",
    "calibration_fit_report.error_after_g": "Calibration error after",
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

#: Where the calibration scale is explained: the accelerometer page's section
#: on calibration, which says which still readings a fit is given and when a fit
#: is applied.
CALIBRATION_PAGE: str = "user-guide/sensors/accelerometer.md#calibration"


def calibration_scale_words(fit: t.Mapping[str, t.Any] | None) -> str:
    """An applied calibration fit as the factor on each axis: ``"1.01, 0.995, 1"``.

    ``None`` (``calibration_applied_fit`` when no fit was applied) is said so.
    Three significant figures, so a degenerate scale of 0.004 is not rounded
    to nothing.
    """
    if not fit or not fit.get("scale"):
        return "no fit applied"
    return ", ".join(f"{float(v):.3g}" for v in fit["scale"])


#: The words of a rejection for raising the error under a build that rejected every last fit short of its target
#: (``calibration_apply_fit_above_target`` false, or not recorded: built before the setting existed), where
#: ``"error"`` meant the fit did not meet the target.
ERROR_SHORT_OF_TARGET: str = "it did not bring the still readings close enough to 1 g"

#: The target a calibration fit meets, in words: :data:`calibration.TARGET_ERROR_G`, and lower than before.
_TARGET: str = f"below {calibration.TARGET_ERROR_G:g} g and below where it started"


def _error_after(report: t.Any) -> float | None:
    """A fit report's error after the fit, or ``None`` where the report or the value is missing."""
    value = report.get("error_after_g") if isinstance(report, t.Mapping) else None
    return None if value is None else float(value)


def short_of_target_marked(report: t.Mapping[str, t.Any] | None) -> bool:
    """Whether a fit applied short of its target is marked: where its error after stayed at or above 0.01 g, or
    its report does not say.

    A fit applied short of the target with its error after below 0.01 g is one whose two errors were equal (a
    lower error below 0.01 g would have met the target): the sensor read close to 1 g before the fit as after
    it, which is a well-calibrated sensor and no cause for a mark.
    """
    after = _error_after(report)
    return after is None or after >= calibration.TARGET_ERROR_G


def target_met_words(
    met: bool | None,
    reports: t.Sequence[t.Mapping[str, t.Any] | None] = (),
    *,
    n_sessions: int | None = None,
) -> str:
    """Whether the applied calibration fit met its target (``calibration_target_met``), in words.

    ``False`` is a fit applied short of the target: the last one the calibration made, applied because it did
    not raise the error. ``reports`` are those fits' ``calibration_fit_report``: where every one gives its error
    after, an error that stayed at or above 0.01 g is said so, and one below it is a fit that did not lower the
    error (its two errors were equal). Without a report, or with errors of both kinds, the words say only that
    the fit did not meet the target. ``n_sessions`` above 1 says in how many of the participant's sessions.
    """
    if met is None:
        return "no fit applied"
    if met:
        return "yes"
    errors = [_error_after(r) for r in reports]
    if errors and all(e is not None and e < calibration.TARGET_ERROR_G for e in errors):
        why = "it did not lower the error"
    elif errors and all(e is not None and e >= calibration.TARGET_ERROR_G for e in errors):
        why = f"its error stayed at or above {calibration.TARGET_ERROR_G:g} g"
    else:
        why = "it did not meet the target"
    where = f"in {len(reports)} of {n_sessions} sessions, " if n_sessions and n_sessions > 1 and reports else ""
    return f"no: {where}the fit was applied though {why}"


def calibration_note(*, with_error: bool = False, above_target: bool = True) -> str:
    """Under the sessions table: what the scale is (and, ``with_error``, the error and the target), and where
    reading them is explained. ``above_target`` is the record's ``calibration_apply_fit_above_target``: whether
    a last fit short of the target was applied."""
    more = docs.markdown_link(CALIBRATION_PAGE, "the accelerometer page, on calibration")
    bound = f"changes no axis's scale by more than {calibration.MAX_GAIN_DIFFERENCE:g}"
    if above_target:
        end = (f" A fit meets its target when it brings the error {_TARGET}; the first that does and {bound} is "
               "applied. When none does, the last fit, on the whole session, is applied if it did not raise the "
               f"error and {bound}, and is marked as not meeting its target.")
    else:
        end = f" A fit is applied when it brings the error {_TARGET}, and {bound}."
    error = (" Calibration error is how far the still readings are from 1 g on average, before and after "
             "the fit." + end if with_error else "")
    return ("Calibration scale is the factor the applied calibration fit multiplied each axis's "
            "reading by; 1 leaves the axis as recorded." + error
            + (f" How to read it: {more}." if more else ""))


#: Where the clipped limit and its source are given: the Axivity page's section on which recordings are processed.
CLIPPED_PAGE: str = "user-guide/devices/axivity.md#which-recordings-are-processed"

#: The clipped limit, as the page writes it: ``"1 %"``.
_CLIPPED_LIMIT: str = f"{axis_checks.CLIPPED_SHARE_LIMIT * 100:g} %"


#: A clipped share that was not counted at the device's own rails (``axis_checks.clipped_share``).
NOT_CHECKED: str = "not checked"

#: Every column of a session's fit report where the session was too short for a fit.
NO_FIT: str = "no fit attempted"


def clipped_words(session: axis_checks.ClippedSession) -> str:
    """One session's clipped share, saying when it is over the limit: ``"3.1 %, over the 1 % limit"``."""
    if session.over is None:
        return NOT_CHECKED
    return percent(session.share) + (f", over the {_CLIPPED_LIMIT} limit" if session.over else "")


def _clipped_headline(sessions: t.Sequence[axis_checks.ClippedSession]) -> list[Row]:
    """The headline's mark for sessions over the clipped limit; nothing when none is."""
    over = [s for s in sessions if s.over]
    if not over:
        return []
    if len(sessions) == 1:
        value = clipped_words(over[0])
    else:
        named = ", ".join(f"{s.session_id}: {percent(s.share)}" for s in over)
        value = f"over {_CLIPPED_LIMIT} in {len(over)} of {len(sessions)} sessions ({named})"
    return [Row("Movement samples at the sensor's range limit", value, BAD)]


def clipped_note() -> str:
    """Under the movement sensor's facts when a session is over the clipped limit: what it means and what to do."""
    more = docs.markdown_link(CLIPPED_PAGE, "the Axivity page, on which recordings are processed")
    return (f"More than {_CLIPPED_LIMIT} of samples at the end of the sensor's range is often the sign of a faulty "
            "axis. Nothing was removed. To leave one out, take it out of the recordings the device's command builds "
            "from and build the tables again (the command's page says how)." + (f" More: {more}." if more else ""))


#: The settings sub-dictionaries: recorded here and nowhere else.
SETTINGS_NOTE = "Settings used (these are not stored with the values)"

#: Keys whose value is itself a verdict: ``key -> value -> GOOD/BAD``.
VERDICTS: dict[str, t.Callable[[t.Any], str | None]] = {
    # False: no fit was applied (too little data, or a last fit rejected, which
    # calibration_rejected marks). True is a fact, not a good fit: no tick.
    "raw_signal_qc.calibrated": lambda v: BAD if v is False else None,
    # False: the fit applied missed its target (the last fit, which did not raise the error). qc_report words
    # and marks this row from the sessions instead (_participant_target_words), which also spares a fit whose
    # errors were equal and below 0.01 g.
    "raw_signal_qc.calibration_target_met": lambda v: BAD if v is False else None,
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
    if value == NO_FIT:
        return NO_FIT  # already in words, and no measure: no unit after it
    if last == "calibration_rejected_reason" and value is None:
        return "none rejected"
    if last == "calibration_target_met" and (value is None or isinstance(value, bool)):
        return target_met_words(value)
    if last == "frac_accel_axis_saturated" and value is None:
        return NOT_CHECKED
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
    """Read one participant's quality record. A missing or unreadable one is said, not raised."""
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
    """What Quality checks says of a recording with no quality record, ``where`` naming its path. **Pure.**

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
    return out + _clipped_headline(axis_checks.clipped_sessions(record))


def _participant_target_words(record: t.Mapping[str, t.Any]) -> tuple[str, str | None]:
    """The participant's ``calibration_target_met`` in words, and its mark, from its sessions.

    The participant's value is ``None`` whenever one session had no fit applied, so it cannot say that another
    session's fit missed the target: the sessions can. Any session applied short of the target is said, with
    how many, and marked unless every such fit had its error after below 0.01 g (:func:`short_of_target_marked`).
    Without session entries, ``n_sessions_calibrated_above_target`` counts them. ``None`` is "no fit applied"
    only where no session had one.
    """
    met = (record.get("raw_signal_qc") or {}).get("calibration_target_met")
    sessions = [s for s in record.get("sessions") or () if isinstance(s, dict) and isinstance(s.get("qc"), dict)]
    short = [s.get("calibration_fit_report") for s in sessions if s["qc"].get("calibration_target_met") is False]
    if short:
        marked = any(short_of_target_marked(r) for r in short)
        return target_met_words(False, short, n_sessions=len(sessions)), BAD if marked else None
    n_short, n_sessions = record.get("n_sessions_calibrated_above_target"), record.get("n_sessions")
    if not sessions and (met is False or (isinstance(n_short, int) and n_short > 0)):
        k = n_short if isinstance(n_short, int) and n_short > 0 else None
        where = (f"in {k} of {n_sessions} sessions, " if k is not None and isinstance(n_sessions, int)
                 and n_sessions > 1 else "")
        return f"no: {where}the fit was applied though it did not meet the target", BAD
    if met is None and any(s["qc"].get("calibrated") for s in sessions):
        return "not every session had a fit applied", None
    return target_met_words(met if isinstance(met, bool) else None), None


def qc_report(record: t.Mapping[str, t.Any], rec: recording_view.Recording | None) -> QcReport:
    """Arrange a quality record for reading.

    Parameters
    ----------
    record : mapping
        The parsed JSON.
    rec : Recording or None
        The same participant's recording, for the recorded days; ``None``
        leaves that line out.
    """
    record = dict(record)
    clipped = axis_checks.clipped_sessions(record)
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
            block = record[key]
            if key == "raw_signal_qc" and "frac_accel_axis_saturated" in block:
                block = {**block, "frac_accel_axis_saturated": axis_checks.clipped_share(block)}
            rows = _rows(key, block, bounds=night_bounds(record))
            if key == "raw_signal_qc" and "calibration_target_met" in block:
                # Said and marked from the sessions, which the participant's one value rolls up and loses.
                label = key_words("raw_signal_qc.calibration_target_met")
                said, verdict = _participant_target_words(record)
                rows = [dataclasses.replace(r, value=said, verdict=verdict) if r.label == label else r
                        for r in rows]
            sections.append(Section(
                SECTION_TITLES[key], tuple(rows),
                note=clipped_note() if key == "raw_signal_qc" and any(s.over for s in clipped) else None,
            ))
            set_aside = block.get("sessions_set_aside") if key == "raw_signal_qc" else None
            if isinstance(set_aside, list) and set_aside and isinstance(set_aside[0], dict):
                # A list of records, which the rows above leave out: a table of its own.
                sections.append(Section(SET_ASIDE_TITLE, table=_table(set_aside, SET_ASIDE_COLUMNS)))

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
        if note and "n_sessions_rule_3" in block:
            note += EDA_TEMPERATURE_NOTE
        sections.append(Section(MODALITY_WORDS.get(name, name), tuple(rows),
                                settings=tuple(settings), note=note))

    if isinstance(record.get("sessions"), list) and record["sessions"]:
        entries = []
        for entry, session in zip(record["sessions"], clipped, strict=True):
            said = {}
            if isinstance(entry, dict):
                qc = entry.get("qc") if isinstance(entry.get("qc"), dict) else {}
                if "calibration_applied_fit" in entry:
                    said["calibration_scale"] = calibration_scale_words(entry["calibration_applied_fit"])
                if "frac_accel_axis_saturated" in qc:
                    said["clipped"] = clipped_words(session)
                fit_report = entry.get("calibration_fit_report")
                if "calibration_target_met" in qc:
                    said["qc"] = {**qc, "calibration_target_met": target_met_words(
                        qc["calibration_target_met"], [fit_report])}
                if (entry.get("calibration_rejected_reason") == calibration.REJECTED_ERROR
                        and qc.get("calibration_apply_fit_above_target") is not True):
                    said["calibration_rejected_reason"] = ERROR_SHORT_OF_TARGET
                if isinstance(fit_report, dict) and fit_report.get("hours_used") is None:
                    said["calibration_fit_report"] = dict.fromkeys(fit_report, NO_FIT)
                    said["calibration_rejected_reason"] = NO_FIT
            entries.append({**entry, **said} if said else entry)
        fitted = any(isinstance(e, dict) and "calibration_scale" in e for e in entries)
        with_error = any(isinstance(e, dict) and isinstance(e.get("calibration_fit_report"), dict)
                         for e in entries)
        above_target = any(isinstance(e, dict) and isinstance(e.get("qc"), dict)
                           and e["qc"].get("calibration_apply_fit_above_target") is True for e in entries)
        sections.append(Section(SECTION_TITLES["sessions"],
                                table=_table(entries, SESSION_COLUMNS),
                                note=calibration_note(with_error=with_error, above_target=above_target)
                                if fitted else None))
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
    "EDA_TEMPERATURE_NOTE",
    "SETTINGS_NOTE",
    "SETTING_WORDS",
    "CLIPPED_PAGE",
    "ERROR_SHORT_OF_TARGET",
    "short_of_target_marked",
    "calibration_note",
    "calibration_scale_words",
    "target_met_words",
    "clipped_note",
    "clipped_words",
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
