"""Raw-sensor build settings that would fail every participant are refused before any signal is read.

Each of these used to fail only after a participant's whole pipeline had run, so on a cohort a
mistyped setting cost the whole build (``riseup.run._entry.refuse_unbuildable``).
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys

import pytest

from riseup.preprocessing.sensors.accelerometer import sleep_window
from riseup.run import _entry

#: Each raw-sensor build runner, with the arguments it needs to parse at all.
RUNNERS = {
    "axivity": [],
    "e4": [],
    "eplus": ["--min-block-s", "60"],
}


def _parse(runner: str, extra: list[str], *, movement_only: bool = False):
    """Parse a runner's arguments. ``movement_only`` adds ``--sensors accelerometer`` to an E4 or EmbracePlus run, for
    a test about another setting: their default sensors include EDA and BVP, which need NeuroKit2 (the ``e4``
    extra), and without it the runner refuses them before it checks anything else."""
    if movement_only and runner in ("e4", "eplus"):
        extra = ["--sensors", "accelerometer", *extra]
    module = importlib.import_module(f"riseup.run.{runner}")
    return module.get_args(["--data-root", "/tmp/nowhere", *RUNNERS[runner], *extra])


@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_the_defaults_parse(runner):
    if runner in ("e4", "eplus"):
        # Their default sensors include EDA and BVP, which need NeuroKit2 (the e4 extra): without it the
        # runner refuses them up front, as the refusal tests below check.
        pytest.importorskip("neurokit2")
    _parse(runner, [])


@pytest.mark.parametrize(
    ("runner", "extra", "words"),
    [
        *[(r, ["--aggregate-to", "60"], "--aggregate-to: must be longer than --epoch-length-s and a whole multiple "
           "of it, not 60 with --epoch-length-s 60") for r in RUNNERS],
        *[(r, ["--day-window-period", "12"], "--day-window-period: must be 24 hours, not 12") for r in RUNNERS],
        *[(r, ["--day-window-base", "24"], "--day-window-base: must be 0 to 23, not 24") for r in RUNNERS],
        ("e4", ["--sensors", "eda", "bvp"], "--sensors: must include accelerometer, not eda bvp"),
        ("eplus", ["--sensors", "eda"], "--sensors: must include accelerometer, not eda"),
    ],
)
def test_a_setting_that_fails_every_participant_is_refused_as_bad_arguments(runner, extra, words, capsys):
    with pytest.raises(SystemExit) as exit_info:
        _parse(runner, extra, movement_only="--sensors" not in extra)
    assert exit_info.value.code == 2
    assert words in capsys.readouterr().err


@pytest.mark.parametrize("runner", ["e4", "eplus"])
@pytest.mark.parametrize("sensors", [None, ["accelerometer", "eda"], ["accelerometer", "bvp"]])
def test_eda_or_bvp_without_neurokit2_is_refused_as_bad_arguments(runner, sensors, monkeypatch, capsys):
    """EDA and BVP are processed with NeuroKit2, which the ``e4`` extra installs. Without it every participant
    fails once the build has begun (after ``--overwrite`` has cleared the tables a run had written), so the
    command is refused first, naming the install and the movement-only alternative."""
    monkeypatch.setitem(sys.modules, "neurokit2", None)  # as if the extra were not installed
    with pytest.raises(SystemExit) as exit_info:
        _parse(runner, [] if sensors is None else ["--sensors", *sensors])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "NeuroKit2" in err and "riseup[e4]" in err and "--sensors accelerometer" in err


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_movement_alone_and_a_reconciliation_need_no_neurokit2(runner, monkeypatch):
    """A movement-only build never calls NeuroKit2, and a reconciliation reads no signal."""
    monkeypatch.setitem(sys.modules, "neurokit2", None)
    _parse(runner, ["--sensors", "accelerometer"])
    _parse(runner, ["--reconcile-only"])


@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_a_coarser_table_that_coarsens_is_accepted(runner):
    _parse(runner, ["--epoch-length-s", "30", "--aggregate-to", "60"], movement_only=True)
    _parse(runner, ["--aggregate-to", "off"], movement_only=True)


def test_the_sleep_window_rule_is_the_sleep_modules_own():
    sleep_window.check_day_window((12, sleep_window.DAY_WINDOW_PERIOD_H))
    with pytest.raises(ValueError, match="must be 24 hours"):
        sleep_window.check_day_window((12, 12))


#: ``riseup.run.windowing``'s arguments that parse at all; its sweep reads the same day rule.
WINDOWING_ARGS = ["--data-root", "/tmp/nowhere", "--signal-column", "enmo", "--max-gap-days", "1",
                  "--descriptive-gate", "worn", "--hourly-wear-rule", "flag", "--max-signal-value", "none",
                  "--cosinor-transform", "log_mg_plus_1"]


def _parse_hours(runner: str, hours: str):
    if runner == "windowing":
        return importlib.import_module("riseup.run.windowing").get_args(
            [*WINDOWING_ARGS, "--min-valid-hours-per-day", hours])
    return _parse(runner, ["--min-valid-hours-per-day", hours], movement_only=True)


@pytest.mark.parametrize("runner", [*sorted(RUNNERS), "windowing"])
@pytest.mark.parametrize("hours", ["0", "-1"])
def test_a_minimum_of_zero_valid_hours_is_refused_as_bad_arguments(runner, hours, capsys):
    """``daily`` keeps a row with no wear for each day between two sessions, and at 0 hours such a
    day is valid (the sweep counts it towards a window's valid days too). Each command refuses the
    value as it parses, before anything is read: exit 2, naming the option."""
    with pytest.raises(SystemExit) as exit_info:
        _parse_hours(runner, hours)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "--min-valid-hours-per-day" in err and "must be above 0 hours" in err


@pytest.mark.parametrize("runner", [*sorted(RUNNERS), "windowing"])
def test_every_command_parses_the_minimum_of_valid_hours_with_one_shared_function(runner, capsys):
    """One parse function, the day table's rule called rather than restated: a whole number from 1 to 24 is
    taken (``16.0`` as 16), and a fraction is refused, naming the option and the value."""
    (action,) = [a for a in importlib.import_module(f"riseup.run.{runner}").build_parser()._actions
                 if a.dest == "min_valid_hours_per_day"]
    assert action.type is _entry.min_valid_hours_per_day
    assert _parse_hours(runner, "1").min_valid_hours_per_day == 1
    assert _parse_hours(runner, "24").min_valid_hours_per_day == 24
    parsed = _parse_hours(runner, "16.0").min_valid_hours_per_day
    assert parsed == 16 and isinstance(parsed, int)
    with pytest.raises(SystemExit) as exit_info:
        _parse_hours(runner, "16.5")
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "argument --min-valid-hours-per-day: must be a whole number of hours, not 16.5" in err


@pytest.mark.parametrize("runner", [*sorted(RUNNERS), "windowing"])
@pytest.mark.parametrize("hours, says", [("25", "must be at most 24 hours, not 25"),
                                         ("sixteen", "must be a whole number of hours from 1 to 24, not sixteen")])
def test_a_minimum_above_24_valid_hours_or_not_a_number_is_refused_as_bad_arguments(runner, hours, says, capsys):
    """Above 24 hours no day could be valid: refused as the command parses, before anything is read (exit 2)."""
    with pytest.raises(SystemExit) as exit_info:
        _parse_hours(runner, hours)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "--min-valid-hours-per-day" in err and says in err


@pytest.mark.parametrize("share", ["1.5", "-0.1", "nan"])
def test_the_sweep_refuses_a_wear_share_outside_0_to_1_as_bad_arguments(share, capsys):
    """Above 1 no hour could count, so every circadian feature came out empty after a whole sweep. Refused as the
    command parses, in the words of the raw-sensor builds; 0 and 1 are shares."""
    windowing = importlib.import_module("riseup.run.windowing")
    with pytest.raises(SystemExit) as exit_info:
        windowing.get_args([*WINDOWING_ARGS, "--min-wear-fraction-per-hour", share])
    assert exit_info.value.code == 2
    assert f"--min-wear-fraction-per-hour: must be a share from 0 to 1, not {share}" in capsys.readouterr().err
    for allowed in ("0", "1"):
        parsed = windowing.get_args([*WINDOWING_ARGS, "--min-wear-fraction-per-hour", allowed])
        assert parsed.min_wear_fraction_per_hour == float(allowed)


def _refused(runner: str, extra: list[str], capsys, *, movement_only: bool = True) -> str:
    """Parse, expecting exit 2; the error output."""
    with pytest.raises(SystemExit) as exit_info:
        _parse(runner, extra, movement_only=movement_only)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("runner", sorted(RUNNERS))
@pytest.mark.parametrize(
    ("extra", "words"),
    [
        (["--min-wear-fraction-per-hour", "1.5"], "must be a share from 0 to 1"),
        (["--min-wear-fraction-per-hour", "-0.1"], "must be a share from 0 to 1"),
        (["--resample-hz", "0"], "--resample-hz: must be above 0, not 0"),
        (["--resample-hz", "-32"], "--resample-hz: must be above 0, not -32"),
        (["--resample-hz", "nan"], "--resample-hz: must be a finite number, not nan"),
        (["--resample-hz", "abc"], "--resample-hz: must be nominal, off or a rate in Hz, not abc"),
        (["--calibration-min-hours", "-1"], "--calibration-min-hours: must be 0 or more, not -1"),
    ],
)
def test_an_accelerometer_setting_its_step_refuses_is_refused_as_bad_arguments(runner, extra, words, capsys):
    """Each refused by the step's own check, called on the value the command would pass, as the command parses:
    exit 2, naming the option, before anything is read or cleared."""
    err = _refused(runner, extra, capsys)
    assert f"{extra[0]}:" in err and words in err


def _eda_bvp_runners():
    pytest.importorskip("neurokit2")  # the e4 extra: without it --sensors eda or bvp is refused first
    return ["e4", "eplus"]


@pytest.mark.parametrize("runner", ["e4", "eplus"])
@pytest.mark.parametrize(
    ("extra", "words"),
    [
        (["--min-eda-coverage", "1.5"], "must be a share from 0 to 1"),
        (["--min-eda-coverage", "-0.1"], "must be a share from 0 to 1"),
        (["--eda-max-gap-s", "0"], "--eda-max-gap-s: must be positive when given, not 0"),
        (["--eda-max-gap-s", "-1"], "--eda-max-gap-s: must be positive when given, not -1"),
        (["--eda-range-us", "60", "0.05"], "--eda-range-us: must be two finite numbers in µS, the lower below the "
         "upper, not 60 0.05"),
        (["--eda-max-slew", "0"], "--eda-max-slew: must be positive, not 0"),
        (["--eda-dilation-s", "-1"], "--eda-dilation-s: must be a finite number of seconds, 0 or more, not -1"),
        (["--min-eda-segment-s", "-1"], "--min-eda-segment-s: must be a finite number, 0 or more, not -1"),
        (["--scr-amplitude-min-us", "-1"], "--scr-amplitude-min-us: must be a finite number, 0 or more, not -1"),
        (["--eda-temperature-range-c", "40", "30"], "--eda-temperature-range-c: must be two finite numbers in °C, "
         "the lower below the upper, not 40 30"),
    ],
)
def test_a_skin_conductance_setting_its_step_refuses_is_refused_as_bad_arguments(runner, extra, words, capsys):
    _eda_bvp_runners()
    err = _refused(runner, ["--sensors", "accelerometer", "eda", *extra], capsys, movement_only=False)
    assert f"{extra[0]}:" in err and words in err


@pytest.mark.parametrize("runner", ["e4", "eplus"])
@pytest.mark.parametrize(
    ("extra", "words"),
    [
        (["--hr-range-bpm", "200", "30"], "the lower above 0 and below the upper"),
        (["--hr-range-bpm", "0", "200"], "the lower above 0 and below the upper"),
        (["--prv-min-window-quality", "-0.1"], "--prv-min-window-quality: must be a quality from 0 to 1, 0 "
         "switching the check off, not -0.1"),
        (["--prv-min-window-quality", "1.5"], "--prv-min-window-quality: must be a quality from 0 to 1, 0 "
         "switching the check off, not 1.5"),
        (["--prv-window-length-s", "0"], "--prv-window-length-s: must be a positive whole number of seconds, not 0"),
    ],
)
def test_a_pulse_setting_its_step_refuses_is_refused_as_bad_arguments(runner, extra, words, capsys):
    _eda_bvp_runners()
    err = _refused(runner, ["--sensors", "accelerometer", "bvp", *extra], capsys, movement_only=False)
    assert f"{extra[0]}:" in err and words in err


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_the_skin_band_is_checked_whatever_the_sensors(runner, capsys):
    """The commands pass ``--eda-temperature-range-c`` as the band the quality record's wear check compares
    with, so a reversed band is refused even for a build of movement alone."""
    err = _refused(runner, ["--eda-temperature-range-c", "40", "30"], capsys)
    assert "--eda-temperature-range-c: must be two finite numbers in °C, the lower below the upper, not 40 30" in err


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_the_settings_of_a_sensor_not_processed_are_not_refused(runner):
    """A movement-only build passes no skin conductance or pulse settings, so none of them can fail it."""
    _parse(runner, ["--sensors", "accelerometer", "--min-eda-coverage", "2", "--hr-range-bpm", "0", "200",
                    "--prv-min-window-quality", "-1"])


@pytest.mark.parametrize("seconds", ["0.2", "0.25", "0.5", "0.999"])
def test_eplus_refuses_a_gap_tolerance_below_one_interval_at_its_slowest_rate(seconds, capsys):
    """The EmbracePlus records skin conductance at 1 to 4 Hz (the adapter's declaration). At 1 Hz consecutive samples
    lie a second apart, so a shorter tolerance makes every interval a hole, at that rate or a little below it, and a
    participant recorded at 1 Hz would fail: the value is refused as the command is parsed, whatever the rate of the
    sessions in the folder. The margin a gap is allowed is for a clock running slow, so a nominal rate holds the
    tolerance to the plain interval: 0.999 s is refused, though with the margin it would reach a second."""
    _eda_bvp_runners()
    err = _refused("eplus", ["--sensors", "accelerometer", "eda", "--eda-max-gap-s", seconds], capsys,
                   movement_only=False)
    assert f"--eda-max-gap-s: must be at least one sampling interval, 1/fs = 1 s at 1 Hz, not " \
           f"{seconds}: a shorter tolerance makes every interval between two samples a hole, at that rate or a little " \
           "below it; this device records skin conductance at 1, 2, 3 or 4 Hz, and a session recorded at 1 Hz would " \
           "fail" in err


@pytest.mark.parametrize("runner, seconds", [("e4", "0.25"), ("e4", "0.5"), ("eplus", "1"), ("eplus", "1.5")])
def test_a_gap_tolerance_every_rate_the_device_records_can_use_is_accepted(runner, seconds):
    """A quarter of a second is one interval at 4 Hz, the E4's one rate; a second is one at 1 Hz, the EmbracePlus's
    slowest."""
    _eda_bvp_runners()
    args = _parse(runner, ["--sensors", "accelerometer", "eda", "--eda-max-gap-s", seconds])
    assert args.eda_max_gap_s == float(seconds)


def test_e4_refuses_a_gap_tolerance_below_one_interval_at_the_rate_the_device_records(capsys):
    """The E4 records skin conductance at 4 Hz on every device (the adapter's declaration), so a tolerance below a
    quarter of a second is refused as the command is parsed, as on the EmbracePlus, not once per participant."""
    _eda_bvp_runners()
    eda_only = ["--sensors", "accelerometer", "eda"]
    err = _refused("e4", [*eda_only, "--eda-max-gap-s", "0.2"], capsys, movement_only=False)
    assert "--eda-max-gap-s: must be at least one sampling interval, 1/fs = 0.25 s at 4 Hz, not " \
           "0.2: a shorter tolerance makes every interval between two samples a hole, at that rate or a little below " \
           "it; this device records skin conductance at 4 Hz" in err
    # Movement alone passes no skin conductance setting, so none is refused.
    assert _parse("e4", ["--sensors", "accelerometer", "--eda-max-gap-s", "0.2"]).eda_max_gap_s == 0.2


@pytest.mark.parametrize("seconds", ["0", "1", "2.25"])
def test_e4_refuses_a_shortest_stretch_too_short_to_filter_at_the_rate_it_records(seconds, capsys):
    """The E4 records skin conductance at 4 Hz, where a stretch of 2.25 s holds 9 samples and NeuroKit2's high-pass
    filter needs 10: no session could use it, so it is refused as the command is parsed."""
    _eda_bvp_runners()
    err = _refused("e4", ["--sensors", "accelerometer", "eda", "--min-eda-segment-s", seconds], capsys,
                   movement_only=False)
    assert f"--min-eda-segment-s: must be above 2.25 s at 4 Hz, not {seconds}: every stretch analysed must hold at " \
           "least 10 samples, the fewest NeuroKit2's high-pass filter can process; this device records skin " \
           "conductance at 4 Hz" in err


@pytest.mark.parametrize("seconds", ["0", "2.25", "2.5", "9"])
def test_eplus_refuses_a_shortest_stretch_too_short_to_filter_at_its_slowest_rate(seconds, capsys):
    """The EmbracePlus records skin conductance at 1 to 4 Hz (the adapter's declaration). At 1 Hz a stretch of 9 s
    holds 9 samples, one fewer than NeuroKit2's high-pass filter needs: a participant recorded at 1 Hz would fail, so
    the value is refused as the command is parsed, whatever the rate of the sessions in the folder."""
    _eda_bvp_runners()
    err = _refused("eplus", ["--sensors", "accelerometer", "eda", "--min-eda-segment-s", seconds], capsys,
                   movement_only=False)
    assert f"--min-eda-segment-s: must be above 9 s at 1 Hz, not {seconds}: every stretch analysed must hold at " \
           "least 10 samples, the fewest NeuroKit2's high-pass filter can process; this device records skin " \
           "conductance at 1, 2, 3 or 4 Hz, and a session recorded at 1 Hz would fail" in err


@pytest.mark.parametrize("runner, seconds", [("e4", "2.5"), ("eplus", "9.5"), ("eplus", "10")])
def test_a_shortest_stretch_every_rate_the_device_records_can_use_is_accepted(runner, seconds):
    """2.5 s holds 10 samples at 4 Hz, the E4's one rate; 9.5 s holds 10 at 1 Hz, the EmbracePlus's slowest."""
    _eda_bvp_runners()
    args = _parse(runner, ["--sensors", "accelerometer", "eda", "--min-eda-segment-s", seconds])
    assert args.min_eda_segment_s == float(seconds)


def test_the_shortest_stretch_accepted_at_one_hz_is_one_neurokit2_processes():
    """The rule is NeuroKit2's own: at 1 Hz its high-pass filter stops on a stretch of 9 samples and processes one
    of 10, so the shortest value the EmbracePlus command accepts gives a stretch that runs."""
    nk = pytest.importorskip("neurokit2")
    import numpy as np

    with pytest.raises(ValueError, match="padlen"):
        nk.eda_phasic(np.linspace(2.0, 2.1, 9), sampling_rate=1, method="highpass")
    assert len(nk.eda_phasic(np.linspace(2.0, 2.1, 10), sampling_rate=1, method="highpass")) == 10


def test_the_e4_rate_the_command_reads_is_the_one_its_files_are_written_at():
    """One declaration of the E4's rates: the command reads it, and the format's writer writes each file at it."""
    from riseup.preprocessing.datasets.e4 import adapt as e4_adapt, synthetic as e4_synthetic
    from riseup.run import e4

    assert e4_synthetic.RATES_HZ is e4_adapt.RATES_HZ
    assert e4._EDA_RATES_HZ == (e4_adapt.RATES_HZ["EDA"],) == (4.0,)


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_a_window_quality_of_0_switches_the_rule_off(runner):
    _eda_bvp_runners()
    args = _parse(runner, ["--prv-min-window-quality", "0"])
    assert _entry.bvp_settings(args)["prv_kwargs"]["min_window_quality"] is None
    args = _parse(runner, ["--prv-min-window-quality", "0.5"])
    assert _entry.bvp_settings(args)["prv_kwargs"]["min_window_quality"] == 0.5


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_each_skin_conductance_option_is_the_commands_and_its_steps(runner):
    """One table of the options and the settings they give, read by both commands and by the check."""
    from riseup.preprocessing.sensors import eda

    parser = importlib.import_module(f"riseup.run.{runner}").build_parser()
    options = {s for a in parser._actions for s in a.option_strings}
    assert set(_entry.EDA_OPTIONS) <= options
    accepted = set(inspect.signature(eda.check_settings).parameters)
    assert set(_entry.EDA_OPTIONS.values()) <= accepted


@pytest.mark.parametrize("runner", sorted(RUNNERS))
@pytest.mark.parametrize(("given", "parsed"), [("nominal", "nominal"), ("off", None), ("32", 32.0), ("12.5", 12.5)])
def test_the_resample_rate_is_read_by_one_shared_function(runner, given, parsed):
    assert _parse(runner, ["--resample-hz", given], movement_only=True).resample_hz == parsed


# --- K1: a parse-time refusal in the option's words ------------------------------------------------------------------


@pytest.mark.parametrize("runner", ["e4", "eplus"])
@pytest.mark.parametrize("hours", ["-1", "-0.5"])
def test_a_negative_minimum_session_length_is_refused_as_bad_arguments(runner, hours, capsys):
    """No session is shorter than a negative length, so it would keep every session, as 0 does, while reading as a
    gate: refused as the command parses (exit 2), in the option's words. 0 keeps every session."""
    err = _refused(runner, ["--min-session-hours", hours], capsys)
    assert f"--min-session-hours: must be 0 or more, not {hours}" in err
    assert _parse(runner, ["--min-session-hours", "0"], movement_only=True).min_session_hours == 0


#: Every parse-time refusal of the device commands with a value: (runner, the option and its value).
_REFUSALS = [
    *[(r, ["--aggregate-to", "60"]) for r in RUNNERS],
    *[(r, ["--day-window-base", "24"]) for r in RUNNERS],
    *[(r, ["--day-window-period", "12"]) for r in RUNNERS],
    *[(r, ["--min-wear-fraction-per-hour", "1.5"]) for r in RUNNERS],
    *[(r, ["--resample-hz", "0"]) for r in RUNNERS],
    *[(r, ["--resample-hz", "abc"]) for r in RUNNERS],
    *[(r, ["--calibration-min-hours", "-1"]) for r in RUNNERS],
    *[(r, ["--min-valid-hours-per-day", "0"]) for r in RUNNERS],
    *[(r, ["--min-valid-hours-per-day", "x"]) for r in RUNNERS],
    *[(r, ["--workers", "0"]) for r in RUNNERS],
    *[(r, ["--eda-temperature-range-c", "40", "30"]) for r in ("e4", "eplus")],
    *[(r, ["--min-session-hours", "-1"]) for r in ("e4", "eplus")],
    ("eplus", ["--limit", "0"]),
]

_EDA_REFUSALS = [["--eda-range-us", "60", "0.05"], ["--eda-max-slew", "0"], ["--eda-max-gap-s", "0.2"],
                 ["--eda-dilation-s", "-1"], ["--min-eda-segment-s", "1"], ["--scr-amplitude-min-us", "-1"],
                 ["--min-eda-coverage", "1.5"]]
_BVP_REFUSALS = [["--hr-range-bpm", "200", "30"], ["--prv-window-length-s", "0"], ["--prv-min-window-quality", "1.5"]]


def _says_it_in_the_options_words(err: str, option: str) -> None:
    (line,) = [line for line in err.splitlines() if ": error: " in line]
    said = line.split(": error: ", 1)[1]
    assert said.startswith((f"{option}: ", f"argument {option}: ")), said
    assert " got " not in said and "None" not in said, said
    assert not re.search(r"\b[a-z]+_[a-z_]+ must\b", said), said  # no Python parameter named
    assert not re.search(r"'[^' ]*'", said), said  # no quoted value


@pytest.mark.parametrize(("runner", "extra"), _REFUSALS)
def test_every_parse_time_refusal_names_the_option_and_no_python(runner, extra, capsys):
    """K1: ``--option: <what is wrong>``, the value as typed, with no Python parameter name and no Python syntax."""
    err = _refused(runner, extra, capsys, movement_only=True)
    _says_it_in_the_options_words(err, extra[0])


@pytest.mark.parametrize("runner", ["e4", "eplus"])
@pytest.mark.parametrize("extra", [*_EDA_REFUSALS, *_BVP_REFUSALS])
def test_every_skin_conductance_and_pulse_refusal_names_the_option_and_no_python(runner, extra, capsys):
    _eda_bvp_runners()
    sensor = "eda" if extra in _EDA_REFUSALS else "bvp"
    err = _refused(runner, ["--sensors", "accelerometer", sensor, *extra], capsys, movement_only=False)
    _says_it_in_the_options_words(err, extra[0])


def test_a_check_s_message_is_reworded_for_the_option_and_kept_for_python():
    """``option_refusal`` drops the parameter's name and shows the value as typed; the check's own message, which a
    Python caller reads, is unchanged. A message that does not start with the name is kept whole after the option."""
    error = ValueError("min_hours must be 0 or more, got -1.0")
    assert _entry.option_refusal("--calibration-min-hours", error, name="min_hours", value=-1.0) == (
        "--calibration-min-hours: must be 0 or more, not -1")
    pair = ValueError("eda_range_us must be two finite numbers, got (60.0, 0.05)")
    assert _entry.option_refusal("--eda-range-us", pair, name="eda_range_us", value=(60.0, 0.05)) == (
        "--eda-range-us: must be two finite numbers, not 60 0.05")
    other = ValueError("something else is wrong, got 3.5")
    assert _entry.option_refusal("--x", other, name="x_s", value=3.5) == "--x: something else is wrong, not 3.5"
    assert _entry.option_refusal(None, error, name="min_hours", value=-1.0) == "must be 0 or more, not -1"
    assert _entry.typed(1e-7) == "1e-07" and _entry.typed(0.1 + 0.2) == repr(0.1 + 0.2) and _entry.typed(16) == "16"
