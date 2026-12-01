"""Raw-sensor build settings that would fail every participant are refused before any signal is read.

Each of these used to fail only after a participant's whole pipeline had run, so on a cohort a
mistyped setting cost the whole build (``riseup.run._entry.refuse_unbuildable``).
"""

from __future__ import annotations

import importlib
import sys

import pytest

from riseup.preprocessing.sensors.accelerometer import sleep_window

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
        *[(r, ["--aggregate-to", "60"], "aggregation must coarsen") for r in RUNNERS],
        *[(r, ["--day-window-period", "12"], "must be 24 hours") for r in RUNNERS],
        *[(r, ["--day-window-base", "24"], "0 to 23") for r in RUNNERS],
        ("e4", ["--sensors", "eda", "bvp"], "must include 'accelerometer'"),
        ("eplus", ["--sensors", "eda"], "must include 'accelerometer'"),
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
