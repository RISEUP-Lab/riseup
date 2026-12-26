"""The Preprocess tab, rendered through ``AppTest`` on fixture roots only.

The launch test starts the real All of Us runner on a tiny synthetic cache
(seconds), with run records kept in a temporary ``RISEUP_HOME``.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import socket
import sys
import time

import pytest
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import jobs
from riseup.dashboard import state
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import run_marker
from riseup.run import status as run_status
from riseup.viz.views import effort as effort_view
from tests._requires import needs_aou, require_aou

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))
KEY = "riseup.preprocess"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))


def _run(root: pathlib.Path | None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = "Preprocess"
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    assert not app.exception, app.exception
    return app


def _texts(app) -> str:
    parts = [m.value for m in app.markdown] + [e.value for e in app.info] + \
        [e.value for e in app.warning] + [e.value for e in app.success] + \
        [e.value for e in app.error] + [c.value for c in app.caption]
    return "\n".join(str(p) for p in parts)


def _button(app, label):
    return next(b for b in app.button if b.label == label)


def _aou_root(tmp_path):
    require_aou()
    from tests.preprocessing.datasets.aou.conftest import build_local_root

    return build_local_root(tmp_path / "aou", n_persons=4, n_days=3, persons_per_shard=2)


def test_without_a_dataset_it_points_to_the_dataset_tab():
    app = _run(None)
    assert any("Dataset" in i.value for i in app.info)


def test_a_folder_with_only_tables_is_offered_a_check_and_passes_it(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk"))
    assert "nothing to build" in _texts(app)
    _button(app, "Check my tables").click().run()
    assert not app.exception
    assert any("meet the standard" in s.value for s in app.success)


def test_a_stopped_build_on_a_folder_read_as_the_users_own_tables_names_its_command_not_a_step_below(tmp_path):
    """The Check my tables page offers no Resume and no Rebuild, so the summary of a stopped build says to run its
    command again, and its warning is said once."""
    from riseup.viz.views import preprocess as pp

    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="python -m riseup.run.axivity --data-root x --overwrite", overwrite=True)
    app = _run(root)
    assert "nothing to build" in _texts(app)
    assert any(b.label == "Check my tables" for b in app.button)
    [said] = [w.value for w in app.warning if "did not finish" in w.value]
    assert said.endswith(pp.OWN_TABLES_REBUILD_STEP) and "below" not in said, said


@needs_aou
def test_all_of_us_is_suggested_and_build_waits_for_the_wear_rule(tmp_path):
    root = _aou_root(tmp_path)
    app = _run(root)
    assert "matches the **All of Us** layout" in _texts(app)
    assert _button(app, "Build tables").disabled
    assert "needs your decision" in _texts(app)
    command = next(c.value for c in app.code if "riseup.run.aou" in c.value)
    assert "--wear-rule" not in command  # nothing chosen, nothing composed


@needs_aou
def test_building_from_the_page_launches_the_runner_and_reports_the_result(tmp_path):
    root = _aou_root(tmp_path)
    app = _run(root)
    wear = next(b for b in app.selectbox if b.key.startswith(f"{KEY}.aou.wear_rule."))
    wear.select("hr_coverage").run()
    assert not _button(app, "Build tables").disabled
    command = next(c.value for c in app.code if "riseup.run.aou" in c.value)
    assert "--wear-rule hr_coverage" in command and "--local" in command
    _button(app, "Build tables").click().run()

    [record] = jobs.runs_for(str(root))
    jobs.wait(record, timeout=120)  # until its process is gone: the outcome is written on the way out
    assert jobs.outcome(record)["exit_code"] == 0, jobs.tail(record)
    assert canonical.canonical_table_state(root, "daily") == canonical.STATE_COMPLETE
    # The page asks the dataset's process scan whether a run is writing (``preprocess._is_live``), which can still
    # list the runner for a moment after it has exited; until then the page rightly says a run is writing.
    deadline = time.monotonic() + 30
    while run_status.running_on(str(root)).busy and time.monotonic() < deadline:
        time.sleep(0.25)
    assert not run_status.running_on(str(root)).busy, run_status.running_on(str(root)).runs

    app = _run(root)
    assert any("The tables are ready" in s.value for s in app.success)
    assert _button(app, "Rebuild…").disabled  # behind the checkbox
    assert "Previous runs" in " ".join(e.label for e in app.expander)


def test_a_live_run_leaves_only_monitoring(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    (root / run_marker.MARKER).write_text(json.dumps({
        "host": socket.gethostname(), "pid": os.getpid(),
        "command": "python -m riseup.run.axivity --data-root x", "started_utc": "2026-09-19T10:00:00Z"}), encoding="utf-8", newline="\n")
    app = _run(root)
    assert any(s.value == "A run is writing this dataset" for s in app.subheader)
    assert "Started outside RISE UP" in _texts(app)
    labels = {b.label for b in app.button}
    assert not labels & {"Build tables", "Resume", "Rebuild…", "Check my tables", "Stop"}


@needs_aou
def test_an_unfinished_build_started_elsewhere_is_not_resumed_with_guessed_settings(tmp_path):
    root = _aou_root(tmp_path)
    import riseup.run.aou as aou

    aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage", "--no-qc",
              "--batch-size", "2"])
    shard = sorted(canonical.canonical_shard_dir(root, "daily").glob("shard_*"))[0]
    (canonical.canonical_shard_dir(root, "daily") / canonical.COMPLETE_MARKER).unlink()
    shard.unlink()
    app = _run(root)
    assert "started outside RISE UP" in _texts(app)
    assert not any(b.label == "Resume" for b in app.button)


def _wait(record, seconds=120):
    deadline = time.time() + seconds
    while jobs.state(record) == jobs.RUNNING and time.time() < deadline:
        time.sleep(0.5)
    return jobs.outcome(record)


def test_tables_without_coverage_get_a_button_that_derives_it(tmp_path):
    """A finished store lacking its coverage table: the step comes first, launches
    riseup.run.coverage on the button, and is gone once the table is complete."""
    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    app = _run(root)
    assert any(s.value == "Add which days hold data" for s in app.subheader)
    command = next(c.value for c in app.code if "riseup.run.coverage" in c.value)
    assert command == canonical.derive_coverage_command(root)
    _button(app, "Add which days hold data").click().run()
    assert not app.exception

    [record] = jobs.runs_for(str(root))
    assert record.runner == "coverage"
    assert _wait(record)["exit_code"] == 0, jobs.tail(record)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_COMPLETE

    app = _run(root)
    assert any("now say which days hold data" in s.value for s in app.success)
    assert not any(b.label == "Add which days hold data" for b in app.button)


def test_a_coverage_read_over_the_budget_is_not_launched_from_the_page(tmp_path, monkeypatch):
    from riseup.preprocessing.io import budget

    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    app = _run(root)
    assert any("Run it deliberately from a terminal" in w.value for w in app.warning)
    assert any("--force-full-read" in c.value for c in app.code if "riseup.run.coverage" in c.value)
    assert not any(b.label == "Add which days hold data" for b in app.button)


def test_a_store_part_way_through_a_rebuild_is_not_offered_coverage(tmp_path):
    root = fx.write_root(tmp_path / "nk", stale=True)
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink(missing_ok=True)
    app = _run(root)
    assert not any(s.value == "Add which days hold data" for s in app.subheader)


def test_an_e4_root_in_the_generic_layout_is_suggested_the_e4_pathway(tmp_path):
    # The generic layout: sourcedata/sub-XX/ses-YY/wearable/ with lowercase
    # CSVs.
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    app = _run(e4fx.write_release_root(tmp_path / "release", hours=0.05))
    assert "matches the **Empatica E4** layout" in _texts(app)
    assert app.selectbox(key=f"{KEY}.pathway.{tmp_path / 'release'}").value == "e4"
    assert not _button(app, "Build tables").disabled
    command = next(c.value for c in app.code if "riseup.run.e4" in c.value)
    assert str(tmp_path / "release") in command


def _e4_app(tmp_path):
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_release_root(tmp_path / "release", hours=0.05)
    return root, _run(root)


def _e4_command(app) -> str:
    return next(c.value for c in app.code if "riseup.run.e4" in c.value)


def _sessions_demo(root: pathlib.Path, *, n_people: int = 1) -> pathlib.Path:
    """The sessions demo (``riseup.run.demo --kind sessions``), its first ``n_people`` only, as its builder makes it."""
    import dataclasses

    from riseup.demo import sessions
    from riseup.demo import write

    full = sessions.build(0, n_participants=4)
    kept = sorted(full.participants["participant_id"])[:n_people]

    def recordings():
        # Made one person at a time, so stopping here makes no one else's.
        for path, data in full.sourcedata():
            if path.split("/")[1] not in kept:
                return
            yield path, data

    people = full.participants[full.participants["participant_id"].isin(kept)].reset_index(drop=True)
    write.write_root(root, dataclasses.replace(full, participants=people, sourcedata=recordings,
                                               summary=dict(full.summary)), command="pytest")
    return root


def test_the_sessions_demo_without_a_short_name_is_built_once_its_source_label_is_given(tmp_path):
    """A device folder whose description gives no Acronym passes step ① with a warning, and step ② asks for the
    rows' source under "Needs your decision"; the build waits for it, and the command carries it."""
    from riseup.viz.views import preprocess as pp

    root = _sessions_demo(tmp_path / "riseup-demo-sessions")
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    del description["Acronym"]
    path.write_text(json.dumps(description), encoding="utf-8", newline="\n")

    app = _run(root)
    texts = _texts(app)
    assert "matches the **Empatica E4** layout" in texts
    assert pp.NO_SHORT_NAME_WORDS in texts
    assert not [e for e in app.error if "can't build tables" in e.value]
    assert any(s.value == "② Settings" for s in app.subheader)
    assert pp.SOURCE_ASKED_WORDS in texts
    source = app.text_input(key=f"{KEY}.e4.source.{root}")
    assert source.label == pp.SETTINGS_GUIDE["source"].label
    assert _button(app, "Build tables").disabled
    assert "--source" not in _e4_command(app)

    source.set_value("demo_E4").run()
    assert not app.exception, app.exception
    assert not _button(app, "Build tables").disabled
    assert "--source demo_E4" in _e4_command(app)


def test_every_advanced_setting_is_a_control_and_a_change_reaches_the_command(tmp_path):
    root, app = _e4_app(tmp_path)
    assert "--eda-max-slew" not in _e4_command(app)  # a default is left to the runner
    assert "Changed from the defaults" not in _texts(app)
    app.number_input(key=f"{KEY}.e4.eda_max_slew.{root}").set_value(12.0).run()
    assert not app.exception
    assert "--eda-max-slew 12" in _e4_command(app)
    assert "**Changed from the defaults:** Fastest plausible change (µS per second)" in _texts(app)
    _button(app, "Restore defaults").click().run()
    assert "--eda-max-slew" not in _e4_command(app)


def _effort_buttons(app) -> dict:
    return {b.label: b for b in app.button if b.key and b.key.startswith(f"{KEY}.effort.e4.")}


def test_the_effort_level_starts_at_medium_and_reaches_the_command(tmp_path, monkeypatch):
    """No number of cores to type: an effort level, Low, Medium or High, which the command carries as --workers."""
    import riseup.dashboard.machine as machine

    monkeypatch.setattr(machine, "capacity", lambda: (8, 64 * 2**30, 128 * 2**30))
    root, app = _e4_app(tmp_path)
    assert not app.exception
    buttons = _effort_buttons(app)
    assert list(buttons) == list(effort_view.EFFORT_LEVELS)
    assert buttons[effort_view.MEDIUM].proto.type == "primary"
    assert not any(n.key and n.key.endswith(f".workers.{root}") for n in app.number_input)  # never a box
    assert "--workers 2" in _e4_command(app)
    buttons[effort_view.LOW].click().run()
    assert "--workers 1" in _e4_command(app)
    assert effort_view.EFFORT_WORDS[effort_view.LOW] in _texts(app)
    _effort_buttons(app)[effort_view.HIGH].click().run()
    assert "--workers 4" in _e4_command(app)


def test_the_page_looks_at_the_recordings_and_the_free_memory_and_the_build_fits_to_it(tmp_path, monkeypatch):
    """A quick look at the recordings and the free memory, with a button to look again; every level offered,
    since the build starts each participant only when it fits; a warning where even the largest does not."""
    import riseup.dashboard.machine as machine
    from riseup.viz.views import build_estimate as be

    gib = 2**30
    heavy = be.MemoryRates(base_bytes=2 * gib, per_unit_all=0.0, per_unit_largest_visit=0.0, measured="a test")
    monkeypatch.setitem(be.MEMORY_RATES, "e4", {be.MEMORY_MOVEMENT: heavy, be.MEMORY_EVERY: heavy})
    free = {"bytes": 3 * gib}
    monkeypatch.setattr(machine, "capacity", lambda: (8, free["bytes"], 16 * gib))
    root, app = _e4_app(tmp_path)
    assert not app.exception
    texts = _texts(app)
    assert "The largest needs about 2.1 GB of memory" in texts
    assert "**Free memory now:** 3.2 GB of 17.2 GB." in texts and "Close the programs" in texts
    assert not any(b.disabled for b in _effort_buttons(app).values())
    assert "--workers 2" in _e4_command(app)
    assert "starts each one only when it fits in the free memory" in texts

    free["bytes"] = 1 * gib  # less than the largest alone
    _button(app, "Check free memory again").click().run()
    assert "The largest participant needs about 2.1 GB of memory, more than the 1.1 GB free now" in _texts(app)


#: Settings the commands parse and then refuse (the runner's ``get_args``), each with the option its refusal names.
REFUSED_AFTER_PARSING = [
    ("e4", ["--eda-max-slew", "0"], "--eda-max-slew"),
    ("e4", ["--eda-max-gap-s", "0"], "--eda-max-gap-s"),
    ("e4", ["--hr-range-bpm", "0", "200"], "--hr-range-bpm"),
    ("e4", ["--hr-range-bpm", "200", "30"], "--hr-range-bpm"),
    ("e4", ["--eda-range-us", "100", "0.05"], "--eda-range-us"),
    ("e4", ["--eda-temperature-range-c", "40", "25"], "--eda-temperature-range-c"),
    ("e4", ["--resample-hz", "0"], "--resample-hz"),
    ("eplus", ["--min-block-s", "60", "--eda-max-gap-s", "0.2"], "--eda-max-gap-s"),
    ("axivity", ["--resample-hz", "0"], "--resample-hz"),
]


@pytest.mark.parametrize("runner, options, option", REFUSED_AFTER_PARSING)
def test_the_page_checks_a_command_as_the_runner_does_after_parsing(tmp_path, runner, options, option):
    """The command check is the runner's own ``get_args``, so a setting it refuses after parsing is refused on the
    page too, in the message of its ``error:`` line alone."""
    from riseup.dashboard import pane

    argv = ["--data-root", str(tmp_path), *options]
    problem = pane.invalid(runner, argv)
    assert problem is not None and problem.startswith(option), problem
    assert "usage:" not in problem and "error:" not in problem
    assert not list(tmp_path.iterdir())  # the check reads nothing and writes nothing


def test_the_page_accepts_what_the_runner_accepts(tmp_path):
    from riseup.dashboard import pane

    assert pane.invalid("e4", ["--data-root", str(tmp_path)]) is None
    assert pane.invalid("eplus", ["--data-root", str(tmp_path), "--min-block-s", "60", "--eda-max-gap-s", "1.5"]) is None
    # The EmbracePlus records skin conductance at 1 Hz too, so a tolerance a 4 Hz session could use is refused.
    assert pane.invalid("eplus", ["--data-root", str(tmp_path), "--min-block-s", "60",
                                  "--eda-max-gap-s", "0.25"]).startswith("--eda-max-gap-s")
    assert pane.invalid("e4", ["--data-root", str(tmp_path), "--no-such-option"]).startswith("unrecognized arguments")


RAW_SENSOR_RUNNERS = {"e4": [], "eplus": ["--min-block-s", "60"], "axivity": []}

#: Settings whose lowest working value is one sampling interval of the device's skin conductance, or the filter's
#: padding at that rate: a command refuses below it where its adapter declares the rates. One closed pair of bounds
#: per setting, shared by every device, cannot say it, so the control's lowest value is the sign rule alone, and the
#: command's refusal, said under the command, names the option.
DEVICE_FLOORS = frozenset({"eda_max_gap_s", "min_eda_segment_s"})


@pytest.mark.parametrize("runner", sorted(RAW_SENSOR_RUNNERS))
def test_every_bound_a_control_enforces_is_one_the_command_accepts(tmp_path, runner):
    """A control's lowest and highest values are settings the command runs with, every signal processed, so a
    control never invites a value the command refuses whatever the recording; but for a device's own floor
    (:data:`DEVICE_FLOORS`), which the command's refusal names."""
    import importlib

    from riseup.dashboard import pane
    from riseup.viz.views import preprocess as pp

    module = importlib.import_module(f"riseup.run.{runner}")
    settings = [s for s in pp.settings_for(runner, module.build_parser()) if s.bounds is not None]
    assert settings
    base = ["--data-root", str(tmp_path), *RAW_SENSOR_RUNNERS[runner]]
    for setting in settings:
        for end in setting.bounds:
            if end is None:
                continue
            value = pp.compose_argv(runner, tmp_path, [setting], {setting.dest: setting.kind(end) if setting.kind
                                                                 else end})[2:]
            words = value or [setting.flag, str(end)]
            problem = pane.invalid(runner, [*base, *words])
            if setting.dest in DEVICE_FLOORS and end == setting.bounds[0] and problem is not None:
                assert problem.startswith(setting.flag), problem
                continue
            assert problem is None, (setting.dest, words, problem)


def test_a_reversed_pair_is_refused_under_the_command_and_the_build_waits(tmp_path):
    from riseup.dashboard.tabs import preprocess as tab

    root, app = _e4_app(tmp_path)
    app.number_input(key=f"{KEY}.e4.hr_range_bpm.{root}.high").set_value(20.0).run()
    assert not app.exception, app.exception
    assert "--hr-range-bpm 30 20" in _e4_command(app)
    [said] = [e.value for e in app.error if "would refuse this command" in e.value]
    assert said.startswith("RISE UP would refuse this command: --hr-range-bpm")
    assert _button(app, "Build tables").disabled
    assert tab.REFUSED_NEXT_STEP in _texts(app)


def test_a_build_that_held_nobody_is_built_again_from_the_form_with_overwrite(tmp_path, monkeypatch):
    """After a run that left every participant out, the form's settings are drawn and its command starts over:
    resuming would leave everyone out again."""
    from riseup.dashboard.tabs import preprocess as tab

    monkeypatch.setattr(tab, "_built_nobody", lambda _root, _summary: True)
    root, app = _e4_app(tmp_path)
    assert not app.exception, app.exception
    assert "② Settings" in [h.value for h in app.subheader]
    assert not _button(app, "Build again").disabled
    assert "--overwrite" in _e4_command(app)
    assert not [b for b in app.button if b.label == "Resume"]


def test_movement_is_always_processed_and_a_pair_is_two_numbers(tmp_path):
    root, app = _e4_app(tmp_path)
    movement = app.checkbox(key=f"{KEY}.e4.sensors.{root}.accelerometer")
    assert movement.value and movement.disabled
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.eda").uncheck()
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").uncheck().run()
    assert "--sensors accelerometer --" in _e4_command(app)
    assert "Electrodermal activity (EDA) – skin conductance is not processed" in _texts(app)
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").check().run()
    app.number_input(key=f"{KEY}.e4.hr_range_bpm.{root}.high").set_value(190.0).run()
    assert "--hr-range-bpm 30 190" in _e4_command(app)


def test_the_settings_chosen_survive_another_tab_the_features_sub_tab_and_a_run(tmp_path, monkeypatch):
    """🛑 After a visit to Explore, to Preprocess ▸ Features, or a build that ran meanwhile, the form keeps the
    reader's choices, never RISE UP's defaults (all three signals ticked), so Replace + Rebuild never builds signals
    the reader had unticked."""
    root, app = _e4_app(tmp_path)
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.eda").uncheck()
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").uncheck().run()
    app.number_input(key=f"{KEY}.e4.min_valid_hours_per_day.{root}").set_value(10).run()
    app.number_input(key=f"{KEY}.e4.calibration_min_hours.{root}").set_value(12.0).run()
    app.multiselect(key=f"{KEY}.e4.participants.{root}").set_value(["sub-002"]).run()
    chosen = _e4_command(app)
    assert "--sensors accelerometer --" in chosen and "--min-valid-hours-per-day 10" in chosen
    assert "--calibration-min-hours 12" in chosen and "--participants sub-002" in chosen

    def kept(app):
        assert not app.exception, app.exception
        assert _e4_command(app) == chosen
        assert not app.checkbox(key=f"{KEY}.e4.sensors.{root}.eda").value
        assert not app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").value
        assert app.number_input(key=f"{KEY}.e4.min_valid_hours_per_day.{root}").value == 10

    app.session_state["riseup.tab"] = "Explore"
    app.run()
    app.session_state["riseup.tab"] = "Preprocess"
    app.run()
    kept(app)

    app.session_state["riseup.preprocess.view"] = "Features"
    app.run()
    app.session_state["riseup.preprocess.view"] = "Canonical tables"
    app.run()
    kept(app)

    # A run writes the dataset: only its progress is drawn, and the form is not.
    folder = jobs.runs_dir() / "20261120T100000-abc123"
    folder.mkdir(parents=True)
    (folder / jobs.RECORD_NAME).write_text(json.dumps({
        "run_id": folder.name, "runner": "e4", "root": str(root), "argv": ["--data-root", str(root)],
        "command": f"python -m riseup.run.e4 --data-root {root}", "pid": 999_999,
        "started_utc": "2026-11-20T10:00:00+00:00", "done_at_start": 0, "folder": str(folder)}),
        encoding="utf-8", newline="\n")
    running = jobs.state
    monkeypatch.setattr(jobs, "state", lambda _record: jobs.RUNNING)
    monkeypatch.setattr(jobs, "tail", lambda _record, n=30: [])
    app.run()
    assert not app.exception, app.exception
    assert any(s.value == "A run is writing this dataset" for s in app.subheader)
    assert not [c for c in app.code if "riseup.run.e4" in c.value and "--sensors" in c.value]
    monkeypatch.setattr(jobs, "state", running)
    app.run()
    kept(app)

    _button(app, "Restore defaults").click().run()
    assert "--calibration-min-hours" not in _e4_command(app)


def test_the_coarser_table_is_offered_in_words_and_only_when_it_coarsens(tmp_path):
    root, app = _e4_app(tmp_path)
    coarser = app.selectbox(key=f"{KEY}.e4.aggregate_to.{root}")
    assert "1 minute" not in coarser.options and "1 hour" in coarser.options  # the epoch is 60 s
    app.selectbox(key=f"{KEY}.e4.epoch_length_s.{root}").set_value(30).run()
    assert "1 minute" in app.selectbox(key=f"{KEY}.e4.aggregate_to.{root}").options


def test_an_automatic_setting_is_left_to_the_runner_until_a_value_is_given(tmp_path):
    root, app = _e4_app(tmp_path)
    app.checkbox(key=f"{KEY}.e4.eda_max_gap_s.{root}.auto").uncheck().run()
    app.number_input(key=f"{KEY}.e4.eda_max_gap_s.{root}").set_value(2.0).run()
    assert "--eda-max-gap-s 2" in _e4_command(app)
    app.multiselect(key=f"{KEY}.e4.participants.{root}").set_value(["sub-001", "sub-002"]).run()
    assert "--participants sub-001 sub-002" in _e4_command(app)


def test_participants_are_picked_from_the_file_or_pasted_and_checked_against_it(tmp_path):
    root, app = _e4_app(tmp_path)
    key = f"{KEY}.e4.participants.{root}"
    assert list(app.multiselect(key=key).options) == ["sub-001", "sub-002"]
    app.text_area(key=f"{key}.paste").input("sub-002\nsub-009").run()
    app.button(key=f"{key}.add").click().run()
    assert app.multiselect(key=key).value == ["sub-002"]
    assert "--participants sub-002" in _e4_command(app)
    assert "Not in your participants file, so not added: sub-009." in _texts(app)
    assert "1 of 2 participants chosen. The tables built will hold this participant only." in _texts(app)


def test_a_built_store_says_the_settings_it_was_built_with(tmp_path):
    from riseup.run import _entry, e4

    pytest.importorskip("neurokit2")  # an E4 build's default sensors include EDA and BVP, which need it

    root = fx.write_root(tmp_path / "r")
    build = canonical.start_build(root, command="python -m riseup.run.e4", overwrite=True,
                                  settings=_entry.build_settings("e4", e4.get_args(["--data-root", str(root)])))
    canonical.finish_build(root, build)
    app = _run(root)
    [built] = [m.value for m in app.markdown if m.value.startswith("**Built**")]
    assert built.endswith(" UTC") and "build" not in built and "sha256" not in built
    [used] = [e for e in app.expander if e.label == "Settings used"]
    inside = "\n".join(m.value for m in used.markdown)
    assert f"**Build** `{build[:12]}`" in inside
    assert "**Settings fingerprint** `sha256:" in inside
    assert "**Resumed**" not in inside  # a build never resumed says nothing of resumes
    assert any("Calibration's first stretch of recording (hours)" in str(t.value) for t in app.table)


def test_a_resumed_build_says_how_many_times_under_settings_used_and_names_another_commit(tmp_path):
    """One line after the commit that started the build (``preprocess.resumed_words``), from the record's resumes."""
    import warnings

    from riseup.preprocessing.build_settings import BuildSettings

    started, other = "1a2b3c4" + "0" * 33, "c0ffee1" + "1" * 33
    root = fx.write_root(tmp_path / "r")

    def start(commit, *, overwrite=False):
        settings = BuildSettings(runner="e4", settings={"epoch_length_s": 60}, commit=commit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", canonical.ResumedOnAnotherCommit)
            return canonical.start_build(root, command="python -m riseup.run.e4", overwrite=overwrite,
                                         settings=settings)

    build = start(started, overwrite=True)
    start(started)
    start(other)
    canonical.finish_build(root, build)
    app = _run(root)
    [used] = [e for e in app.expander if e.label == "Settings used"]
    inside = [m.value for m in used.markdown]
    # Never when each resume ran: neither a resume's time nor its date, read from the record this run wrote, in the
    # line the page shows.
    [shown] = [line for line in inside if line.startswith("**Resumed**")]
    entries = canonical.read_build_record(root)[canonical.RESUMED]
    assert len(entries) == 2
    for entry in entries:
        assert entry["utc"] not in shown and entry["utc"][:10] not in shown
    assert shown == "**Resumed** twice; once by another version of the code (`c0ffee1`)."
    assert inside.index(f"**Code** commit `{started}`") < inside.index(shown)


def test_a_resumed_build_that_recorded_no_settings_still_says_it_was_resumed(tmp_path):
    """The line follows what the record holds instead of the settings (``pp.SETTINGS_NOT_RECORDED``): a build begun
    without settings and resumed has resume entries all the same, here with no commit known anywhere."""
    from riseup.viz.views import preprocess as pp

    root = fx.write_root(tmp_path / "r")
    build = canonical.start_build(root, command="python -m riseup.run.e4", overwrite=True)
    assert canonical.start_build(root, command="python -m riseup.run.e4", overwrite=False) == build
    canonical.finish_build(root, build)
    app = _run(root)
    [used] = [e for e in app.expander if e.label == "Settings used"]
    inside = [m.value for m in used.markdown]
    assert inside.index(pp.SETTINGS_NOT_RECORDED) < inside.index("**Resumed** once.")


def test_feature_sets_are_named_in_the_dataset_tab_s_words_and_nothing_running_is_said_plainly(tmp_path):
    from riseup.viz.views import features as features_view

    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "rec"))
    app = _run(root)
    [sets] = [m.value for m in app.markdown if m.value.startswith("**Feature sets**")]
    for choice in features_view.feature_sets(root):
        assert f"- {features_view.set_line(choice)}" in sets
    assert fx.FEATURE_SLUG not in sets
    assert "1-day windows, starting 1 day apart · at 1-hour resolution" in sets
    assert any(m.value == "**No build running**" for m in app.markdown)
    assert not any(m.value.startswith("**Running**") for m in app.markdown)


def test_a_store_built_before_settings_were_recorded_says_so(tmp_path):
    root = fx.write_root(tmp_path / "r")
    canonical.finish_build(root, canonical.start_build(root, command="python -m riseup.run.e4", overwrite=True))
    app = _run(root)
    assert "before RISE UP recorded every setting" in _texts(app)


def test_a_build_that_did_not_finish_is_never_called_built(tmp_path):
    """🛑 A build record that says the build did not finish, over tables from an earlier build, never shows every
    table ticked and "Built <time> (build ..., settings ...)"."""
    from riseup.viz.views import preprocess as pp

    root = fx.write_root(tmp_path / "r", n_participants=3)
    fx.make_participants(fx.participant_ids(4)).to_parquet(root / "participants.parquet", index=False)
    canonical.start_build(root, command="python -m riseup.run.axivity --data-root x --overwrite", overwrite=True)
    app = _run(root)
    texts = _texts(app)
    tables = next(m.value for m in app.markdown if m.value.startswith("**Tables**"))
    assert "**Built**" not in texts and "✅" not in tables
    assert "perhaps from an earlier build" in texts
    [said] = [w.value for w in app.warning if "did not finish" in w.value]
    # A folder of tables alone is read as the user's own, whose page offers no rebuild: it names the command.
    assert "may be from an earlier build" in said and said.endswith(pp.OWN_TABLES_REBUILD_STEP)
    assert "1 is not in them: NK-04." in said
    assert not any(e.label == "Settings used" for e in app.expander)


def test_a_build_stopped_before_its_first_batch_is_resumed_with_the_participants_it_was_started_for(tmp_path):
    """🛑 After a stop, the form is never back to everyone with "Build tables" launching them all, the build that
    runs out of memory on a small laptop. A stopped build is resumed with its own recorded command."""
    import shlex

    from riseup.viz.views import preprocess as pp

    root, app = _e4_app(tmp_path)
    assert "--participants" not in _e4_command(app)  # the form starts at everyone
    argv = ["--data-root", str(root), "--participants", "sub-002", "--overwrite"]
    canonical.start_build(root, command="python -m riseup.run.e4 " + shlex.join(argv), overwrite=True)
    app = _run(root)
    assert pp.BUILD_RESUME_STEP in _texts(app)
    assert not any(b.label == "Build tables" for b in app.button)
    command = _e4_command(app)
    assert "--participants sub-002" in command and "--overwrite" not in command

    launched = []
    import riseup.dashboard.jobs as jobs_module

    original = jobs_module.launch
    jobs_module.launch = lambda runner, argv, **kw: launched.append((runner, list(argv)))
    try:
        _button(app, "Resume").click().run()
    finally:
        jobs_module.launch = original
    # Its own settings, and the effort the page asks for now: the count changes only the speed.
    (runner, resumed), = launched
    assert runner == "e4" and resumed[:-2] == ["--data-root", str(root), "--participants", "sub-002"]
    assert resumed[-2] == "--workers"


def test_the_running_line_reads_the_same_live_state_as_the_page_below_it(tmp_path, monkeypatch):
    """🛑 Never "No build running" above "A run is writing this dataset", while a run the app has just started holds
    no marker yet."""
    root = fx.write_root(tmp_path / "nk")
    folder = jobs.runs_dir() / "20261118T170400-abc123"
    folder.mkdir(parents=True)
    (folder / jobs.RECORD_NAME).write_text(json.dumps({
        "run_id": folder.name, "runner": "axivity", "root": str(root), "argv": ["--data-root", str(root)],
        "command": f"python -m riseup.run.axivity --data-root {root}", "pid": 999_999,
        "started_utc": "2026-11-18T17:04:00+00:00", "done_at_start": 0, "folder": str(folder)}),
        encoding="utf-8", newline="\n")
    monkeypatch.setattr(jobs, "state", lambda _record: jobs.RUNNING)
    monkeypatch.setattr(jobs, "tail", lambda _record, n=30: [])
    app = _run(root)
    assert any(s.value == "A run is writing this dataset" for s in app.subheader)
    running = [m.value for m in app.markdown if m.value.startswith("**Running**")]
    assert running == ["**Running** 1 run writing this dataset (see below)"]


def test_a_model_run_reading_the_dataset_is_said_to_read_it_not_to_write_it(tmp_path):
    """A registered model run blocks a build as a writer does, and the page says what it does: reading."""
    from riseup.preprocessing.io import run_marker

    root = fx.write_root(tmp_path / "nk")
    with run_marker.reading(root, command=f"python -m riseup.run.experiment --data-root {root} --experiment e.json",
                            reads=run_marker.parts(tables=True)):
        app = _run(root)
        assert any(s.value == "A model run is reading this dataset" for s in app.subheader)
        running = [m.value for m in app.markdown if m.value.startswith("**Running**")]
        assert running == ["**Running** 1 model run reading this dataset (see below)"]
        with run_marker.hold(root, command="python -m riseup.run.windowing", writes=run_marker.parts(features=["x"])):
            app = _run(root)
            assert any(s.value == "Runs are writing and reading this dataset" for s in app.subheader)
            running = [m.value for m in app.markdown if m.value.startswith("**Running**")]
            assert running == ["**Running** 1 run writing this dataset and 1 model run reading it (see below)"]

def test_a_run_that_ends_unwatched_leaves_no_tab_reading_the_dataset_as_it_was(tmp_path):
    """Explore read the dataset while a build ran; once the build has ended, Explore reads what it wrote."""
    root = fx.write_root(tmp_path / "r", with_store=False)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = "Explore"
    app.session_state[state.ROOT_KEY] = str(root)
    app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    assert any("no canonical tables yet" in i.value for i in app.info)  # cached: no store

    # The build writes the store and its outcome while no page watches it.
    fx.write_root(root, with_store=True)
    folder = jobs.runs_dir() / "20261024T100000-abc123"
    folder.mkdir(parents=True)
    (folder / jobs.RECORD_NAME).write_text(json.dumps({
        "run_id": folder.name, "runner": "axivity", "root": str(root), "argv": ["--data-root", str(root)],
        "command": f"python -m riseup.run.axivity --data-root {root}", "pid": 999_999,
        "started_utc": "2026-10-24T10:00:00+00:00", "done_at_start": 0, "folder": str(folder)}), encoding="utf-8", newline="\n")
    (folder / jobs.OUTCOME_NAME).write_text(json.dumps({"exit_code": 0}), encoding="utf-8", newline="\n")

    app.session_state["riseup.tab"] = "Preprocess"
    app.run()
    assert not app.exception, app.exception
    assert any("The tables are ready" in s.value for s in app.success)
    app.session_state["riseup.tab"] = "Explore"
    app.run()
    assert not app.exception, app.exception
    assert not [i.value for i in app.info if "no canonical tables yet" in i.value]


def _finished_run(root: pathlib.Path, runner: str, started_utc: str) -> None:
    """A run this app launched on ``root`` and that ended well, as its record and outcome leave it."""
    folder = jobs.runs_dir() / f"{started_utc[:19].replace('-', '').replace(':', '')}-{runner}"
    folder.mkdir(parents=True)
    (folder / jobs.RECORD_NAME).write_text(json.dumps({
        "run_id": folder.name, "runner": runner, "root": str(root), "argv": ["--data-root", str(root)],
        "command": f"python -m riseup.run.{runner} --data-root {root}", "pid": 999_999,
        "started_utc": started_utc, "done_at_start": 0, "folder": str(folder)}), encoding="utf-8", newline="\n")
    (folder / jobs.OUTCOME_NAME).write_text(json.dumps({"exit_code": 0}), encoding="utf-8", newline="\n")


def _boxes(app) -> list[str]:
    return [b.value for b in [*app.success, *app.info, *app.warning, *app.error]]


def _killed_at_its_last_step(tmp_path, monkeypatch) -> pathlib.Path:
    """The sessions demo's first participant, built by ``riseup.run.e4`` (movement only) and killed after its last
    table, before it recorded itself as finished."""
    from riseup.run import _entry
    from riseup.run import e4

    root = _sessions_demo(tmp_path / "riseup-demo-sessions")

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(canonical, "finish_build", killed)
        assert e4.main(["--data-root", str(root), "--sensors", "accelerometer"]) == _entry.EXIT_INTERRUPTED
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    return root


def test_a_build_that_wrote_every_table_and_stopped_is_recorded_as_finished_by_its_own_command(tmp_path,
                                                                                              monkeypatch):
    """🛑 Not "Rebuild…" alone: the build's own command, without --overwrite, computes nothing and records it as
    finished (``canonical.close_written_build``), and the page then reads the build as finished."""
    from riseup.viz.views import preprocess as pp

    root = _killed_at_its_last_step(tmp_path, monkeypatch)
    build_id = canonical.read_build_record(root)["build_id"]
    app = _run(root)
    [said] = [w.value for w in app.warning if "did not finish" in w.value]
    assert said.endswith(pp.BUILD_RECORD_STEP)
    assert not [b for b in app.button if b.label in ("Rebuild…", "Build tables", "Resume")]
    assert "② Settings" not in [h.value for h in app.subheader]
    command = _e4_command(app)
    assert command == f"python -m riseup.run.e4 --data-root {root} --sensors accelerometer"  # no --workers asked
    _button(app, "Record the build as finished").click().run()
    assert not app.exception, app.exception

    [record] = jobs.runs_for(str(root))
    outcome = _wait(record)
    assert outcome["exit_code"] == 3, jobs.tail(record)
    assert not {"build_closed", "build_left_open"} & set(outcome)  # the page reads the record, not the outcome
    assert canonical.complete_build_id(root) == build_id
    deadline = time.monotonic() + 30
    while run_status.running_on(str(root)).busy and time.monotonic() < deadline:
        time.sleep(0.25)
    app = _run(root)
    [done] = [s.value for s in app.success if "Last run" in s.value]
    assert done.endswith(pp.BUILD_RECORDED_WORDS)
    assert any(m.value.startswith("**Built**") for m in app.markdown)
    assert _button(app, "Rebuild…").disabled  # a finished build: behind the checkbox, as before
    [previous] = [d.value for d in app.dataframe if "outcome" in d.value.columns]
    assert previous["outcome"].tolist() == ["recorded as finished"]


def _e4_main(root, *extra):
    from riseup.run import e4

    return e4.main(["--data-root", str(root), "--sensors", "accelerometer", *extra])


def test_a_rebuild_stopped_before_it_removed_the_tables_is_offered_the_rebuild_with_the_reason(tmp_path,
                                                                                              monkeypatch):
    """The tables an earlier build wrote, under a record begun after them: the build's own command would leave the
    record open (``canonical.why_build_stays_open``), so the page says why and offers the rebuild, never a record it
    cannot make. Its own run says the same."""
    from riseup.run import _entry
    from riseup.viz.views import preprocess as pp

    root = _killed_at_its_last_step(tmp_path, monkeypatch)
    time.sleep(1.1)  # the record's start is written to the second: the next one begins after the tables

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(canonical, "discard_for_rebuild", killed)
        assert _e4_main(root, "--overwrite") == _entry.EXIT_INTERRUPTED
    app = _run(root)
    [said] = [w.value for w in app.warning if "did not finish" in w.value]
    assert said.endswith(f"was written before it started, by an earlier build. {pp.BUILD_REBUILD_STEP}"), said
    assert not any(b.label == "Record the build as finished" for b in app.button)
    assert any(b.label == "Rebuild…" for b in app.button)

    # Its own command, run again, leaves the record open, as the page said it would.
    assert _e4_main(root) == _entry.EXIT_ALREADY_COMPLETE
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED


def test_a_build_at_another_resolution_stopped_before_its_first_table_is_resumed_not_recorded(tmp_path,
                                                                                             monkeypatch):
    """Through the runner: the 60 s tables are finished, and a build at another resolution (``--epoch-length-s
    30``) stopped in its first batch. The folder's tables read as finished, but its command builds: the page resumes
    it."""
    from riseup.run import _entry

    root = _sessions_demo(tmp_path / "riseup-demo-sessions")
    assert _e4_main(root) == 0
    opened = canonical.start_build

    def killed_once_open(*args, **kwargs):
        opened(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(canonical, "start_build", killed_once_open)
        assert _e4_main(root, "--epoch-length-s", "30") == _entry.EXIT_INTERRUPTED
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    app = _run(root)
    assert not app.exception, app.exception
    assert any(b.label == "Resume" for b in app.button)
    assert not any(b.label == "Record the build as finished" for b in app.button)
    assert "--epoch-length-s 30" in _e4_command(app)


def test_another_tabs_run_is_never_reported_as_a_build(tmp_path):
    """🛑 Preprocess reports only the runners it launches (``pp.TABLES_RUNNERS``), so another tab's run never reads
    as a build: on a root whose last job was an experiment it names no last run, and a build before the experiment
    is still its last run."""
    from riseup.viz.views import preprocess as pp

    assert {"axivity", "e4", "eplus_materialize", "eplus", pp.COVERAGE_RUNNER} <= pp.TABLES_RUNNERS
    assert not {"experiment", "labels", "split", "compare_clusters", pp.FEATURES_RUNNER} & pp.TABLES_RUNNERS

    root = fx.write_root(tmp_path / "nk")
    _finished_run(root, "experiment", "2026-11-20T22:44:00+00:00")
    app = _run(root)
    assert not [b for b in _boxes(app) if "Last run" in b]
    assert not [e for e in app.expander if "Previous runs" in e.label]

    _finished_run(root, "axivity", "2026-11-20T22:00:00+00:00")
    app = _run(root)
    [said] = [b for b in _boxes(app) if "Last run" in b]
    assert said.startswith("Last run (Axivity: build tables, 2026-11-20 22:00 UTC): Done. The tables are ready.")
    [previous] = [d.value for d in app.dataframe if "step" in d.value.columns]
    assert previous["step"].tolist() == ["Axivity: build tables"]
