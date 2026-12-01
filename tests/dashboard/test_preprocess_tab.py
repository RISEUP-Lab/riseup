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
    deadline = time.time() + 120
    while jobs.state(record) == jobs.RUNNING and time.time() < deadline:
        time.sleep(0.5)
    assert jobs.outcome(record)["exit_code"] == 0, jobs.tail(record)
    assert canonical.canonical_table_state(root, "daily") == canonical.STATE_COMPLETE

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


def test_movement_is_always_processed_and_a_pair_is_two_numbers(tmp_path):
    root, app = _e4_app(tmp_path)
    movement = app.checkbox(key=f"{KEY}.e4.sensors.{root}.accelerometer")
    assert movement.value and movement.disabled
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.eda").uncheck()
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").uncheck().run()
    assert "--sensors accelerometer --" in _e4_command(app)
    assert "Electrodermal activity (EDA) – skin conductance is not processed" in _texts(app)
    app.checkbox(key=f"{KEY}.e4.sensors.{root}.bvp").check().run()
    app.number_input(key=f"{KEY}.e4.hr_range_bpm.{root}.high").set_value(200.0).run()
    assert "--hr-range-bpm 30 200" in _e4_command(app)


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
    assert any("Recording length needed for calibration (hours)" in str(t.value) for t in app.table)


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
    assert "may be from an earlier build" in said and said.endswith(pp.BUILD_REBUILD_STEP)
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
