"""End-to-end tests for tab 0, through Streamlit's own test harness.

``AppTest`` executes the real script in a real script-run context, so these are
not mocks: the page is rendered, the view model is called, and every element is
inspectable. That matters more here than usual, because the failure mode this
tab has to avoid is **rendering something reassuring about a root that is not
usable** -- and only an actual render can show that.

No browser and no data access: every root is built by ``tests/viz/_fixtures``.
"""

from __future__ import annotations

import pathlib
import socket
import sys

import pytest
from streamlit.testing.v1 import AppTest

from riseup.preprocessing import schema
from riseup.preprocessing.io import workbench
from riseup.dashboard import cli
from riseup.dashboard import guards
from riseup.dashboard import state
from riseup.viz.views import dataset as view
from riseup.viz.views import recording as recording_view

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))
TAB_KEY = "riseup.tab"


def _run(root: pathlib.Path | None = None) -> AppTest:
    """Render the app, optionally with a root already resolved.

    Seeding ``session_state`` rather than driving the form is deliberate: this
    is how every *other* tab will arrive at the root, so testing that path
    tests the contract the rest of the app depends on.
    """
    app = AppTest.from_file(APP, default_timeout=60)
    # The tabs are lazy, so the Dataset tab's body runs only when it is open.
    app.session_state[TAB_KEY] = "Dataset"
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    return app


def _click(app: AppTest, label: str) -> None:
    """Press the button whose label contains *label*, and rerun.

    By label rather than by index: the picker's buttons are the folders it
    found, so their positions move with the directory being shown. Matched
    loosely because a label may carry a mark beside its text.
    """
    matches = [button for button in app.button if label in button.label]
    assert matches, f"no button labelled {label!r} among {[b.label for b in app.button]}"
    matches[0].click().run()


def _text(app: AppTest) -> str:
    """Everything the page said, as one lowercase blob."""
    parts: list[str] = []
    for collection in (
        app.markdown,
        app.info,
        app.warning,
        app.error,
        app.success,
        app.caption,
    ):
        parts.extend(element.value for element in collection)
    return "\n".join(parts).lower()


# --- the app runs at all ----------------------------------------------------


def test_the_app_renders_with_no_dataset_open():
    """The very first screen. It must invite, not error."""
    app = _run()

    assert not app.exception
    assert "nothing open yet" in _text(app)
    # Every tab is named from the start, so the app's shape is visible, and
    # they run in the order the work does: open a dataset, process it, look at
    # it, decide the question, choose the models that answer it, and only then
    # read what they found. Spelt out rather than
    # compared against the script's own constant, because importing that module
    # *runs* the app -- and because this list is the specification. Explain is
    # not among them: it is shown only where RISEUP_EXPLAIN_TAB asks for it.
    assert [tab.label for tab in app.tabs] == [
        "Home",
        "Dataset",
        "Preprocess",
        "Explore",
        "Study design",
        "Models",
        "Results",
        "Contact",
    ]


@pytest.mark.parametrize("tab", ["Study design", "Models", "Results"])
def test_a_tab_opened_before_a_dataset_points_to_the_dataset_tab(tab):
    """Every tab is built; without a root they say where to start."""
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state[TAB_KEY] = tab
    app.run()
    assert not app.exception
    assert "the **dataset** tab" in _text(app)


def test_a_hidden_tab_does_not_run():
    """Lazy tabs: with Home open, the Dataset tab's body never executes."""
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state[TAB_KEY] = "Home"
    app.run()
    assert not app.exception
    assert "dataset selection" not in [h.value.lower() for h in app.header]


# --- a usable root ----------------------------------------------------------


def test_a_usable_root_reports_what_it_can_do(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk"))

    assert not app.exception
    page = _text(app)
    assert "you can:" in page
    assert view.CAN_VIEW in page
    assert view.WHERE[view.CAN_VIEW].lower() in page
    # The signals it genuinely carries, named as Explore names them, and not
    # the ones it does not.
    for channel in fx.POPULATED_CHANNELS:
        assert recording_view.CHANNEL_LABELS[channel].lower() in page
    assert "nordklinik" in page
    # Nothing repeats the boxes in a list of its own.
    assert not any("detail behind" in e.label.lower() for e in app.expander)



def test_a_root_without_a_participants_file_keeps_the_label_files_it_holds(tmp_path):
    """A root holding label files and no participants file says its label files can still be clinical labels."""
    root = fx.write_outcome_root(tmp_path / "out")
    for supplied in root.glob("participants.*"):
        supplied.unlink()
    page = _text(_run(root))
    assert "label file" in page and "can still be used as clinical labels" in page
    assert "group people or use clinical labels" not in page

def test_a_usable_root_names_the_channels_it_does_not_carry(tmp_path):
    """Absence is stated, so an empty channel is not mistaken for a signal."""
    app = _run(fx.write_root(tmp_path / "nk"))
    labels = [e.label for e in app.expander]
    assert any("not measured in this dataset" in label.lower() for label in labels)
    page = _text(app)
    for channel in fx.UNPOPULATED_CHANNELS:
        if channel in recording_view.CHANNEL_LABELS:
            assert recording_view.CHANNEL_LABELS[channel].lower() in page


# --- the state that reads as success ---------------------------------------


def test_a_stale_root_is_refused_on_the_page_not_merely_flagged(tmp_path):
    """🛑 The test this tab exists for.

    A mid-rebuild store reads fine and returns the previous build. The page
    must say so in the capability list, because a user who is told "3 tables,
    100 participants" will explore them.
    """
    app = _run(fx.write_root(tmp_path / "nk", stale=True))

    assert not app.exception
    page = _text(app)
    assert "previous version" in page
    assert "part-way through a rebuild" in page
    # ...and it must not claim the capability.
    for box in app.success:
        assert view.CAN_VIEW not in box.value


def test_a_build_that_did_not_finish_is_said_not_shown_as_finished(tmp_path):
    """🛑 Every table complete, from an earlier build, under a build record that never finished.

    Neither "All finished, and safe to read" nor a green "You can" for viewing them: the page says the last
    build did not finish, that the tables may be from an earlier build, who of the participants file they lack,
    and that they are rebuilt on Preprocess. Computing features is offered, as Preprocess offers it, with what it
    will not record.
    """
    root = fx.write_root(tmp_path / "nk", n_participants=3)
    fx.make_participants(fx.participant_ids(4)).to_parquet(root / "participants.parquet", index=False)
    from riseup.preprocessing.io import canonical

    canonical.start_build(root, command="python -m riseup.run.axivity --data-root x", overwrite=True)
    app = _run(root)
    assert not app.exception
    page = _text(app)
    assert "all finished, and safe to read" not in page and "finished, and safe to read" not in page
    assert "did not finish" in page and "may be from an earlier build" in page
    assert "of the 4 participants in the participants file, 1 is not in them: nk-04." in page
    assert "complete on disk, but perhaps from an earlier build" in page
    assert "rebuild the canonical tables on the **preprocess** tab" in page
    assert not any(view.CAN_VIEW in box.value for box in app.success)
    assert any(view.CAN_FEATURES in box.value for box in app.success)
    assert any(view.UNFINISHED_BUILD_CAVEAT in c.value for c in app.caption)
    assert "3 participants in the canonical tables" in page


def test_a_finished_build_reads_all_finished_as_before(tmp_path):
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    canonical.finish_build(root, canonical.start_build(root, command="x", overwrite=True))
    page = _text(_run(root))
    assert "all finished, and safe to read" in page and "did not finish" not in page


def test_a_root_with_no_store_explains_what_would_unlock_it(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk", with_store=False))

    assert not app.exception
    assert "no canonical tables here yet" in _text(app)


# --- a root that is not a dataset ------------------------------------------


def test_a_folder_that_is_not_a_dataset_is_described_not_refused(tmp_path):
    plain = tmp_path / "holiday_photos"
    plain.mkdir()
    (plain / "IMG_0001.jpg").write_bytes(b"")

    app = _run(plain)

    assert not app.exception
    page = _text(app)
    # Said once, with what goes in a dataset folder, rather than a refusal for
    # every part of one.
    assert "none of the files rise up looks for are in this folder" in page
    assert "participants.json" in page
    assert "not yet:" not in page
    assert "img_0001.jpg" in page  # reported, rather than silently ignored


def test_a_path_that_does_not_exist_says_so_and_stops(tmp_path):
    """🛑 The page must answer the question that was asked.

    It used to report on the folder anyway: eight capabilities, each
    unavailable, one of them quoting an operating-system error at a reader who
    had simply mistyped a path.
    """
    app = _run(tmp_path / "definitely-not-here")
    page = _text(app)

    assert not app.exception
    assert "there is no folder at" in page
    assert "errno" not in page
    # ...and nothing pretends to describe it.
    assert "you can:" not in page
    assert "dataset overview" not in page


def test_a_path_naming_a_file_is_told_apart_from_a_missing_one(tmp_path):
    """Two different mistakes, and the fix for each is different."""
    a_file = tmp_path / "participants.csv"
    a_file.write_text("participant_id\nsub-001\n", encoding="utf-8", newline="\n")

    app = _run(a_file)
    page = _text(app)

    assert not app.exception
    assert "is a file, not a folder" in page


def test_blocked_capabilities_are_grouped_into_what_to_do_about_them(tmp_path):
    """One job per cause, rather than one refusal per capability."""
    app = _run(fx.write_root(tmp_path / "nk", with_store=False))
    page = _text(app)

    assert "not yet:" in page
    assert "add the canonical tables" in page


# --- picking a folder instead of typing one ---------------------------------


def _laptop(monkeypatch) -> None:
    """Make the platform detection deterministic: not the governed VM."""
    monkeypatch.setattr(workbench, "SYSTEM_WB_PATH", "/nonexistent/wb")


def test_a_root_can_be_picked_by_walking_this_machines_folders(tmp_path, monkeypatch):
    """The whole point of the control: click through to a root, never type it.

    Driven the way a person drives it -- type nothing, open the picker, step
    into a folder, take it -- because what this has to prove is that the
    resolved root reaching ``session_state`` is the folder that was clicked.
    """
    _laptop(monkeypatch)
    root = fx.write_root(tmp_path / "nk")

    app = _run()
    app.text_input[0].set_value(str(tmp_path)).run()
    _click(app, "Browse")
    _click(app, root.name)
    _click(app, "Open this folder")

    assert not app.exception
    # Stored as `paths.as_location` returns it -- a Path for a local root.
    assert str(app.session_state[state.ROOT_KEY]) == str(root)
    assert "you can:" in _text(app)


def test_the_picker_does_not_offer_files_or_leave_the_machine(tmp_path, monkeypatch):
    """It lists folders, and only folders: a file is not a root."""
    _laptop(monkeypatch)
    (tmp_path / "study").mkdir()
    (tmp_path / "notes.txt").write_text("", encoding="utf-8", newline="\n")

    app = _run()
    app.text_input[0].set_value(str(tmp_path)).run()
    _click(app, "Browse")

    labels = " ".join(button.label for button in app.button)
    assert "study" in labels
    assert "notes.txt" not in labels


def test_the_picker_is_not_offered_on_the_governed_platform(tmp_path, monkeypatch):
    """There the root is a bucket URI, which no directory listing can reach."""
    fake_cli = tmp_path / "wb"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    fake_cli.chmod(0o755)
    monkeypatch.setattr(workbench, "SYSTEM_WB_PATH", str(fake_cli))

    app = _run()

    assert not app.exception
    assert not any("browse" in button.label.lower() for button in app.button)
    # ...and the route that works everywhere is still there.
    assert any(button.label == "Open" for button in app.button)


# --- governance -------------------------------------------------------------


def test_a_local_root_is_not_nagged_about_a_rule_that_does_not_apply(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk"))
    assert not app.exception
    assert "must not leave this environment" not in _text(app)


def test_the_governance_notice_is_keyed_on_the_root_being_remote():
    """Detected, not declared, so no operator has to remember to switch it on."""
    assert guards.governance_notice("gs://example-bucket")
    assert guards.governance_notice("data/ICL") is None


# --- the path limit (Windows with long paths off) -----------------------------


@pytest.mark.parametrize("room", [-1, 0])
def test_a_root_too_long_for_this_machines_path_limit_is_told_what_to_do(tmp_path, monkeypatch, room):
    """The limit is this machine's (``paths.path_length_limit``), set here just past or just at what the root needs."""
    from riseup.preprocessing.io import paths
    from riseup.viz.views import dataset as dataset_view

    root = fx.write_root(tmp_path / "nk")
    monkeypatch.setattr(paths, "path_length_limit", lambda: len(str(root)) + dataset_view.ROOM_BELOW_ROOT + room)
    app = _run(root)
    assert not app.exception
    told = "turn on long paths" in _text(app)
    assert told == (room < 0)


def test_offending_identifiers_can_be_revealed(tmp_path):
    """A person repairing their own spreadsheet needs to see which ids are wrong."""
    app = _run(fx.write_root(tmp_path / "nk", illegal_ids=True))

    assert not app.exception
    assert "cannot use" in _text(app)
    assert any("offending ids" in e.label for e in app.expander)


# --- the entry point --------------------------------------------------------


def test_the_composed_command_binds_loopback_and_nothing_else(capsys):
    """Shown before launching, so it is reproducible and reportable."""
    assert cli.main(["--print-command", "--headless"]) == 0

    printed = capsys.readouterr().out
    assert f"--server.address={guards.LOOPBACK_ADDRESS}" in printed
    assert "--browser.gatherUsageStats=False" in printed
    assert "app.py" in printed
    for public in ("0.0.0.0", "--server.address=localhost"):
        assert public not in printed


def test_without_streamlit_the_entry_point_says_how_to_install_it_and_exits_1(capsys, monkeypatch):
    """Streamlit is an extra, not a dependency of ``riseup``: where it is missing, ``riseup-dashboard`` prints the
    install line and exits 1, with no traceback and nothing started. ``None`` in ``sys.modules`` makes the import
    fail as an absent package does."""
    monkeypatch.setitem(sys.modules, "streamlit.web", None)
    monkeypatch.setitem(sys.modules, "streamlit.web.bootstrap", None)
    assert cli.main(["--headless"]) == 1
    printed = capsys.readouterr().out
    assert "the dashboard needs Streamlit, which is not installed." in printed
    assert "pip install 'riseup[dashboard,models]'" in printed
    assert "http://" not in printed  # no address: nothing was started


def test_the_bind_address_is_not_configurable_from_the_command_line():
    """There is no flag to widen it, which is the point of an unconditional rule."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--server.address", "0.0.0.0"])
    assert guards.flag_options()["server.address"] == guards.LOOPBACK_ADDRESS


def test_the_launched_app_watches_no_files_and_the_command_says_so(capsys, monkeypatch):
    """``riseup-dashboard`` turns Streamlit's file watcher off, as a flag, so a stale config file cannot turn it back
    on; the printed command carries it, and the server is started with it."""
    from streamlit.web import bootstrap

    assert guards.flag_options()["server.fileWatcherType"] == "none"
    assert cli.main(["--print-command"]) == 0
    assert "--server.fileWatcherType=none" in capsys.readouterr().out.split()

    started = {}
    monkeypatch.setattr(bootstrap, "load_config_options", lambda flag_options: started.update(loaded=flag_options))
    monkeypatch.setattr(bootstrap, "run", lambda script, is_hello, args, flag_options: started.update(run=flag_options))
    assert cli.main(["--headless"]) == 0
    assert started["loaded"]["server.fileWatcherType"] == started["run"]["server.fileWatcherType"] == "none"


def test_streamlit_s_developer_messages_are_withheld_and_the_address_is_printed(capsys, monkeypatch):
    """Streamlit's start-up messages, among them its offer to install "agent skills" into the installed package (in
    the terminal and as a button in the page), are withheld by a flag, so a stale config file cannot bring them back;
    `riseup-dashboard` prints the address itself, on the port it fixed before the server started."""
    from streamlit.web import bootstrap

    assert guards.flag_options()["logger.hideWelcomeMessage"] is True
    started = {}
    monkeypatch.setattr(bootstrap, "load_config_options", lambda flag_options: started.update(loaded=flag_options))
    monkeypatch.setattr(bootstrap, "run", lambda script, is_hello, args, flag_options: started.update(run=flag_options))
    assert cli.main(["--headless"]) == 0
    port = started["run"]["server.port"]
    assert started["loaded"]["logger.hideWelcomeMessage"] is started["run"]["logger.hideWelcomeMessage"] is True
    assert cli.address_line(port) in capsys.readouterr().out
    assert cli.address_line(port).endswith(f"http://{guards.LOOPBACK_ADDRESS}:{port}")

    assert cli.main(["--headless", "--port", "8765"]) == 0
    assert started["run"]["server.port"] == 8765
    assert cli.address_line(8765) in capsys.readouterr().out


def test_a_port_already_taken_is_skipped():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind((guards.LOOPBACK_ADDRESS, 0))
        taken.listen()
        port = taken.getsockname()[1]
        chosen = cli.free_port(port, tries=20)
        assert port < chosen < port + 20
    with pytest.raises(OSError, match="no free port"):
        cli.free_port(port, tries=0)


def test_the_app_script_ships_inside_the_installed_package():
    """`scripts/` is not distributed by a wheel; this has to be importable."""
    script = cli.app_script_path()
    assert script.is_file()
    assert script.parent.name == "dashboard"


def test_counts_are_shown_exactly_with_no_disclosure_floor(tmp_path):
    """A researcher sees their own data as it is.

    A data use agreement forbids *publishing* small cells, not looking at them
    inside the environment; a disclosure floor belongs to an export step. Six
    participants are reported as six, and one file as one file, in the singular.
    """
    root = fx.write_root(tmp_path / "nk", n_participants=6)
    source = root / "sourcedata"
    source.mkdir()
    (source / "one.cwa").write_bytes(b"")

    app = _run(root)
    page = _text(app)

    assert "`cwa`: 1 file\n" in page + "\n" and "file(s)" not in page
    assert "**6 participants**" in page
    assert f"<{schema.DISCLOSURE_FLOOR}" not in page and schema.format_count(1) not in page


def test_an_empty_box_off_the_platform_asks_for_a_path(monkeypatch):
    """🛑 It used to ask the platform, on a machine that has no platform.

    An empty box once meant "use the default store", which was an answer on a
    governed VM and nothing on a laptop; there is no default store now. Asked
    anyway it shells out to a CLI named `wb`, and on a machine with
    conda installed that name belongs to something else entirely, so the reader
    was shown an unrelated program's usage error.
    """
    _laptop(monkeypatch)
    app = _run()
    _click(app, "Open")

    page = _text(app)
    assert not app.exception
    assert "no path given" in page
    assert "wb" not in page.split("no path given")[1][:80]
    assert state.ROOT_KEY not in app.session_state or not app.session_state[
        state.ROOT_KEY
    ]


def test_an_empty_box_closes_the_open_dataset(tmp_path, monkeypatch):
    """Emptying the box and clicking Open closes the dataset: no page goes on showing a folder whose path is gone."""
    _laptop(monkeypatch)
    app = _run(fx.write_root(tmp_path / "nk"))
    assert "you can:" in _text(app)
    app.text_input[0].set_value("")
    _click(app, "Open")

    assert not app.exception
    assert state.ROOT_KEY not in app.session_state
    page = _text(app)
    assert "you can:" not in page and "no path given" not in page
    assert "nothing open yet" in page


def test_a_finished_store_offers_a_rebuild_and_marks_the_circadian_note(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk"))
    [can] = [s.value for s in app.success if s.value.startswith("You can:")]
    assert view.CAN_FEATURES + view.CAVEAT_MARK in can
    assert any(c.value.startswith(view.CAVEAT_MARK + " Circadian") for c in app.caption)


def test_the_root_box_help_says_what_to_type_and_promises_no_default_store():
    """An empty box is refused everywhere, so its help may not offer one."""
    app = _run()
    help_text = app.text_input[0].help
    assert "gs://" in help_text and "folder" in help_text
    assert "default store" not in help_text
    assert "leave it empty" not in help_text.lower()


def test_the_groups_read_as_one_job_rather_than_a_list_of_names(tmp_path):
    """The summary replaces the five capability names it stands for."""
    app = _run(fx.write_root(tmp_path / "nk", with_store=False))
    page = _text(app)

    assert f"not yet: {view.CAN_VIEW}, and {view.CAN_FEATURES}" in page
    assert page.count("not yet:") == len(view.unlocks(view.capabilities(
        view.describe_root(fx.write_root(tmp_path / "nk2", with_store=False)))))


def test_the_participants_columns_are_counted_before_they_are_listed(tmp_path):
    """How many there are, and how many of them are any use for grouping."""
    app = _run(fx.write_root(tmp_path / "nk"))
    page = _text(app)

    assert "could group this cohort" in page
    assert any(
        "which columns can group this cohort" in e.label.lower() for e in app.expander
    )


def test_an_e4_root_in_the_generic_layout_is_offered_processing(tmp_path):
    # The generic layout (sourcedata/sub-XX/ses-YY/wearable/acc.csv): the
    # CSVs are evidence of recordings RISE UP reads, wherever they sit.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from preprocessing.datasets.e4 import _fixtures as e4fx

    app = _run(e4fx.write_release_root(tmp_path / "release", hours=0.05))
    assert not app.exception
    [can] = [s.value for s in app.success if s.value.startswith("You can:")]
    assert view.CAN_BUILD in can
    assert "no reader for those" not in _text(app)
