"""The Dataset tab's demo datasets, in words (``riseup.viz.views.demo``). Pure: it takes the facts and says them.

The view may not import the demo generators (only their runner does), so it says their sizes and times itself; the
tests here hold its words to the runner's ``--kind`` choices and to the generators' own estimates.
"""

from __future__ import annotations

import fnmatch
import pathlib

import pytest

import riseup.demo
from riseup.run import _entry
from riseup.run import demo as runner
from riseup.viz.views import build_estimate
from riseup.viz.views import demo as view
from riseup.viz.words import size_words


# --- the kinds, held to the runner and the generators ------------------------------------------------------------


def test_the_kinds_are_the_runners_kind_choices():
    [kind] = [action for action in runner.build_parser()._actions if action.dest == "kind"]
    assert set(view.KIND_WORDS) == set(kind.choices)
    assert view.kinds() == ("longitudinal", "episodic", "sessions")  # the modelling demos first


@pytest.mark.parametrize("kind", view.kinds())
def test_each_kinds_size_and_time_are_the_generators_estimate(kind):
    """The page cannot import the generators, so it says their estimate itself: held here within 5 % on disk, and
    equal in the words a time is said in."""
    builder = riseup.demo.builder(kind)
    estimate = builder.estimate(builder.N_PARTICIPANTS)
    entry = view.KIND_WORDS[kind]
    assert entry.n_participants == builder.N_PARTICIPANTS == estimate["participants"]
    assert abs(entry.disk_bytes - estimate["bytes"]) <= 0.05 * estimate["bytes"]
    assert build_estimate.duration_words(entry.make_seconds) == build_estimate.duration_words(estimate["seconds"])
    builds = estimate.get("build_seconds") or {}
    assert [scope for scope, _ in entry.process_seconds] == (["movement alone", "all four signals"] if builds else [])
    for (_, seconds), key in zip(entry.process_seconds, ("accelerometer", "all")):
        assert build_estimate.duration_words(seconds) == build_estimate.duration_words(builds[key])


def test_the_words_say_the_data_are_invented_and_mean_nothing_clinically():
    assert "invented" in view.INVENTED_WORDS and "no clinical meaning" in view.INVENTED_WORDS
    assert "for modelling" in view.title("longitudinal")
    assert "for modelling" in view.title("episodic")
    assert "for processing" in view.title("sessions")
    assert "not for modelling" in view.caption("sessions")


def test_a_typed_folder_starting_with_a_tilde_is_in_the_home_folder():
    home = pathlib.Path.home()
    assert pathlib.Path(view.typed_folder("  ~/riseup-demo-sessions ")) == home / "riseup-demo-sessions"
    assert view.typed_folder("/data/x") == "/data/x"


def test_size_and_time_say_size_making_and_for_recordings_processing():
    entry = view.KIND_WORDS["sessions"]
    words = view.size_and_time_words("sessions")
    assert words.startswith(f"About {size_words(entry.disk_bytes)} on disk, and ")
    assert f"{build_estimate.duration_words(entry.make_seconds)} to make" in words
    for scope, seconds in entry.process_seconds:
        assert f"{build_estimate.duration_words(seconds)} for {scope}" in words
    assert words.endswith(f"Timed on {build_estimate.MEASURED_ON}.")
    for kind in ("longitudinal", "episodic"):  # delivered as tables: nothing to process
        assert "process" not in view.size_and_time_words(kind)


def test_an_unknown_kind_is_refused_naming_the_kinds():
    with pytest.raises(ValueError, match="longitudinal, episodic, sessions"):
        view.demo_argv("x", "cohort")


# --- where it is offered, and where a demo goes ------------------------------------------------------------------


def test_offered_on_a_computer_the_reader_is_at_and_never_on_the_workbench():
    assert view.offered(None, on_workbench=False)
    assert view.offered("/data/empty", on_workbench=False)
    assert not view.offered(None, on_workbench=True)
    assert not view.offered("/data/empty", on_workbench=True)


def test_not_offered_beside_a_dataset_opened_from_a_bucket():
    assert not view.offered("gs://some-bucket/study", on_workbench=False)


def test_with_nothing_open_a_demo_goes_in_a_named_folder_in_the_home_folder(tmp_path):
    for kind in view.kinds():
        folder = view.suggested_folder(kind, opened=None, opened_holds_nothing=False, home=str(tmp_path))
        assert pathlib.Path(folder) == tmp_path / f"riseup-demo-{kind}"


def test_an_opened_folder_holding_nothing_is_used_as_it_is(tmp_path):
    assert view.suggested_folder("sessions", opened=str(tmp_path), opened_holds_nothing=True,
                                 home="/elsewhere") == str(tmp_path)


def test_an_opened_folder_holding_something_gets_a_named_folder_inside_it(tmp_path):
    folder = view.suggested_folder("longitudinal", opened=str(tmp_path), opened_holds_nothing=False,
                                   home="/elsewhere")
    assert pathlib.Path(folder) == tmp_path / "riseup-demo-longitudinal"


def test_every_suggested_name_is_a_documented_demo_name():
    """``riseup-demo-<kind>``: the names the documentation gives, so a demo made here is named as one made there."""
    for kind in view.kinds():
        name = pathlib.Path(view.suggested_folder(kind, opened=None, opened_holds_nothing=False, home="/h")).name
        assert fnmatch.fnmatch(name, "riseup-demo-*")


@pytest.mark.parametrize("folder, says", [
    ("", "Type the folder"),
    ("   ", "Type the folder"),
    ("gs://some-bucket/demo", "on this computer only"),
])
def test_a_folder_that_names_nothing_here_is_refused_before_anything_runs(folder, says):
    assert says in view.folder_problem(folder)


def test_a_folder_on_this_computer_passes():
    assert view.folder_problem("/data/riseup-demo-sessions") is None


def test_the_command_names_the_folder_and_the_kind_and_nothing_else():
    assert view.demo_argv(pathlib.Path("/d/x"), "sessions") == ["--data-root", str(pathlib.Path("/d/x")),
                                                                "--kind", "sessions"]
    assert view.button_label("sessions") == "Make the sessions demo"


# --- how it ended --------------------------------------------------------------------------------------------------


def _said(recorded, *, exists=True):
    return view.outcome("/d/demo", recorded, folder_exists=exists)


def test_made_offers_to_open_it():
    said = _said({"exit_code": 0})
    assert said.level == "success" and said.can_open and not said.show_output
    assert "`/d/demo`" in said.words


def test_already_there_offers_to_open_it_too():
    said = _said({"exit_code": _entry.EXIT_ALREADY_COMPLETE})
    assert said.level == "info" and said.can_open
    assert "already holds" in said.words


def test_a_demo_made_and_since_deleted_says_nothing():
    assert _said({"exit_code": 0}, exists=False) is None
    assert _said({"exit_code": _entry.EXIT_ALREADY_COMPLETE}, exists=False) is None


def test_refused_shows_the_runners_own_words_and_says_what_to_do():
    said = _said({"exit_code": 1})
    assert said.level == "error" and said.show_output and not said.can_open
    assert "new or empty folder" in said.words


def test_stopped_says_to_delete_the_folder():
    said = _said({"exit_code": _entry.EXIT_STOPPED})
    assert not said.can_open and "Delete `/d/demo`" in said.words


def test_another_run_writing_the_folder():
    said = _said({"exit_code": _entry.EXIT_RUN_IN_PROGRESS})
    assert said.level == "warning" and "another run" in said.words


def test_out_of_memory_says_so_plainly():
    said = _said({"exit_code": _entry.EXIT_OUT_OF_MEMORY, _entry.OUT_OF_MEMORY_KEY: True})
    assert said.level == "error" and "ran out of memory" in said.words and said.show_output


def test_no_outcome_names_memory_first():
    said = _said(None)
    assert said.level == "warning" and "ran out of memory" in said.words and "Delete `/d/demo`" in said.words


def test_any_other_ending_shows_what_the_run_said():
    said = _said({"exit_code": 2})
    assert said.level == "error" and said.show_output and not said.can_open
