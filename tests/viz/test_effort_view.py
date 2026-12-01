"""``viz.views.effort``: the Preprocess tab's effort level, Low, Medium or High, turned into ``--workers``."""

import pytest

from riseup.viz.views import build_estimate as be
from riseup.viz.views import effort
from riseup.viz.views import preprocess as pp

GIB = 2**30


def _levels(*, cores=8, runner="e4"):
    return {c.level: c for c in effort.levels(runner, cores=cores)}


def test_the_levels_are_up_to_one_two_and_four_at_once_and_the_page_starts_at_medium():
    assert effort.EFFORT_LEVELS == (effort.LOW, effort.MEDIUM, effort.HIGH)
    assert [effort.EFFORT_WORKERS[level] for level in effort.EFFORT_LEVELS] == [1, 2, 4]
    assert set(effort.EFFORT_WORDS) == set(effort.EFFORT_LEVELS)
    assert effort.EFFORT_WORDS[effort.MEDIUM].startswith("Up to two at a time")
    assert effort.chosen_level(list(_levels().values()), None).level == effort.MEDIUM


def test_only_the_cores_grey_a_level_out_since_the_build_fits_the_number_to_the_memory():
    found = _levels(cores=2)
    assert found[effort.MEDIUM].available and not found[effort.HIGH].available
    assert "2 processor cores" in found[effort.HIGH].why_not
    assert all(c.available for c in _levels(cores=None).values())


def test_the_default_falls_back_to_low_where_nothing_else_is_offered():
    found = list(_levels(cores=1).values())
    assert effort.chosen_level(found, effort.HIGH).level == effort.LOW


def test_a_participant_who_does_not_fit_alone_gets_a_warning():
    warning = effort.low_warning([8 * GIB, 1 * GIB], 4 * GIB, "e4")
    assert "largest participant needs about" in warning and "resumes where it stopped" in warning
    assert effort.low_warning([2 * GIB], 4 * GIB, "e4") is None
    assert effort.low_warning(None, 4 * GIB, "e4") is None


def test_the_quick_look_and_the_free_memory_are_said_plainly():
    assert effort.sizes_words([3.6e9, 1.1e9, 2e9], "e4") == (
        "3 participants to process. The largest needs about 3.6 GB of memory, the smallest about 1.1 GB.")
    words = effort.free_memory_words(int(5.8e9), int(13.7e9))
    assert words.startswith("**Free memory now:** 5.8 GB of 13.7 GB.") and "Close the programs" in words
    assert "cannot read" in effort.free_memory_words(None, None)


def test_a_wanted_level_is_kept_while_there_is_room_for_it():
    assert effort.chosen_level(list(_levels().values()), effort.HIGH).level == effort.HIGH


def test_the_small_print_counts_participants_and_files():
    found = _levels()
    assert effort.effort_detail(found[effort.LOW], "e4") == "Works on one participant at a time."
    assert effort.effort_detail(found[effort.HIGH], "e4") == "Works on up to 4 participants at once."
    assert effort.effort_detail(found[effort.HIGH], "e4", 3) == (
        "Works on up to 4 participants at once. There are only 3 participants to process.")
    assert effort.effort_detail(found[effort.MEDIUM], "eplus_materialize") == "Works on up to 2 files at once."


@pytest.mark.parametrize("argv", [["--data-root", "x"], ["--data-root", "x", "--workers", "3"],
                                  ["--data-root", "x", "--workers=3"]])
def test_with_workers_sets_the_count_once(argv):
    assert effort.with_workers(argv, 2) == ["--data-root", "x", "--workers", "2"]


def test_the_levels_replace_the_workers_box_on_the_steps_they_cover():
    for runner in effort.EFFORT_RUNNERS:
        assert "workers" in pp.managed_settings(runner)
    # Still named in plain words where a recorded build's settings are listed.
    assert pp.guide_for("e4", "workers").label == "Worked on at once"


def test_the_estimate_is_shared_among_the_workers_and_never_beyond_the_people():
    eight = be.BuildEstimate(seconds=3600.0, movement_only_seconds=3600.0, n_recordings=8, n_participants=8)
    assert "about 1 hour" in be.estimate_words(eight, "e4")
    assert "about 15 minutes" in be.estimate_words(eight, "e4", workers=4)
    two = be.BuildEstimate(seconds=3600.0, movement_only_seconds=3600.0, n_recordings=2, n_participants=2)
    assert "about 30 minutes" in be.estimate_words(two, "e4", workers=4)


def test_the_estimate_counts_the_waits_for_memory(monkeypatch):
    """Two participants that fit only one at a time take as long at Medium as at Low."""
    import pandas as pd

    sizes = pd.DataFrame({"participant_id": ["a", "b"], "recording": ["a/1", "b/1"], "duration_h": [None, None],
                          be.COMPONENT_MOVEMENT: [100.0, 100.0]})
    monkeypatch.setitem(be.BUILD_RATES, "axivity", be.Rates(0.0, {be.COMPONENT_MOVEMENT: 1.0}, "a test", "a test"))
    heavy = be.MemoryRates(base_bytes=0, per_unit_all=1e7, per_unit_largest_visit=0.0, measured="a test")
    monkeypatch.setitem(be.MEMORY_RATES, "axivity", {be.MEMORY_MOVEMENT: heavy})
    # 1 GB each: in 1.5 GB they run one at a time, in 4 GB side by side.
    assert be.scheduled_build_seconds(sizes, "axivity", {}, workers=2, budget_bytes=1.5e9) == 200.0
    assert be.scheduled_build_seconds(sizes, "axivity", {}, workers=2, budget_bytes=4e9) == 100.0
