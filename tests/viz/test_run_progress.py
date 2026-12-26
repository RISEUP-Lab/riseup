"""A running job's bar, read from the lines it printed (``riseup.viz.views.run_progress``)."""

from __future__ import annotations

import datetime as dt

import pytest

from riseup.viz.views import machine
from riseup.viz.views import run_progress as view

STARTED = dt.datetime(2026, 11, 24, 14, 2, tzinfo=dt.UTC)
ROUNDS = machine.PROGRESS_LABEL


def _since() -> str:
    return f"Running since {STARTED.astimezone():%H:%M}"


def _main(lines):
    return view.read_progress(lines).main


def test_an_experiments_bar_is_read_as_the_runner_prints_it():
    """``models.experiment.PROGRESS_FORMAT``: the count, then the time elapsed and the time left."""
    progress = view.read_progress([f"{ROUNDS}:  67%|######6   | 12/18 [00:05<02:10]"])
    assert progress.main == view.Count(words="model rounds", n_done=12, n_total=18, seconds_left=130.0)
    assert progress.stage is None and progress.fraction == pytest.approx(12 / 18)


@pytest.mark.parametrize(("line", "units", "done", "total"), [
    ("rungs:  50%|█████     | 2/4 [01:00<01:00, 30.0s/rung]", "models", 2, 4),
    ("applications: 100%|██████████| 3/3 [00:02<00:00,  1.5it/s]", "applications", 3, 3),
    ("embed chronos2:  10%|█         | 1/10 [00:01<00:09,  1.0part/s]", "parts of the windows read", 1, 10),
    ("integrated gradients:  25%|██▌       | 4/16 [00:08<00:24, 2.0s/batch]", "batches explained", 4, 16),
    ("Demo people:  40%|████      | 48/120 [00:04<00:06, 12.0it/s]", "people made", 48, 120),
    ("Making E4 recordings:  75%|███████▌  | 3/4 [00:09<00:03,  3.0s/it]", "recordings made", 3, 4),
])
def test_each_runners_main_bar_is_known_by_its_label(line, units, done, total):
    main = _main([line])
    assert (main.words, main.n_done, main.n_total) == (units, done, total)


def test_a_warning_printed_after_the_bar_on_its_line_does_not_hide_it():
    """As an experiment prints it when it reuses a round: the bar's redraw, then the warning, on one line. With every
    redraw a line of its own (``jobs.tail(redraws=True)``) the latest count is read, never an older one."""
    lines = [f"{ROUNDS}:  33%|███▎      | 4/12 [00:00<00:01]Warning: a complete fit round is reused as it is",
             f"{ROUNDS}:  50%|█████     | 6/12 [00:03<00:03]", "Warning: a complete fit round is reused as it is"]
    assert _main(lines).n_done == 6
    line = f"Warning: slow disk {ROUNDS}:  50%|#####     | 9/18 [00:10<00:10]p1: 1,234 epochs"
    assert (_main([line]).n_done, _main([line]).seconds_left) == (9, 10.0)


def test_a_line_caught_half_written_is_never_misread():
    """The page reads the log while the runner writes it: ``4/1`` is the start of ``4/12``, not a count."""
    lines = [f"{ROUNDS}:  25%|██▌       | 3/12 [00:00<00:01]", f"{ROUNDS}:  33%|███▎      | 4/1"]
    assert _main(lines).n_done == 3 and _main(lines).n_total == 12


def test_the_steps_around_the_count_are_named_and_an_inner_bar_never_is():
    """Reading the dataset before the first round and scoring the results after the last are named; once the
    rounds are complete the page keeps their count (no jump back to zero) and says the step under way."""
    before = view.read_progress(["Reading coverage shards:  33%|███▎      | 2/6 [00:00<00:00, 12.0it/s]"])
    assert before.main is None and before.fraction is None
    assert view.running_words(STARTED, before) == f"{_since()} · reading the dataset, 2 of 6"
    after = view.read_progress([f"{ROUNDS}: 100%|██████████| 12/12 [00:07<00:00]",
                                "evaluate · unmatched:  33%|███▎      | 1/3 [00:30<01:01, 30.64s/it]"])
    assert after.fraction == 1.0
    assert view.running_words(STARTED, after) == (
        f"{_since()} · 12 of 12 model rounds · now scoring the results, 1 of 3 · about 1 minute left")
    # A bar in neither list (a recording being read) is never shown, inside the count or out of it.
    inner = view.read_progress([f"{ROUNDS}:  50%|#####     | 6/12 [00:03<00:03]",
                                "Reading sub-01:  10%|#         | 1/10 [00:00<00:05]"])
    assert inner.main.n_done == 6 and inner.stage is None


def test_the_latest_state_wins_and_nothing_counted_is_getting_started():
    lines = [f"{ROUNDS}:  10%|#         | 2/18 [00:01<00:08]", "fitting...",
             f"{ROUNDS}:  22%|##2       | 4/18 [00:02<00:07]"]
    assert _main(lines).n_done == 4
    nothing = view.read_progress(["dataset folder : /r", "task         : trait_supervised"])
    assert nothing == view.RunProgress(main=None) and nothing.fraction is None
    assert view.running_words(STARTED, nothing) == f"{_since()} · {view.STARTING_WORDS}"
    assert view.read_progress([]) == view.RunProgress(main=None)


def test_the_time_left_is_said_only_where_the_runner_has_an_estimate():
    unknown = view.read_progress([f"{ROUNDS}:   0%|          | 0/18 [00:00<?]"])
    assert unknown.main.seconds_left is None
    assert view.running_words(STARTED, unknown) == f"{_since()} · 0 of 18 model rounds"
    known = view.read_progress([f"{ROUNDS}:  67%|######6   | 12/18 [00:05<02:10]"])
    assert view.running_words(STARTED, known) == f"{_since()} · 12 of 18 model rounds · about 2 minutes left"
    done = view.read_progress([f"{ROUNDS}: 100%|##########| 18/18 [00:30<00:00]"])
    assert view.running_words(STARTED, done) == f"{_since()} · 18 of 18 model rounds"
    hour = view.read_progress([f"{ROUNDS}:   5%|5         | 1/20 [03:00<1:30:00]"])
    assert hour.main.seconds_left == 5400.0
