"""``plots/epoch-<n:05d>/<figure>.parquet`` -- the path rule only; nothing writes there yet.

The name it pins: ``riseup.models.io.runs.plot_path(round_dir, epoch, figure)``.
What it pins: a figure's data lives in its round's ``plots/``, one folder per epoch named
with five digits at least (``epoch-00007``), as ``<figure>.parquet``; a bucket URI stays a URI
(the store's path algebra, never a ``pathlib.Path`` that would fold ``gs://`` into ``gs:/``);
the rule writes nothing; and the substance of a path rule: a
figure name that would leave its epoch's folder, or a negative epoch, is refused.
"""

from __future__ import annotations

import pathlib

import pytest

ROUND = "round-select-0123456789abcdef"


def _plot_path():
    """The function under test, imported per test so each test fails on its own while it is missing."""
    from riseup.models.io import runs

    return runs.plot_path


@pytest.mark.parametrize("epoch, folder", [
    (0, "epoch-00000"),
    (7, "epoch-00007"),
    (12345, "epoch-12345"),
    (123456, "epoch-123456"),
])
def test_a_figure_lives_in_its_epochs_folder_under_the_rounds_plots(tmp_path, epoch, folder):
    round_dir = tmp_path / "runs" / ROUND
    path = _plot_path()(round_dir, epoch, "calibration")
    assert pathlib.Path(str(path)) == round_dir / "plots" / folder / "calibration.parquet"


def test_a_local_round_gives_a_local_path(tmp_path):
    path = _plot_path()(tmp_path / ROUND, 3, "roc")
    assert isinstance(path, (pathlib.Path, str))
    assert pathlib.Path(str(path)).is_absolute()


def test_a_bucket_round_keeps_its_uri():
    round_dir = f"gs://example-bucket/root/runs/task-mood-{'a' * 16}/learner-mlp-{'b' * 16}/setting-{'c' * 16}/{ROUND}"
    assert str(_plot_path()(round_dir, 3, "roc")) == f"{round_dir}/plots/epoch-00003/roc.parquet"


def test_the_rule_writes_nothing(tmp_path):
    round_dir = tmp_path / ROUND
    _plot_path()(round_dir, 1, "calibration")
    assert list(tmp_path.iterdir()) == [], "a path rule creates no folder and no file"


@pytest.mark.parametrize("figure", ["", "..", "../roc", "a/b", "a\\b", "/abs"])
def test_a_figure_name_that_would_leave_its_epochs_folder_is_refused(tmp_path, figure):
    with pytest.raises(ValueError):
        _plot_path()(tmp_path / ROUND, 1, figure)


def test_a_negative_epoch_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _plot_path()(tmp_path / ROUND, -1, "roc")
