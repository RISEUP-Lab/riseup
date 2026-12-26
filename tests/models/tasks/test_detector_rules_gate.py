"""The state task reads its labelling only when the labels' detector rules are the task's.

A labelling's catalogue entry may record the burn-in and the day of silence its day labels were made under
(``parameters.burn_in_valid_days``, ``parameters.silence_days``); the task holds ``min_history_days`` and
``unit.reset_after_days``. Where the entry records a value, it must equal the task's; an entry that records none is
read as before. The root is the day-start-hour gate's.
"""

from __future__ import annotations

import pytest

from riseup.models.tasks import support

from . import test_day_start_hour_gate as gate


def _recording(monkeypatch, **rules) -> None:
    """Every label file's entry records these detector rules beside its hour."""
    plain = gate._parameters
    monkeypatch.setattr(gate, "_parameters", lambda hour, **more: plain(hour, **more, **rules))


def test_an_entry_recording_the_tasks_rules_builds(tmp_path, monkeypatch):
    _recording(monkeypatch, burn_in_valid_days=30, silence_days=14)
    assert support.build_task(gate._root(tmp_path), gate._task()).record()["hot_window"] == [30, 5]


def test_an_entry_recording_no_rule_builds(tmp_path):
    support.build_task(gate._root(tmp_path), gate._task())


@pytest.mark.parametrize("rules, words", [
    ({"burn_in_valid_days": 28, "silence_days": 14}, r"burn_in_valid_days 28.*min_history_days is 30"),
    ({"burn_in_valid_days": 30, "silence_days": 15}, r"silence_days 15.*unit.reset_after_days is 14"),
    ({"silence_days": 15}, r"'my_state'.*silence_days 15.*unit.reset_after_days is 14"),
])
def test_another_burn_in_or_silence_is_refused_naming_both(tmp_path, monkeypatch, rules, words):
    _recording(monkeypatch, **rules)
    with pytest.raises(support.NotSupported, match=words):
        support.build_task(gate._root(tmp_path), gate._task())
