"""The four window settings have one map of words, and every tab reads it.

Resolution, window length, step and longest gap bridged are asked on Preprocess ▸ Features and on Study design ③,
and shown on Explore ▸ Features; a feature set says what it was computed with in the same words. They are
``viz.views.features.CONFIG_WORDS``, and a label written a second time anywhere in
``riseup/viz`` or ``riseup/dashboard`` is refused here, since two copies drift.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import riseup.dashboard as _dashboard_package
import riseup.viz as _viz_package
from riseup.viz.views import features

VIZ_ROOT = pathlib.Path(_viz_package.__file__).parent
DASHBOARD_ROOT = pathlib.Path(_dashboard_package.__file__).parent
THE_MAP = VIZ_ROOT / "views" / "features.py"

#: The agreed labels, by ``config.json`` key.
LABELS: dict[str, str] = {
    "epoch_length_s": "Resolution",
    "length": "Window length (days)",
    "step_size": "Window step (days)",
    "max_gap_days": "Longest gap bridged (days)",
}


def test_the_map_holds_the_agreed_labels_and_definitions():
    assert {key: features.CONFIG_WORDS[key][0] for key in LABELS} == LABELS
    assert features.CONFIG_WORDS["epoch_length_s"][1] == (
        "How often the signal has a value: at 1-minute resolution, one value per minute, so 1,440 values a day. "
        "Each value summarises the device's own, much faster measurements over that minute.")
    assert features.CONFIG_WORDS["length"][1] == "How many whole days one window covers."
    assert features.CONFIG_WORDS["step_size"][1] == (
        "How many days after one window starts the next one starts. Equal to the window length: back to back. "
        "Shorter: the windows overlap.")
    assert features.CONFIG_WORDS["max_gap_days"][1].startswith(
        "The longest run of days with no recording that still counts as one continuous stretch. A longer gap ends "
        "the stretch, and no window crosses it. 0 bridges no gap.")


def _modules() -> list[pathlib.Path]:
    return sorted(p for root in (VIZ_ROOT, DASHBOARD_ROOT) for p in root.rglob("*.py") if p != THE_MAP)


def _writes_a_label(text: str) -> bool:
    """A string that is one of the labels, or holds one of the ``(days)`` labels, or names the resolution with a
    unit in brackets (``Resolution (seconds)``)."""
    text = text.strip()
    if text in LABELS.values() or text.startswith(LABELS["epoch_length_s"] + " ("):
        return True
    return any(label in text for label in LABELS.values() if label.endswith("(days)"))


def _literals(path: pathlib.Path) -> list[str]:
    """Every string constant of the module, docstrings and other bare string statements left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bare = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in bare]


def test_there_are_modules_to_check():
    assert len(_modules()) > 20


@pytest.mark.parametrize("path", _modules(), ids=lambda p: str(p.relative_to(VIZ_ROOT.parent)))
def test_no_other_module_writes_a_window_setting_label(path: pathlib.Path):
    found = [text for text in _literals(path) if _writes_a_label(text)]
    assert not found, (f"{path.name} writes {found}: read the label from viz.views.features.CONFIG_WORDS, the one "
                       "map of the window settings' words")


def test_the_resolution_help_explains_the_resolutions_offered():
    """🛑 The help explains the resolutions offered: with only 1 hour offered, it never explains 1-minute data."""
    assert features.resolution_words([3600]) == (
        "How often the signal has a value: at 1-hour resolution, one value per hour, so 24 values a day. Each value "
        "summarises the device's own, much faster measurements over that hour.")
    assert features.resolution_words([60]) == features.CONFIG_WORDS["epoch_length_s"][1]  # the definition's example
    both = features.resolution_words([3600, 60])
    assert "1-minute resolution" in both and "1-hour resolution" in both and both.endswith("over that time.")
    assert features.resolution_words([]) == features.CONFIG_WORDS["epoch_length_s"][1]
