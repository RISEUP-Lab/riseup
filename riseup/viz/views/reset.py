"""The words of a tab's Reset, which clears every choice on the tab after a small confirmation. **Pure.**

A researcher running several experiments in a row starts a tab afresh with it, rather than undoing each choice by
hand. What it clears is the dashboard's (``riseup.dashboard.reset``); what it never touches is said to the reader
here: the dataset stays open, and nothing saved or running changes.
"""

from __future__ import annotations

#: The button beside the tab's heading.
LABEL: str = "Reset"

#: Its tooltip.
HELP: str = "Clear every choice on this tab and start it fresh."

#: The confirmation the button opens.
CONFIRM: str = ("Clear every choice on this tab and start it fresh? Your dataset stays open, and nothing saved or "
                "running is touched.")

#: The button that resets.
CONFIRM_BUTTON: str = "Reset this tab"

#: Said on Study design's confirmation: its reset clears the Models tab too.
MODELS_TOO: str = "The Models tab is reset too, since its models were chosen for this study."

__all__ = ["CONFIRM", "CONFIRM_BUTTON", "HELP", "LABEL", "MODELS_TOO"]
