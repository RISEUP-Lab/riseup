"""Explore ▸ Recording on the longitudinal demo a new user makes: it opens on someone with a valid day.

The demo's first person in id order is one of its quality cases, with no pulse sensor and so no valid day; the
first view of a new user's first dataset should not be the one recording with nothing to show
(``riseup.viz.views.recording.opening_participant``).
"""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("streamlit")  # the dashboard extra: the demo itself needs none of it

from streamlit.testing.v1 import AppTest  # noqa: E402

from riseup.dashboard import cli  # noqa: E402
from riseup.dashboard import state  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from riseup.viz.views import recording  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))
PICKER = "riseup.explore.participant"


def _open(root: pathlib.Path) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = "Explore"
    app.session_state[state.ROOT_KEY] = str(root)
    app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    assert not app.exception, app.exception
    return app


def _valid_days(root: pathlib.Path) -> dict[str, int]:
    daily = canonical.read_canonical_tables(root, tables=["daily"], columns=["is_valid_day"])["daily"]
    return daily.groupby("participant_id")["is_valid_day"].sum().astype(int).to_dict()


def test_recording_opens_on_the_first_person_with_a_valid_day(default_root):
    valid = _valid_days(default_root)
    app = _open(default_root)
    picker = app.selectbox(key=PICKER)
    options = list(picker.options)

    # The list is the store's, in its order, everyone in it; only the opening choice moved.
    assert tuple(options) == recording.list_participants(default_root, epoch_length_s=3600)
    assert valid.get(options[0], 0) == 0, "the demo's first person was expected to have no valid day"
    opened = picker.value
    assert valid.get(opened, 0) > 0
    assert all(valid.get(p, 0) == 0 for p in options[: options.index(opened)])
    assert app.get("image"), "expected the opened person's signal figure"

    # A person the reader picks stays picked, whatever their days.
    picker.select(options[0]).run()
    app.run()
    assert not app.exception, app.exception
    assert app.selectbox(key=PICKER).value == options[0]
