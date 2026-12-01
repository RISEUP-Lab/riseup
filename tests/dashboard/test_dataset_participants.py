"""The Dataset tab's participants explorer, rendered through ``AppTest``.

The stranger root from ``tests/viz/_fixtures`` throughout: no real data, no
browser. The judgements themselves are tested in ``tests/viz``; these check
that the page shows them, and that saving writes where it should.
"""

from __future__ import annotations

import json
import pathlib
import sys

from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import state
from riseup.viz.views import cohort

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))
KEY = "riseup.dataset.participants"


def _run(root: pathlib.Path, view: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = "Dataset"
    app.session_state[f"{KEY}.view"] = view
    app.session_state[state.ROOT_KEY] = str(root)
    app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    assert not app.exception, app.exception
    return app


def _root(tmp_path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(fx.write_root(tmp_path / "nk"))


def _captions(app: AppTest) -> str:
    return "\n".join(c.value for c in app.caption)


# --- file preview ------------------------------------------------------------


def test_the_preview_hides_free_text_and_names_it(tmp_path):
    app = _run(_root(tmp_path), "File preview")
    shown = list(app.dataframe[0].value.columns)
    assert fx.FREE_TEXT_COLUMN not in shown
    assert fx.MOSTLY_SHORT_FREE_TEXT_COLUMN not in shown
    assert "2 free-text column(s) hidden" in _captions(app)
    assert fx.FREE_TEXT_COLUMN in _captions(app)


def test_the_free_text_toggle_shows_it(tmp_path):
    app = _run(_root(tmp_path), "File preview")
    app.toggle(key=f"{KEY}.show_free_text").set_value(True).run()
    assert fx.FREE_TEXT_COLUMN in list(app.dataframe[0].value.columns)


def test_the_preview_shows_the_file_as_supplied(tmp_path):
    app = _run(_root(tmp_path), "File preview")
    assert "participant_id" in list(app.dataframe[0].value.columns)
    assert len(app.dataframe[0].value) == 6  # the whole file: fewer rows than the default 10


# --- all columns ----------------------------------------------------------------


def test_every_column_is_named_in_plain_words(tmp_path):
    app = _run(_root(tmp_path), "All columns")
    table = app.dataframe[0].value
    assert set(table["Kind"]) <= set(cohort.CLASS_LABELS.values())
    assert "studienarm" in set(table["Column"])


def test_empty_and_constant_columns_are_folded_and_counted(tmp_path):
    app = _run(_root(tmp_path), "All columns")
    shown = set(app.dataframe[0].value["Column"])
    assert "rauchstatus" not in shown and "serum_marker" not in shown
    toggle = app.toggle(key=f"{KEY}.show_folded")
    assert "Show the 3 empty or same-for-everyone columns" == toggle.label
    toggle.set_value(True).run()
    assert {"rauchstatus", "serum_marker"} <= set(app.dataframe[0].value["Column"])


# --- one column ------------------------------------------------------------------


def _images(app: AppTest) -> int:
    return len(app.get("image"))


def test_the_first_ranked_column_is_drawn_by_default(tmp_path):
    root = _root(tmp_path)
    app = _run(root, "One column")
    frame = fx.make_participants(fx.participant_ids(6))
    top = cohort.profile_participants(frame).columns["column"].iloc[0]
    assert app.selectbox(key=f"{KEY}.column").value == top
    assert any(" of 6 people" in c.value for c in app.caption)
    assert any("Save to" in b.label for b in app.button)


def test_a_file_with_one_row_per_person_offers_no_count_switch(tmp_path):
    app = _run(_root(tmp_path), "One column")
    assert not [s for s in app.get("button_group") if "Count" in str(s.proto.label)]


def test_a_long_file_can_be_counted_over_visits(tmp_path):
    """Several rows per person: the switch is offered, and the page says what it counted."""
    root = pathlib.Path(fx.write_root(tmp_path / "nk", n_visits=3))
    app = _run(root, "One column")
    assert any("Count" in str(s.proto.label) for s in app.get("button_group"))
    assert any(" of 6 people" in c.value for c in app.caption)

    app.session_state[f"{KEY}.count"] = cohort.COUNT_VISITS
    app.run()
    assert not app.exception
    assert any(" of 18 visits" in c.value for c in app.caption)
    assert any("each visit counts once" in c.value.lower() for c in app.caption)


def test_a_free_text_column_says_why_it_has_no_figure(tmp_path):
    app = _run(_root(tmp_path), "One column")
    with_figure = _images(app)
    app.selectbox(key=f"{KEY}.column").select(fx.FREE_TEXT_COLUMN).run()
    assert not app.exception
    assert any("free text" in i.value for i in app.info)
    assert _images(app) == with_figure - 1
    assert not any("Save to" in b.label for b in app.button)


def _save(app: AppTest, name: str, *, replace: bool = False) -> AppTest:
    app.text_input[-1].set_value(name)
    if replace:
        app.checkbox[-1].check()
    [b for b in app.button if "Save to" in b.label][0].click().run()
    return app


def test_saving_writes_the_figure_and_its_record(tmp_path):
    root = _root(tmp_path)
    app = _run(root, "One column")
    app.selectbox(key=f"{KEY}.column").select("studienarm").run()
    _save(app, "arm_split")
    assert any(e.value.startswith("Saved") for e in app.success), [e.value for e in app.error]
    target = root / "figures" / "dataset"
    assert (target / "arm_split.png").is_file()
    record = json.loads((target / "arm_split.json").read_text(encoding="utf-8"))
    assert record["figure"] == "column_distribution"
    assert record["inputs"]["column"] == "studienarm"
    assert record["source"]["fingerprint"].startswith("sha256:")


def test_the_same_figure_saved_in_a_second_format_adds_that_format(tmp_path):
    """A PDF, then the same figure as a PNG under the same name, is never refused as "already saved"."""
    root = _root(tmp_path)
    app = _run(root, "One column")
    app.selectbox(key=f"{KEY}.column").select("studienarm").run()
    app.pills[-1].set_value(["PDF"])
    _save(app, "arm_split")
    app.pills[-1].set_value(["PNG"])
    _save(app, "arm_split")
    assert not any("already saved" in w.value for w in app.warning)
    target = root / "figures" / "dataset"
    assert (target / "arm_split.pdf").is_file() and (target / "arm_split.png").is_file()
    assert json.loads((target / "arm_split.json").read_text(encoding="utf-8"))["formats"] == ["png", "pdf"]
    _save(app, "arm_split")
    [said] = [w.value for w in app.warning if "already saved" in w.value]
    assert "as PNG" in said


def test_saving_twice_under_one_name_is_refused_then_replaced_on_request(tmp_path):
    root = _root(tmp_path)
    app = _run(root, "One column")
    app.selectbox(key=f"{KEY}.column").select("studienarm").run()
    _save(app, "arm_split")
    _save(app, "arm_split")
    assert any("already saved" in w.value for w in app.warning)
    _save(app, "arm_split", replace=True)
    assert any(e.value.startswith("Saved") for e in app.success)


def test_a_bad_name_is_explained_not_raised(tmp_path):
    app = _run(_root(tmp_path), "One column")
    _save(app, "my figure")
    assert not app.exception
    assert any("can use only" in e.value for e in app.error)
