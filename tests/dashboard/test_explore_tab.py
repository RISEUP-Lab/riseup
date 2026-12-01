"""The Explore tab, rendered through ``AppTest`` on fixture roots only."""

from __future__ import annotations

import io
import json
import pathlib
import sys
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import guards
from riseup.dashboard import state
from riseup.viz.views import cohort_export as export_view
from tests._requires import needs_aou, require_aou

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))
KEY = "riseup.explore"


def _run(root: pathlib.Path | None, **session) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = "Explore"
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    for key, value in session.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception, app.exception
    return app


def test_without_a_dataset_it_points_to_the_dataset_tab():
    app = _run(None)
    assert any("Dataset" in i.value for i in app.info)


def test_the_cohort_view_says_who_is_in_the_dataset(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"), **{f"{KEY}.view": "Cohort"})
    assert any("people in the participants file" in m.value for m in app.markdown)
    assert app.dataframe


def test_a_recording_is_drawn_for_the_first_participant(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"))
    assert app.selectbox(key=f"{KEY}.participant").value == fx.RECORDING_ID
    assert app.get("image"), "expected the signal figure"
    assert list(app.multiselect(key=f"{KEY}.channels.{fx.RECORDING_ID}").value) == ["hr_avg"]


def test_only_the_overlays_this_recording_has_are_offered(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    (root / "participants.parquet").unlink()  # so no labels
    app = _run(root)
    [pills] = [p for p in app.get("button_group") if "Overlays" in str(p.proto.label)]
    offered = [o.content for o in pills.proto.options]
    assert "Labels" not in offered and "Sleep windows" in offered



def test_labels_that_cannot_be_drawn_say_why_on_the_page(tmp_path):
    """A refused label layout is shown on the page, with the column it lacks, not only carried by the view."""
    import pandas as pd

    root = fx.write_recording_root(tmp_path / "rec")
    supplied = pd.read_parquet(root / "participants.parquet")
    supplied.drop(columns=["label_state"]).to_parquet(root / "participants.parquet", index=False)
    app = _run(root)
    assert any("Labels are not shown" in w.value and "label_state" in w.value for w in app.warning)

def test_choosing_a_session_moves_the_window_to_it(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root)
    picker = app.selectbox(key=f"{KEY}.session.{fx.RECORDING_ID}")
    # One session is always picked, the first to begin with: there is no "All sessions".
    assert picker.value == "ses-01"
    assert list(picker.options) and not any("All sessions" in o for o in picker.options)
    picker.select("ses-02").run()
    assert not app.exception
    start = app.date_input(key=f"{KEY}.start.{fx.RECORDING_ID}.ses-02.20260510").value
    assert str(start) == "2026-05-10"


def test_the_actigram_explains_how_to_read_it(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"), **{f"{KEY}.recording_view": "Actigram"})
    assert any("Each row is one day" in m.value for m in app.markdown)


def test_a_stale_store_is_refused_not_drawn(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk", stale=True))
    assert any("being rebuilt" in w.value for w in app.warning)
    assert not app.get("image")


def test_a_root_with_no_store_says_so(tmp_path):
    app = _run(fx.write_root(tmp_path / "nk", with_store=False))
    assert any("no canonical tables" in i.value for i in app.info)


def test_saving_a_signal_figure_lands_in_the_participants_folder(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root)
    [b for b in app.button if "Save to" in b.label][0].click().run()
    assert any(s.value.startswith("Saved") for s in app.success), [e.value for e in app.error]
    folder = root / "figures" / "recording" / fx.RECORDING_ID
    sidecars = list(folder.glob("*.json"))
    assert len(sidecars) == 1
    record = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert record["figure"] == "signal"
    assert record["participant_id"] == fx.RECORDING_ID
    tables = {t["table"]: t for t in record["source"]["tables"]}
    assert tables["epochs"]["file"] == "wearables/epochs/epoch_3600s.parquet"
    assert all(t["fingerprint"].startswith("sha256:") for t in tables.values())
    assert str(tmp_path) not in sidecars[0].read_text(encoding="utf-8")  # no absolute path in a record


def test_the_actigram_and_coverage_views_draw(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    for view in ("Actigram", "Coverage"):
        app = _run(root, **{f"{KEY}.recording_view": view})
        assert app.get("image"), view


def test_coverage_blocks_wait_for_a_chosen_budget(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.recording_view": "Coverage"})
    assert app.selectbox(key=f"{KEY}.coverage_budget").value is None
    app.selectbox(key=f"{KEY}.coverage_budget").select(7).run()
    assert not app.exception


def test_saving_an_actigram_records_its_scale(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.recording_view": "Actigram"})
    [b for b in app.button if "Save to" in b.label][0].click().run()
    assert any(s.value.startswith("Saved") for s in app.success), [e.value for e in app.error]
    record = json.loads(next((root / "figures" / "recording" / fx.RECORDING_ID).glob("actigram_*.json")).read_text(encoding="utf-8"))
    assert record["inputs"]["scale"]["kind"] == "percentile"
    assert record["inputs"]["channel"] == "hr_avg"


# --- Sleep, Features, Quality checks ----------------------------------------------------


def test_the_sleep_view_draws_the_diary_and_the_measures(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"), **{f"{KEY}.recording_view": "Sleep"})
    assert len(app.get("image")) == 2
    assert any("night" in m.value and "passed the night checks" in m.value for m in app.markdown)


def test_the_features_view_says_when_no_set_exists(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"), **{f"{KEY}.recording_view": "Features"})
    assert any("No window-level features" in i.value for i in app.info)


def test_the_features_view_draws_a_set_with_its_window_checks(tmp_path):
    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "rec"))
    app = _run(root, **{f"{KEY}.recording_view": "Features",
                        "riseup.explore.features.set": fx.FEATURE_SLUG})
    assert app.get("image")
    # The first session, ses-01, opens: three windows, one of them usable.
    assert any(m.value.startswith("3 windows") and "usable in 1" in m.value for m in app.markdown)


def test_a_set_that_never_asked_the_rhythm_question_says_so(tmp_path):
    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "rec"))
    app = _run(root, **{f"{KEY}.recording_view": "Features",
                        "riseup.explore.features.set": fx.NOT_APPLICABLE_SLUG})
    # The sentence Models says too (``features.not_calculated_words``), then Explore's own tail.
    assert any(i.value.startswith("This feature set has no circadian features") and
               "That was a choice made when the set was computed" in i.value for i in app.info)


def test_the_quality_view_says_when_there_is_no_record(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"),
               **{f"{KEY}.recording_view": "Quality checks"})
    assert any("no quality record" in i.value for i in app.info)


def test_the_quality_view_says_a_missing_record_of_tables_rise_up_built_is_a_build_that_did_not_finish(tmp_path):
    from riseup.preprocessing.io import canonical

    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.recording_view": "Quality checks"})
    [brought] = [i.value for i in app.info if "no quality record" in i.value]
    assert "tables brought ready-made usually have none" in brought

    built_root = fx.write_recording_root(tmp_path / "built")  # another root: the first one's reads are cached
    canonical.start_build(built_root, command="x", overwrite=True)
    app = _run(built_root, **{f"{KEY}.recording_view": "Quality checks"})
    [built] = [i.value for i in app.info if "no quality record" in i.value]
    assert "RISE UP built these tables" in built and "the last build did not finish" in built
    assert "ready-made" not in built and "**Preprocess**" in built


def test_the_quality_view_says_a_build_that_wrote_no_record_for_anyone_left_nothing_missing(tmp_path):
    """🛑 The modelling demo's tables (built by RISE UP, with no original recordings) are never said to lack every
    record because a build did not finish, with a rebuild the Preprocess tab cannot offer."""
    import shutil

    from riseup.preprocessing.io import canonical

    root = fx.write_recording_root(tmp_path / "none")
    canonical.finish_build(root, canonical.start_build(root, command="x", overwrite=True))
    app = _run(root, **{f"{KEY}.recording_view": "Quality checks"})
    [words] = [i.value for i in app.info if "no quality record" in i.value]
    assert "wrote no quality record for any recording, so nothing is missing" in words
    assert "did not finish" not in words and "Rebuild" not in words

    # The same finished build, with another recording's record beside it: this one is missing.
    other = fx.write_recording_root(tmp_path / "others")
    canonical.finish_build(other, canonical.start_build(other, command="x", overwrite=True))
    record = fx.write_qc_record(other)
    shutil.move(record, canonical.qc_path(other, "sub-someone-else"))
    app = _run(other, **{f"{KEY}.recording_view": "Quality checks"})
    [words] = [i.value for i in app.info if "no quality record" in i.value]
    assert "most likely means a build did not finish" in words and "nothing is missing" not in words


def test_the_quality_view_shows_the_record(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    fx.write_qc_record(root)
    app = _run(root, **{f"{KEY}.recording_view": "Quality checks"})
    assert any("At a glance" in m.value for m in app.markdown)
    assert app.get("dataframe")


def test_saving_a_feature_figure_records_the_sets_config(tmp_path):
    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "rec"))
    app = _run(root, **{f"{KEY}.recording_view": "Features",
                        "riseup.explore.features.set": fx.FEATURE_SLUG})
    [form_button] = [b for b in app.button if "Save to" in str(b.label)]
    form_button.click().run()
    assert not app.exception
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("*.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    params = meta.get("parameters", meta)
    text = json.dumps(params)
    assert fx.FEATURE_SLUG in text and "min_valid_days_per_window" in text
    assert "features/config" in text


# --- Explore ▸ Cohort ---------------------------------------------------------------------


def _cohort_key(name: str, root) -> str:
    return f"{KEY}.cohort.{name}.{root}"


def test_a_filter_narrows_the_recording_picker(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort", _cohort_key("label", root): "episode"})
    assert any(m.value.startswith("**1 person** matches · **1** has a recording. The Recording tab lists only that "
                                  "person.") for m in app.markdown)
    app.session_state[f"{KEY}.view"] = "Recording"
    app.run()
    assert not app.exception
    picker = app.selectbox(key=f"{KEY}.participant")
    assert list(picker.options) == [fx.RECORDING_ID]
    assert any("Filtered on the" in c.value for c in app.caption)


def test_a_value_condition_filters_people(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort", _cohort_key("columns", root): ["kohorte"]})
    values = app.multiselect(key=_cohort_key("cond.kohorte.values", root))
    values.select(values.options[0]).run()
    assert not app.exception
    assert any("people** match" in m.value for m in app.markdown)


def test_the_filter_speaks_the_dictionarys_words(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    # A measurement, so the filter offers a range: six people's whole-number ages are codes.
    supplied = pd.read_parquet(root / "participants.parquet")
    supplied["groesse_m"] = 1.5 + 0.01 * supplied.index
    supplied.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "kohorte": {"Description": "Recruiting hospital. One of three sites.",
                    "Levels": {"sued": "South", "nord": "North", "mitte": "Centre"}},
        "groesse_m": {"Description": "Height at enrolment", "Units": "m"},
    }), encoding="utf-8", newline="\n")
    app = _run(root, **{f"{KEY}.view": "Cohort",
                        _cohort_key("columns", root): ["kohorte", "groesse_m"]})
    assert any(m.value.startswith("**kohorte: Recruiting hospital**") for m in app.markdown)
    assert any(c.value == "Recruiting hospital. One of three sites." for c in app.caption)
    assert list(app.multiselect(key=_cohort_key("cond.kohorte.values", root)).options) == [
        "South", "North", "Centre"]
    assert app.slider(key=_cohort_key("cond.groesse_m.range", root)).label == "Between (m)"
    assert "search names and descriptions" in app.selectbox(key=_cohort_key("add", root)).label


def test_a_label_file_filters_people_and_shows_their_states(tmp_path):
    root = fx.write_outcome_root(tmp_path / "out", n_participants=12)
    option = f"labels/{fx.OUTCOME_LABELLING}"
    app = _run(root, **{f"{KEY}.view": "Cohort", _cohort_key("columns", root): [option]})
    assert any(m.value.startswith(f"**{fx.OUTCOME_LABELLING}** · label file") for m in app.markdown)
    states = app.multiselect(key=_cohort_key(f"cond.{option}.states", root))
    states.select(fx.CODE_MANIC).run()
    assert not app.exception
    assert any("people** match" in m.value for m in app.markdown)
    [table] = app.dataframe
    assert f"{fx.OUTCOME_LABELLING} (label file)" in table.value.columns
    assert table.value[f"{fx.OUTCOME_LABELLING} (label file)"].str.contains(fx.CODE_MANIC).all()


def test_the_filter_survives_a_look_at_the_recording_tab(tmp_path):
    # Streamlit forgets a widget it did not draw, and the Cohort sub-tab is
    # drawn only while open: coming back used to find the condition emptied
    # and the filter silently gone.
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort", _cohort_key("columns", root): ["kohorte"]})
    values = app.multiselect(key=_cohort_key("cond.kohorte.values", root))
    chosen = values.options[0]
    values.select(chosen).run()
    for view in ("Recording", "Cohort"):
        app.session_state[f"{KEY}.view"] = view
        app.run()
        assert not app.exception
    assert list(app.multiselect(key=_cohort_key("cond.kohorte.values", root)).value) == [chosen]
    assert any("people** match" in m.value for m in app.markdown)
    assert not app.warning
    app.session_state[f"{KEY}.view"] = "Recording"
    app.run()
    assert any("Filtered on the" in c.value for c in app.caption)


def test_measuring_draws_the_summaries_and_saves_into_the_cohort_folder(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    [measure] = [b for b in app.button if "Measure" in str(b.label)]
    measure.click().run()
    assert not app.exception
    assert app.get("image"), "expected the distribution figure"
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    assert not app.exception
    assert list((root / "figures" / "cohort").glob("*.json"))


def test_a_split_by_a_visit_column_measures_each_session(tmp_path):
    root = fx.write_outcome_root(tmp_path / "out", n_participants=12)
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    [measure] = [b for b in app.button if "Measure" in str(b.label)]
    measure.click().run()
    split = app.selectbox(key=_cohort_key("group", root))
    assert any(o.startswith("geschlecht") for o in split.options)
    split.set_value("geschlecht").run()
    assert not app.exception
    assert app.get("image")
    assert not any("no session can be matched" in c.value for c in app.caption)


def test_a_gap_choice_adds_each_persons_longest_stretch(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    [measure] = [b for b in app.button if "Measure" in str(b.label)]
    measure.click().run()
    [table] = app.dataframe
    assert "Signals" in table.value.columns
    assert not any(c.startswith("Longest stretch") for c in table.value.columns)
    app.selectbox(key=_cohort_key("stretch_gap", root)).set_value(1).run()
    assert not app.exception
    [table] = app.dataframe
    assert "Longest stretch, whole days (gaps up to 1 day bridged)" in table.value.columns
    show = app.selectbox(key=_cohort_key("measure_kind", root))
    show.set_value("longest_stretch_days").run()
    assert not app.exception and app.get("image")


def _zip(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_the_tables_behind_the_page_download_as_one_zip(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    assert any("Measure the recordings above to add their summaries." in m.value for m in app.markdown)
    [measure] = [b for b in app.button if "Measure" in str(b.label)]
    measure.click().run()
    app.selectbox(key=_cohort_key("stretch_gap", root)).set_value(1).run()
    assert not app.get("download_button")
    [prepare] = [b for b in app.button if b.label == "Prepare the tables"]
    prepare.click().run()
    assert not app.exception
    assert app.get("download_button")
    _, data = app.session_state[_cohort_key("extract", root)]
    files = _zip(data)
    assert {export_view.PARTICIPANTS_FILE, export_view.PER_PERSON_FILE, export_view.PER_SESSION_FILE,
            export_view.COLUMNS_FILE, export_view.ABOUT_FILE} <= set(files)
    about = json.loads(files[export_view.ABOUT_FILE])
    assert about["longest_stretch_max_gap_days"] == 1
    assert fx.FREE_TEXT_COLUMN in about["free_text_withheld"]
    assert fx.FREE_TEXT_COLUMN.encode() not in files[export_view.PARTICIPANTS_FILE].splitlines()[0]
    # Asking for the free text changes the tables, so they are prepared again.
    app.checkbox(key=_cohort_key("extract_free_text", root)).check().run()
    assert not app.get("download_button")
    [prepare] = [b for b in app.button if b.label == "Prepare the tables"]
    prepare.click().run()
    _, data = app.session_state[_cohort_key("extract", root)]
    assert fx.FREE_TEXT_COLUMN.encode() in _zip(data)[export_view.PARTICIPANTS_FILE].splitlines()[0]
    assert not (root / "extracts").exists()


def test_on_a_governed_root_the_tables_are_saved_into_the_dataset_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "is_governed_root", lambda r: True)
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    assert any(c.value == export_view.GOVERNED_WORDS for c in app.caption)
    assert not [b for b in app.button if b.label == "Prepare the tables"]
    [save] = [b for b in app.button if str(b.label) == "Save to extracts/cohort/"]
    save.click().run()
    assert not app.exception
    [written] = (root / "extracts" / "cohort").glob("*.zip")
    files = _zip(written.read_bytes())
    assert export_view.PARTICIPANTS_FILE in files and export_view.PER_PERSON_FILE not in files
    assert any(f"extracts/cohort/{written.name}" in s.value for s in app.success)
    [save] = [b for b in app.button if str(b.label) == "Save to extracts/cohort/"]
    save.click().run()
    assert any("already saved" in w.value for w in app.warning)


def test_a_root_without_a_participants_file_lists_the_store(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    (root / "participants.parquet").unlink()
    app = _run(root, **{f"{KEY}.view": "Cohort"})
    assert any("no participants file" in m.value for m in app.markdown)
    assert app.dataframe


def test_opening_a_person_from_the_cohort_selects_them_and_their_session(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{
        f"{KEY}.view": "Recording",
        f"{KEY}.open_participant": fx.RECORDING_ID,
        f"{KEY}.open_session": (fx.RECORDING_ID, "ses-02"),
    })
    assert app.selectbox(key=f"{KEY}.participant").value == fx.RECORDING_ID
    assert app.selectbox(key=f"{KEY}.session.{fx.RECORDING_ID}").value == "ses-02"


# --- comparing -----------------------------------------------------------------------------


def _compare(root, view: str = "Signal", **extra) -> AppTest:
    return _run(root, **{f"{KEY}.compare": True, f"{KEY}.recording_view": view, **extra})


def test_two_sessions_of_one_person_can_be_compared(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{
        f"{KEY}.session.{fx.RECORDING_ID}": "ses-01",
        f"{KEY}.slot2.participant": fx.RECORDING_ID,
        f"{KEY}.slot2.session": "ses-02",
    })
    assert app.get("image")
    assert any("same in every panel" in c.value for c in app.caption)


def test_compare_opens_the_main_person_by_the_key_the_cohort_view_declares():
    """``fill_slots`` writes ``explore_cohort.OPEN_PARTICIPANT_KEY``, the key ``explore.py`` pops, never its own spelling."""
    import ast
    import inspect

    from riseup.dashboard.tabs import explore_compare

    spelled = [n.value for n in ast.walk(ast.parse(inspect.getsource(explore_compare)))
               if isinstance(n, ast.Constant) and isinstance(n.value, str) and "open_participant" in n.value]
    assert not spelled, spelled


def test_a_slot_never_shows_what_another_already_shows(tmp_path):
    # NK-01 · ses-01 twice: the second slot moves to the session nobody shows.
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{f"{KEY}.session.{fx.RECORDING_ID}": "ses-01",
                            f"{KEY}.slot2.participant": fx.RECORDING_ID,
                            f"{KEY}.slot2.session": "ses-01"})
    assert app.session_state[f"{KEY}.slot2.participant"] == fx.RECORDING_ID
    assert app.selectbox(key=f"{KEY}.slot2.session").value == "ses-02"
    assert [o.split(" · ")[0] for o in app.selectbox(key=f"{KEY}.slot2.session").options] == ["ses-02"]
    assert not any("twice" in w.value for w in app.warning)
    assert app.get("image")
    main = app.selectbox(key=f"{KEY}.session.{fx.RECORDING_ID}")
    assert [o.split(" · ")[0] for o in main.options] == ["ses-01"]
    # 🛑 The other slots are never "Person 2" with undated sessions: each is marked as the first is, and its
    # sessions are dated as the main picker dates them.
    assert any(m.value.startswith("① **") for m in app.markdown) and any(m.value == "②" for m in app.markdown)
    assert app.selectbox(key=f"{KEY}.slot2.participant").label == "② Person"
    [dated] = app.selectbox(key=f"{KEY}.slot2.session").options
    assert dated.startswith("ses-02 · ") and " to " in dated
    # A third slot is not offered NK-01, who has no session left to give it.
    [add] = [b for b in app.button if "Add a person" in str(b.label)]
    add.click().run()
    assert not app.exception
    assert fx.RECORDING_ID not in app.selectbox(key=f"{KEY}.slot3.participant").options


def test_a_typed_slot_that_repeats_the_main_one_is_refused_not_replaced(tmp_path, monkeypatch):
    from riseup.dashboard.tabs import explore

    monkeypatch.setattr(explore, "PICKER_MAX", 0)
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{f"{KEY}.participant_typed": "NK-02",
                            f"{KEY}.slot2.participant": "NK-02"})
    assert app.text_input(key=f"{KEY}.slot2.participant").value == "NK-02"
    assert any("NK-02 is in the comparison twice" in w.value for w in app.warning)
    assert not app.get("image")


def test_compare_these_sessions_fills_the_slots_with_them(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root)
    assert not app.toggle(key=f"{KEY}.compare").value
    button = app.button(key=f"{KEY}.compare_sessions")
    assert button.proto.type != "tertiary"  # a clear button, beside the switch
    button.click().run()
    assert not app.exception
    assert app.toggle(key=f"{KEY}.compare").value
    assert app.selectbox(key=f"{KEY}.session.{fx.RECORDING_ID}").value == "ses-01"
    assert app.session_state[f"{KEY}.slot2.participant"] == fx.RECORDING_ID
    assert app.selectbox(key=f"{KEY}.slot2.session").value == "ses-02"
    assert app.get("image")
    # While comparing, the switch is on and the button has done its work.
    assert not [b for b in app.button if b.label == "Compare these sessions"]


def test_the_other_sessions_of_the_person_fill_the_free_slots(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{f"{KEY}.session.{fx.RECORDING_ID}": "ses-01"})
    assert app.session_state[f"{KEY}.slot2.participant"] != fx.RECORDING_ID
    app.button(key=f"{KEY}.add_sessions").click().run()
    assert not app.exception
    assert app.session_state[f"{KEY}.n_slots"] == 3
    assert app.session_state[f"{KEY}.slot3.participant"] == fx.RECORDING_ID
    assert app.selectbox(key=f"{KEY}.slot3.session").value == "ses-02"
    # Every session is in now, so the button is gone.
    assert not [b for b in app.button if "other sessions" in str(b.label)]


def test_the_cohort_compare_opens_each_person_on_one_session(tmp_path):
    # The Cohort tab's Compare names people, not sessions: NK-01 opens on its first.
    from riseup.dashboard.tabs import explore_cohort

    root = fx.write_recording_root(tmp_path / "rec")
    app = _run(root, **{f"{KEY}.view": "Recording", f"{KEY}.compare": True,
                        explore_cohort.OPEN_PARTICIPANT_KEY: "NK-02",
                        f"{KEY}.n_slots": 2, f"{KEY}.slot2.participant": fx.RECORDING_ID})
    assert app.session_state[f"{KEY}.slot2.participant"] == fx.RECORDING_ID
    assert app.selectbox(key=f"{KEY}.slot2.session").value == "ses-01"
    assert app.get("image") and not app.warning


def test_a_person_with_one_session_gets_no_session_choice(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"), **{f"{KEY}.participant": "NK-02"})
    assert not [b for b in app.selectbox if b.label.startswith("Session")]
    assert not [b for b in app.button if b.label == "Compare these sessions"]
    assert app.get("image")


def test_the_session_chosen_is_what_every_view_but_coverage_shows(tmp_path):
    # Both fixture nights are in ses-01, so ses-02 has none.
    root = fx.write_recording_root(tmp_path / "rec")
    chosen = {f"{KEY}.session.{fx.RECORDING_ID}": "ses-02"}
    app = _run(root, **chosen, **{f"{KEY}.recording_view": "Sleep"})
    assert any("no nights with a sleep window in session ses-02" in i.value for i in app.info)
    app = _run(root, **chosen, **{f"{KEY}.recording_view": "Coverage"})
    assert any("Coverage shows all 2 of NK-01's sessions together" in c.value for c in app.caption)
    app = _run(root, **chosen, **{f"{KEY}.recording_view": "Actigram"})
    [b for b in app.button if "Save to" in b.label][0].click().run()
    record = json.loads(next((root / "figures" / "recording" / fx.RECORDING_ID)
                             .glob("actigram_*.json")).read_text(encoding="utf-8"))
    assert record["inputs"]["session_id"] == "ses-02"


def _long_root(tmp_path, n_days=120):
    """A store whose people each have ``n_days`` of hourly epochs: too long to draw whole (built through All of Us)."""
    require_aou()
    from tests.preprocessing.datasets.aou.conftest import build_local_root
    import riseup.run.aou as aou

    root = build_local_root(tmp_path / "aou", n_persons=3, n_days=n_days, persons_per_shard=3)
    assert aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage",
                     "--no-qc", "--batch-size", "3"]) == 0
    return root


@needs_aou
def test_a_long_recording_opens_on_its_first_eight_weeks_and_coverage_shades_them(tmp_path):
    root = _long_root(tmp_path)
    app = _run(root, **{f"{KEY}.recording_view": "Actigram"})
    length = app.session_state[f"{KEY}.dates_length"]
    assert length == 56
    assert not [b for b in app.selectbox if b.label.startswith("Session")]  # All of Us has none
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    pid = app.selectbox(key=f"{KEY}.participant").value
    record = json.loads(next((root / "figures" / "recording" / pid).glob("actigram_*.json")).read_text(encoding="utf-8"))
    first = pd.Timestamp(record["inputs"]["dates"]["from"])
    assert pd.Timestamp(record["inputs"]["dates"]["to"]) - first == pd.Timedelta(days=55)

    app.session_state[f"{KEY}.recording_view"] = "Coverage"
    app.run()
    assert any("yellow band" in c.value for c in app.caption)
    # The whole recording is one choice away, and then nothing is shaded.
    app.session_state[f"{KEY}.dates_length"] = 0
    app.run()
    assert not app.exception and not any("yellow band" in c.value for c in app.caption)


def test_a_short_recording_gets_no_dates_choice(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"))
    assert not [s for s in app.get("button_group") if "Length" in str(s.proto.label)]
    assert f"{KEY}.dates_length" not in app.session_state


@needs_aou
def test_comparing_long_recordings_shares_the_length_and_each_keeps_its_start(tmp_path):
    root = _long_root(tmp_path)
    app = _compare(root, "Coverage", **{f"{KEY}.dates_length": 28})
    assert not app.exception
    assert any("4 weeks (chosen above)" in c.value for c in app.caption)
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    pid = app.selectbox(key=f"{KEY}.participant").value
    sidecar = next((root / "figures" / "recording" / pid).glob("compare_coverage*.json"))
    slots = json.loads(sidecar.read_text(encoding="utf-8"))["inputs"]["slots"]
    for slot in slots:
        dates = slot["dates"]
        assert pd.Timestamp(dates["to"]) - pd.Timestamp(dates["from"]) == pd.Timedelta(days=27)


def test_the_comparison_can_be_set_side_by_side(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, "Actigram")
    layout = app.get("button_group")
    assert any("One above the other" in str(b.proto.options) for b in layout)
    app.session_state[f"{KEY}.compare.layout"] = "side_by_side"
    app.run()
    assert not app.exception and app.get("image")
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("compare_actigram*.json")
    assert json.loads(sidecar.read_text(encoding="utf-8"))["inputs"]["layout"] == "side_by_side"


def test_the_actigram_comparison_forces_the_fixed_scale(tmp_path):
    app = _compare(fx.write_recording_root(tmp_path / "rec"), "Actigram")
    assert any("same fixed one for everyone" in c.value for c in app.caption)


def test_raw_signal_and_quality_checks_say_how_to_see_them(tmp_path):
    for view in ("Raw signal", "Quality checks"):
        app = _compare(fx.write_recording_root(tmp_path / view), view)
        assert any("Switch **Compare**" in i.value for i in app.info)


def test_the_sub_tabs_run_in_their_fixed_order(tmp_path):
    app = _run(fx.write_recording_root(tmp_path / "rec"))
    labels = [t.label for t in app.tabs]
    labels = labels[labels.index("Signal"):][:7]
    assert labels == ["Signal", "Actigram", "Coverage", "Sleep", "Features", "Raw signal",
                      "Quality checks"]


def test_two_sessions_compare_on_coverage_as_one_timeline(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, "Coverage", **{
        f"{KEY}.session.{fx.RECORDING_ID}": "ses-01",
        f"{KEY}.slot2.participant": fx.RECORDING_ID,
        f"{KEY}.slot2.session": "ses-02",
    })
    assert any("one timeline per person" in c.value for c in app.caption)
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("compare_coverage*.json")
    assert json.loads(sidecar.read_text(encoding="utf-8"))["inputs"]["timelines"] == [fx.RECORDING_ID]


def test_sleep_compares_on_shared_scales(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, "Sleep", **{f"{KEY}.slot2.participant": "NK-02"})
    assert not app.exception
    assert app.get("image")
    assert any("same in every panel" in c.value for c in app.caption)
    saves = [b for b in app.button if "Save to" in str(b.label)]
    assert len(saves) == 2  # the diaries and the measures
    saves[1].click().run()
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("compare_sleep*.json")
    inputs = json.loads(sidecar.read_text(encoding="utf-8"))["inputs"]
    assert [s["participant_id"] for s in inputs["slots"]] == [fx.RECORDING_ID, "NK-02"]
    assert inputs["value_ranges"]


def test_features_compare_on_shared_scales(tmp_path):
    root = fx.write_feature_sets(fx.write_recording_root(tmp_path / "rec"))
    app = _compare(root, "Features", **{
        f"{KEY}.session.{fx.RECORDING_ID}": "ses-01",
        f"{KEY}.slot2.participant": fx.RECORDING_ID,
        f"{KEY}.slot2.session": "ses-02",
        "riseup.explore.features.compare.set": fx.FEATURE_SLUG,
    })
    assert not app.exception
    assert app.get("image")
    assert any("same in every panel" in c.value for c in app.caption)
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("compare_features*.json")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    assert record["inputs"]["feature_set"] == fx.FEATURE_SLUG
    assert [s["session_id"] for s in record["inputs"]["slots"]] == ["ses-01", "ses-02"]
    assert any(t["table"].startswith("features/") for t in record["source"]["tables"])


def test_a_slot_can_be_added_and_removed(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root)
    [add] = [b for b in app.button if "Add a person" in str(b.label)]
    add.click().run()
    assert app.session_state[f"{KEY}.n_slots"] == 3
    app.button(key=f"{KEY}.slot2.remove").click().run()
    assert not app.exception and app.session_state[f"{KEY}.n_slots"] == 2


def test_a_new_slot_opens_on_somebody_not_already_compared(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root)
    [add] = [b for b in app.button if "Add a person" in str(b.label)]
    add.click().run()
    people = [fx.RECORDING_ID, app.session_state[f"{KEY}.slot2.participant"],
              app.session_state[f"{KEY}.slot3.participant"]]
    assert len(set(people)) == 3
    assert not any("twice" in w.value for w in app.warning)


def test_a_mistyped_id_in_a_typed_slot_is_said_not_replaced(tmp_path, monkeypatch):
    # Past PICKER_MAX a slot is typed. A typo used to be overwritten with
    # another participant before the box was drawn, so the reader saw somebody
    # else's recording and no message.
    from riseup.dashboard.tabs import explore

    monkeypatch.setattr(explore, "PICKER_MAX", 0)
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{f"{KEY}.participant_typed": fx.RECORDING_ID,
                            f"{KEY}.slot2.participant": "NK-O1"})
    assert not app.exception
    assert app.text_input(key=f"{KEY}.slot2.participant").value == "NK-O1"
    assert any("NK-O1" in w.value for w in app.warning)
    # And the slot it names can still be removed.
    assert app.button(key=f"{KEY}.slot2.remove")


def test_saving_a_comparison_records_every_slot(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    app = _compare(root, **{
        f"{KEY}.session.{fx.RECORDING_ID}": "ses-01",
        f"{KEY}.slot2.participant": fx.RECORDING_ID,
        f"{KEY}.slot2.session": "ses-02",
    })
    [save] = [b for b in app.button if "Save to" in str(b.label)]
    save.click().run()
    assert not app.exception
    [sidecar] = (root / "figures" / "recording" / fx.RECORDING_ID).glob("compare_signal*.json")
    text = json.dumps(json.loads(sidecar.read_text(encoding="utf-8")))
    assert '"ses-01"' in text and '"ses-02"' in text


# --- the raw pane ------------------------------------------------------------------------


def test_a_dataset_with_no_recordings_says_there_is_nothing_underneath(tmp_path):
    # The stranger root brings tables and no sourcedata/.
    app = _run(fx.write_recording_root(tmp_path / "rec"),
               **{f"{KEY}.recording_view": "Raw signal"})
    assert any("no original recordings" in i.value for i in app.info)
    assert not app.get("image")


def test_the_raw_pane_is_refused_on_a_bucket(tmp_path, monkeypatch):
    from riseup.viz.views import preprocess as preprocess_view

    root = fx.write_recording_root(tmp_path / "rec")
    monkeypatch.setattr(preprocess_view, "is_remote", lambda r: True)
    app = _run(root, **{f"{KEY}.recording_view": "Raw signal"})
    assert any("read from this machine's disk" in i.value for i in app.info)


def test_the_raw_pane_reads_a_window_of_an_e4_session(tmp_path):
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from preprocessing.datasets.e4 import _fixtures as e4fx

    from riseup.preprocessing.io import canonical

    root = e4fx.write_root(tmp_path / "E4", hours=2.0)
    # The Recording tab needs canonical tables to pick a participant; this test
    # is about what sits *underneath* them, so they are written rather than
    # built (the E4 runner has its own tests).
    tables = fx.make_tables(["ZZZ_001"], epoch_length_s=60)
    canonical.write_canonical_tables(tables, root)
    app = _run(root, **{f"{KEY}.recording_view": "Raw signal"})
    assert not app.exception
    assert app.get("image"), "expected the raw figure"
    assert any("Every raw sample is drawn" in c.value for c in app.caption)


def test_the_raw_pane_reads_a_window_of_a_generic_layout_e4_session(tmp_path):
    # The generic layout puts E4 under sourcedata/sub-XX/ses-YY/wearable/acc.csv.
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from preprocessing.datasets.e4 import _fixtures as e4fx

    from riseup.preprocessing.io import canonical

    root = e4fx.write_release_root(tmp_path / "release", hours=2.0)
    tables = fx.make_tables(["sub-002"], epoch_length_s=60)
    canonical.write_canonical_tables(tables, root)
    app = _run(root, **{f"{KEY}.recording_view": "Raw signal"})
    assert not app.exception
    assert app.get("image"), "expected the raw figure"
    assert any("Every raw sample is drawn" in c.value for c in app.caption)
