"""The Study design tab on the stranger root, on a root missing pieces, and on a governed root.

The tab opens on the stranger root and says what is missing; a question
is designed step by step, one step on screen at a time, and handed to Models; what the reader chose is still
there after another tab was open; results per recording session are offered only where a label file places its labels on sessions; and on a
governed root the label file and split panes show their command and write nothing. The journey end to
end, through a launched experiment, is ``test_journey.py``.
"""

from __future__ import annotations

import pytest

from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import pane
from riseup.preprocessing.io import processes
from tests.dashboard import _journey as j
from tests.dashboard._journey import fx


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))


def _still(app, root) -> str:
    """What the study still needs, as the tab last stored it for Models, in the page's words; ``""`` where nothing
    is. Study design itself says it on its bar and at the foot of the step on screen."""
    from riseup.viz.views import study_design as view

    missing = j.design_missing(app, root)
    return view.missing_words(missing) if missing else ""


def _on_every_step(app, root, read) -> list:
    """``read(app)``'s items gathered on each step that can be opened, ① to the end view, the tab left on the last
    one: one step is on screen at a time."""
    out = []
    for step in j.design_steps(app, root):
        if step["open"]:
            out += list(read(j.design_step(app, root, step["number"])))
    return out


def test_without_a_dataset_study_design_and_models_point_to_the_dataset_tab():
    for tab in ("Study design", "Models"):
        assert "Dataset" in j.texts(j.run(None, tab))


def test_the_stranger_root_opens_and_says_it_has_no_label_file_and_no_split(tmp_path):
    """With no label file, the maker is in the open on ②, beside how to bring one's own; the steps after ② wait
    for it."""
    from riseup.viz.views import model as model_view

    root = fx.write_root(tmp_path / "nk")
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    texts = j.texts(j.design_step(j.ok(app), root, 2))
    assert "needs a label file of categories, and the dataset has none it can use yet" in texts
    assert list(j.by_key(app.radio, f"riseup.design.labels.way.{root}").options) == [
        "Make a label file from a column", "Use your own file"]
    assert "None yet. Make one below" not in texts
    assert not any(e.label.startswith("See this dataset's label files") for e in app.expander)
    assert model_view.OWN_LABEL_FILE_WORDS in texts and "[Label files, in full](" in texts
    assert "Still to choose: the label file (② Which labels do you want to use?);" in _still(app, root)
    assert "Still to choose: the label file." in [c.value for c in app.caption]  # at the foot of the step
    assert [step["open"] for step in j.design_steps(app, root)] == [True, True, False, False, False, False, False]


def test_a_root_without_a_participants_file_says_what_would_unlock_a_label_file(tmp_path):
    root = fx.write_root(tmp_path / "bare", with_participants=False)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    texts = j.texts(j.design_step(j.ok(app), root, 2))
    assert "can't read the participants file" in texts and "Add a participants file" in texts


def test_a_root_whose_participants_file_places_no_state_says_why(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    texts = j.texts(j.design_step(j.ok(app), root, 2))
    assert "can't place one yet" in texts and "session_id" in texts


def test_a_designed_question_is_handed_to_models_and_kept_while_another_tab_is_open(tmp_path):
    from riseup.viz.views import model as model_view
    from riseup.viz.views import models_view

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    # One step on screen at a time, under its pane's heading: the last one answered, then each in turn.
    assert [s.value for s in app.subheader] == ["⑥ How the people were recruited"]
    assert [[s.value for s in j.design_step(app, root, n).subheader] for n in range(1, 7)] == [
        ["① Which analysis do you want to run?"], ["② Which labels do you want to use?"],
        ["③ Segmentation and windowing"], ["④ Person-level or session-level results"],
        ["⑤ How this dataset is used"], ["⑥ How the people were recruited"]]
    # One-day windows set by hand, in words; and a label file exists, so the maker is in its expander.
    assert "A window per day, at 1-minute resolution; gaps are not bridged." in j.texts(j.design_step(app, root, 3))
    assert any(e.label == "See this dataset's label files, or make a new one"
               for e in j.design_step(app, root, 2).expander)
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.task["classes"] == {"a": ["a"], "b": ["b"]} and design.task["positive_class"] == "b"
    # Your study, a line per pane, each labelled by name, in a section drawn open just above the
    # page's last line; nothing is still to choose, so no yellow box.
    lines = j.summary_lines(app)
    assert lines == [
        "**Analysis**: Classification",
        "**Labels**: `z`, **a** against **b**; a high score points to **b**",
        "**Windows**: a window per day, at 1-minute resolution; gaps are not bridged",
        "**Results**: one result per recording session",
        lines[4],
        "**Recruitment**: a number chosen for each group, as in a case-control study",
    ]
    assert lines[4].startswith("**Split**: Hold-out on `mine_v1`, which splits 12 people: ")
    assert j.summary(app).label == "Your study" and j.summary_open(app)
    assert j.drawn_just_above(app, j.summary(app), j.designed_box(app))
    assert not [s.value for s in app.subheader]  # the end view asks nothing, and has no pane's heading
    assert j.missing_box(app) is None and app.session_state[f"riseup.design::missing.{root}"] == ()
    # Models opens on the same summary, closed, in place of its old sentence, above its first pane.
    j.go(app, "Models")
    assert j.summary_lines(app) == lines and not j.summary_open(app)
    assert "The question, from" not in j.texts(app)
    nodes = list(app.main)
    first_pane = next(h for h in app.subheader if h.value == "① Model selection")
    assert nodes.index(j.summary(app)) < nodes.index(first_pane)
    # Models ① states no fact of the design and draws no glossary line for it: Your study says it.
    assert "How the people are used" not in j.texts(app)
    assert model_view.GLOSSARY["hold-out"] not in j.texts(app)
    assert models_view.HOLD_OUT_SELECTION_WORDS in j.texts(app)
    assert not j.has_key(app.radio, j.models_key("classification.protocol", root))
    # Back on Study design: the step it was left on (the end view), and every choice, are still there.
    j.go(app, "Study design")
    assert j.design_step_open(app, root) == j.DESIGN_END
    assert any("The study is designed" in s.value for s in app.success)
    assert j.by_key(j.design_step(app, root, 4).radio, j.design_key("level", root)).value == "session"
    assert j.by_key(j.design_step(app, root, 5).selectbox, j.design_key("split", root)).value == "mine_v1"
    assert j.by_key(app.radio, j.design_key("used", root)).value == "hold_out"
    assert j.by_key(j.design_step(app, root, 6).radio, j.design_key("representative", root)).value == "none"
    assert j.by_key(j.design_step(app, root, 2).multiselect, j.design_key("groups.picked.z", root)).value == [
        "a", "b"]
    assert app.session_state[f"riseup.design::design.{root}"] is not None  # whichever step is on screen


def test_no_text_the_tab_shows_holds_an_em_dash(tmp_path):
    """Not one em dash on the page, on any step or on the bar, nor in the analyses' words."""
    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    j.by_key(j.design_step(app, root, 5).radio, "riseup.design.split.way." + str(root)).set_value("file").run()
    shown = _on_every_step(j.ok(app), root, lambda app: [
        j.texts(app), *(r.options for r in app.radio), *(list(r.proto.captions) for r in app.radio),
        *(s.options for s in app.selectbox), *(s.value for s in app.subheader), *(b.label for b in app.button)])
    flat = "\n".join(str(x) for part in shown for x in (part if isinstance(part, list) else [part]))
    assert "\u2014" not in flat


def test_the_level_pane_says_what_a_result_is_made_of_then_asks_then_says_how_results_are_made(tmp_path):
    """The intro, the label file's facts at once, the question with a caption under
    each level and no tooltip, and the lines on what the page does not ask for the analysis picked, with no word
    "answer"."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    d = lambda name: j.design_key(name, root)  # noqa: E731
    texts = j.texts(j.design_up_to(app, root, 4))
    assert view.level_intro(clustering=False, labelled=True, label_mode="session",
                            levels=["participant", "session"]) in [c.value for c in app.caption]
    assert "`z` labels 12 recording sessions of 12 people: 12 have one session, 0 have more. Nobody's categories " \
           "differ between their sessions." in texts
    level = j.by_key(app.radio, d("level"))
    assert level.label == view.LEVEL_QUESTION and level.value is None and not level.help
    assert list(level.options) == ["Per person", "Per recording session"]
    assert list(level.proto.captions) == [view.level_caption(lv, clustering=False, labelled=True)
                                          for lv in ("participant", "session")]
    assert "**How results are made**" in texts
    for line in view.how_results_made(compose_fixed("classes"), levels=["participant", "session"]):
        assert f"- {line}" in texts
    assert "With your groups from ②, nobody's group differs." in texts  # nobody's categories differ here
    app = j.design_classification(j.run(root, "Study design"), root, level="participant")
    shown = "\n".join(_on_every_step(app, root, lambda app: [
        j.texts(app), *(s.value for s in app.subheader), *(r.label for r in app.radio),
        *(str(o) for r in app.radio for o in r.options), *(c for r in app.radio for c in r.proto.captions)]))
    assert "answer is one row" not in shown and "One answer" not in shown and "majority vote" not in shown
    assert view.NOBODY_SEVERAL_WORDS in shown


def compose_fixed(target_kind: str) -> dict:
    from riseup.experiments import compose

    return compose.FIXED_FIELDS[target_kind]


# --- ③ segmentation and windowing ----------------------------------------------------------------------------


def _images(app) -> int:
    return len(app.get("image"))


def test_the_windows_pane_explains_itself_and_with_no_feature_set_asks_for_the_four_settings(tmp_path):
    """The intro always; on a dataset with no feature set no choice of source, the four
    settings starting empty; the sketch drawn with the worked example's settings until they are chosen; the windows
    named among what is still to choose, before the level."""
    from riseup.viz.views import features as features_view
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    d = lambda name: j.design_key(name, root)  # noqa: E731
    texts = j.texts(j.design_up_to(app, root, 3))
    assert view.SEGMENTATION_INTRO in texts
    # with no feature set, no answer is offered, so what a feature set is goes unsaid
    assert view.FEATURE_SET_EXPLAINED not in texts
    assert f"More: [{view.SEGMENTATION_LINK}](" in texts
    assert view.NO_FEATURE_SET_WORDS in texts and not j.has_key(app.radio, d("unit_source"))
    labels = {e.key: e.label for e in [*app.selectbox, *app.number_input]}
    assert [labels[d(f"unit.{k}")] for k in view.UNIT_KEYS] == [
        features_view.CONFIG_WORDS[k][0] for k in ("epoch_length_s", "length", "step_size", "max_gap_days")]
    assert all(j.by_key(app.number_input, d(f"unit.{k}")).value is None for k in ("length", "step_size",
                                                                                   "max_gap_days"))
    assert j.by_key(app.selectbox, d("unit.epoch_length_s")).value is None
    assert _images(app) == 1  # ③'s sketch; ⑤'s sketch of the designs is on its own step
    assert view.sketch_caption(length=7, step_size=1, max_gap_days=2, yours=False) in texts
    assert "Still to choose: the windows." in [c.value for c in app.caption]  # at the foot of the step
    still = _still(app, root)
    assert "the windows (③ Segmentation and windowing)" in still
    assert still.index("the windows") < still.index("the level of the results (④ ")

    j.set_windows_by_hand(app, root, length=1, step_size=1, max_gap_days=0)
    texts = j.texts(app)
    assert "A window per day, at 1-minute resolution; gaps are not bridged." in texts
    assert "These settings give" in texts
    assert view.NO_SET_MATCHES_WORDS in texts
    assert "Your settings, on an example recording." in texts and "Example settings" not in texts
    assert "the windows" not in _still(app, root)
    assert "Still to choose: the windows." not in [c.value for c in app.caption]


def test_a_feature_sets_windows_or_the_same_windows_by_hand_name_the_set(visits):
    """On a dataset with a feature set: where the settings come from is asked, nothing preselected; a set's windows
    say models can read it; the same four settings by hand name it; another gap does not."""
    from tests.models import _kept_root as kr
    from riseup.viz.views import study_design as view

    root = visits
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 3, labelling="bands", categories=("hi", "lo"),
                         positive="hi")
    source = j.by_key(app.radio, d("unit_source"))
    assert list(source.options) == list(view.WINDOWS_SOURCE_WORDS.values()) and source.value is None
    # what a feature set is, under the answer it serves, and not above the question
    assert list(source.proto.captions) == [view.FEATURE_SET_EXPLAINED, ""]
    assert view.FEATURE_SET_EXPLAINED not in [c.value for c in app.caption]
    j.use_feature_set(app, root, kr.STORE)
    picker = j.by_key(app.selectbox, d("unit_set"))
    assert list(picker.options) == [f"{kr.STORE}: Steps · 7-day windows, starting 7 days apart · at 1-hour resolution"]
    texts = j.texts(app)
    assert view.FEATURE_SET_READ_WORDS in texts
    assert "7-day windows, one after another with no overlap, at 1-hour resolution; gaps of up to 1 day are bridged." \
        in texts
    assert "Your settings, on an example recording." in texts

    j.set_windows_by_hand(app, root, epoch_length_s=3600, length=7, step_size=7, max_gap_days=1)
    assert f"The feature set `{kr.STORE}` has these windows: models can read it." in j.texts(app)
    j.by_key(app.number_input, d("unit.max_gap_days")).set_value(0).run()
    assert view.NO_SET_MATCHES_WORDS in j.texts(j.ok(app))


def test_a_feature_set_from_an_earlier_build_is_listed_marked_and_refused_once_chosen(tmp_path):
    """Marked, not hidden: a set a model refuses (``compose.refused_feature_sets``) is listed with why; chosen, it
    stays chosen, says why and what to do, and gives no windows; by hand, the same windows name it with why."""
    import json
    import pathlib

    from riseup.experiments import compose
    from riseup.preprocessing.io import canonical
    from riseup.preprocessing.io import features as features_io
    from riseup.run import labels as labels_runner
    from riseup.viz.views import model as model_view
    from riseup.viz.views import study_design as view
    from tests.models import _kept_root as kr

    root = j.e4_shaped_root(tmp_path / "visits")
    assert labels_runner.main(model_view.labels_argv(root, labelling="bands", column="punkte", mode="session",
                                                     bands="lo=:15,hi=15:")) == 0
    path = pathlib.Path(features_io.config_path(root, kr.STORE))
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, "canonical_build_id": "older"}), encoding="utf-8", newline="\n")
    canonical.finish_build(root, canonical.start_build(root, command="test", overwrite=True))
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 3, labelling="bands", categories=("hi", "lo"),
                         positive="hi")
    j.use_feature_set(app, root, kr.STORE)
    picker = j.by_key(app.selectbox, d("unit_set"))
    assert list(picker.options) == [f"{kr.STORE}: Steps · 7-day windows, starting 7 days apart · at 1-hour resolution "
                                    "(can't be used: it was computed from an earlier build of the tables)"]
    assert picker.value == kr.STORE
    assert view.refused_set_words(compose.REFUSED_EARLIER_BUILD) in [w.value for w in app.warning]
    assert view.FEATURE_SET_READ_WORDS not in j.texts(app)
    assert "the windows (③ Segmentation and windowing)" in _still(app, root)

    j.set_windows_by_hand(app, root, epoch_length_s=3600, length=7, step_size=7, max_gap_days=1)
    assert view.feature_set_match_words([], {kr.STORE: compose.REFUSED_EARLIER_BUILD}) in j.texts(j.ok(app))


def test_results_per_session_are_offered_only_where_each_label_describes_a_session(tmp_path):
    """No control that only makes sense with sessions on a root without them. The labelled stranger root's file
    is in session mode, so both levels are offered; a clustering of everyone on a root whose participants file names
    no session is not asked: results per person are stated, with why, and the level is set."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 4)
    assert list(j.by_key(app.radio, j.design_key("level", root)).options) == ["Per person", "Per recording session"]
    bare = fx.write_root(tmp_path / "plain")
    other = j.design_clustering_up_to(j.run(bare, "Study design"), bare, 4)
    assert not j.has_key(other.radio, j.design_key("level", bare))
    assert "④ Person-level results" in [s.value for s in other.subheader]
    texts = j.texts(other)
    assert view.single_level_words("participant", label_mode=None) in texts
    assert ("Models read windows. A person's windows are combined into one result: the cluster they are put in."
            in texts)
    assert ("The features of a person's windows are averaged, and a model puts that average in one cluster: each "
            "result is one cluster.") in texts
    assert "the level of the results" not in _still(other, bare) and _still(other, bare)


# --- a governed root gets the command ------------------------------------------------------------------


def _fill_labels(app, root) -> None:
    k = lambda name: f"riseup.design.labels.{name}.{root}"  # noqa: E731
    j.by_key(app.selectbox, k("column")).select("zustand").run()
    j.by_key(app.text_input, k("name")).input("z2").run()
    j.ok(app)


def _fill_split(app, root) -> None:
    k = lambda name: f"riseup.design.split.{name}.{root}"  # noqa: E731
    j.by_key(app.text_input, k("name")).input("mine_v2").run()
    j.by_key(app.number_input, k("n_folds")).set_value(3).run()
    j.ok(app)


def test_on_a_local_root_the_label_file_and_split_panes_offer_to_write(tmp_path):
    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    _fill_labels(j.design_step(j.ok(app), root, 2), root)
    assert j.has_key(app.button, f"riseup.design.labels.do.write.{root}")
    _fill_split(j.design_up_to(app, root, 5), root)
    assert j.has_key(app.button, f"riseup.design.split.do.freeze.{root}")


def test_on_a_governed_root_the_label_file_and_split_panes_show_the_command_and_write_nothing(tmp_path,
                                                                                               monkeypatch):
    """``guards.is_governed_root`` keys on a bucket root, which this environment cannot reach; the rule
    the panes follow is that function's answer, so it is set here."""
    root = j.labelled_root(tmp_path)
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    _fill_labels(j.design_step(j.ok(app), root, 2), root)
    assert not j.has_key(app.button, f"riseup.design.labels.do.write.{root}")
    assert sum(pane.GOVERNED_WORDS in i.value for i in app.info) == 1
    assert any("riseup.run.labels" in c.value and "--labelling z2" in c.value for c in app.code)
    _fill_split(j.design_up_to(app, root, 5), root)
    assert not j.has_key(app.button, f"riseup.design.split.do.freeze.{root}")
    assert sum(pane.GOVERNED_WORDS in i.value for i in app.info) == 1
    assert any("riseup.run.split" in c.value and "--name mine_v2" in c.value for c in app.code)
    assert not (root / "labels" / "z2.parquet").exists() and not (root / "splits" / "mine_v2.parquet").exists()


def test_run_short_refuses_a_governed_root_whatever_calls_it(tmp_path, monkeypatch):
    """The panes draw no button on a governed root, and the launcher refuses one anyway."""
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    launched = []
    monkeypatch.setattr(jobs, "launch", lambda *a, **kw: launched.append(a))
    errors = []
    monkeypatch.setattr(pane.st, "error", errors.append)
    assert pane.run_short("gs://bucket/root", "labels", ["--data-root", "gs://bucket/root"]) is None
    assert not launched and errors and pane.GOVERNED_WORDS in errors[0]


# --- ① which analysis, and no trained model to choose here --------------------------------------------------


def test_every_analysis_is_listed_with_what_it_does_why_it_matters_and_its_state(tmp_path):
    """From ``compose.analyses_for``: the built ones to
    pick, each its name and what it does, then why it matters and its state on this dataset; the others beneath,
    not clickable, saying only that novelty detection runs from a terminal and the others are not built."""
    from riseup.models.tasks import analyses
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    analysis = j.by_key(app.radio, j.design_key("analysis", root))
    unlabelled = j.by_key(app.radio, j.analysis_key("clustering", root))
    assert list(analysis.options) == [f"**{a.name}.** {a.asks}" for k, a in analyses.ANALYSES.items()
                                      if a.status == "dashboard" and k in view.LEARN_FROM_LABELS]
    assert list(unlabelled.options) == [f"**{analyses.ANALYSES['clustering'].name}.** "
                                        f"{analyses.ANALYSES['clustering'].asks}"]
    captions = list(analysis.proto.captions)
    assert captions[0] == f"Why it matters: {analyses.ANALYSES['classification'].why}  \nReady on this dataset."
    assert captions[1].endswith("  \nNeeds a label file of numbers: make one in ②.")
    markdown = [m.value for m in app.markdown]
    # Two groups: those that learn from labels first; ranking beneath the first.
    first, second = (markdown.index(f"**{h}**") for h in view.ANALYSIS_GROUP_HEADINGS.values())
    ranking = markdown.index(f":material/construction: **{analyses.ANALYSES['ranking'].name}.** "
                             f"{analyses.ANALYSES['ranking'].asks}")
    novelty = markdown.index(f":material/construction: **{analyses.ANALYSES['novelty'].name}.** "
                             f"{analyses.ANALYSES['novelty'].asks}")
    assert first < ranking < second < novelty
    assert view.WITHOUT_LABELS_CAPTION in [c.value for c in app.caption]
    # The two lists are one choice, and the page says so first.
    assert [c.value for c in app.caption].index(view.ANALYSIS_ONE_CHOICE_WORDS) < [
        c.value for c in app.caption].index(view.WITHOUT_LABELS_CAPTION)
    assert view.ANALYSIS_ONE_CHOICE_WORDS == "Choose one analysis: choosing in either list clears the other."
    # Choosing in one group clears the other.
    unlabelled.set_value("clustering").run()
    assert j.by_key(app.radio, j.design_key("analysis", root)).value is None
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    assert j.by_key(app.radio, j.analysis_key("clustering", root)).value is None
    for key in ("novelty", "ranking", "normative"):
        entry = analyses.ANALYSES[key]
        state = view.COMMAND_LINE_WORDS if key == "novelty" else view.PLANNED_WORDS
        assert f":material/construction: **{entry.name}.** {entry.asks}" in markdown, key
        assert f"Why it matters: {entry.why}  \n**{state}**" in [c.value for c in app.caption], key
    assert "command line" not in j.texts(app)
    # Self-supervised pre-training stays in the library: the page never lists it.
    assert analyses.ANALYSES["pretraining"].name not in j.texts(app)
    assert not any(analyses.ANALYSES["pretraining"].name in str(o) for o in analysis.options)


def test_an_analysis_not_available_yet_still_offers_to_make_what_it_needs(tmp_path):
    """What it waits for is made in ②, and its caption in ① says so: no box in ① repeats it;
    ② offers the maker."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("regression").run()
    texts = j.texts(j.ok(app))
    assert "cannot run here yet" not in texts
    assert any(view.NEEDS_WORDS["value_labels"] in c
               for c in j.by_key(app.radio, j.design_key("analysis", root)).proto.captions)
    assert j.has_key(j.design_step(app, root, 2).selectbox, f"riseup.design.labels.column.{root}")


def test_study_design_designs_a_study_to_train_and_offers_no_trained_model(tmp_path):
    """Study design asks no train-or-use question, and ② always asks for the groups; testing a
    kept model on another dataset is not in the dashboard at all."""
    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).selectbox, j.design_key("labelling", root)).select("z").run()
    j.ok(app)
    assert not j.has_key(app.radio, j.design_key("how", root))
    assert j.has_key(app.multiselect, j.design_key("groups.picked.z", root))
    shown = "\n".join([j.texts(app), *(str(o) for r in app.radio for o in r.options),
                       *(s.value for s in app.subheader)])
    for words in ("trained one", "Train new models", "--kept-root", "a label file is optional here",
                  "Apply a model already trained"):
        assert words not in shown, words


def test_a_split_of_ones_own_is_saved_through_the_runners_command(tmp_path):
    """⑤ *Use your own file*: the path, a name and whether people the file leaves out go in no set, as
    ``riseup.run.split --from-file``'s command, checked before it is saved; what the file holds, in a popover. The
    words on folds are *Draw one*'s; the file has its own."""
    from riseup.viz.views import split_use
    from riseup.viz.views import model as model_view

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    k = lambda name: f"riseup.design.split.{name}.{root}"  # noqa: E731
    assert split_use.FOLDS_CAPTION in j.texts(app)
    j.by_key(app.radio, k("way")).set_value("file").run()
    texts = j.texts(j.ok(app))
    assert model_view.OWN_SPLIT_FILE_WORDS in texts and split_use.FOLDS_CAPTION not in texts
    assert "RISE UP checks it, then saves it" in texts
    assert j.by_key(app.text_input, k("file.name")).label == "Name of the split"
    outside = j.by_key(app.checkbox, k("file.outside"))
    assert outside.label == "Leave out the people your file does not list"
    assert "no model is fitted, chosen or scored on them" in outside.help and "refused" in outside.help
    j.by_key(app.text_input, k("file.path")).input(str(tmp_path / "theirs.csv")).run()
    j.by_key(app.text_input, k("file.name")).input("theirs_v1").run()
    j.by_key(app.checkbox, k("file.outside")).check().run()
    command = next(c.value for c in j.ok(app).code if "riseup.run.split" in c.value)
    assert "--from-file" in command and "--outside-split" in command and "--name theirs_v1" in command
    freeze = j.by_key(app.button, f"riseup.design.split.do.file.freeze.{root}")
    assert freeze.label == "Save this split" and freeze.disabled  # checked first
    assert "Check first: the people in each set and fold are shown" in j.texts(app)


def test_on_a_governed_root_a_split_file_shows_its_command_and_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    k = lambda name: f"riseup.design.split.{name}.{root}"  # noqa: E731
    j.by_key(app.radio, k("way")).set_value("file").run()
    j.by_key(app.text_input, k("file.path")).input("/elsewhere/theirs.csv").run()
    j.by_key(app.text_input, k("file.name")).input("theirs_v1").run()
    j.ok(app)
    assert any("--from-file /elsewhere/theirs.csv" in c.value for c in app.code)
    assert not j.has_key(app.button, f"riseup.design.split.do.file.freeze.{root}")
    assert any(pane.GOVERNED_WORDS in i.value for i in app.info)


# --- ② the label maker, and a label file of one's own ------------------------------------------------------


def test_the_maker_opens_when_the_question_needs_a_kind_of_label_file_the_dataset_lacks(tmp_path):
    """The labelled root holds a file of categories only: a regression, which needs numbers, opens the maker, the
    files listed in an expander above it; a classification or a clustering keeps both in the expander."""
    root = j.labelled_root(tmp_path)
    for analysis, open_maker in (("regression", True), ("classification", False), ("clustering", False)):
        app = j.run(root, "Study design")
        j.by_key(app.radio, j.analysis_key(analysis, root)).set_value(analysis).run()
        labels = [e.label for e in j.design_step(j.ok(app), root, 2).expander]
        assert ("See this dataset's label files" in labels) is open_maker, analysis
        assert ("See this dataset's label files, or make a new one" in labels) is (not open_maker), analysis
        assert j.has_key(app.selectbox, f"riseup.design.labels.column.{root}")


def test_a_label_file_of_ones_own_is_checked_then_added(tmp_path):
    """② *Use your own file*: a path and a name, ``riseup.run.labels --from-file``'s command, its dry run's counts,
    then the file added, on a local root only."""
    import pandas as pd

    from riseup.preprocessing.outcomes import labels as labels_io
    from riseup.viz.views import model as model_view

    root = j.labelled_root(tmp_path)
    ids = list(pd.read_parquet(root / "participants.parquet")["participant_id"].astype(str))
    path = tmp_path / "mine.csv"
    pd.DataFrame({"participant_id": ids, "session_id": ["ses-01"] * len(ids),
                  "label_state": ["x"] * 4 + ["y"] * (len(ids) - 4)}).to_csv(path, index=False, lineterminator="\n")
    k = lambda name: f"riseup.design.labels.{name}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, k("way")).set_value("file").run()
    assert model_view.OWN_LABEL_FILE_WORDS in j.texts(j.ok(app))
    j.by_key(app.text_input, k("file.path")).input(str(path)).run()
    j.by_key(app.text_input, k("file.name")).input("mine").run()
    command = next(c.value for c in j.ok(app).code if "riseup.run.labels" in c.value)
    assert "--from-file" in command and "--labelling mine" in command and "--column" not in command
    add = f"riseup.design.labels.do.file.add.{root}"
    assert j.by_key(app.button, add).disabled
    j.by_key(app.button, f"riseup.design.labels.do.file.check.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert f"**What it would write:** {len(ids)} label rows for {len(ids)} people" in texts
    assert "A label per recording session, from the supplied file 'mine.csv'." in texts
    assert not (root / "labels" / "mine.parquet").exists()
    j.by_key(app.button, add).click().run()
    j.ok(app)
    read = labels_io.read_labelling(root, "mine")
    assert read.kept_states == ("x", "y") and read.entry["built_by"][labels_io.SUPPLIED_FROM] == "mine.csv"


def test_a_label_file_of_ones_own_not_saved_as_utf8_is_refused_with_how_to_save_it(tmp_path):
    """Excel's plain "CSV (Comma delimited)" on Windows writes an accented category in cp1252: the check shows
    the runner's refusal, which says how to save the file as UTF-8, and nothing is added."""
    import pandas as pd

    from riseup.preprocessing.tables import participants as participants_table

    root = j.labelled_root(tmp_path)
    ids = list(pd.read_parquet(root / "participants.parquet")["participant_id"].astype(str))
    path = tmp_path / "mine.csv"
    path.write_bytes(("participant_id,session_id,label_state\r\n" + "".join(
        f"{pid},ses-01,{'dépression' if i % 2 else 'euthymie'}\r\n" for i, pid in enumerate(ids))).encode("cp1252"))
    k = lambda name: f"riseup.design.labels.{name}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, k("way")).set_value("file").run()
    j.by_key(app.text_input, k("file.path")).input(str(path)).run()
    j.by_key(app.text_input, k("file.name")).input("mine").run()
    j.by_key(app.button, f"riseup.design.labels.do.file.check.{root}").click().run()
    assert "RISE UP refused this, and said why:" in [e.value for e in app.error]
    assert any(participants_table.NOT_UTF8_WORDS in c.value for c in app.code)
    assert j.by_key(app.button, f"riseup.design.labels.do.file.add.{root}").disabled
    assert not (root / "labels" / "mine.parquet").exists()


def test_on_a_governed_root_a_label_file_of_ones_own_shows_its_command_and_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    root = j.labelled_root(tmp_path)
    k = lambda name: f"riseup.design.labels.{name}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, k("way")).set_value("file").run()
    j.by_key(app.text_input, k("file.path")).input("/elsewhere/mine.csv").run()
    j.by_key(app.text_input, k("file.name")).input("mine").run()
    j.ok(app)
    assert any("--from-file /elsewhere/mine.csv" in c.value for c in app.code)
    assert not j.has_key(app.button, f"riseup.design.labels.do.file.add.{root}")
    assert any(pane.GOVERNED_WORDS in i.value for i in app.info)


def test_a_label_file_the_catalogue_does_not_list_says_to_add_it_with_use_your_own_file(tmp_path):
    import pandas as pd

    from riseup.viz.views import model as model_view

    root = j.labelled_root(tmp_path)
    pd.read_parquet(root / "labels" / "z.parquet").to_parquet(root / "labels" / "loose.parquet", index=False)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    texts = j.texts(j.design_step(j.ok(app), root, 2))
    assert model_view.UNCATALOGUED_WORDS in texts and "`loose`: not added yet" in texts


def test_a_label_file_waiting_for_a_split_says_so_in_the_pages_words(tmp_path):
    root = j.labelled_root(tmp_path, split=False)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).selectbox, j.design_key("labelling", root)).select("z").run()
    texts = j.texts(j.ok(app))
    assert "`z` cannot be used yet. Needs a split: make one in ⑤." in texts and "splits/" not in texts
    # ⑤ opens once ② to ④ are answered, and says there is none yet, with the forms to make one.
    assert "None yet. Draw one below, or use your own file." in j.texts(j.design_up_to(app, root, 5))


def test_a_clustering_on_a_dataset_with_no_split_is_ready_to_describe_everyone(tmp_path):
    """The library's check reads no design; Describe needs no split here, so ① does not say one is needed."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path, split=False)
    app = j.run(root, "Study design")
    labelled = j.by_key(app.radio, j.analysis_key("classification", root))
    unlabelled = j.by_key(app.radio, j.analysis_key("clustering", root))
    assert any(view.DESCRIBE_READY_WORDS in c for c in unlabelled.proto.captions)
    assert sum(view.NEEDS_WORDS["split"] in c for c in labelled.proto.captions) == 1  # classification still needs one
    unlabelled.set_value("clustering").run()
    assert not any("Clustering cannot run here yet" in i.value for i in j.ok(app).info)


# --- ④'s refusal and the check at the end of the page: people with more than one label ---------------------


@pytest.fixture(scope="module")
def visits(tmp_path_factory):
    """The E4-shaped root, a score taken at each of two visits cut into two bands: some people hold both."""
    from riseup.run import labels as labels_runner
    from riseup.viz.views import model as model_view

    root = j.e4_shaped_root(tmp_path_factory.mktemp("visits"))
    assert labels_runner.main(model_view.labels_argv(root, labelling="bands", column="punkte", mode="session",
                                                     bands="lo=:15,hi=15:")) == 0
    return root


def _design_bands(root, level: str):
    from tests.models import _kept_root as kr

    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 3, labelling="bands", categories=("hi", "lo"),
                         positive="hi")
    j.use_feature_set(app, root, kr.STORE)
    j.by_key(j.design_step(app, root, 4).radio, d("level")).set_value(level).run()
    j.use_dataset(app, root, "hold_out", split=kr.SPLIT, recruitment="none")
    return j.ok(app)


def test_per_session_the_people_holding_two_labels_are_counted_exactly_and_kept(visits, tmp_path, monkeypatch):
    """The check on the end view, with no numbered heading: the library's exact count, the record's after the
    run, then its warning and the names; no checkbox anywhere, and the task never sets ``mixed_participants``."""
    from riseup.experiments import compose

    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    app = _design_bands(visits, "session")
    texts = j.texts(j.design_step(app, visits, j.DESIGN_END))
    design = app.session_state[f"riseup.design::design.{visits}"]
    record, refusal = compose.several_labels(visits, design.task)
    assert refusal is None and record["n_in_several_states"] > 0
    assert (f"{record['n_in_several_states']:,} of the {record['n_people']:,} people this study scores hold more "
            "than one label; the run records the same count beside its results.") in texts
    assert any(w.value == record["warning"] and "the results are still valid" in w.value for w in app.warning)
    assert any("The study is designed" in s.value for s in app.success)
    # Your study names the feature set whose windows ③ uses, and is drawn below the check, just above the last line.
    from tests.models import _kept_root as kr

    assert j.summary_lines(app)[2].endswith(f"(feature set `{kr.STORE}`)")
    assert j.drawn_just_above(app, j.summary(app), j.designed_box(app))
    assert "mixed_participants" not in design.task
    assert not any("Stop if anyone" in c.label for c in app.checkbox)
    assert not [s.value for s in app.subheader]  # the check has no heading
    assert not any(e.value.startswith("Person-level results are not possible") for e in app.error)


def test_per_person_the_refusal_comes_at_once_in_the_level_pane_with_its_ways_out(visits, tmp_path, monkeypatch):
    """In ④: with results per person and groups putting someone in two, the
    error at once, before the split is chosen, from the label file's own rows; then the ways out, the first switching
    the level a click away, never applied for the reader. While the refusal stands ④ is still to choose, so ⑤ and
    the steps after it cannot be opened, and nothing is composed."""
    from tests.models import _kept_root as kr
    from riseup.viz.views import study_design as view

    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    d = lambda name: j.design_key(name, visits)  # noqa: E731
    app = j.design_up_to(j.run(visits, "Study design"), visits, 3, labelling="bands", categories=("hi", "lo"),
                         positive="hi")
    j.use_feature_set(app, visits, kr.STORE)
    facts = next(m.value for m in j.design_step(app, visits, 4).markdown if m.value.startswith("`bands` labels"))
    assert "With your groups from ②," in facts and "people's groups differ." in facts
    j.by_key(app.radio, d("level")).set_value("participant").run()
    refusals = [e.value for e in j.ok(app).error if e.value.startswith("Person-level results are not possible")]
    assert len(refusals) == 1 and "people have sessions in more than one group (for example " in refusals[0]
    assert refusals[0].endswith("and one result cannot be judged against two labels. Ways out:")
    ways = view.ways_out(mode="session", clustering=False)
    texts = j.texts(app)
    assert ways["merge"] in texts and ways["curated"] in texts
    assert f"[{view.CURATED_LABELS_LINK}](" in texts
    assert j.by_key(app.button, f"riseup.design.do.per_session.{visits}").label == ways["per_session"]
    # ④'s refusal stands, so ④ is still to choose: the steps after it stay closed, nothing is composed, and the
    # study is never called designed.
    assert [step["open"] for step in j.design_steps(app, visits)] == [True, True, True, True, False, False, False]
    assert not any(e.value.startswith("This study cannot be built as it stands") for e in j.ok(app).error)
    assert _still(app, visits) == (f"{view.MISSING_LEAD} one of the ways out (④ Person-level or session-level "
                                   "results); ⑤ How this dataset is used; ⑥ How the people were recruited.")
    assert "Still to choose: one of the ways out." in [c.value for c in app.caption]
    assert not any("The study is designed" in s.value for s in app.success)
    assert app.session_state[f"riseup.design::design.{visits}"] is None
    assert j.summary(app) is None  # no study yet, so no summary of it
    assert j.texts(app).count(ways["merge"]) == 1  # the ways out are ④'s alone
    assert j.by_key(app.radio, d("level")).value == "participant"
    j.by_key(app.button, f"riseup.design.do.per_session.{visits}").click().run()
    assert j.by_key(j.ok(app).radio, d("level")).value == "session"
    assert not any(e.value.startswith(("Person-level results", "This study cannot be built")) for e in app.error)
    j.use_dataset(app, visits, "hold_out", split=kr.SPLIT, recruitment="none")
    assert j.designed_box(app) is not None


def test_a_study_the_library_refuses_is_never_called_designed(visits, tmp_path, monkeypatch):
    """The end view: when the library refuses the composed study for a reason ④ could not see, its refusal is
    shown with a button back to ④, no study is handed to Models, and the page does not call it designed."""
    from riseup.dashboard import cache
    from riseup.viz.views import study_design as view

    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    monkeypatch.setattr(cache, "several_labels", lambda *a, **k: (None, "a refusal ④ could not see"))
    app = _design_bands(visits, "session")
    # Every step is answered, so the end view opens; it is the one still to settle, and says why.
    assert [step["open"] for step in j.design_steps(app, visits)] == [True] * 7
    j.design_step(app, visits, j.DESIGN_END)
    assert any(e.value.startswith("This study cannot be built as it stands") and e.value.endswith(
        "a refusal ④ could not see") for e in app.error)
    back = j.by_key(app.button, f"riseup.design.do.to_level.{visits}")
    assert back.label == view.GO_TO_LEVEL
    assert not any("The study is designed" in s.value for s in app.success)
    assert j.summary(app) is None  # no study, no summary of it
    assert app.session_state[f"riseup.design::design.{visits}"] is None
    back.click().run()
    assert j.design_step_open(j.ok(app), visits) == 4 and j.has_key(app.radio, j.design_key("level", visits))
    # Models says so, pointing at the end of Study design, in place of the sentence naming its panes.
    j.go(app, "Models")
    assert [w.value for w in app.warning if w.value.startswith("**Study design**")] == [view.REFUSED_ON_MODELS]
    assert view.UNSEEN_WORDS not in j.texts(app)


def test_the_end_of_the_page_says_how_many_results_the_study_gives_at_its_level(visits, tmp_path, monkeypatch):
    """The level changes the number of results, so the end of the page says it,
    counted on the study's units as the plan builds them: a person, or a recording session of a person, with a
    window. On the visits root each person has two sessions, so the two levels give different numbers."""
    from riseup.models.tasks import spec as task_spec
    from riseup.models.tasks import support
    from tests.models import _kept_root as kr

    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    d = lambda name: j.design_key(name, visits)  # noqa: E731
    counts = {}
    for level, noun in (("participant", "person"), ("session", "recording session")):
        app = j.design_clustering_up_to(j.run(visits, "Study design"), visits, 3)
        j.use_feature_set(app, visits, kr.STORE)
        j.by_key(j.design_step(app, visits, 4).radio, d("level")).set_value(level).run()
        j.use_dataset(app, visits, "hold_out", split=kr.SPLIT)
        design = app.session_state[f"riseup.design::design.{visits}"]
        assert design is not None, j.texts(app)
        j.design_step(app, visits, j.DESIGN_END)
        units = support.build_task(visits, task_spec.load(design.task)).units
        key = ["participant_id", "session_id"] if level == "session" else ["participant_id"]
        counts[level] = len(units[key].drop_duplicates())
        assert f"This study gives {counts[level]:,} results, one per {noun}." in j.texts(app)
    assert counts["session"] > counts["participant"] > 0
    # A classification says it before the count of people holding more than one label.
    app = j.design_step(_design_bands(visits, "session"), visits, j.DESIGN_END)
    said = [m.value for m in app.markdown]
    at = next(i for i, m in enumerate(said) if m.startswith("This study gives "))
    assert said[at] == f"This study gives {counts['session']:,} results, one per recording session."
    assert "people this study scores hold more than one label" in said[at + 1]


def test_a_clustering_waits_for_whose_recordings_are_put_into_clusters(tmp_path):
    """The question is asked with nothing chosen, as every other is; the study
    lists it as still to choose and waits, the steps after ② closed and nothing composed, until it is answered."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    who = j.by_key(j.design_step(j.ok(app), root, 2).radio, d("cl.who"))
    assert who.label == "Whose recordings are put into clusters?" and who.value is None
    assert view.EVERYONE_CLUSTERS_WORDS not in j.texts(app)
    assert _still(app, root).startswith("The study is not designed yet. Still to choose: whose recordings are put "
                                        "into clusters (② Which labels do you want to use?);")
    assert "Still to choose: whose recordings are put into clusters." in [c.value for c in app.caption]
    assert [step["open"] for step in j.design_steps(app, root)] == [True, True, False, False, False, False, False]
    assert app.session_state[f"riseup.design::design.{root}"] is None
    j.by_key(app.radio, d("cl.who")).set_value("everyone").run()
    assert view.EVERYONE_CLUSTERS_WORDS in j.texts(j.ok(app))
    j.set_windows_by_hand(app, root)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "describe")
    assert app.session_state[f"riseup.design::design.{root}"] is not None
    assert j.designed_box(app) is not None


# --- ② the labels: the vocabulary, the maker top-down, and the groups -------------------------------------------


def test_the_labels_pane_says_what_a_label_is_how_the_analysis_uses_labels_and_where_they_are_kept(tmp_path):
    from riseup.models.tasks import analyses
    from riseup.viz.views import model as model_view
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    for key in ("classification", "regression", "clustering"):
        app = j.run(root, "Study design")
        j.by_key(app.radio, j.analysis_key(key, root)).set_value(key).run()
        captions = [c.value for c in j.design_step(j.ok(app), root, 2).caption]
        at = captions.index(model_view.GLOSSARY["label"])
        assert captions[at + 1:at + 3] == [analyses.ANALYSES[key].label_use, model_view.GLOSSARY["label file"]], key
        assert "pre-training" not in "\n".join(captions[at:at + 3])
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    selector = j.by_key(j.design_step(j.ok(app), root, 2).selectbox, j.design_key("labelling", root))
    assert selector.placeholder == view.LABEL_FILE_PLACEHOLDER == "Choose the label file your analysis uses"
    assert selector.help == view.LABEL_FILE_HELP and "participants file" in selector.help
    j.by_key(j.design_step(app, root, 1).radio, j.design_key("analysis.unlabelled", root)).set_value(
        "clustering").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, j.design_key("cl.who", root)).set_value("states").run()
    clustering = j.by_key(j.ok(app).selectbox, j.design_key("labelling", root))
    assert (clustering.placeholder, clustering.help) == (view.LABEL_FILE_PLACEHOLDER, view.LABEL_FILE_HELP)
    assert j.by_key(app.multiselect, j.design_key("cl.groupings", root)).label == (
        "Compare the clusters with these labels (optional)")


def test_no_tab_of_the_journey_says_outcome_state_target_or_class(tmp_path):
    """The page vocabulary on Study design, every step and the bar, a classification designed to the end."""
    import re

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    shown = _on_every_step(app, root, lambda app: [
        j.texts(app), *(r.label for r in app.radio), *(r.options for r in app.radio),
        *(list(r.proto.captions) for r in app.radio), *(s.label for s in app.selectbox),
        *(s.placeholder for s in app.selectbox), *(m.label for m in app.multiselect),
        *(b.label for b in app.button), *(b.help or "" for b in app.button), *(c.label for c in app.checkbox),
        *(s.value for s in app.subheader)])
    flat = "\n".join(str(x) for part in shown for x in (part if isinstance(part, list) else [part]))
    flat = re.sub(r"<[^>]*>", "", re.sub(r"<style>.*?</style>", "", flat, flags=re.S))  # the page's own markup
    flat = re.sub(r"\]\([^)]*\)", "]", flat)  # a link's words are read; its address is not
    flat = flat.replace("symptom state", "")
    found = [flat[max(0, m.start() - 60):m.end() + 20]
             for m in re.finditer(r"\b(outcomes?|targets?|class|classes|states?)\b", flat, flags=re.I)]
    assert not found, found


@pytest.fixture
def three(tmp_path):
    """The labelled stranger root with a second label file, ``drei``, of three categories."""
    import json

    import pandas as pd

    from riseup.run import labels as labels_runner
    from riseup.viz.views import model as model_view

    root = j.labelled_root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")
    people["drei"] = pd.array(["bd", "mdd", "hc"] * (len(people) // 3), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "zustand": {"Levels": {"a": "Erste", "b": "Zweite"}},
        "drei": {"Levels": {"bd": "bipolar disorder", "mdd": "depression", "hc": "healthy control"}}}),
        encoding="utf-8", newline="\n")
    assert labels_runner.main(model_view.labels_argv(root, labelling="drei", column="drei", mode="session")) == 0
    return root


def test_categories_put_together_form_a_group_and_the_spec_holds_the_groups(three):
    """Each category picked is its own group; *patients* gathers two of them; the spec's ``classes`` and
    ``positive_class`` are composed from the groups."""
    root = three
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).selectbox, d("labelling")).select("drei").run()
    picked = j.by_key(j.ok(app).multiselect, d("groups.picked.drei"))
    assert picked.label == "Which categories should the model tell apart?"
    assert "bd: bipolar disorder, 4 people" in picked.options
    texts = j.texts(app)
    assert "Each category picked is its own group" in texts and "never counted as another group" in texts
    from riseup.viz.views import model as model_view

    assert model_view.GLOSSARY["group"] in texts and model_view.GLOSSARY["category"] in texts
    j.pick_groups(app, root, "drei", ["bd", "mdd", "hc"])
    assert "The groups the model tells apart: **bd**, **hc** and **mdd**." in j.texts(app)
    assert not j.has_key(app.selectbox, d("positive"))  # three groups: no positive to choose
    j.by_key(app.text_input, d("groups.merge_name.drei.0")).input("patients").run()
    j.by_key(app.multiselect, d("groups.merge_categories.drei.0")).set_value(["bd", "mdd"]).run()
    assert "The groups the model tells apart: **patients** (bd, mdd) and **hc**." in j.texts(j.ok(app))
    j.by_key(app.selectbox, d("positive")).select("patients").run()
    j.set_windows_by_hand(app, root)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "hold_out", split="mine_v1", recruitment="none")
    design = j.ok(app).session_state[f"riseup.design::design.{root}"]
    assert design.task["classes"] == {"patients": ["bd", "mdd"], "hc": ["hc"]}
    assert design.task["positive_class"] == "patients" and design.n_classes == 2
    # A second row offers only the categories no other row holds.
    j.by_key(j.design_step(app, root, 2).button, f"riseup.design.do.groups.add.drei.{root}").click().run()
    assert list(j.by_key(j.ok(app).multiselect, d("groups.merge_categories.drei.1")).options) == [
        "hc: healthy control, 4 people"]


def test_a_group_that_cannot_be_built_says_why_and_nothing_is_composed(three):
    root = three
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("classification").run()
    j.by_key(j.design_step(j.ok(app), root, 2).selectbox, d("labelling")).select("drei").run()
    j.pick_groups(app, root, "drei", ["bd", "mdd", "hc"])
    j.by_key(app.text_input, d("groups.merge_name.drei.0")).input("the patients").run()
    j.by_key(app.multiselect, d("groups.merge_categories.drei.0")).set_value(["bd", "mdd"]).run()
    assert any("'the patients' cannot name a group" in e.value for e in j.ok(app).error)
    assert "a fix to the groups above" in _still(app, root)
    assert app.session_state[f"riseup.design::design.{root}"] is None


def test_a_saved_question_with_categories_put_together_opens_into_the_groups_step(three):
    """A saved task's ``classes`` open as the categories picked and those put together, its ``positive_class`` as the
    group a high score points to; the design composed again is the saved one."""
    from riseup.experiments import compose, specs

    root = three
    d = lambda name: j.design_key(name, root)  # noqa: E731
    unit = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
    task = compose.task_dict(labelling="drei", labelling_mode="session", level="participant", unit=unit,
                             split="mine_v1", target_kind="classes", classes={"patients": ["bd", "mdd"], "hc": ["hc"]},
                             positive_class="patients")
    experiment = compose.experiment_dict(target_kind="classes", protocol="single_split", inner=None, seed=0,
                                         metric="auroc",
                                         rungs={"dummy_prior": {"model": "dummy_prior", "sources": []}})
    specs.write_specs(root, "saved", task, experiment)
    app = j.run(root, "Study design")
    j.by_key(app.selectbox, d("open_name")).select("saved").run()
    j.by_key(app.button, f"riseup.design.do.open.{root}").click().run()
    # Every step is answered by what was opened, so the tab lands on its end view, the study designed.
    assert j.design_step_open(j.ok(app), root) == j.DESIGN_END and j.designed_box(app) is not None
    j.design_step(app, root, 2)
    assert j.by_key(app.multiselect, d("groups.picked.drei")).value == ["bd", "mdd", "hc"]
    assert j.by_key(app.text_input, d("groups.merge_name.drei.0")).value == "patients"
    assert j.by_key(app.multiselect, d("groups.merge_categories.drei.0")).value == ["bd", "mdd"]
    assert j.by_key(app.selectbox, d("positive")).value == "patients"
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.task["classes"] == {"patients": ["bd", "mdd"], "hc": ["hc"]}


def test_the_maker_runs_top_down_from_the_column_and_offers_only_what_it_allows(visits):
    """The column first, those of the kind the analysis reads listed first; a number is kept (preselected for a
    regression) or cut into ranges (for a classification); one mode is a sentence; the name and the description
    follow the column until the reader types their own."""
    from riseup.viz.views import model as model_view

    root = visits
    k = lambda name: f"riseup.design.labels.{name}.{root}"  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("regression").run()
    column = j.by_key(j.design_step(j.ok(app), root, 2).selectbox, k("column"))
    assert column.label == "Which column of the participants file holds the labels?"
    # Each column with its kind, a regression's numbers first.
    assert list(column.options) == ["age (numbers)", "punkte (numbers)", "sex (text)"]
    assert "The new label file still needs: a column." in j.texts(app)
    assert not j.has_key(app.text_input, k("name")) and not j.has_key(app.radio, k("how"))
    column.select("punkte").run()
    assert j.by_key(j.ok(app).selectbox, k("column")).value == "punkte"  # the bare name is what is kept
    kind = j.by_key(j.ok(app).radio, k("kind"))
    assert list(kind.options) == list(model_view.LABEL_KIND_WORDS.values()) and kind.value == "values"
    texts = j.texts(app)
    assert "Each label describes one recording session." in texts and not j.has_key(app.radio, k("mode"))
    assert j.by_key(app.text_input, k("name")).value == "punkte"
    assert j.by_key(app.text_input, k("description")).value == "a made-up score, taken at each visit"
    assert not j.has_key(app.selectbox, k("qualifier"))
    # A classification preselects ranges, and lists the columns of codes or words first (its label is a category),
    # each kind in the file's order.
    j.by_key(j.design_step(app, root, 1).radio, j.design_key("analysis", root)).set_value("classification").run()
    assert j.by_key(j.design_step(j.ok(app), root, 2).radio, k("kind")).value == "ranges"
    assert list(j.by_key(app.selectbox, k("column")).options) == ["sex (text)", "age (numbers)", "punkte (numbers)"]
    assert j.by_key(app.text_input, k("bands")).label == "Ranges"
    # A column of codes or words: nothing to choose; the name follows the column.
    j.by_key(app.selectbox, k("column")).select("sex").run()
    assert "Each value is a category." in j.texts(j.ok(app)) and not j.has_key(app.radio, k("kind"))
    assert j.by_key(app.text_input, k("name")).value == "sex"
    assert j.by_key(app.text_input, k("description")).value == ""
    # A name the reader typed stays when the column changes.
    j.by_key(app.text_input, k("name")).input("mine").run()
    j.by_key(app.selectbox, k("column")).select("punkte").run()
    assert j.by_key(j.ok(app).text_input, k("name")).value == "mine"
    assert "The new label file still needs: the ranges." in j.texts(app)
    assert "Still to choose: the ranges." not in j.texts(app)  # "Still to choose" is the study's alone
    j.by_key(app.text_input, k("bands")).input("lo=:15,hi=15:").run()
    command = next(c.value for c in j.ok(app).code if "riseup.run.labels" in c.value)
    assert "--labelling mine" in command and "--column punkte" in command and "--bands" in command
    assert "--qualifier" not in command and "--mode session" in command


# --- ⑤ how this dataset is used ------------------------------------------------------------------------------


def test_the_design_names_the_protocol_and_only_splits_that_suit_it_are_offered(tmp_path):
    """⑤: one question, how the dataset is used, answered by a named design; the splits offered follow the design
    (hold-out needs the three sets, nested cross-validation three folds), and the one chosen is said with its exact
    counts. A clustering is offered Describe too; a classification is not."""
    from riseup.run import split as split_runner
    from riseup.viz.views import model as model_view
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    assert split_runner.main(model_view.split_argv(root, name="shares_v1", n_folds=None,
                                                   fractions={"fit": 0.5, "select": 0.25, "evaluate": 0.25})) == 0
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    texts = j.texts(j.ok(app))
    for words in (split_use.INTRO, split_use.PLAIN_CV_WORDS, split_use.UNCERTAINTY_WORDS):
        assert words in texts
    assert "external validation" not in texts and "Apply a model" not in texts  # Apply left
    assert split_use.CLUSTERS_HELD_OUT_WORDS not in texts  # a classification's pane says nothing of clusters
    used = j.by_key(app.radio, d("used"))
    assert used.label == "How is this dataset used?" and used.value is None
    # no Describe: a classification's preset has none
    assert list(used.options) == ["Hold-out", "Nested cross-validation"]
    assert list(used.proto.captions) == [split_use.DESIGN_CAPTIONS["hold_out"],
                                         split_use.DESIGN_CAPTIONS["nested_cross_validation"]]
    assert _still(app, root) == ("The study is not designed yet. Still to choose: ⑤ How this dataset is used; "
                                 "⑥ How the people were recruited.")
    assert "Still to choose: how this dataset is used." in [c.value for c in app.caption]
    assert not any(r.label in ("What is this dataset for?", "How are people set aside for evaluation?")
                   for r in app.radio)
    used.set_value("hold_out").run()
    assert list(j.by_key(j.ok(app).selectbox, d("split")).options) == ["mine_v1", "shares_v1"]
    assert j.by_key(app.selectbox, d("split")).label == "Split"
    # the pane's opening paragraph and the design's caption say what each set is for; the glossary's lines would
    # repeat it
    for term in ("training set", "model-selection set", "evaluation set"):
        assert model_view.GLOSSARY[term] not in j.texts(app)
    assert "a split (⑤ How this dataset is used)" in _still(app, root)
    j.by_key(app.radio, d("used")).set_value("nested_cross_validation").run()
    assert list(j.by_key(j.ok(app).selectbox, d("split")).options) == ["mine_v1"]  # shares_v1 has no folds
    assert model_view.GLOSSARY["fold"] not in j.texts(app)
    j.by_key(app.selectbox, d("split")).select("mine_v1").run()
    # what the split is balanced on, from its freeze record, as a fact
    assert "`mine_v1` deals 12 people into 3 folds of 4. Balanced on `z`." in j.texts(j.ok(app))


def test_a_clustering_is_offered_describe_and_told_how_held_out_people_meet_the_clusters(tmp_path):
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    used = j.by_key(j.ok(app).radio, j.design_key("used", root))
    assert list(used.options) == ["Hold-out", "Nested cross-validation", "Describe"]
    assert split_use.CLUSTERS_HELD_OUT_WORDS in j.texts(app)
    # Describe's caption says a comparison with labels there does not test the clusters
    assert used.proto.captions[-1] == split_use.DESIGN_CAPTIONS["describe"]
    # Hold-out's says nothing of a cut-off between groups, which a clustering never chooses
    assert used.proto.captions[0] == split_use.design_caption("hold_out", "clustering")
    assert "cut-off" not in used.proto.captions[0] and "cut-off" in split_use.DESIGN_CAPTIONS["hold_out"]
    assert split_use.DESIGN_CAPTIONS["describe"].endswith(
        "To test them, hold people out (Hold-out or Nested cross-validation).")


def test_the_designs_are_sketched_before_the_question_on_a_made_up_dataset(tmp_path):
    """The sketch of the designs the analysis offers, captioned: made up, dealt by the code that deals a real split,
    and how its nested rounds are drawn. Shown before anything is chosen, so the reader compares first."""
    from riseup.viz.views import split_example
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    caption = split_use.sketch_caption(n_people=split_example.EXAMPLE_PEOPLE, n_folds=split_example.EXAMPLE_FOLDS,
                                       nested=True)
    captions = [c.value for c in j.ok(app).caption]
    assert caption in captions
    assert captions.index(caption) < captions.index(split_use.PLAIN_CV_WORDS)  # above the question's notes
    assert j.by_key(app.radio, j.design_key("used", root)).value is None


def test_the_folds_and_the_three_sets_are_said_after_the_intro_and_before_the_sketch_uses_them(tmp_path):
    """⑤ says what folds and the three sets are right after its introduction, and before
    the sketch, whose legend and columns use them, is drawn."""
    from riseup.viz.views import split_example
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    sketch = split_use.sketch_caption(n_people=split_example.EXAMPLE_PEOPLE, n_folds=split_example.EXAMPLE_FOLDS,
                                      nested=True)
    captions = [c.value for c in j.ok(app).caption]
    at = captions.index(split_use.FOLDS_AND_SETS_WORDS)
    assert captions[at - 1] == split_use.INTRO and at < captions.index(sketch)
    # the sketch itself, the figure drawn just above its caption, comes after the paragraph too
    nodes = list(app.main)
    at_node = {text: next(i for i, n in enumerate(nodes) if isinstance(getattr(n, "value", None), str)
                          and n.value == text) for text in (split_use.FOLDS_AND_SETS_WORDS, sketch)}
    figure = at_node[sketch] - 1
    assert nodes[figure].type == "image" and at_node[split_use.FOLDS_AND_SETS_WORDS] < figure


def test_describe_takes_the_split_that_reserves_nobody_for_pre_training_without_asking(tmp_path):
    """``mine_v1`` holds everyone out of pre-training (``pretrain_held_out``), so Describe takes it and says so; the
    task names it exactly as a choice would. A second split holding other people brings the selector back."""
    from riseup.run import split as split_runner
    from riseup.viz.views import model as model_view
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "describe")
    texts = j.texts(app)
    assert "Everyone in the split `mine_v1` is put in clusters: 12 people, so it is chosen for you." in texts
    assert "pre-training" not in texts and "runner" not in texts
    assert not j.has_key(app.selectbox, d("split"))
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.task["split"] == "mine_v1" and design.protocol == "descriptive"
    # A split holding other people (some reserved for pre-training) does not qualify, and changes nothing. (Written
    # behind the page's back, so the page's cached reads of the dataset are dropped, as saving on the page does.)
    from riseup.dashboard import cache

    assert split_runner.main(model_view.split_argv(root, name="pre_v1", n_folds=3) + ["--pretrain-held-out-fraction", "0.75"]) == 0
    cache.forget_root(str(root))
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "describe")
    assert split_use.chosen_for_you_words(next(
        s for s in model_view.split_summaries(root) if s.name == "mine_v1")) in j.texts(app)
    # Two splits reserving nobody, holding different people: the reader chooses.
    import pandas as pd

    other = pd.DataFrame({"participant_id": pd.read_parquet(root / "splits" / "mine_v1.parquet")["participant_id"]})
    other["pretrain_set"] = pd.array(["pretrain_held_out"] * (len(other) - 1) + [pd.NA], dtype="string")
    other.to_csv(tmp_path / "other.csv", index=False, lineterminator="\n")
    assert split_runner.main(model_view.split_file_argv(root, name="other_v1", path=str(tmp_path / "other.csv"))) == 0
    cache.forget_root(str(root))
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "describe")
    assert list(j.by_key(app.selectbox, d("split")).options) == ["mine_v1", "other_v1", "pre_v1"]


def test_the_groups_spread_over_the_split_with_a_warning_where_one_misses_a_fold(three):
    """The spread of ②'s groups, at once, from the label file's rows and the split read through their gates; a
    group missing from a set or a fold is warned, as the library refuses it when planned; participants columns on
    request."""
    from riseup.viz.views import split_use

    root = three
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    app = j.design_up_to(app, root, 5, labelling="drei", categories=("bd", "mdd", "hc"), positive=None)
    j.use_dataset(app, root, "hold_out", split="mine_v1")
    texts = j.texts(j.design_step(app, root, 5))
    # which folds became which set, and what the split is balanced on, from its freeze record
    assert ("`mine_v1` splits 12 people: 4 into the training set, 4 into the model-selection set, 4 into the "
            "evaluation set (fold 0 the evaluation set, fold 1 the model-selection set, the rest the training set). "
            "Balanced on `z`.") in texts
    assert split_use.SPREAD_HEADING in texts
    spread = next(f.value for f in app.dataframe if list(f.value.columns) == ["Training set", "Model-selection set",
                                                                                "Evaluation set"])
    assert list(spread.index) == ["bd", "hc", "mdd"] and int(spread.to_numpy().sum()) == 12
    warned = [w.value for w in app.warning if w.value.startswith("Nobody of group")]
    zero = [(g, c) for g in spread.index for c in spread.columns if spread.at[g, c] == 0]
    assert len(warned) == len(zero)
    j.by_key(app.radio, d("used")).set_value("nested_cross_validation").run()
    folds = next(f.value for f in j.ok(app).dataframe if list(f.value.columns) == ["Fold 0", "Fold 1", "Fold 2"])
    zero = [(g, c) for g in folds.index for c in folds.columns if folds.at[g, c] == 0]
    assert len([w for w in app.warning if " has nobody in fold " in w.value]) == len(zero)
    # a group with some people but fewer than split_use.FEW_PEOPLE in a fold: one warning per group, saying only the
    # count and pointing to step ① of the Models tab, advising nothing (10 is a rule of thumb, not a threshold)
    few = {g for g in folds.index for c in folds.columns if 0 < folds.at[g, c] < split_use.FEW_PEOPLE}
    few_warned = [w.value for w in app.warning if " has fewer than 10 people in " in w.value]
    assert few and len(few_warned) == len(few)
    assert all("Step ① of the Models tab" in w and "cross-validation" not in w and "fewer folds" not in w
               for w in few_warned)
    j.by_key(app.multiselect, d("spread_columns")).set_value(["zustand"]).run()
    by_column = next(f.value for f in j.ok(app).dataframe if f.value.index.name == "zustand")
    assert list(by_column.index) == ["a", "b"] and int(by_column.to_numpy().sum()) == 12


def test_the_spread_counts_the_people_with_windows_once_the_study_is_known(tmp_path):
    """⑤ opens once the windows and the level are chosen, so its spread counts the people with windows in the
    study, and says how many. Two people whose labels name a recording session the store does not hold stay in the
    split with no window: the tables drop them, and the warnings read those counts. Where age and sex are handled
    is said under the columns' picker. (Where the units cannot be built, the spread counts the people dealt: the
    next test.)"""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path, without_windows=2)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "hold_out", split="mine_v1")
    j.by_key(j.design_step(app, root, 5).multiselect, d("spread_columns")).set_value(["zustand"]).run()
    sets = ["Training set", "Model-selection set", "Evaluation set"]

    def tables(app):
        groups = next(f.value for f in j.ok(app).dataframe if f.value.index.name == "group")
        by_column = next(f.value for f in app.dataframe if f.value.index.name == "zustand")
        assert list(groups.columns) == sets and list(by_column.columns) == sets
        return groups, by_column

    groups, by_column = tables(app)
    captions = [c.value for c in app.caption]
    assert int(groups.to_numpy().sum()) == 10 and int(by_column.to_numpy().sum()) == 10
    known = "People with windows in this study: 10 of the 12 in the split."
    assert captions.count(known) == 2 and split_use.SPREAD_DEALT_CAPTION not in captions  # under each table
    assert split_use.SPREAD_COLUMNS_CAPTION in captions
    warnings = [w.value for w in app.warning if w.value.startswith(("Nobody of group", "Group *"))]
    assert warnings == split_use.spread_warnings(groups, "single_split")
    # the study still composes, and the end view counts the same people (its check of people with more than one
    # label, on the same units)
    j.by_key(j.design_step(app, root, 6).radio, d("representative")).set_value("none").run()
    assert j.designed_box(j.ok(app)) is not None


def test_where_the_study_cannot_be_built_the_spread_counts_the_people_dealt_and_says_so(tmp_path):
    """Windows longer than every recording give the study no window, and the library refuses it; ⑤ keeps its
    tables, counted over the people dealt into the split and captioned so, and the end view shows the refusal
    once the study is composed."""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 3)
    j.set_windows_by_hand(app, root, length=5, step_size=1)
    j.set_level(app, root, "session")
    j.use_dataset(app, root, "hold_out", split="mine_v1", recruitment="none")
    groups = next(f.value for f in j.design_step(app, root, 5).dataframe if f.value.index.name == "group")
    assert int(groups.to_numpy().sum()) == 12
    assert split_use.SPREAD_DEALT_CAPTION in [c.value for c in app.caption]
    assert any("have no units at all" in e.value for e in j.design_step(app, root, j.DESIGN_END).error)
    assert j.designed_box(app) is None


def test_recruitment_is_asked_with_a_label_file_and_says_what_it_changes(tmp_path):
    """With a label file: how the people were recruited, nothing chosen, and what it changes for the analysis;
    a marked part is offered where the split has a column to mark it. Its answer is the task's
    ``representative``, unchanged in meaning."""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root)
    recruited = j.by_key(app.radio, j.design_key("representative", root))
    assert recruited.label == "How were the people in this dataset recruited?"
    # mine_v1 has no column of its own
    assert list(recruited.options) == [split_use.RECRUITMENT_WORDS[k] for k in ("none", "all")]
    assert split_use.recruitment_words("classification") in j.texts(app)
    assert "representative" not in app.session_state[f"riseup.design::design.{root}"].task
    recruited.set_value("all").run()
    assert app.session_state[f"riseup.design::design.{root}"].task["representative"] == "all"
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "hold_out", split="mine_v1")
    assert _still(app, root).endswith("Still to choose: ⑥ How the people were recruited.")
    assert app.session_state[f"riseup.design::design.{root}"] is None


def test_recruitment_answers_are_worded_for_the_analysis(tmp_path):
    """A clustering compared with a label file is asked about its categories, not
    groups; its answer gives the task's ``representative`` as a classification's does."""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, d("cl.who")).set_value("states").run()
    j.by_key(j.ok(app).selectbox, d("labelling")).select("z").run()
    j.pick_groups(app, root, "z", ["a", "b"], positive="b")
    j.set_windows_by_hand(app, root)
    j.set_level(app, root, "session")
    j.use_dataset(app, root, "hold_out", split="mine_v1")
    recruited = j.by_key(j.design_step(j.ok(app), root, 6).radio, d("representative"))
    assert list(recruited.options) == [split_use.recruitment_answers("clustering")[k] for k in ("none", "all")]
    assert recruited.options[0] == "A number chosen for each category (for example, patients and healthy controls)"
    assert split_use.recruitment_words("clustering") in j.texts(app)


def test_the_own_file_form_says_a_split_by_site_or_period_is_made_from_a_file(tmp_path):
    """The form's caption says a split by site or by period is a file of one's
    own, and the form says what the new split still needs, never "Still to choose"."""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    j.by_key(app.radio, "riseup.design.split.way." + str(root)).set_value("file").run()
    captions = [c.value for c in j.ok(app).caption]
    assert split_use.FILE_CAPTION in captions
    assert split_use.FILE_CAPTION.endswith("A split by site or by period (each site its own fold, say) is made this "
                                           "way: give each person's fold in the file.")
    assert "The new split still needs: your file, a name." in captions
    assert not any(c.startswith("Still to choose: your file") for c in captions)


def test_a_dataset_with_no_split_is_described_with_everyone(tmp_path):
    """Describing a dataset that holds no frozen split needs none: the task's split is null, which the library
    allows under ``descriptive`` alone on such a root; the Models tab says so."""
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path, split=False)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(app, root, "describe")
    assert split_use.EVERYONE_WORDS in j.texts(app) and not j.has_key(app.selectbox, d("split"))
    # A clustering of everyone reads no label file, and the end view still says how many results it gives.
    assert "This study gives 12 results, one per person." in j.texts(j.design_step(app, root, j.DESIGN_END))
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.task["split"] is None and design.protocol == "descriptive"
    lines = j.summary_lines(app)
    assert lines[1] == "**Labels**: no label file (everyone with recordings)" and len(lines) == 5  # no recruitment
    assert lines[4].startswith("**Split**: Describe, and this dataset has no split, so everyone with recordings is "
                               "put in clusters (")
    j.go(app, "Models")
    assert j.summary_lines(app) == lines
    # Hold-out still needs a split, and says how to make one.
    j.go(app, "Study design")
    j.use_dataset(app, root, "hold_out")
    assert split_use.NO_SPLIT_WORDS in j.texts(app) and "a split (⑤ " in _still(app, root)


def test_a_new_split_is_drawn_from_folds_or_by_shares_only_under_hold_out(tmp_path):
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    s = lambda name: f"riseup.design.split.{name}.{root}"  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    folds = j.by_key(app.number_input, s("n_folds"))
    assert (folds.label, folds.min, folds.value) == ("How many folds?", 3, None)
    texts = j.texts(app)
    assert split_use.FOLDS_CAPTION in texts and split_use.DEFAULTS_CAPTION not in texts
    assert any(e.label == "See this dataset's splits, or make a new one" for e in app.expander)
    # "Still to choose" is the study's line alone
    assert "The new split still needs: a name, the number of folds." in texts
    assert "Still to choose: a name" not in texts
    assert not j.has_key(app.checkbox, s("by_shares"))
    assert not any("subsets" in r.label.lower() for r in app.radio)  # the old radio of sets, and its "None", is gone
    j.use_dataset(app, root, "hold_out")
    j.by_key(app.checkbox, s("by_shares")).check().run()
    assert j.by_key(app.checkbox, s("by_shares")).label == "Split by shares instead, with no folds"
    assert not j.has_key(j.ok(app).number_input, s("n_folds"))
    assert [n.label for n in app.number_input if n.key in (s("fit"), s("select"), s("evaluate"))] == [
        "Training share", "Model-selection share", "Evaluation share"]
    j.by_key(app.text_input, s("name")).input("shares_v2").run()
    for short, value in (("fit", 0.5), ("select", 0.25), ("evaluate", 0.25)):
        j.by_key(app.number_input, s(short)).set_value(value).run()
    command = next(c.value for c in j.ok(app).code if "riseup.run.split" in c.value)
    shares = processes.quote_for_shell("fit=0.5,select=0.25,evaluate=0.25")  # quoted in PowerShell, for its commas
    assert f"--fractions {shares}" in command and "--n-folds" not in command
    assert "--no-subsets" not in command
    assert split_use.DEFAULTS_CAPTION in j.texts(app)
    j.by_key(app.button, f"riseup.design.split.do.check.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert "**What it would save:**" in texts and "People per set: training set: " in texts
    assert j.by_key(app.button, f"riseup.design.split.do.freeze.{root}").label == "Save this split"
    j.by_key(app.radio, j.design_key("used", root)).set_value("nested_cross_validation").run()
    assert not j.has_key(j.ok(app).checkbox, s("by_shares"))


def test_no_text_of_the_pane_says_allocation_part_or_a_group_of_people_set_aside(tmp_path):
    """⑤, its forms and Models ① say split, fold and the training, model-selection and
    evaluation sets; a group is only ever ②'s. Read from what the page shows, every widget's words included."""
    import re

    root = j.labelled_root(tmp_path)
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.by_key(j.design_step(app, root, 5).radio, "riseup.design.split.way." + str(root)).set_value("draw").run()
    shown = [j.texts(j.ok(app)), *(r.options for r in app.radio), *(list(r.proto.captions) for r in app.radio),
             *(r.label for r in app.radio), *(s.label for s in app.selectbox), *(s.options for s in app.selectbox),
             *(n.label for n in app.number_input), *(c.label for c in app.checkbox), *(b.label for b in app.button),
             *(t.label for t in app.text_input), *(t.help or "" for t in app.text_input),
             *(list(f.value.columns) for f in app.dataframe)]
    j.by_key(app.radio, "riseup.design.split.way." + str(root)).set_value("file").run()
    shown += [j.texts(j.ok(app)), *(t.label for t in app.text_input), *(c.label for c in app.checkbox)]
    # Models ①: how each round chooses its best model, its answers and what each says (the panes below are not this
    # test's).
    j.go(app, "Models")
    inner = j.by_key(app.radio, j.models_key("classification.inner", root))
    shown += [inner.label, inner.options, list(inner.proto.captions)]
    flat = "\n".join(str(x) for part in shown for x in (part if isinstance(part, list) else [part])).lower()
    assert "allocat" not in flat
    for phrase in ("training group", "model-selection group", "evaluation group", "three groups",
                   "every person is evaluated once", "set aside"):
        assert phrase not in flat, phrase
    # "part" only where it is no fold: a marked part of the people recruited, or the parts of an analysis.
    stray = [m.group(0) for m in re.finditer(r".{30}\bparts?\b.{30}", flat)
             if "marked part" not in m.group(0)]
    assert not stray, stray


def test_a_saved_experiment_opens_its_protocol_into_its_design_and_keeps_its_opt_in_to_stop(three):
    """A saved experiment's protocol opens as ⑤'s design (``nested_cv``: Nested cross-validation); its task's
    ``mixed_participants: "refuse"``, set outside the page, is kept in the composed task and said at the end."""
    from riseup.experiments import compose, specs
    from riseup.viz.views import study_design as view

    root = three
    d = lambda name: j.design_key(name, root)  # noqa: E731
    unit = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
    task = compose.task_dict(labelling="drei", labelling_mode="session", level="participant", unit=unit,
                             split="mine_v1", target_kind="classes", classes={"bd": ["bd"], "hc": ["hc"]},
                             positive_class="bd", representative="all", mixed_participants="refuse")
    experiment = compose.experiment_dict(target_kind="classes", protocol="nested_cv", inner="holdout", seed=0,
                                         metric="auroc",
                                         rungs={"dummy_prior": {"model": "dummy_prior", "sources": []}})
    specs.write_specs(root, "turns", task, experiment)
    app = j.run(root, "Study design")
    j.by_key(app.selectbox, d("open_name")).select("turns").run()
    j.by_key(app.button, f"riseup.design.do.open.{root}").click().run()
    assert j.design_step_open(j.ok(app), root) == j.DESIGN_END  # an opened experiment lands on the end view
    assert any(i.value == view.OPENED_REFUSE_WORDS for i in app.info)
    assert j.by_key(j.design_step(app, root, 5).radio, d("used")).value == "nested_cross_validation"
    assert j.by_key(app.selectbox, d("split")).value == "mine_v1"
    assert j.by_key(j.design_step(app, root, 6).radio, d("representative")).value == "all"
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.task["mixed_participants"] == "refuse" and design.protocol == "nested_cv"
    j.go(app, "Models")  # opened: on its last step; ① holds the round's choice
    assert j.by_key(j.models_step(app, root, 1).radio, j.models_key("classification.inner", root)).value == "holdout"


def test_the_only_split_that_suits_is_chosen_and_the_recruitment_is_asked_in_its_own_step(tmp_path):
    """⑤ chooses the only split that suits the design and says so; ⑥, the next step, asks how the people were
    recruited, only where a label file is read: for a clustering of everyone it is not needed, and *Next*
    goes from ⑤ to the end view."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import split_use

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)
    j.by_key(j.ok(app).radio, j.design_key("used", root)).set_value("hold_out").run()
    assert j.by_key(j.ok(app).selectbox, j.design_key("split", root)).value == "mine_v1"
    assert split_use.ONLY_SPLIT_WORDS in [c.value for c in app.caption]
    assert [h.value for h in app.subheader] == ["⑤ How this dataset is used"]
    following = j.by_key(app.button, steps_ui.next_key("riseup.design", str(root)))
    assert following.label == "Next: Sampling" and not following.disabled
    following.click().run()
    assert [h.value for h in j.ok(app).subheader] == ["⑥ How the people were recruited"]
    assert j.by_key(app.radio, j.design_key("representative", root)).label == split_use.RECRUITMENT_QUESTION
    # A clustering of everyone reads no label file: ⑥ is not needed, cannot be opened, and Next skips it.
    other = j.design_clustering_up_to(j.run(root, "Study design"), root, 5)
    j.use_dataset(other, root, "describe")
    assert [step["open"] for step in j.design_steps(other, root)] == [True, True, True, True, True, False, True]
    following = j.by_key(other.button, steps_ui.next_key("riseup.design", str(root)))
    assert following.label == "Next: Your study"
    following.click().run()
    assert j.design_step_open(j.ok(other), root) == j.DESIGN_END and j.designed_box(other) is not None
    assert "⑥ How the people were recruited" not in _on_every_step(other, root, lambda app: [
        h.value for h in app.subheader])


# --- the steps: the bar, Back and Next, and each kind of study designed step by step ------------------------------


@pytest.fixture
def bar(monkeypatch):
    """The ``Step`` objects the tab gave its step bar at its last run: ``bar["steps"]`` (``view.design_steps``) and
    ``bar["end"]`` (``view.end_step``). What the bar writes under each button is the bar's own, tested with it."""
    from riseup.viz.views import study_design as view

    seen: dict = {}
    steps_of, end_of = view.design_steps, view.end_step

    def design_steps(**given):
        seen["steps"] = steps_of(**given)
        return seen["steps"]

    def end_step(**given):
        seen["end"] = end_of(**given)
        return seen["end"]

    monkeypatch.setattr(view, "design_steps", design_steps)
    monkeypatch.setattr(view, "end_step", end_step)
    return seen


def _footer(app, root):
    """*Back* and *Next* under the step on screen, each ``None`` where it is not drawn."""
    from riseup.dashboard import steps as steps_ui

    keys = (steps_ui.back_key("riseup.design", str(root)), steps_ui.next_key("riseup.design", str(root)))
    return tuple(j.by_key(app.button, key) if j.has_key(app.button, key) else None for key in keys)


def _next(app, root):
    """A click on *Next*."""
    _footer(app, root)[1].click().run()
    return j.ok(app)


def _said(bar) -> list:
    """Each step's state and answer, as the bar was given them."""
    return [(s.state, s.answer) for s in bar["steps"]]


def test_the_bar_back_and_next_move_the_step_and_a_step_becoming_settled_moves_nobody(tmp_path, bar):
    """The tab opens on its first step still to choose; a step opens once every step before it is answered;
    *Next* waits for the step on screen and says what it waits for; answering a step leaves the reader on it (the
    stored step is sticky); a step asked for that cannot open gives way to the first one still to choose."""
    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import steps as steps_view

    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    assert j.design_step_open(app, root) == 1
    assert [s["open"] for s in j.design_steps(app, root)] == [True] + [False] * 6
    assert [s["current"] for s in j.design_steps(app, root)] == [True] + [False] * 6
    back, following = _footer(app, root)
    assert back is None and following.label == "Next: Labels" and following.disabled
    assert following.help == bar["steps"][0].reason == "Still to choose: the analysis."
    assert {s.state for s in bar["steps"]} == {steps_view.TODO} and bar["end"].state == steps_view.TODO
    # Answered: the reader stays on ①, Next opens, and ② can be opened; ③ still cannot.
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    assert j.design_step_open(j.ok(app), root) == 1
    assert [s["open"] for s in j.design_steps(app, root)] == [True, True] + [False] * 5
    assert not _footer(app, root)[1].disabled
    _next(app, root)
    assert j.design_step_open(app, root) == 2 and [h.value for h in app.subheader] == [
        "② Which labels do you want to use?"]
    back, following = _footer(app, root)
    assert back.label == "Back: Analysis" and following.label == "Next: Windows" and following.disabled
    back.click().run()
    assert j.design_step_open(j.ok(app), root) == 1
    # The bar's button opens a step too; one that cannot open yet gives way to the first step still to choose.
    assert j.design_step_open(j.design_step(app, root, 2), root) == 2
    app.session_state[steps_ui.step_key("riseup.design", str(root))] = 5
    app.run()
    assert j.design_step_open(j.ok(app), root) == 2
    assert [s["current"] for s in j.design_steps(app, root)] == [False, True] + [False] * 5


@pytest.mark.parametrize(("level", "words"), [("participant", "per person"), ("session", "per recording session")])
def test_a_classification_is_designed_step_by_step(tmp_path, bar, level, words):
    """Per person and per recording session: each step answered in turn, *Next* to the following one, the bar given
    each answer in a few words, and the end view, *Your study*, once every step is done."""
    from riseup.viz.views import steps as steps_view

    done, todo = steps_view.DONE, steps_view.TODO
    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("classification").run()
    assert _said(bar)[0] == (done, "Classification")
    j.by_key(_next(app, root).selectbox, d("labelling")).select("z").run()
    assert bar["steps"][1].state == todo and bar["steps"][1].reason == (
        "Still to choose: the categories to tell apart.")
    j.pick_groups(app, root, "z", ["a", "b"], positive="b")
    assert _said(bar)[1] == (done, "z: a, b") and j.design_step_open(app, root) == 2
    j.set_windows_by_hand(_next(app, root), root)
    assert _said(bar)[2] == (done, "1-day windows") and j.design_step_open(app, root) == 3
    j.set_level(_next(app, root), root, level)
    assert _said(bar)[3] == (done, words) and j.design_step_open(app, root) == 4
    j.by_key(_next(app, root).radio, d("used")).set_value("hold_out").run()
    assert _said(bar)[4] == (done, "Hold-out · mine_v1")  # the only split that suits, chosen for the reader
    assert bar["end"].state == todo and app.session_state[f"riseup.design::design.{root}"] is None
    j.by_key(_next(app, root).radio, d("representative")).set_value("none").run()
    assert _said(bar) == [(done, "Classification"), (done, "z: a, b"), (done, "1-day windows"), (done, words),
                          (done, "Hold-out · mine_v1"), (done, "case-control")]
    assert (bar["end"].state, bar["end"].answer) == (done, "designed")
    # The study stands before the end view is opened; Next opens it, and it has Back alone.
    assert app.session_state[f"riseup.design::design.{root}"].task["level"] == level
    assert _footer(app, root)[1].label == "Next: Your study"
    _next(app, root)
    assert j.design_step_open(app, root) == j.DESIGN_END and j.designed_box(app) is not None
    back, following = _footer(app, root)
    assert back.label == "Back: Sampling" and following is None


@pytest.fixture
def numbers(tmp_path):
    """The labelled stranger root with a label file of numbers, ``wert``, one per recording session."""
    import json

    import pandas as pd

    from riseup.run import labels as labels_runner
    from riseup.viz.views import model as model_view

    root = j.labelled_root(tmp_path)
    people = pd.read_parquet(root / "participants.parquet")
    people["wert"] = [float(5 + (7 * i) % 23) for i in range(len(people))]
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "zustand": {"Levels": {"a": "Erste", "b": "Zweite"}},
        "wert": {"Description": "a made-up score", "Format": "number"}}), encoding="utf-8", newline="\n")
    assert labels_runner.main(model_view.labels_argv(root, labelling="wert", column="wert", mode="session",
                                                     kind="value")) == 0
    return root


def test_a_regression_is_designed_step_by_step(numbers, bar):
    """A number describes a recording session, so ④ states its one level and is done without a question; ⑥'s first
    answer is a regression's own."""
    from riseup.viz.views import steps as steps_view

    done = steps_view.DONE
    root = numbers
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis")).set_value("regression").run()
    j.by_key(_next(app, root).selectbox, d("labelling")).select("wert").run()
    assert _said(bar)[:2] == [(done, "Regression"), (done, "wert: a number")]
    j.set_windows_by_hand(_next(app, root), root)
    assert _said(bar)[3] == (done, "per recording session")  # stated: the one level offered
    assert j.levels_asked(_next(app, root), root) == [] and j.design_step_open(app, root) == 4
    j.use_dataset(app, root, "hold_out", split="mine_v1", recruitment="none")
    assert _said(bar)[2:] == [(done, "1-day windows"), (done, "per recording session"),
                              (done, "Hold-out · mine_v1"), (done, "a chosen range")]
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.target_kind == "value" and design.task["level"] == "session"
    assert j.designed_box(app) is not None and j.design_step_open(app, root) == j.DESIGN_END


def test_a_clustering_of_everyone_is_designed_step_by_step_and_is_not_asked_how_people_were_recruited(tmp_path, bar):
    """No label file is read, so ⑥ is not needed, says so, cannot be opened, and *Next* goes from ⑤ to the end
    view."""
    from riseup.viz.views import steps as steps_view
    from riseup.viz.views import study_design as view

    done = steps_view.DONE
    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    # Until ② is answered the study may still read a label file: ⑥ waits, it is not dropped.
    assert (bar["steps"][5].state, bar["steps"][5].reason) == (steps_view.TODO, view.STEP_WAITS_FOR_LABELS)
    j.by_key(_next(app, root).radio, d("cl.who")).set_value("everyone").run()
    assert _said(bar)[:2] == [(done, "Clustering"), (done, "no label file")]
    assert bar["steps"][5] == steps_view.Step(6, "Sampling", steps_view.NOT_NEEDED, answer="no labels read",
                                              reason=view.NO_LABELS_READ_REASON)
    j.set_windows_by_hand(_next(app, root), root)
    j.set_level(_next(app, root), root, "participant")
    j.by_key(_next(app, root).radio, d("used")).set_value("describe").run()
    assert _said(bar)[2:5] == [(done, "1-day windows"), (done, "per person"), (done, "Describe · mine_v1")]
    assert bar["end"].state == done
    assert [s["open"] for s in j.design_steps(j.ok(app), root)] == [True] * 5 + [False, True]
    assert _footer(app, root)[1].label == "Next: Your study"
    _next(app, root)
    assert j.design_step_open(app, root) == j.DESIGN_END and j.designed_box(app) is not None
    assert _footer(app, root)[0].label == "Back: Split"  # Back skips the step not needed
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.clustering and not design.labelled and "representative" not in design.task
    assert len(j.summary_lines(app)) == 5  # no line for the recruitment


def test_a_clustering_of_the_people_holding_chosen_categories_is_designed_step_by_step(tmp_path, bar):
    """A clustering of states reads a label file, so ⑥ is asked, in its own words."""
    from riseup.viz.views import steps as steps_view

    done = steps_view.DONE
    root = j.labelled_root(tmp_path)
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.by_key(_next(app, root).radio, d("cl.who")).set_value("states").run()
    j.by_key(j.ok(app).selectbox, d("labelling")).select("z").run()
    j.pick_groups(app, root, "z", ["a", "b"], positive="b")
    assert _said(bar)[1] == (done, "z: a, b")
    j.set_windows_by_hand(_next(app, root), root)
    j.set_level(_next(app, root), root, "session")
    j.by_key(_next(app, root).radio, d("used")).set_value("hold_out").run()
    assert bar["steps"][5].state == steps_view.TODO and bar["steps"][5].reason == (
        "Still to choose: how the people were recruited.")
    j.by_key(_next(app, root).radio, d("representative")).set_value("all").run()
    assert _said(bar) == [(done, "Clustering"), (done, "z: a, b"), (done, "1-day windows"),
                          (done, "per recording session"), (done, "Hold-out · mine_v1"),
                          (done, "from the population")]
    design = app.session_state[f"riseup.design::design.{root}"]
    assert design.clustering and design.labelled and design.task["representative"] == "all"
    assert j.designed_box(app) is not None


def test_at_each_step_no_other_steps_heading_or_widget_is_on_the_page(tmp_path):
    """One step on screen: its pane's heading alone, and only its own choices' widgets; the end view has no pane's
    heading. Held mid-way through a design too, where the later steps are still to choose."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    own = {1: {"analysis", "analysis.unlabelled"}, 2: {"labelling", "groups.picked.z", "positive"},
           3: {"unit.epoch_length_s", "unit.length", "unit.step_size", "unit.max_gap_days"}, 4: {"level"},
           5: {"used", "split"}, 6: {"representative"}}
    every = {j.design_key(name, root): n for n, names in own.items() for name in names}
    levels = ["participant", "session"]

    def check(app, numbers):
        for n in numbers:
            j.design_step(app, root, n)
            assert [h.value for h in app.subheader] == [view.pane_heading(n, levels=levels)], n
            drawn = {every[key] for key in j.keyed_widgets(app) if key in every}
            assert drawn == {n}, (n, drawn)

    check(j.design_up_to(j.run(root, "Study design"), root, 4), range(1, 5))  # mid-way: ④ to ⑥ still to choose
    app = j.design_classification(j.run(root, "Study design"), root)
    check(app, range(1, 7))
    j.design_step(app, root, j.DESIGN_END)
    assert not [h.value for h in app.subheader] and not [key for key in j.keyed_widgets(app) if key in every]


def test_models_sees_the_study_whichever_step_study_design_was_left_on(tmp_path):
    """The design, and what it still needs, are stored on every run, never by the end view: Models reads a
    designed study though *Your study* was never opened, and what is missing though the tab was left mid-way."""
    from riseup.viz.views import study_design as view

    root = j.labelled_root(tmp_path)
    app = j.design_up_to(j.run(root, "Study design"), root, 5)  # left mid-way, on ⑤
    j.go(app, "Models")
    assert j.summary(app) is None and j.missing_box(app).value == (
        f"{view.MISSING_LEAD_ON_MODELS} step ⑤ of the Study design tab, How this dataset is used; step ⑥ of the "
        "Study design tab, How the people were recruited.")
    j.go(app, "Study design")
    assert j.design_step_open(app, root) == 5  # where it was left
    j.use_dataset(app, root, "hold_out", split="mine_v1", recruitment="none")
    assert j.design_step_open(app, root) == 6  # the end view never opened
    j.go(app, "Models")
    assert j.missing_box(app) is None and j.summary(app) is not None
    # Left on an earlier step, with an answer taken away: Models says what is missing again.
    j.go(app, "Study design")
    j.by_key(j.design_step(app, root, 3).number_input, j.design_key("unit.length", root)).set_value(None).run()
    assert j.design_step_open(j.ok(app), root) == 3
    j.go(app, "Models")
    assert "the windows (step ③ of the Study design tab" in j.missing_box(app).value and j.summary(app) is None


def test_opening_an_experiment_forgets_the_step_on_screen_and_lands_on_your_study(tmp_path):
    """An experiment opened while another step is on screen: the stored step is forgotten, so the tab shows its end
    view, the study designed."""
    from riseup.experiments import compose, specs

    root = j.labelled_root(tmp_path)
    unit = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
    task = compose.task_dict(labelling="z", labelling_mode="session", level="session", unit=unit, split="mine_v1",
                             target_kind="classes", classes={"a": ["a"], "b": ["b"]}, positive_class="b")
    experiment = compose.experiment_dict(target_kind="classes", protocol="single_split", inner=None, seed=0,
                                         metric="auroc",
                                         rungs={"dummy_prior": {"model": "dummy_prior", "sources": []}})
    specs.write_specs(root, "saved", task, experiment)
    app = j.design_up_to(j.run(root, "Study design"), root, 3)  # ③ on screen, the study not designed
    assert j.design_step_open(app, root) == 3 and j.designed_box(app) is None
    j.by_key(app.selectbox, j.design_key("open_name", root)).select("saved").run()
    j.by_key(app.button, f"riseup.design.do.open.{root}").click().run()
    assert j.design_step_open(j.ok(app), root) == j.DESIGN_END
    assert j.designed_box(app) is not None and j.summary_open(app)
    # Models, opened with it, is on its own first step still to choose, not where it was left.
    assert f"riseup.models::step.{root}" not in app.session_state


def test_a_label_file_just_written_is_chosen_and_the_checks_words_leave(tmp_path):
    """After *Write the label file*, ② chooses the new file (the step no longer waits for one) and the form says
    it is written, in place of the check's counts and of "a label file named ... exists"."""
    root = j.labelled_root(tmp_path)
    app = j.run(root, "Study design")
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    _fill_labels(j.design_step(j.ok(app), root, 2), root)
    j.by_key(app.button, f"riseup.design.labels.do.check.{root}").click().run()
    assert "What it would write" in j.texts(j.ok(app))
    j.by_key(app.button, f"riseup.design.labels.do.write.{root}").click().run()
    texts = j.texts(j.ok(app))
    assert j.by_key(app.selectbox, j.design_key("labelling", root)).value == "z2"
    assert "The label file `z2` is written, and chosen here." in texts
    assert "The label file `z2` is written; it is listed above." in texts
    assert "What it would write" not in texts and "Choose another name" not in texts
    assert not j.has_key(app.button, f"riseup.design.labels.do.write.{root}")
    app.run()  # the next run: the file stays chosen; the one-off line under the choice is gone
    texts = j.texts(j.ok(app))
    assert j.by_key(app.selectbox, j.design_key("labelling", root)).value == "z2"
    assert "is written, and chosen here" not in texts and "Choose another name" not in texts


# --- without the models extra ---------------------------------------------------------------------------------------


def _without_the_models_extra(monkeypatch) -> None:
    """From here on the modelling library fails to import as where ``riseup[dashboard]`` is installed alone:
    ``pydantic`` cannot be imported, and the two modules that import it on the way from the page
    (``riseup.models.registry``, then ``riseup.models.domains``) are imported afresh. Checked before the page is
    drawn: importing the registry raises what a clean environment raises."""
    import importlib
    import sys

    import riseup.models

    monkeypatch.setitem(sys.modules, "pydantic", None)
    for name in ("registry", "domains"):
        monkeypatch.delitem(sys.modules, f"riseup.models.{name}", raising=False)
        monkeypatch.delattr(riseup.models, name, raising=False)
    with pytest.raises(ModuleNotFoundError) as missing:
        importlib.import_module("riseup.models.registry")
    assert missing.value.name == "pydantic"


def test_without_the_models_extra_choosing_an_analysis_says_what_to_install(tmp_path, monkeypatch):
    """① is drawn; choosing an analysis meets the modelling library, and the page says what to install where it
    showed a traceback."""
    from riseup.viz.views import machine as machine_view

    root = fx.write_root(tmp_path / "nk")
    app = j.run(root, "Study design")
    _without_the_models_extra(monkeypatch)
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    assert not app.exception, app.exception
    assert [w.value for w in app.warning] == [machine_view.MODELS_EXTRA_WORDS]
    assert not app.subheader  # no step is drawn on a study that cannot be designed here
    # Models sends the reader back to Study design, where the sentence is, not to an answer already given.
    from riseup.viz.views import study_design as view

    assert [i.value for i in j.go(app, "Models").info] == [view.UNSEEN_WORDS] and not app.warning


def test_without_the_models_extra_opening_a_saved_experiment_says_what_to_install(tmp_path, monkeypatch):
    """A saved experiment (written where the extra is installed) is read through the loaders, which need it: the
    opening fails with what to install, and nothing is opened."""
    from riseup.experiments import compose
    from riseup.experiments import specs
    from riseup.viz.views import machine as machine_view

    root = fx.write_root(tmp_path / "nk")
    task = compose.clustering_task_dict(labelling=None, labelling_mode=None, level="participant", split=None,
                                        unit={"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1})
    kmeans = compose.clustering_rung_body("kmeans", sources=["features:E3600_L7_S7_steps[descriptive]"],
                                          values={"n_clusters": [3]})
    specs.write_specs(root, "saved", task, compose.clustering_experiment_dict(
        protocol="descriptive", inner=None, seed=0, metric=None, rungs={"kmeans": kmeans}, labelled=False, n_classes=0))
    app = j.run(root, "Study design")
    _without_the_models_extra(monkeypatch)
    j.by_key(app.button, f"riseup.design.do.open.{root}").click().run()
    assert not app.exception, app.exception
    assert [e.value for e in app.error] == [machine_view.MODELS_EXTRA_WORDS]
    assert j.by_key(app.radio, j.analysis_key("clustering", root)).value is None  # nothing opened


def test_without_the_models_extra_starting_from_a_recorded_experiment_says_what_to_install(monkeypatch):
    """The Models tab's *Start a new experiment from this one*: its callback runs before the page is drawn, so what it
    meets is said by it."""
    from riseup.dashboard import cache
    from riseup.dashboard.tabs import study_design
    from riseup.experiments import readers
    from riseup.viz.views import machine as machine_view

    def missing(record):
        raise ModuleNotFoundError("No module named 'pydantic'", name="pydantic")

    monkeypatch.setattr(cache, "experiment_record", lambda *args: {})
    monkeypatch.setattr(readers, "spec_of_record", missing)
    assert study_design.open_recorded("root", "ex-0", None) == (False, machine_view.MODELS_EXTRA_WORDS)


def test_a_missing_module_the_models_extra_would_not_bring_still_raises(tmp_path, monkeypatch):
    from riseup.experiments import compose

    def missing(task_kind):
        raise ModuleNotFoundError("No module named 'elsewhere'", name="elsewhere")

    root = fx.write_root(tmp_path / "nk")
    app = j.run(root, "Study design")
    monkeypatch.setattr(compose, "target_kind_of", missing)
    j.by_key(app.radio, j.design_key("analysis", root)).set_value("classification").run()
    assert [e.message for e in app.exception] == ["No module named 'elsewhere'"]
