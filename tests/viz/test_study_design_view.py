"""``riseup.viz.views.study_design``: what Study design lists and says, from the library's answers as plain data."""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.experiments import compose
from riseup.viz.views import split_use
from riseup.viz.views import study_design as view


def _frame(rows):
    return pd.DataFrame(rows, columns=["analysis", "labelling", "supported", "validated", "reason", "needs", "name",
                                       "asks", "why", "status", "docs", "label_use"])


def _row(analysis, labelling=None, supported=True, validated=True, reason=None, status="dashboard", needs=None,
         why=None, label_use=None):
    return {"analysis": analysis, "labelling": labelling, "supported": supported, "validated": validated,
            "reason": reason, "needs": needs, "name": analysis.title(), "asks": f"What {analysis} does.",
            "why": why, "status": status, "docs": f"docs/{analysis}.md", "label_use": label_use}


def test_how_an_analysis_uses_labels_travels_in_the_frame():
    """② says it beneath what a label is (``compose.ANALYSIS_WORD_COLUMNS``' ``label_use``)."""
    (said,) = view.analysis_choices(_frame([_row("classification", "z", label_use="It learns from labels.")]))
    assert said.label_use == "It learns from labels."
    (unsaid,) = view.analysis_choices(_frame([_row("ranking", status="planned", supported=False)]))
    assert unsaid.label_use is None


def test_each_analysis_takes_one_of_four_states_and_its_validating_label_files():
    frame = _frame([
        _row("classification", "z"), _row("classification", "w", supported=False, validated=False,
                                           reason="w is a value file"),
        _row("regression", None, supported=False, validated=False, reason="no label file of numbers per visit"),
        _row("clustering", None, validated=False), _row("clustering", "z"),
        _row("novelty", None, supported=False, validated=False, status="command_line"),
        _row("ranking", None, supported=False, validated=False, status="planned"),
    ])
    choices = {c.key: c for c in view.analysis_choices(frame)}
    assert list(choices) == ["classification", "regression", "clustering", "novelty", "ranking"]
    assert (choices["classification"].state, choices["classification"].labellings) == (view.AVAILABLE, ("z",))
    assert (choices["regression"].state, choices["regression"].reason) == (
        view.UNAVAILABLE, "no label file of numbers per visit")
    assert (choices["clustering"].state, choices["clustering"].labellings) == (view.AVAILABLE, ("z",))
    assert choices["novelty"].state == view.PLANNED and choices["novelty"].command_line
    assert choices["ranking"].state == view.PLANNED and not choices["ranking"].command_line
    # Every analysis the dashboard runs may be picked, so what it lacks can be made on the page.
    assert [c.key for c in choices.values() if c.selectable] == ["classification", "regression", "clustering"]


def test_a_label_file_of_the_right_kind_is_offered_before_the_root_can_run_it_and_says_what_it_waits_for():
    (only,) = view.analysis_choices(_frame([_row("classification", "z", supported=False, reason="no frozen split",
                                                 needs="split")]))
    assert only.state == view.UNAVAILABLE and only.labellings == ("z",)
    assert only.waiting == {"z": "no frozen split"} and only.reason == "no frozen split" and only.needs == "split"


def test_a_clustering_with_no_label_file_runs_unvalidated_and_reads_as_ready():
    """The outcome pane says nothing validates a clustering of everyone; its line says it is ready."""
    (only,) = view.analysis_choices(_frame([_row("clustering", None, validated=False)]))
    assert only.state == view.UNVALIDATED and only.selectable
    assert view.state_words(only) == view.READY_WORDS == "Ready on this dataset."


def test_each_analysis_shows_its_name_what_it_does_why_it_matters_and_its_state():
    """Why it matters travels in the frame (``compose.ANALYSIS_WORD_COLUMNS``' ``why``), as what it does does."""
    (ready,) = view.analysis_choices(_frame([_row("classification", "z", why="It matters.")]))
    assert view.analysis_label(ready) == "**Classification.** What classification does."
    assert view.analysis_caption(ready) == "Why it matters: It matters.  \nReady on this dataset."
    (unexplained,) = view.analysis_choices(_frame([_row("classification", "z")]))
    assert view.analysis_caption(unexplained) == "Ready on this dataset."


def test_what_a_waiting_analysis_needs_is_said_by_the_pane_that_makes_it():
    """Told apart by ``check_analyses``' ``needs``, never by its reason's words."""
    from riseup.models.tasks import support

    assert set(view.NEEDS_WORDS) == set(support.ANALYSIS_NEEDS)
    choices = {c.key: c for c in view.analysis_choices(_frame([
        _row("classification", None, supported=False, validated=False, reason="anything",
             needs=support.NEEDS_LABELS["state"]),
        _row("regression", None, supported=False, validated=False, reason="anything",
             needs=support.NEEDS_LABELS["value"]),
        _row("clustering", None, supported=False, validated=False, reason="anything", needs=support.NEEDS_SPLIT),
        _row("other", None, supported=False, validated=False, reason="the store has no coverage table."),
    ]))}
    assert view.state_words(choices["classification"]) == "Needs a label file of categories: make one in ②."
    assert view.state_words(choices["regression"]) == "Needs a label file of numbers: make one in ②."
    assert view.state_words(choices["clustering"]) == "Needs a split: make one in ⑤."
    assert view.state_words(choices["other"]) == "Not ready on this dataset: the store has no coverage table."
    # Picked, it says the same words after its name.
    assert view.not_ready_words(choices["regression"]) == ("Regression cannot run here yet. Needs a label file of "
                                                          "numbers: make one in ②.")


def test_a_picked_analysis_waiting_for_what_a_pane_below_makes_gets_no_box_of_its_own():
    """Its caption already points to the pane that makes what it waits for, so ①
    shows no box; a reason no pane can fix keeps its box, and an analysis that runs here has none."""
    from riseup.models.tasks import support

    choices = {c.key: c for c in view.analysis_choices(_frame([
        _row("classification", None, supported=False, validated=False, reason="anything",
             needs=support.NEEDS_LABELS["state"]),
        _row("regression", None, supported=False, validated=False, reason="anything",
             needs=support.NEEDS_LABELS["value"]),
        _row("clustering", None, supported=False, validated=False, reason="anything", needs=support.NEEDS_SPLIT),
        _row("other", None, supported=False, validated=False, reason="the store has no coverage table."),
        _row("ready", "z"),
    ]))}
    for key in ("classification", "regression", "clustering"):
        assert view.not_ready_notice(choices[key]) is None, key
    assert view.not_ready_notice(choices["clustering"], describe_ready=True) is None
    assert view.not_ready_notice(choices["ready"]) is None
    assert view.not_ready_notice(choices["other"]) == view.not_ready_words(choices["other"]) == (
        "Other cannot run here yet. Not ready on this dataset: the store has no coverage table.")


def test_a_clustering_waiting_only_for_a_split_is_ready_to_describe_where_the_dataset_holds_none():
    """``check_analyses`` reads no design; Describe needs no split on a dataset holding no frozen split."""
    from riseup.experiments import design
    from riseup.models.tasks import support
    from riseup.viz.views import model as model_view

    choices = {c.key: c for c in view.analysis_choices(_frame([
        _row("clustering", None, supported=False, validated=False, reason="anything", needs=support.NEEDS_SPLIT),
        _row("classification", None, supported=False, validated=False, reason="anything", needs=support.NEEDS_SPLIT),
        _row("regression", None, supported=False, validated=False, reason="anything",
             needs=support.NEEDS_LABELS["value"]),
    ]))}
    frozen = model_view.SplitSummary(name="s", n_participants=4, sets={"pretrain_held_out": 4}, parts={0: 2, 1: 2}, subsets={},
                                     how="drawn by RISE UP", frozen=True, problem=None, columns={}, recorded=True,
                                     assignment_hash="h")
    clustering, classification = design.protocols("clustering"), design.protocols("classification")
    assert view.ready_to_describe(choices["clustering"], clustering, [])
    assert not view.ready_to_describe(choices["clustering"], clustering, [frozen])  # a split then must be named
    assert not view.ready_to_describe(choices["classification"], classification, [])  # no Describe to fall back on
    assert not view.ready_to_describe(choices["regression"], design.protocols("regression"), [])
    assert view.state_words(choices["clustering"], describe_ready=True) == view.DESCRIBE_READY_WORDS == (
        "Ready on this dataset to describe everyone. To hold people out, make a split in ⑤.")
    assert view.state_words(choices["clustering"]) == "Needs a split: make one in ⑤."


def test_a_waiting_label_file_says_what_it_needs_in_the_pages_words_where_a_pane_makes_it():
    """② says why a label file of the right kind cannot be used yet: the page's words where the row's ``needs`` names
    what a pane makes (a split), the library's reason otherwise, since no other reason a label file waits for is a
    named constant (``tasks.support._label_file_report``)."""
    from riseup.models.tasks import support

    (only,) = view.analysis_choices(_frame([
        _row("classification", "z", supported=False, reason=support._NO_USABLE_SPLIT, needs=support.NEEDS_SPLIT),
        _row("classification", "w", supported=False, reason="the label file holds 1 state(s)")]))
    assert view.waiting_words(only, "z") == "`z` cannot be used yet. Needs a split: make one in ⑤."
    assert view.waiting_words(only, "w") == "`w` cannot be used yet: the label file holds 1 state(s)."
    assert "splits/" not in view.waiting_words(only, "z")
    # The library's own reason, whatever its words, never reaches the page where the pane that makes a split can say it.
    assert support._NO_USABLE_SPLIT not in view.waiting_words(only, "z")


def _file(name, *, kind="state", problem=None):
    from riseup.viz.views import model as model_view

    return model_view.LabelFile(name=name, mode="session", kind=kind, states=(), n_rows=1, n_participants=1,
                                values=None, made="", description=None, problem=problem)


def test_the_label_maker_opens_when_the_dataset_has_no_usable_label_file_of_the_kind_the_question_needs():
    """Categories for a classification, numbers for a regression (the row's label files of the kind it reads,
    ``labellings``); a file that cannot be read is not usable. A clustering needs none, so it opens the maker only
    on a dataset with no label file at all."""
    import dataclasses

    choices = {c.key: c for c in view.analysis_choices(_frame([
        _row("classification", "states"), _row("classification", "broken"),
        _row("regression", "numbers"), _row("clustering", None, validated=False)]))}
    classification, regression = choices["classification"], choices["regression"]
    clustering = dataclasses.replace(choices["clustering"], question="clustering")
    states, numbers, broken = _file("states"), _file("numbers", kind="value"), _file("broken", problem="unreadable")
    assert view.label_maker_open(classification, ()) and view.label_maker_open(regression, ())
    assert not view.label_maker_open(classification, (states, numbers))
    assert view.label_maker_open(classification, (numbers, broken))
    assert view.label_maker_open(regression, (states,)) and not view.label_maker_open(regression, (numbers,))
    assert view.label_maker_open(clustering, ())
    assert not view.label_maker_open(clustering, (broken,)) and not view.label_maker_open(clustering, (numbers,))


def test_a_wait_a_pane_can_end_is_said_before_another_reason():
    (only,) = view.analysis_choices(_frame([
        _row("classification", "a", supported=False, reason="an events labelling"),
        _row("classification", "b", supported=False, reason="no frozen split", needs="split")]))
    assert (only.reason, only.needs) == ("no frozen split", "split")


def test_an_analysis_not_in_the_dashboard_says_only_whether_it_runs_from_a_terminal():
    """One the library runs says it runs from a terminal and is under development; one not built says that; no
    command, no date and no link."""
    planned, command_line = view.analysis_choices(_frame([
        _row("ranking", status="planned", supported=False), _row("novelty", status="command_line", supported=False)]))
    assert view.PLANNED_WORDS == "Not built."
    assert view.COMMAND_LINE_WORDS == "Runs from a terminal, under development."
    for choice, words in ((planned, view.PLANNED_WORDS), (command_line, view.COMMAND_LINE_WORDS)):
        assert not choice.selectable
        assert view.state_words(choice) == f"**{words}**"
        assert "command line" not in view.analysis_caption(choice) and "yet" not in view.analysis_caption(choice)
    assert view.PLANNED_ICON == ":material/construction:"


def test_an_analysis_kept_in_the_library_is_never_listed():
    """Self-supervised pre-training stays in the library and its docs, and the page never
    lists it (status ``library``); novelty detection, run from a terminal, is still listed. The statuses are the
    library's own (``analyses.STATUSES``)."""
    from riseup.models.tasks import analyses

    frame = _frame([_row(key, status=entry.status, supported=entry.status == "dashboard")
                    for key, entry in analyses.ANALYSES.items()])
    listed = [c.key for c in view.analysis_choices(frame)]
    assert listed == [k for k, a in analyses.ANALYSES.items() if a.status != "library"]
    assert "pretraining" not in listed and "novelty" in listed


def test_no_word_the_page_shows_holds_an_em_dash():
    words = [view.PLANNED_WORDS, view.COMMAND_LINE_WORDS, view.READY_WORDS, *view.NEEDS_WORDS.values(),
             *view.LEVEL_WORDS.values(),
             *view.UNITS_WORDS.values(), *view.BLOCKS_WORDS.values(), *view.WEIGHTING_WORDS.values(),
             *view.CLUSTER_WORDS.values(), view.OPENED_REFUSE_WORDS, *_fourth_pane_words()]
    assert not [w for w in words if "\u2014" in w]


@pytest.mark.parametrize("unit, words", [
    ((60, 1, 1, 0), "A window per day, at 1-minute resolution; gaps are not bridged."),
    ((60, 7, 1, 1), "7-day windows, a new one every day, at 1-minute resolution; gaps of up to 1 day are bridged."),
    ((3600, 7, 7, 2), ("7-day windows, one after another with no overlap, at 1-hour resolution; gaps of up to 2 "
                       "days are bridged.")),
    ((30, 14, 3, 0), "14-day windows, a new one every 3 days, at 30-second resolution; gaps are not bridged."),
    ((900, 1, 2, 7), ("1-day windows, a new one every 2 days, at 15-minute resolution; gaps of up to 7 days are "
                      "bridged.")),
])
def test_the_windows_a_model_reads_are_said_in_a_sentence(unit, words):
    epoch, length, step, gap = unit
    assert view.windows_words(epoch_length_s=epoch, length=length, step_size=step, max_gap_days=gap) == words


# --- ③ segmentation and windowing ------------------------------------------------------------------------------

#: Words the page never uses.
_BANNED = ("outcome", "state", "target", "class", "predict")


def _third_pane_words() -> list[str]:
    return [view.SEGMENTATION_INTRO, view.FEATURE_SET_EXPLAINED, view.ANALYSIS_ONE_CHOICE_WORDS, view.SEGMENTATION_LINK, view.WINDOWS_SOURCE_LABEL,
            *view.WINDOWS_SOURCE_WORDS.values(), view.NO_FEATURE_SET_WORDS, view.FEATURE_SET_LABEL,
            view.FEATURE_SET_PLACEHOLDER, view.FEATURE_SET_READ_WORDS, view.FEATURE_SET_INCOMPLETE_WORDS,
            view.NEEDS_DECISION, view.NO_SET_MATCHES_WORDS, view.SKETCH_CAPTION,
            view.feature_set_match_words(["E60_L1_S1_enmo"]), view.feature_set_match_words(["a", "b"]),
            view.sketch_caption(length=7, step_size=1, max_gap_days=2, yours=False),
            view.sketch_caption(length=7, step_size=1, max_gap_days=2, yours=True)]


def test_the_third_panes_words_have_no_em_dash_and_no_banned_word():
    assert view.SEGMENTATION_INTRO.startswith("Models read a recording in equal-sized pieces called windows.")
    assert view.SEGMENTATION_INTRO.endswith("not from how the recordings were cut.")
    assert view.FEATURE_SET_EXPLAINED.startswith("Inside each window, a model reads")
    assert view.FEATURE_SET_EXPLAINED.endswith("A model can read a feature set only if the study uses that set's "
                                               "windows.")
    assert view.WINDOWS_SOURCE_CAPTIONS == {view.WINDOWS_FROM_SET: view.FEATURE_SET_EXPLAINED, view.WINDOWS_BY_HAND: ""}
    assert list(view.WINDOWS_SOURCE_WORDS.values()) == ["Use a feature set's windows", "Set the windows yourself"]
    words = _third_pane_words()
    assert not [w for w in words if "\u2014" in w]
    lowered = " ".join(words).lower()
    assert not [b for b in _BANNED if b in lowered]


def test_a_feature_sets_windows_are_its_four_settings_or_none_when_one_is_not_recorded():
    config = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0, "signal_column": "enmo"}
    assert view.unit_of(config) == {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
    assert view.unit_of({**config, "max_gap_days": None}) is None
    assert view.feature_set_option("E60_L1_S1_enmo", "Movement") == "E60_L1_S1_enmo: Movement"


def test_windows_set_by_hand_say_which_feature_sets_have_them():
    assert view.feature_set_match_words(["E60_L1_S1_enmo"]) == (
        "The feature set `E60_L1_S1_enmo` has these windows: models can read it.")
    assert view.feature_set_match_words(["a", "b"]) == "The feature sets `a` and `b` have these windows: models can " \
        "read them."
    assert view.feature_set_match_words([]) == view.NO_SET_MATCHES_WORDS


def test_a_feature_set_models_cant_read_is_marked_with_why_and_refused_once_chosen():
    """The reasons are the library's (``compose.refused_feature_sets``), said again here because viz may not import
    ``riseup.experiments``."""
    from riseup.experiments import compose

    assert set(view.REFUSED_SET_WORDS) == set(view.REFUSED_SET_STEPS) == {
        compose.REFUSED_EARLIER_BUILD, compose.REFUSED_UNUSABLE_SIGNAL}
    assert view.feature_set_option("E60_L1_S1_enmo", "Movement", refused=compose.REFUSED_EARLIER_BUILD) == (
        "E60_L1_S1_enmo: Movement (can't be used: it was computed from an earlier build of the tables)")
    assert view.refused_set_words(compose.REFUSED_EARLIER_BUILD) == (
        "Models can't read this feature set: it was computed from an earlier build of the tables. Compute it "
        "again from the current tables in Preprocess ▸ Features, or choose another.")
    # Windows set by hand name a set that has them but models can't read, beside those they can.
    old = {"E60_L1_S1_old": compose.REFUSED_EARLIER_BUILD}
    assert view.feature_set_match_words(["E60_L1_S1_enmo"], old) == (
        "The feature set `E60_L1_S1_enmo` has these windows: models can read it. The feature set `E60_L1_S1_old` "
        "has these windows too, but models can't read it: it was computed from an earlier build of the tables.")
    assert view.feature_set_match_words([], old) == (
        "The feature set `E60_L1_S1_old` has these windows, but models can't read it: it was computed from an "
        f"earlier build of the tables. {view.SIGNALS_READ_WORDS}.")
    words = [*view.REFUSED_SET_WORDS.values(), *view.REFUSED_SET_STEPS.values(),
             *(view.refused_set_words(r) for r in view.REFUSED_SET_WORDS)]
    assert not [w for w in words if "—" in w]
    assert not [b for b in _BANNED if b in " ".join(words).lower()]


def test_the_facts_line_is_the_windows_in_a_sentence_then_what_they_give():
    unit = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}
    sentence = "A window per day, at 1-minute resolution; gaps are not bridged."
    assert view.windows_facts(unit, None) == sentence
    assert view.windows_facts(unit, "Each unbroken stretch ...") == f"{sentence} Each unbroken stretch ..."
    # the people given no window stay in the split but get no result
    assert view.windows_facts(unit, "Given.", n_without=6) == (
        f"{sentence} Given. The 6 people with no window stay in the split but get no result.")
    assert view.windows_facts(unit, "Given.", n_without=1) == (
        f"{sentence} Given. The 1 person with no window stays in the split but gets no result.")
    assert view.windows_facts(unit, None, n_without=6) == sentence
    assert view.window_settings_words(length=7, step_size=1, max_gap_days=2) == (
        "7-day windows, a new one every day; gaps of up to 2 days are bridged.")


def test_results_per_recording_session_are_offered_only_where_a_session_can_carry_them():
    levels = ("participant", "session")
    assert view.levels_offered(levels, label_mode="session", has_sessions=False) == ["participant", "session"]
    assert view.levels_offered(levels, label_mode="span", has_sessions=True) == ["participant"]
    assert view.levels_offered(levels, label_mode=None, has_sessions=True) == ["participant", "session"]
    assert view.levels_offered(levels, label_mode=None, has_sessions=False) == ["participant"]
    assert view.levels_offered(("session",), label_mode="span", has_sessions=False) == []


# --- ④ the level of the results -------------------------------------------------------------------------------

_BOTH, _PERSON, _SESSION = ["participant", "session"], ["participant"], ["session"]


def _fourth_pane_words() -> list[str]:
    """Every text ④ and the check at the end of the page can show, filled in."""
    words = [view.level_heading(levels) for levels in (_BOTH, _PERSON, _SESSION, [])]
    for clustering in (False, True):
        for labelled in (True, False):
            for mode in ("session", "span", None):
                for levels in (_BOTH, _PERSON, _SESSION):
                    words.append(view.level_intro(clustering=clustering, labelled=labelled, label_mode=mode,
                                                  levels=levels))
            words += [view.level_caption(level, clustering=clustering, labelled=labelled) for level in _BOTH]
        for mode in ("session", "span"):
            words += [view.person_level_refusal(n, ("p1", ("a", "b")), mode=mode, clustering=clustering)
                      for n in (1, 3)]
            words += list(view.ways_out(mode=mode, clustering=clustering).values())
    words += [view.single_level_words(level, label_mode=mode) for level in ("participant", "session", None)
              for mode in ("session", "span", None)]
    words += [view.LEVEL_QUESTION, *view.LEVEL_WORDS.values(), view.NO_LEVEL_WORDS, view.HOW_RESULTS_LABEL,
              view.CURATED_LABELS_LINK, view.several_labels_words(None),
              view.several_labels_words({"n_in_several_states": 3, "n_people": 40}),
              view.library_refusal_words("")]
    for fixed in (compose.FIXED_FIELDS["classes"], compose.FIXED_FIELDS["value"], compose.CLUSTERING_FIXED):
        for levels in (_BOTH, _PERSON, _SESSION):
            words += view.how_results_made(fixed, levels=levels)
    frame = _rows(["a", "a", "b"], ["x", "y", "x"])
    words += [view.label_facts(frame, name="f", mode=mode, numbers=False, classes={"g": ["x"], "h": ["y"]}).words
              for mode in ("session", "span")]
    return words


def test_the_fourth_panes_words_have_no_em_dash_no_banned_word_and_no_answer():
    words = _fourth_pane_words()
    assert not [w for w in words if "\u2014" in w]
    # "a rule you can state in your methods" is the verb, in the page's text: not the word the page avoids.
    lowered = " ".join(words).lower().replace("can state in your methods", "")
    assert not [b for b in (*_BANNED, "answer") if b in lowered]


def test_the_heading_says_the_levels_offered():
    assert view.level_heading(_BOTH) == "Person-level or session-level results"
    assert view.level_heading(_PERSON) == "Person-level results"
    assert view.level_heading(_SESSION) == "Session-level results"
    assert view.level_heading([]) == "Level of the results"


def test_the_intro_says_what_a_result_is_made_of_and_what_it_is_held_against():
    session = view.level_intro(clustering=False, labelled=True, label_mode="session", levels=_BOTH)
    assert session == ("Labels describe recording sessions, but models score windows. Each window takes the label of "
                       "its session, and a model's window scores are combined into one result per person or per "
                       "recording session. These results are judged against the labels, never single windows.")
    assert view.level_intro(clustering=False, labelled=True, label_mode="session", levels=_SESSION) == (
        session.replace("per person or per recording session", "per recording session"))
    span = view.level_intro(clustering=False, labelled=True, label_mode="span", levels=_PERSON)
    assert span == ("Labels cover periods of dates, but models score windows. Each window takes the label of the days "
                    "it covers (a window across a change of label takes none), and a model's window scores are "
                    "combined into one result per person. These results are judged against the labels, never single "
                    "windows.")
    for mode, levels, words in (("session", _BOTH, session), ("span", _PERSON, span)):
        assert view.level_intro(clustering=True, labelled=True, label_mode=mode, levels=levels) == words.replace(
            "These results are judged against the labels", "These results are compared with the labels")
    assert view.level_intro(clustering=True, labelled=False, label_mode=None, levels=_BOTH) == (
        "Models read windows. A person's windows, or a recording session's, are combined into one result: the "
        "cluster they are put in.")
    assert view.level_intro(clustering=True, labelled=False, label_mode=None, levels=_PERSON) == (
        "Models read windows. A person's windows are combined into one result: the cluster they are put in.")
    # A label file still to choose: introduced by the levels the dataset allows, until one is chosen.
    assert view.level_intro(clustering=False, labelled=False, label_mode=None, levels=_BOTH) == session
    assert view.level_intro(clustering=False, labelled=False, label_mode=None, levels=_PERSON) == span


def test_each_level_offered_says_beneath_it_what_a_result_is():
    assert view.LEVEL_QUESTION == "Should results be per person or per recording session?"
    assert view.LEVEL_WORDS == {"participant": "Per person", "session": "Per recording session"}
    split = ("A person's recordings always stay together in the split, so no model is evaluated on someone it learnt "
             "from.")
    assert view.level_caption("participant", clustering=False, labelled=True) == (
        "All of a person's windows give one result, judged against their label. Each person must hold one label "
        "throughout.")
    assert view.level_caption("participant", clustering=True, labelled=True) == (
        "All of a person's windows give one result, compared with their label. Each person must hold one label "
        "throughout.")
    assert view.level_caption("participant", clustering=True, labelled=False) == (
        "All of a person's windows give one result: the cluster they are put in.")
    # per session, a person with several sessions is several cases; the interval resamples people
    assert view.SESSIONS_COUNT_WORDS == ("A person with several sessions counts once per session in the results. "
                                         "Each score's interval resamples people, not sessions, so it allows for this.")
    assert view.level_caption("session", clustering=False, labelled=True) == (
        f"Each recording session gives its own result, judged against its own label. {split} "
        f"{view.SESSIONS_COUNT_WORDS}")
    assert view.level_caption("session", clustering=True, labelled=True) == (
        f"Each recording session gives its own result, compared with its own label. {split} "
        f"{view.SESSIONS_COUNT_WORDS}")
    assert view.level_caption("session", clustering=True, labelled=False) == (
        f"Each recording session gives its own result: the cluster it is put in. {split}")


def test_a_level_offered_alone_is_stated_with_why():
    assert view.single_level_words("participant", label_mode="span") == (
        "Each result describes one person: this label file's labels cover periods of dates, not recording sessions.")
    assert view.single_level_words("participant", label_mode=None) == (
        "Each result describes one person: this dataset's recordings are not divided into sessions.")
    assert view.single_level_words("session", label_mode="session") == (
        "Each result describes one recording session: a number in this label file describes one session. "
        f"{view.SESSIONS_COUNT_WORDS}")
    assert view.single_level_words("session", label_mode=None) == (
        "Each result describes one recording session: a regression's label is a number per recording session, so "
        f"its results are per session too. {view.SESSIONS_COUNT_WORDS}")
    assert view.single_level_words(None, label_mode="span") == view.NO_LEVEL_WORDS == (
        "No result can be placed here yet: a number describes a recording session, and this label file's labels "
        "cover periods of dates.")


def _rows(people, states, *, sessions=None, values=None) -> pd.DataFrame:
    """A label file's rows as the outcome gate gives them: session mode unless ``sessions`` is ``False``."""
    frame = {"participant_id": people}
    if sessions is not False:
        frame["session_id"] = sessions or [f"ses-{i}" for i in range(len(people))]
    else:
        frame["label_start"] = pd.to_datetime(["2024-01-01"] * len(people))
        frame["label_end"] = pd.to_datetime(["2024-02-01"] * len(people))
    if values is not None:
        frame["label_value"] = values
    else:
        frame["label_state"] = states
    return pd.DataFrame(frame)


def test_the_facts_line_counts_sessions_people_and_whose_categories_differ_exactly():
    rows = _rows(["p1", "p1", "p2", "p3", "p3", "p3"], ["bd", "hc", "hc", "mdd", "mdd", "bd"],
                 sessions=["s1", "s2", "s1", "s1", "s2", "s3"])
    facts = view.label_facts(rows, name="status", mode="session", numbers=False)
    assert facts.words == ("`status` labels 6 recording sessions of 3 people: 1 has one session, 2 have more. 2 "
                           "people's categories differ between their sessions.")
    assert (facts.n_differ, facts.n_groups_differ, facts.example) == (2, 0, None)
    # With ②'s groups: a category in no group is left out; a person whose groups differ is counted, the first by id
    # given with their groups, sorted.
    grouped = view.label_facts(rows, name="status", mode="session", numbers=False,
                               classes={"patients": ["bd", "mdd"], "hc": ["hc"]})
    assert grouped.words.endswith(" With your groups from ②, 1 person's group differs.")
    assert (grouped.n_groups_differ, grouped.example) == (1, ("p1", ("hc", "patients")))
    merged = view.label_facts(rows, name="status", mode="session", numbers=False, classes={"patients": ["bd", "mdd"]})
    # the people whose categories differ inside one group are said to be pooled; p1's hc session is
    # in no group, so only p3 is pooled
    assert merged.words.endswith(" With your groups from ②, nobody's group differs: the sessions of the 1 person "
                                 "whose categories differ within your groups all fall in one group, so per person "
                                 "they are scored together.") and merged.example is None
    pooled = view.label_facts(rows, name="status", mode="session", numbers=False,
                              classes={"all": ["bd", "mdd", "hc"]})
    assert pooled.words.endswith(" With your groups from ②, nobody's group differs: the sessions of the 2 people "
                                 "whose categories differ all fall in one group, so per person they are scored "
                                 "together.")
    apart = view.label_facts(rows, name="status", mode="session", numbers=False,
                             classes={"bd": ["bd"], "hc": ["hc"], "mdd": ["mdd"]})
    assert apart.words.endswith(" With your groups from ②, 2 people's groups differ.")
    assert apart.example == ("p1", ("bd", "hc"))
    one = view.label_facts(_rows(["p1", "p1"], ["a", "a"]), name="z", mode="session", numbers=False)
    assert one.words == ("`z` labels 2 recording sessions of 1 person: 0 have one session, 1 has more. Nobody's "
                         "categories differ between their sessions.")
    differ = view.label_facts(_rows(["p1", "p1", "p2"], ["a", "b", "a"]), name="z", mode="session", numbers=False)
    assert "1 person's categories differ between their sessions." in differ.words


def test_the_facts_line_of_periods_of_dates_and_of_numbers():
    rows = _rows(["p1", "p1", "p2"], ["cold", "hot", "cold"], sessions=False)
    facts = view.label_facts(rows, name="mood", mode="span", numbers=False, classes={"cold": ["cold"], "hot": ["hot"]})
    assert facts.words == ("`mood` labels 3 periods of dates of 2 people: 1 has one period, 1 has more. 1 person's "
                           "categories change over their recording. With your groups from ②, 1 person's group "
                           "changes.")
    assert facts.example == ("p1", ("cold", "hot"))
    many = _rows(["p1", "p1", "p2", "p2"], ["cold", "hot", "cold", "hot"], sessions=False)
    assert view.label_facts(many, name="mood", mode="span", numbers=False, classes={"c": ["cold"], "h": ["hot"]}) \
        .words.endswith("2 people's categories change over their recording. With your groups from ②, 2 people's "
                        "groups change.")
    assert view.label_facts(many, name="mood", mode="span", numbers=False, classes={"all": ["cold", "hot"]}) \
        .words.endswith(" With your groups from ②, nobody's group changes: the periods of the 2 people whose "
                        "categories change all fall in one group, so per person they are scored together.")
    numbers = _rows(["p1", "p1", "p2", "p2"], None, values=[3.0, 12.0, 7.0, 7.0])
    facts = view.label_facts(numbers, name="hdrs", mode="session", numbers=True, classes={"x": ["3.0"]})
    assert facts.words == ("`hdrs` labels 4 recording sessions of 2 people: 0 have one session, 2 have more. 1 "
                           "person's numbers differ between their sessions.")
    assert facts.n_groups_differ == 0


def test_the_facts_counts_take_thousands_separators():
    people = [f"p{i:05d}" for i in range(1200)]
    facts = view.label_facts(_rows(people, ["a"] * 1200), name="z", mode="session", numbers=False)
    assert facts.words.startswith("`z` labels 1,200 recording sessions of 1,200 people: 1,200 have one session, 0 "
                                  "have more.")


def test_the_person_level_refusal_names_how_many_and_one_of_them():
    assert view.person_level_refusal(3, ("p1", ("hc", "patients")), mode="session", clustering=False) == (
        "Person-level results are not possible with these groups: 3 people have sessions in more than one group "
        "(for example p1: hc and patients), and one result cannot be judged against two labels. Ways out:")
    assert view.person_level_refusal(1, ("p1", ("a", "b")), mode="session", clustering=False).startswith(
        "Person-level results are not possible with these groups: 1 person has sessions in more than one group")
    assert view.person_level_refusal(2, ("p1", ("cold", "hot")), mode="span", clustering=False) == (
        "Person-level results are not possible with these groups: 2 people's labels change over their recording "
        "into more than one group (for example p1: cold and hot), and one result cannot be judged against two "
        "labels. Ways out:")
    assert view.person_level_refusal(1, ("p1", ("a", "b")), mode="span", clustering=True) == (
        "Person-level results are not possible with these groups: 1 person's labels change over their recording "
        "into more than one group (for example p1: a and b), and one result cannot be compared with two labels. "
        "Ways out:")


def test_the_ways_out_follow_the_label_files_mode_and_the_analysis():
    ways = view.ways_out(mode="session", clustering=False)
    assert ways == {
        "per_session": ("Use session-level results instead: each session is judged against its own label, and the "
                        "person is kept."),
        "merge": ("Put their categories together in one group, in ②: a person whose categories all fall in one "
                  "group holds one label."),
        "curated": ("Supply a label file of your own with one category per person, chosen by a rule you can state in "
                    "your methods."),
    }
    assert view.ways_out(mode="session", clustering=True)["per_session"] == (
        "Use session-level results instead: each session is compared with its own label, and the person is kept.")
    assert view.ways_out(mode="span", clustering=False)["curated"] == (
        "Supply a label file of your own with one category per person, for example labelling only the stretch you "
        "study, chosen by a rule you can state in your methods.")
    assert view.CURATED_LABELS_LINK == "How a label file is made and supplied"


@pytest.mark.parametrize("fixed, levels, lines", [
    (compose.FIXED_FIELDS["classes"], _BOTH, [
        "A model gives each window a probability for each group, and a result is the mean of its windows' "
        "probabilities.",
        "A model that reads windows in order (a sequence model, one of the choices on the Models tab) scores each "
        "unbroken stretch of recording; a result combines its stretches, a longer stretch counting for more.",
        "In fitting, each person counts the same, however many windows they have."]),
    (compose.FIXED_FIELDS["value"], _SESSION, [
        "A model gives each window a number, and a result is the mean of its windows' numbers.",
        "In fitting, each person counts the same, however many windows they have."]),
    (compose.CLUSTERING_FIXED, _BOTH, [
        "The features of a person's windows, or a session's, are averaged, and a model puts that average in one "
        "cluster: each result is one cluster."]),
    (compose.CLUSTERING_FIXED, _PERSON, [
        "The features of a person's windows are averaged, and a model puts that average in one cluster: each result "
        "is one cluster."]),
    (compose.CLUSTERING_FIXED, _SESSION, [
        "The features of a session's windows are averaged, and a model puts that average in one cluster: each result "
        "is one cluster."]),
], ids=["classes", "value", "clustering-both", "clustering-person", "clustering-session"])
def test_how_results_are_made_says_only_the_analysis_own_lines(fixed, levels, lines):
    """What the page does not ask is said, from the composed experiment's fixed fields."""
    assert view.HOW_RESULTS_LABEL == "How results are made"
    assert view.how_results_made(fixed, levels=levels) == lines


def test_a_sequence_model_counting_each_stretch_once_says_so():
    fixed = {**compose.FIXED_FIELDS["classes"], "level_aggregation": {"units": "mean_probability", "blocks": "mean"}}
    assert view.how_results_made(fixed, levels=_BOTH)[1].endswith(
        "a result combines its stretches, each stretch counting once.")


@pytest.mark.parametrize("blocks, stretch", [("length_weighted", "a longer stretch counting for more."),
                                             ("mean", "each stretch counting once.")])
def test_a_vote_with_a_fixed_cut_off_says_how_windows_vote_and_how_a_sequence_models_stretches_count(blocks, stretch):
    """A spec voting at a fixed cut-off (``level_aggregation.units: "majority_vote"``) is said, not left silent; a
    sequence model's stretches reach the vote through their windows as they reach the mean, so the blocks line
    follows it too."""
    fixed = {**compose.FIXED_FIELDS["classes"], "level_aggregation": {"units": "majority_vote", "blocks": blocks}}
    lines = view.how_results_made(fixed, levels=_BOTH)
    assert lines[0] == ("A model gives each window a probability, and each window at or above a cut-off the experiment "
                        "states votes for the group a high score points to; a result is that group when at least half "
                        "its windows vote for it.")
    assert lines[1].endswith(stretch) and lines[2] == view.WEIGHTING_WORDS["per_person"]
    assert view.fixed_field_words(fixed, levels=_BOTH)["level_aggregation"] == f"{lines[0]} {lines[1]}"


def test_every_aggregator_but_a_clusterings_has_its_line():
    """A clustering's line depends on the levels offered (``CLUSTER_WORDS``); every other aggregator has its own."""
    from riseup.analysis import aggregate
    from riseup.models import schema

    named = {name for name, a in aggregate.AGGREGATORS.items() if set(a.kinds) - {schema.CLUSTERING}}
    assert named == set(view.UNITS_WORDS)


def test_the_check_at_the_end_of_the_page_says_the_records_count_or_the_refusal():
    record = {"n_in_several_states": 1234, "n_people": 4000, "level": "session"}
    assert view.several_labels_words(record) == (
        "1,234 of the 4,000 people this study scores hold more than one label; the run records the same count beside "
        "its results.")
    assert view.several_labels_words(None) == (
        "Everyone this study scores holds one label across all the windows it scores.")
    assert view.library_refusal_words("2 participant(s) hold units of two classes or more") == (
        "This study cannot be built as it stands, and RISE UP says why:\n\n2 participant(s) hold units of two "
        "classes or more")


def test_the_end_of_the_page_counts_the_results_at_the_level_chosen():
    """One result per person with a window, or per recording session of a person
    with a window; a session's id is counted within its person, as the scoring key counts it."""
    units = pd.DataFrame({"participant_id": ["a", "a", "a", "b", "b", "c"],
                          "session_id": ["s1", "s1", "s2", "s1", "s1", "s1"],
                          "target": ["x", "x", "y", "x", "x", "y"]})
    assert view.results_count(units, level="participant") == 3
    assert view.results_count(units, level="session") == 4
    assert view.results_count(units.iloc[:0], level="session") == 0
    assert view.results_count_words(100, level="participant") == "This study gives 100 results, one per person."
    assert view.results_count_words(2500, level="session") == (
        "This study gives 2,500 results, one per recording session.")
    assert view.results_count_words(1, level="participant") == "This study gives 1 result, one per person."


# --- the groups a classification tells apart ------------------------------------------------------------

CATEGORIES = ("bipolar", "depression", "schizophrenia", "healthy control")


def test_each_category_picked_is_its_own_group_named_by_its_code_with_nothing_to_name():
    groups = view.groups_from(CATEGORIES, ["depression", "bipolar"], [])
    assert groups.classes == {"bipolar": ("bipolar",), "depression": ("depression",)}
    assert groups.problems == () and groups.missing == ("which group a high score points to",)
    groups = view.groups_from(CATEGORIES, ["bipolar", "depression"], [], positive="depression")
    assert groups.positive == "depression" and groups.missing == ()


def test_a_code_that_is_no_name_gives_its_group_a_name_in_the_alphabet():
    groups = view.groups_from(CATEGORIES, ["healthy control", "bipolar", "schizophrenia"], [])
    assert list(groups.classes) == ["bipolar", "schizophrenia", "healthy_control"]
    assert groups.classes["healthy_control"] == ("healthy control",)
    assert groups.missing == () and groups.positive is None  # three groups: no positive to choose


def test_categories_put_together_form_one_group_and_the_rest_stand_on_their_own():
    groups = view.groups_from(CATEGORIES, ["bipolar", "depression", "healthy control"],
                              [("patients", ["depression", "bipolar"])], positive="patients")
    assert groups.classes == {"patients": ("bipolar", "depression"), "healthy_control": ("healthy control",)}
    assert groups.positive == "patients" and groups.missing == () and groups.problems == ()
    two_merges = view.groups_from(CATEGORIES, list(CATEGORIES), [("mood", ["bipolar", "depression"]),
                                                                 ("other", ["schizophrenia", "healthy control"])])
    assert two_merges.classes == {"mood": ("bipolar", "depression"), "other": ("schizophrenia", "healthy control")}


def test_a_category_not_picked_is_left_out_never_counted_as_another_group():
    groups = view.groups_from(CATEGORIES, ["bipolar", "healthy control"], [("patients", ["bipolar", "depression"])])
    assert groups.classes == {"patients": ("bipolar",), "healthy_control": ("healthy control",)}
    assert "depression" not in {c for cats in groups.classes.values() for c in cats}


def test_what_is_missing_is_said_in_the_order_it_is_chosen():
    assert view.groups_from(CATEGORIES, [], []).missing == ("the categories to tell apart",)
    assert view.groups_from(CATEGORIES, ["bipolar"], []).missing == ("two groups or more",)
    together = view.groups_from(CATEGORIES, ["bipolar", "depression"], [("patients", ["bipolar", "depression"])])
    assert together.classes == {"patients": ("bipolar", "depression")} and together.missing == ("two groups or more",)
    unnamed = view.groups_from(CATEGORIES, ["bipolar", "depression", "healthy control"],
                               [("", ["bipolar", "depression"])])
    assert unnamed.missing == ("a name for bipolar and depression put together",)
    empty = view.groups_from(CATEGORIES, ["bipolar", "depression", "healthy control"], [("patients", [])])
    assert empty.missing == ("the categories patients gathers",)
    assert view.groups_from(CATEGORIES, ["bipolar", "depression"], [("", [])]).classes == {
        "bipolar": ("bipolar",), "depression": ("depression",)}  # an empty row is no row


def test_a_group_that_cannot_be_built_says_why():
    bad_name = view.groups_from(CATEGORIES, ["bipolar", "depression", "healthy control"],
                                [("the patients", ["bipolar", "depression"])])
    assert bad_name.problems and "'the patients'" in bad_name.problems[0] and "letters, digits" in bad_name.problems[0]
    twice = view.groups_from(CATEGORIES, ["bipolar", "depression", "healthy control"],
                             [("a", ["bipolar"]), ("b", ["bipolar", "depression"])])
    assert any("'bipolar'" in p and "one group at most" in p for p in twice.problems)
    clash = view.groups_from(CATEGORIES, ["bipolar", "depression"], [("depression", ["bipolar"])])
    assert any("'depression'" in p and "twice" in p for p in clash.problems)
    for groups in (bad_name, twice, clash):
        assert groups.positive is None and "a fix to the groups above" in groups.missing


def test_a_positive_group_no_longer_among_the_groups_is_not_kept():
    groups = view.groups_from(CATEGORIES, ["bipolar", "depression"], [], positive="patients")
    assert groups.positive is None and groups.missing == ("which group a high score points to",)


def test_categories_put_together_offer_only_the_picked_ones_no_other_row_holds():
    picked = ["bipolar", "depression", "healthy control"]
    merges = [("patients", ["bipolar", "depression"]), ("", [])]
    assert view.merge_options(picked, merges, 0) == ["bipolar", "depression", "healthy control"]
    assert view.merge_options(picked, merges, 1) == ["healthy control"]


def test_a_saved_tasks_classes_open_into_the_picks_and_the_categories_put_together():
    for classes in ({"bipolar": ["bipolar"], "depression": ["depression"]},
                    {"patients": ["bipolar", "depression"], "healthy_control": ["healthy control"]},
                    {"well": ["bipolar"], "unwell": ["depression", "schizophrenia"]}):
        picked, merges = view.groups_form(classes)
        rebuilt = view.groups_from(CATEGORIES, picked, merges).classes
        assert {k: set(v) for k, v in rebuilt.items()} == {k: set(v) for k, v in classes.items()}
    picked, merges = view.groups_form({"patients": ["bipolar", "depression"], "healthy_control": ["healthy control"]})
    assert picked == ["bipolar", "depression", "healthy control"]
    assert merges == [("patients", ["bipolar", "depression"])]


def test_a_clustering_compares_its_clusters_with_categories_and_never_calls_them_groups():
    """The same step, in clustering's words: the categories picked choose who is put into clusters and what the
    clusters are compared with; "group" keeps its one meaning, what a classification tells apart."""
    groups = view.groups_from(CATEGORIES, [], [], clustering=True)
    assert groups.missing == ("the categories to compare the clusters with",)
    one = view.groups_from(CATEGORIES, ["bipolar"], [], clustering=True)
    assert one.missing == ("two categories or more, once put together",)
    for words in (view.GROUPS_WORDS["clustering"], view.groups_from(CATEGORIES, ["bipolar"], [("x y", ["bipolar"])],
                                                                     clustering=True).problems):
        text = " ".join(words.values()) if isinstance(words, dict) else " ".join(words)
        assert "group" not in text.lower(), text
    assert "group" in view.GROUPS_WORDS["classification"]["pick_note"]


def test_a_clusterings_question_of_whose_recordings_waits_for_an_answer():
    """Asked with nothing chosen, with its question mark, and the study waits for
    it; then a label file only where the people holding chosen categories are clustered."""
    assert view.CLUSTER_WHO_QUESTION == "Whose recordings are put into clusters?"
    assert view.labels_missing(clustering=True, who=None, labelling=None) == (
        "whose recordings are put into clusters",)
    assert view.labels_missing(clustering=True, who=view.CLUSTER_EVERYONE, labelling=None) == ()
    assert view.labels_missing(clustering=True, who=view.CLUSTER_STATES, labelling=None) == ("the label file",)
    assert view.labels_missing(clustering=True, who=view.CLUSTER_STATES, labelling="f",
                               groups_missing=("the categories to compare the clusters with",)) == (
        "the categories to compare the clusters with",)
    assert view.labels_missing(clustering=False, who=None, labelling=None) == ("the label file",)
    assert view.labels_missing(clustering=False, who=None, labelling="f", groups_missing=("x",)) == ("x",)
    lowered = " ".join([view.CLUSTER_WHO_QUESTION, view.CLUSTER_WHO_HELP, view.CLUSTER_WHO_MISSING,
                        *view.CLUSTER_WHO_WORDS.values()]).lower()
    assert not [b for b in _BANNED if b in lowered]


def test_a_regressions_label_file_says_its_numbers_and_never_that_a_model_predicts_them():
    """The models learn to give the number from the wearable data."""
    assert view.number_label_words("0 to 52") == (
        "A number per recording session (0 to 52): the models learn to give it from the wearable data.")
    assert "predict" not in view.number_label_words(None).lower()


def test_a_clusterings_high_score_tooltip_names_the_model_selection_set():
    """The set's name in full, as ⑤ introduces it, never "selection data"."""
    assert "found on the model-selection set" in view.GROUPS_WORDS["clustering"]["positive_help"]
    for words in view.GROUPS_WORDS.values():
        assert "selection data" not in " ".join(words.values())


def test_a_category_reads_with_its_meaning_and_people_and_a_group_with_its_categories():
    from riseup.viz.views import model as model_view

    described = model_view.LabelState(state="bd", n_rows=40, n_participants=23, description="bipolar disorder")
    bare = model_view.LabelState(state="hc", n_rows=9, n_participants=1, description=None)
    assert view.category_words(described) == "bd: bipolar disorder, 23 people"
    assert view.category_words(bare) == "hc (1 person)"
    assert view.group_label("patients", ("bd", "mdd")) == "patients (bd, mdd)"
    assert view.group_label("bd", ("bd",)) == "bd"
    assert view.groups_sentence({"patients": ("bd", "mdd"), "hc": ("hc",)}) == "**patients** (bd, mdd) and **hc**"


def test_the_analyses_come_in_two_groups_those_that_learn_from_labels_first():
    """① in two groups: the analyses whose models learn from labels, then those that learn
    without them, each with the built ones before the planned ones; every analysis that predicts a label is in the
    first group, and clustering and novelty detection are in the second."""
    from riseup.models.tasks import analyses
    from riseup.models.tasks import spec as task_spec

    predicting = {k for k, a in analyses.ANALYSES.items() if a.question == task_spec.PREDICTION}
    assert predicting <= set(view.LEARN_FROM_LABELS) <= set(analyses.ANALYSES)
    assert not {"clustering", "novelty", "normative", "pretraining"} & set(view.LEARN_FROM_LABELS)

    def choice(key, state):
        return view.AnalysisChoice(key=key, name=key.title(), asks="", state=state, reason=None, labellings=(),
                                   docs=None, command_line=False)

    choices = [choice("classification", view.AVAILABLE), choice("regression", view.UNAVAILABLE),
               choice("clustering", view.AVAILABLE), choice("novelty", view.PLANNED),
               choice("ranking", view.PLANNED), choice("normative", view.PLANNED)]
    labelled, unlabelled = view.analysis_groups(choices)
    assert (labelled.learns_from_labels, labelled.heading, labelled.caption) == (
        True, "Models that learn from labels", None)
    assert [c.key for c in labelled.choices] == ["classification", "regression", "ranking"]
    assert (unlabelled.learns_from_labels, unlabelled.heading) == (False, "Models that learn without labels")
    assert unlabelled.caption == view.WITHOUT_LABELS_CAPTION and "never guide" in unlabelled.caption
    assert [c.key for c in unlabelled.choices] == ["clustering", "novelty", "normative"]
    assert view.analysis_groups(choices[:2]) == (labelled.__class__(
        learns_from_labels=True, heading="Models that learn from labels", caption=None, choices=tuple(choices[:2])),)


# --- the study, a line per pane ----------------------------------------------------------------------------------

_UNIT = {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}

#: The page's words never say these, whole words or their forms.
_SUMMARY_BANNED = r"\b(outcomes?|states?|targets?|class|classes|predict\w*)\b"


def _split(name="my_split", *, parts=None, subsets=None, test=None):
    from riseup.viz.views import model as model_view

    parts, subsets = parts or {}, subsets or {}
    n = test if test is not None else (sum(parts.values()) or sum(subsets.values()))
    return model_view.SplitSummary(name=name, n_participants=n, sets={"pretrain_held_out": n}, parts=parts, subsets=subsets,
                                   how="drawn by RISE UP", frozen=True, problem=None, columns={}, recorded=True,
                                   assignment_hash=name)


def _checked(summary) -> list[str]:
    """The lines, each held to the page's vocabulary: labelled in bold by its name, in the panes' order, with
    no circled number anywhere, no em dash, no banned word."""
    import re

    assert summary.heading == view.SUMMARY_HEADING == "Your study"
    assert view.SUMMARY_NAMES == ("Analysis", "Labels", "Windows", "Results", "Split", "Recruitment")
    for name, line in zip(view.SUMMARY_NAMES, summary.lines):
        assert line.startswith(f"**{name}**: "), line
        assert not set(line) & set(view.PANE_NUMBERS), line
        assert "—" not in line and not line.endswith("."), line
        assert not re.search(_SUMMARY_BANNED, line.replace("Classification", ""), flags=re.IGNORECASE), line
    assert not set(summary.markdown) & set(view.PANE_NUMBERS) and summary.heading not in summary.markdown
    return list(summary.lines)


def test_the_demo_study_reads_a_line_per_pane_in_the_words_each_pane_says():
    """A demo study: a classification of cases against controls on a feature set's windows, per person, nested
    cross-validation, a number chosen for each group."""
    cases = ["bd", "mdd", "scz"]
    task = compose.task_dict(labelling="dx", labelling_mode="session", level="participant", unit=_UNIT,
                             split="my_split", target_kind="classes",
                             classes={"cases": cases, "hc": ["hc"]},
                             positive_class="cases")
    split = _split("my_split", parts={0: 20, 1: 20, 2: 20, 3: 20, 4: 20})
    summary = view.design_summary(analysis="Classification", task=task, design="nested_cross_validation",
                                  clustering=False, split=split, feature_set="E60_L1_S1_enmo")
    assert _checked(summary) == [
        "**Analysis**: Classification",
        "**Labels**: `dx`, **cases** (bd, mdd, scz) against **hc**; a high score points to **cases**",
        "**Windows**: a window per day, at 1-minute resolution; gaps are not bridged (feature set "
        "`E60_L1_S1_enmo`)",
        "**Results**: one result per person",
        "**Split**: Nested cross-validation on `my_split`, which deals 100 people into 5 folds of 20",
        "**Recruitment**: a number chosen for each group, as in a case-control study",
    ]
    # No second colon after a line's name, but the one introducing a list of a split's sets.
    assert all(line.count(":") == 1 for line in summary.lines)
    # Each line a paragraph of its own, under no heading and no bullet: the heading is the section's label.
    assert summary.markdown == "\n\n".join(summary.lines)
    # Each piece is the pane's own words: one definition per phrase.
    assert all(view.groups_sentence({name: cats}) in summary.lines[1] for name, cats in task["classes"].items())
    assert split_use.split_holds(split, "nested_cv") in summary.lines[4]
    assert split_use.split_facts(split, "nested_cv") == f"`my_split` {split_use.split_holds(split, 'nested_cv')}."
    assert view.windows_words(**_UNIT).rstrip(".")[1:] in summary.lines[2]


def test_a_classification_of_three_groups_names_no_group_a_high_score_points_to_and_hold_out_says_its_sets():
    task = compose.task_dict(labelling="dx", labelling_mode="session", level="session", unit=_UNIT, split="s",
                             target_kind="classes", classes={"bd": ["bd"], "mdd": ["mdd"], "hc": ["hc"]},
                             representative="all")
    lines = _checked(view.design_summary(
        analysis="Classification", task=task, design="hold_out", clustering=False,
        split=_split("s", subsets={"task_fit": 60, "task_select": 20, "task_evaluate": 20})))
    assert lines[1] == "**Labels**: `dx`, groups **bd**, **mdd** and **hc**"
    assert lines[3] == "**Results**: one result per recording session"
    assert lines[4] == ("**Split**: Hold-out on `s`, which splits 100 people: 60 into the training set, 20 into the "
                        "model-selection set, 20 into the evaluation set")
    assert lines[5] == "**Recruitment**: drawn from the population the question is about"


def test_a_regression_says_its_number_and_no_group_and_windows_set_by_hand_say_the_gap_bridged():
    unit = {"epoch_length_s": 60, "length": 7, "step_size": 1, "max_gap_days": 2}
    task = compose.task_dict(labelling="phq9", labelling_mode="session", level="session", unit=unit, split="s",
                             target_kind="value", representative={"column": "site", "values": ["a", "b"]})
    lines = _checked(view.design_summary(analysis="Regression", task=task, design="nested_cross_validation",
                                         clustering=False, split=_split("s", parts={0: 4, 1: 4, 2: 4})))
    assert lines == [
        "**Analysis**: Regression",
        "**Labels**: `phq9`, a number per recording session",
        "**Windows**: 7-day windows, a new one every day, at 1-minute resolution; gaps of up to 2 days are bridged",
        "**Results**: one result per recording session",
        "**Split**: Nested cross-validation on `s`, which deals 12 people into 3 folds of 4",
        "**Recruitment**: drawn from the population the question is about (only the people whose `site` is a or b)",
    ]
    # recruited over a chosen range, ⑥'s first answer is worded for a regression (split_use.recruitment_answers)
    chosen = view.design_summary(analysis="Regression", task={**task, "representative": None},
                                 design="nested_cross_validation", clustering=False,
                                 split=_split("s", parts={0: 4, 1: 4, 2: 4}))
    assert chosen.lines[5] == "**Recruitment**: across a chosen range of the number"


def test_a_clustering_with_labels_says_what_its_clusters_are_compared_with():
    task = compose.clustering_task_dict(labelling="dx", labelling_mode="session", level="participant", unit=_UNIT,
                                        split="s", classes={"patients": ["bd", "mdd"], "hc": ["hc"]},
                                        positive_class="patients")
    lines = _checked(view.design_summary(analysis="Clustering", task=task, design="hold_out", clustering=True,
                                         split=_split("s", subsets={"task_fit": 6, "task_select": 3,
                                                                    "task_evaluate": 3}),
                                         groupings=("sex",)))
    assert lines[1] == ("**Labels**: `dx`, the clusters compared with **patients** (bd, mdd) and **hc**; a high score "
                        "points to **patients**; the clusters are also compared with the label file `sex`")
    assert lines[5] == "**Recruitment**: a number chosen for each category"  # ⑥'s words for a clustering


def test_describing_everyone_says_how_many_people_are_clustered_and_asks_nothing_of_recruitment():
    """A clustering of everyone reads no label file, so ⑥ is not asked and has no line; Describe has no folds or
    sets, so ⑤ says how many people are put in clusters: those of the split, or, with no split, those with a
    window, where ③ counted them."""
    task = compose.clustering_task_dict(labelling=None, labelling_mode=None, level="session", unit=_UNIT,
                                        split="s")
    lines = _checked(view.design_summary(analysis="Clustering", task=task, design="describe", clustering=True,
                                         split=_split("s", test=100), groupings=("sex", "dx")))
    assert lines == [
        "**Analysis**: Clustering",
        "**Labels**: no label file (everyone with recordings); the clusters are compared with the label files `sex` "
        "and `dx`",
        "**Windows**: a window per day, at 1-minute resolution; gaps are not bridged",
        "**Results**: one result per recording session",
        "**Split**: Describe on `s`, which holds 100 people, all put in clusters at once",
    ]
    nobody = dict(task, split=None)
    lines = _checked(view.design_summary(analysis="Clustering", task=nobody, design="describe", clustering=True,
                                         n_people=12))
    assert lines[1] == "**Labels**: no label file (everyone with recordings)"
    assert lines[4] == ("**Split**: Describe, and this dataset has no split, so everyone with recordings is put in "
                        "clusters (12 people with at least one window)")
    uncounted = view.design_summary(analysis="Clustering", task=nobody, design="describe", clustering=True)
    assert uncounted.lines[4] == ("**Split**: Describe, and this dataset has no split, so everyone with recordings is "
                                  "put in clusters")
    named = view.design_summary(analysis="Clustering", task=dict(task, split="gone"), design="describe",
                                clustering=True)
    assert named.lines[4] == "**Split**: Describe on `gone`"


# --- what the study still needs, each with its pane -------------------------------------------------------------


def test_each_pane_heading_is_its_number_then_its_title_as_the_page_draws_it():
    """One definition of the panes' headings, read by the page and by the list of what is still to choose; ④'s title
    follows the levels offered."""
    assert [view.pane_heading(n) for n in (1, 2, 3, 5, 6)] == [
        "① Which analysis do you want to run?", "② Which labels do you want to use?", "③ Segmentation and windowing",
        "⑤ How this dataset is used", "⑥ How the people were recruited"]
    assert view.pane_heading(4, levels=["participant", "session"]) == "④ Person-level or session-level results"
    assert view.pane_heading(4, levels=["participant"]) == "④ Person-level results"
    assert view.pane_title(4) == view.level_heading(()) == "Level of the results"


def test_with_no_analysis_only_the_analysis_is_missing_in_its_pane():
    """The panes below ① are not drawn until an analysis is picked, so nothing else is listed."""
    (only,) = view.missing_answers(analysis=False, windows=False, level=False, design=False)
    assert (only.pane, only.title, only.words) == (1, "Which analysis do you want to run?", "the analysis")
    assert only.heading == "① Which analysis do you want to run?"
    assert view.missing_words([only]) == ("The study is not designed yet. Still to choose: the analysis (① Which "
                                          "analysis do you want to run?).")


def test_every_missing_answer_carries_its_pane_in_the_panes_order():
    """②'s answers in :func:`labels_missing`'s words, then ③ to ⑥; a split only once a design is chosen, the way out
    of ④'s refusal in ④."""
    missing = view.missing_answers(
        analysis=True, labels=view.labels_missing(clustering=False, who=None, labelling=None), windows=False,
        level=False, design=False, split=False, recruitment=False, levels=["participant", "session"])
    assert [(m.pane, m.words) for m in missing] == [
        (2, "the label file"), (3, "the windows"), (4, "the level of the results"), (5, "how this dataset is used"),
        (6, "how the people were recruited")]
    assert [m.heading for m in missing] == [view.pane_heading(m.pane, levels=["participant", "session"])
                                            for m in missing]
    later = view.missing_answers(analysis=True, labels=("two groups or more",), ways_out=False, split=False,
                                 levels=["participant"])
    assert [(m.heading, m.words) for m in later] == [
        ("② Which labels do you want to use?", "two groups or more"),
        ("④ Person-level results", "one of the ways out"), ("⑤ How this dataset is used", "a split")]
    assert view.missing_answers(analysis=True) == ()
    # every answer the page may list is in one table, each with its pane
    assert {pane for pane, _ in view.MISSING_WORDS.values()} == {1, 3, 4, 5, 6}
    assert set(view.PANE_TITLES) | {4} == set(range(1, len(view.PANE_NUMBERS) + 1))


def test_the_list_is_worded_for_study_design_and_for_models_whose_own_panes_are_numbered_too():
    """Study design: the study is not designed yet, each answer followed by its pane; Models: the same answers, each
    pane named as an item of the Study design tab, since a bare ③ there is one of Models' own
    panes. Answers are parted by semicolons: some of ②'s hold a comma."""
    missing = view.missing_answers(analysis=True, labels=("two categories or more, once put together",),
                                   windows=False, levels=["participant"])
    assert view.missing_words(missing) == (
        "The study is not designed yet. Still to choose: two categories or more, once put together (② Which labels "
        "do you want to use?); the windows (③ Segmentation and windowing).")
    assert view.missing_words(missing, on_models=True) == (
        "**Study design** is not finished. Still to choose: two categories or more, once put together (step ② of "
        "the Study design tab, Which labels do you want to use?); the windows (step ③ of the Study design tab, "
        "Segmentation and windowing).")
    # An answer whose words are its pane's title is said by its pane alone.
    same = view.missing_answers(analysis=True, design=False, recruitment=False, levels=["participant"])
    assert [m.words.lower() == m.title.lower() for m in same] == [True, True]
    assert view.missing_words(same) == ("The study is not designed yet. Still to choose: ⑤ How this dataset is used; "
                                        "⑥ How the people were recruited.")
    assert view.missing_words(same, on_models=True) == (
        "**Study design** is not finished. Still to choose: step ⑤ of the Study design tab, How this dataset is "
        "used; step ⑥ of the Study design tab, How the people were recruited.")
    import re

    for words in (view.missing_words(missing), view.missing_words(missing, on_models=True),
                  *(w for _, w in view.MISSING_WORDS.values()), view.MISSING_LEAD, view.MISSING_LEAD_ON_MODELS,
                  view.UNSEEN_WORDS, view.REFUSED_ON_MODELS):
        assert "—" not in words and not [b for b in _BANNED if re.search(rf"\b{b}", words.lower())], words


def test_models_names_study_designs_panes_where_study_design_was_not_drawn_this_session():
    """With nothing known of what Study design still needs, the Models tab names its panes, by their headings,
    ⑥ as asked only of a study with labels; where the library refused the study, that Study design says why."""
    assert view.UNSEEN_WORDS == (
        "Design the study first, on the **Study design** tab: ① Which analysis do you want to run?; ② Which labels do "
        "you want to use?; ③ Segmentation and windowing; ④ Level of the results; ⑤ How this dataset is used; and, for "
        "a study with labels, ⑥ How the people were recruited. The models that can answer it are chosen here.")
    assert all(view.pane_heading(n) in view.UNSEEN_WORDS for n in range(1, 7))
    assert view.REFUSED_ON_MODELS.startswith("**Study design** cannot build this study as it stands")


# --- the steps, for the tab's step bar -------------------------------------------------------------------------

_CLASSIFICATION = dict(analysis="Classification", labelling="group", classes={"case": ("mdd",), "control": ("hc",)},
                       unit={"epoch_length_s": 60, "length": 7, "step_size": 7, "max_gap_days": 1},
                       level="participant", design=split_use.NESTED, split="demo_v1", recruitment="none")


def _states(steps):
    return [s.state for s in steps]


def test_a_designed_classification_is_six_steps_done_each_with_its_answer_in_a_few_words():
    from riseup.viz.views import steps as steps_view

    steps = view.design_steps(missing=(), **_CLASSIFICATION)
    assert [s.number for s in steps] == [1, 2, 3, 4, 5, 6]
    # ⑥'s bar title is Sampling; its summary line keeps the name Recruitment (SUMMARY_NAMES)
    assert [s.title for s in steps] == list(view.STEP_TITLES) == [
        "Analysis", "Labels", "Windows", "Level", "Split", "Sampling"]
    assert _states(steps) == [steps_view.DONE] * 6
    assert [s.answer for s in steps] == ["Classification", "group: case, control", "7-day windows", "per person",
                                         "nested CV · demo_v1", "case-control"]
    # The wording rule: an answer stands alone, in a few words, with no "Done:" and no full stop.
    for s in steps:
        assert 1 <= len(s.answer.replace(" · ", " ").split()) <= 4, s.answer
        assert not s.answer.endswith(".") and "Done" not in s.answer and s.reason is None


def test_with_no_analysis_chosen_every_step_is_to_choose_and_the_later_ones_say_they_wait_for_it():
    from riseup.viz.views import steps as steps_view

    steps = view.design_steps(missing=view.missing_answers(analysis=False))
    assert _states(steps) == [steps_view.TODO] * 6
    assert steps[0].reason == "Still to choose: the analysis."
    assert {s.reason for s in steps[1:]} == {view.STEP_WAITS_FOR_ANALYSIS}
    assert all(s.answer is None for s in steps)
    assert not steps_view.reachable(steps, 2)


def test_a_step_is_to_choose_exactly_where_missing_answers_lists_its_pane_and_says_those_answers():
    """No new rule: the states are ``missing_answers`` grouped by pane."""
    from riseup.viz.views import steps as steps_view

    missing = view.missing_answers(analysis=True, labels=("the label file", "two categories or more"), windows=False,
                                   level=False, ways_out=False, design=True, split=False, recruitment=False,
                                   levels=["participant", "session"])
    steps = view.design_steps(missing=missing, analysis="Classification", labelling="z", design=split_use.HOLD_OUT)
    assert _states(steps) == [steps_view.DONE] + [steps_view.TODO] * 5
    assert [s.reason for s in steps[1:]] == [
        "Still to choose: the label file; two categories or more.", "Still to choose: the windows.",
        "Still to choose: the level of the results; one of the ways out.", "Still to choose: a split.",
        "Still to choose: how the people were recruited."]
    for flags in (dict(windows=False), dict(level=False), dict(ways_out=False), dict(design=False),
                  dict(split=False), dict(recruitment=False), dict(labels=("the label file",))):
        missing = view.missing_answers(analysis=True, **flags)
        steps = view.design_steps(missing=missing, **_CLASSIFICATION)
        assert {s.number for s in steps if s.state == steps_view.TODO} == {m.pane for m in missing}, flags


def test_recruitment_is_not_needed_where_no_label_file_is_read_and_says_why():
    """A clustering of everyone reads no label file, so ⑥ asks nothing; the bar says so in words."""
    from riseup.viz.views import steps as steps_view

    steps = view.design_steps(missing=(), analysis="Clustering", labelling=None,
                              unit={"length": 1}, level="session", design=split_use.DESCRIBE, split=None)
    assert _states(steps) == [steps_view.DONE] * 5 + [steps_view.NOT_NEEDED]
    assert steps[5].answer == view.NO_LABELS_READ == "no labels read"
    assert steps[5].reason == view.NO_LABELS_READ_REASON
    assert [s.answer for s in steps[:5]] == ["Clustering", "no label file", "1-day windows",
                                             "per recording session", "Describe · everyone"]
    # Past the last needed step is the end view, and Back from it skips ⑥.
    assert steps_view.next_number(steps, 5, has_end=True) == 7
    assert steps_view.previous_number(steps, 7) == 5


def test_recruitment_waits_while_the_labels_are_still_to_choose():
    """A classification with no label file chosen yet is not a study without labels: ⑥ waits, it is not dropped."""
    from riseup.viz.views import steps as steps_view

    missing = view.missing_answers(analysis=True, labels=("the label file",))
    steps = view.design_steps(missing=missing, analysis="Classification", labelling=None)
    assert steps[5].state == steps_view.TODO and steps[5].reason == view.STEP_WAITS_FOR_LABELS
    assert steps[1].state == steps_view.TODO


@pytest.mark.parametrize(("given", "number", "answer"), [
    (dict(labelling="punkte", numbers=True, classes={}), 2, "punkte: a number"),
    (dict(numbers=True, recruitment="none"), 6, "a chosen range"),
    (dict(recruitment="all"), 6, "from the population"),
    (dict(recruitment="column"), 6, "a marked part"),
    (dict(level="session"), 4, "per recording session"),
    (dict(design=split_use.HOLD_OUT, split="mine_v1"), 5, "Hold-out · mine_v1"),
    (dict(design=split_use.DESCRIBE, split="mine_v1"), 5, "Describe · mine_v1"),
    (dict(unit={"length": 1}), 3, "1-day windows"),
    (dict(classes={f"group_{i}": (f"c{i}",) for i in range(5)}), 2, "group: 5 groups"),
    (dict(labelling="mood", classes={"low": ("a",), "mid": ("b",), "high": ("c",)}), 2, "mood: low, mid, high"),
])
def test_each_answer_on_the_bar(given, number, answer):
    steps = view.design_steps(missing=(), **{**_CLASSIFICATION, **given})
    assert steps[number - 1].answer == answer


def test_the_end_view_is_done_once_the_study_stands_and_to_choose_with_the_librarys_refusal():
    from riseup.viz.views import steps as steps_view

    done = view.end_step(missing=())
    assert (done.number, done.title, done.state, done.answer) == (7, view.SUMMARY_HEADING, steps_view.DONE,
                                                                  view.END_DESIGNED)
    waits = view.end_step(missing=view.missing_answers(analysis=True, windows=False))
    assert waits.state == steps_view.TODO and waits.reason == view.END_WAITS
    refused = view.end_step(missing=(), refusal="3 people hold two labels")
    assert refused.state == steps_view.TODO
    assert refused.reason == view.library_refusal_words("3 people hold two labels")
    # Every step settled and the study refused: the end view opens, to say why.
    steps = view.design_steps(missing=(), **_CLASSIFICATION)
    assert steps_view.current(steps, None, has_end=True) == 7


def test_a_clustering_of_everyone_says_where_its_agreement_with_a_label_file_is_read():
    """⑥ is not asked of a study reading no label file, but of each file its clusters are compared
    with on Results, once it has run; AMI and ARI are named where the clusters are said to be compared."""
    assert view.NO_LABELS_READ_REASON == ("Not asked here: this study reads no label file. Once it has run, compare "
                                          "its clusters with any label file on Results, which asks this then.")
    assert "AMI and ARI" in view.EVERYONE_CLUSTERS_WORDS and "**Results**" in view.EVERYONE_CLUSTERS_WORDS
    assert view.EVERYONE_CLUSTERS_WORDS.endswith("Comparing chooses nothing.")
    lowered = view.EVERYONE_CLUSTERS_WORDS.lower()
    assert not [b for b in _BANNED if b in lowered] and "—" not in lowered


def test_the_steps_words_keep_the_pages_rules():
    import re

    for words in (*view.STEP_TITLES, view.STEP_WAITS_FOR_ANALYSIS, view.STEP_WAITS_FOR_LABELS, view.NO_LABELS_READ,
                  view.NO_LABELS_READ_REASON, view.END_DESIGNED, view.END_WAITS, view.GO_TO_LEVEL):
        assert "—" not in words and not [b for b in _BANNED if re.search(rf"\b{b}", words.lower())], words
    assert all(" " not in title for title in view.STEP_TITLES)  # one word each, so the bar never cuts one


def test_an_opened_experiment_comes_back_on_the_feature_set_with_its_windows():
    """A task keeps its windows, not the set ③ named: of the complete sets with those windows, the first its models
    read, else the first by name; with none, the windows come back set by hand."""
    matching = ["E3600_L7_S7_hr_avg", "E3600_L7_S7_steps"]
    assert view.opened_feature_set(matching, ["E3600_L7_S7_steps", "E3600_L7_S7_hr_avg"]) == "E3600_L7_S7_steps"
    assert view.opened_feature_set(matching, ["E60_L1_S1_enmo", "E3600_L7_S7_hr_avg"]) == "E3600_L7_S7_hr_avg"
    assert view.opened_feature_set(matching, []) == "E3600_L7_S7_hr_avg"
    assert view.opened_feature_set([], ["E3600_L7_S7_steps"]) is None
