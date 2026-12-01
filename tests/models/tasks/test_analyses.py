"""``tasks.analyses``: the declared analyses, held to the words they borrow from the task layer and the registry.

The table below pins each entry: other modules read the
fields for words and the support check (``support.check_analyses``) reads them for the axes, so a changed
entry is a changed contract. The aggregators are read from this test only, since ``riseup.models`` imports
nothing of ``riseup.analysis``.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
from pathlib import Path

import pytest

from riseup.models import registry
from riseup.models import schema as models_schema
from riseup.models.tasks import analyses, presets, spec
from tests._requires import needs_path

DOCS = Path(__file__).resolve().parents[3] / "docs"

#: The table of analyses: key -> (status, question, target_kinds, task_kinds, labels, several_labels, unit_aggregation).
TABLE = {
    "classification": ("dashboard", "prediction", ("classes",), ("binary", "multiclass"), "required",
                       "kept_per_visit", "mean_probability"),
    "regression": ("dashboard", "prediction", ("value",), ("regression",), "required", "kept_per_visit",
                   "mean_value"),
    "clustering": ("dashboard", "clustering", ("classes", "none"), ("clustering",), "optional", "kept_per_visit",
                   "key_value"),
    "novelty": ("command_line", "novelty", ("classes",), ("novelty",), "required", "within_person", None),
    "ranking": ("planned", None, (), (), None, None, None),
    "normative": ("planned", None, (), (), None, None, None),
    "pretraining": ("library", None, (), (), "none", None, None),
}

_AXES = ("status", "question", "target_kinds", "task_kinds", "labels", "several_labels", "unit_aggregation")

#: The fields an analysis run from the command line leaves empty, and why: a detector's score is per
#: person and day, so no unit is aggregated; pre-training runs no task spec, so it has no question, target, task kind
#: or several-labels rule; and neither is in the dashboard, so neither says how it uses labels there.
EMPTY_ON_PURPOSE = {
    "novelty": {"unit_aggregation", "label_use"},
    "pretraining": {"question", "target_kinds", "task_kinds", "several_labels", "unit_aggregation", "label_use"},
}


def test_the_entries_are_the_plans_table_in_the_pages_order():
    assert list(analyses.ANALYSES) == list(TABLE)
    for key, row in TABLE.items():
        entry = analyses.ANALYSES[key]
        assert entry.key == key
        assert tuple(getattr(entry, field) for field in _AXES) == row, key


def test_every_non_planned_entry_fills_every_field():
    for entry in analyses.ANALYSES.values():
        filled = {f.name for f in dataclasses.fields(entry) if getattr(entry, f.name) not in (None, (), "")}
        if entry.status == "planned":
            assert filled == {"key", "name", "asks", "why", "status", "docs"}, entry.key
            continue
        every = {f.name for f in dataclasses.fields(entry)}
        assert filled == every - EMPTY_ON_PURPOSE.get(entry.key, set()), entry.key
    # Only an analysis run from the command line leaves a field empty: a dashboard one runs a task spec, which needs
    # them all.
    assert all(analyses.ANALYSES[k].status in ("command_line", "library") for k in EMPTY_ON_PURPOSE)


def test_each_question_has_a_preset():
    for question in spec.QUESTIONS:
        preset = presets.for_question(question)
        assert preset.built and preset.pinned["question"] == question
    for entry in analyses.ANALYSES.values():
        preset = analyses.preset_for(entry)
        if entry.question is None:
            assert preset is None, entry.key
        else:
            assert preset.built and preset.pinned["question"] == entry.question, entry.key
    with pytest.raises(KeyError, match="pin the question 'ranking'"):
        presets.for_question("ranking")


def test_the_axes_are_the_task_layers_words():
    for entry in analyses.ANALYSES.values():
        assert entry.question is None or entry.question in spec.QUESTIONS
        assert set(entry.target_kinds) <= set(spec.TARGET_KINDS), entry.key
        assert (entry.labels == "optional") == (spec.NO_TARGET in entry.target_kinds), entry.key
        for kind in entry.target_kinds:
            if kind != spec.NO_TARGET:
                assert kind in models_schema.LABEL_KIND_OF_TARGET, entry.key


def test_task_kinds_are_the_schemas_words_and_the_registrys_tuples():
    by_key = {key: entry.task_kinds for key, entry in analyses.ANALYSES.items()}
    assert set().union(*by_key.values()) == set(models_schema.TASK_KINDS)
    assert by_key["classification"] == registry.SUPERVISED_TASK_KINDS == (models_schema.BINARY,
                                                                           models_schema.MULTICLASS)
    assert by_key["regression"] == registry.REGRESSION_TASK_KINDS == (models_schema.REGRESSION,)
    assert by_key["clustering"] == registry.CLUSTERING_TASK_KINDS == (models_schema.CLUSTERING,)
    assert by_key["novelty"] == registry.NOVELTY_TASK_KINDS == (models_schema.NOVELTY,)


def test_unit_aggregation_is_an_aggregator_applying_to_the_kinds():
    from riseup.analysis import aggregate

    for entry in analyses.ANALYSES.values():
        if entry.unit_aggregation is None:
            continue
        aggregator = aggregate.AGGREGATORS[entry.unit_aggregation]
        assert set(entry.task_kinds) <= set(aggregator.kinds), entry.key
        assert not aggregator.needs_threshold, entry.key  # no threshold policy on the page


@needs_path("docs", what="the docs pages")
def test_each_docs_page_exists_with_its_section():
    for entry in analyses.ANALYSES.values():
        page, _, anchor = entry.docs.partition("#")
        path = DOCS / page
        assert path.is_file(), entry.key
        if anchor:
            headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
            slugs = {re.sub(r"[^a-z0-9 _-]", "", h.lower()).strip().replace(" ", "-") for h in headings}
            assert anchor in slugs, entry.key


def test_status_reasons_cover_every_status_and_say_whether_it_is_built():
    """Whether an analysis is in the dashboard and, where it is not, whether it is built: one run from a terminal
    says it is under development, one not built says so, and one kept in the library says it never will be in the
    dashboard. None promises a date ("yet")."""
    assert set(analyses.STATUS_REASONS) == set(analyses.STATUSES)
    assert analyses.STATUS_REASONS["dashboard"] is None
    assert analyses.STATUS_REASONS["command_line"] == (
        "not in the dashboard; it runs from a terminal, under development")
    assert analyses.STATUS_REASONS["planned"] == "not built"
    assert "never in the dashboard" in analyses.STATUS_REASONS["library"]
    assert not [reason for reason in analyses.STATUS_REASONS.values() if reason and "yet" in reason]


def test_pre_training_stays_in_the_library_and_novelty_detection_is_listed_as_run_from_a_terminal():
    """Clinicians will not pre-train from a dashboard, so the page never lists it; online
    novelty detection runs from a terminal, and is listed as doing so."""
    assert analyses.STATUSES == ("dashboard", "command_line", "planned", "library")
    assert analyses.ANALYSES["pretraining"].status == "library"
    assert analyses.ANALYSES["novelty"].status == "command_line"
    assert [k for k, a in analyses.ANALYSES.items() if a.status == "library"] == ["pretraining"]


def test_each_entry_says_what_it_does_and_why_it_matters_in_plain_sentences():
    """The page shows the name, what it does (``asks``) and why it matters (``why``), each a sentence or two, with
    no em dash."""
    for entry in analyses.ANALYSES.values():
        for words in (entry.name, entry.asks, entry.why):
            assert words and words.strip() == words and "\u2014" not in words, entry.key
        assert entry.asks.endswith(".") and entry.why.endswith("."), entry.key
    assert analyses.ANALYSES["regression"].asks.startswith("Map wearable data to a number for each recording session")
    assert analyses.ANALYSES["pretraining"].why == ("It makes use of large unlabelled datasets when labelled ones are "
                                                    "small.")
    assert analyses.ANALYSES["normative"].why == ("Each person gets their own deviation score, instead of a comparison "
                                                  "of averages.")
    # Each stops at its research question: no screening or monitoring tool, stratified care or early warning.
    assert not [entry.key for entry in analyses.ANALYSES.values()
                if re.search(r"screening|monitoring|stratified care|early warning", entry.why)]
    assert analyses.ANALYSES["novelty"].why == ("It asks whether a change from the person's own baseline precedes a "
                                                "new episode.")
    assert not any("\u2014" in reason for reason in analyses.STATUS_REASONS.values() if reason)


def test_each_dashboard_analysis_says_how_it_uses_labels_in_plain_sentences():
    """Study design's ② says, beneath what a label is, how the analysis chosen in ① uses labels:
    required of every analysis in the dashboard, and the others bring theirs when they join it."""
    for entry in analyses.ANALYSES.values():
        if entry.status == "dashboard":
            assert entry.label_use and entry.label_use.endswith(".") and "\u2014" not in entry.label_use, entry.key
        else:
            assert entry.label_use is None, entry.key
    assert analyses.ANALYSES["classification"].label_use == (
        "Classification learns from labels that are categories (e.g. bipolar disorder).")
    assert analyses.ANALYSES["regression"].label_use == "Regression learns from labels that are numbers (e.g. 17 on a depression rating scale)."
    assert analyses.ANALYSES["clustering"].label_use == (
        "Clustering finds its clusters in the wearable data alone, never in labels. You may compare the clusters "
        "with the categories of clinical or demographic labels (e.g. diagnosis, sex).")
    assert analyses.ANALYSES["clustering"].asks == (
        "Find clusters of people, or recording sessions, whose wearable data are alike, with no label guiding them "
        "(e.g. distinct rest-activity profiles). The clusters can then be compared with clinical labels.")
    assert "subgroups" in analyses.ANALYSES["clustering"].why


def test_an_entry_outside_its_vocabulary_is_refused():
    with pytest.raises(ValueError, match="status"):
        analyses.Analysis(key="x", name="X", asks="?", why="!", status="soon", docs="index.md")
    with pytest.raises(ValueError, match="task_kinds"):
        analyses.Analysis(key="x", name="X", asks="?", why="!", status="planned", docs="index.md",
                          task_kinds=("ordinal",))
    with pytest.raises(ValueError, match="needs a question"):
        analyses.Analysis(key="x", name="X", asks="?", why="!", status="dashboard", docs="index.md")
    with pytest.raises(ValueError, match="needs a label_use"):
        analyses.Analysis(key="x", name="X", asks="?", why="!", status="dashboard", docs="index.md",
                          question=spec.PREDICTION)


def test_the_module_imports_no_torch():
    code = ("import sys; import riseup.models.tasks.analyses; "
            "assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True)
