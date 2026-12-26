"""``views.preprocess``: the pathway suggestion, the store's state, settings and command."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import importlib
import json
import pathlib

import pandas as pd

import pytest

from riseup.preprocessing.datasets.compliance import FAIL, PASS, WARN, Check, ComplianceReport
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import processes
from riseup.run import _entry
from riseup.viz.views import preprocess as pp
from riseup.preprocessing.windowing.features.circadian import CIRCADIAN_DEFINITIONS
from tests._docs_site import check_link
from tests._requires import AOU, needs_aou, require_aou

from . import _fixtures as fx


def _report(*statuses: str) -> ComplianceReport:
    return ComplianceReport("x", "root", tuple(Check(f"c{i}", s, "") for i, s in enumerate(statuses)))


# --- the suggestion -------------------------------------------------------------------


def test_one_passing_pathway_is_suggested():
    reports = {"axivity": _report(FAIL), "e4": _report(PASS, PASS), "aou": _report(FAIL),
               pp.OWN_TABLES: _report(PASS)}
    s = pp.suggest_pathway(reports, has_recordings=True)
    assert (s.kind, s.key) == (pp.SUGGEST_ONE, "e4")


def test_several_passing_pathways_are_listed_and_asked_about():
    s = pp.suggest_pathway({"axivity": _report(PASS), "e4": _report(PASS)}, has_recordings=True)
    assert s.kind == pp.SUGGEST_SEVERAL and s.candidates == ("axivity", "e4")


def test_tables_without_recordings_go_to_checking_them():
    reports = {"axivity": _report(FAIL), "aou": _report(FAIL), pp.OWN_TABLES: _report(PASS)}
    assert pp.suggest_pathway(reports, has_recordings=False).kind == pp.SUGGEST_OWN


def test_the_closest_is_the_fewest_failures_among_those_that_matched_something():
    reports = {
        "axivity": _report(PASS, FAIL, FAIL),
        "e4": _report(PASS, PASS, FAIL),
        "aou": _report(FAIL),  # one failure, but nothing matched: not "close"
    }
    s = pp.suggest_pathway(reports, has_recordings=True)
    assert (s.kind, s.key) == (pp.SUGGEST_CLOSEST, "e4")


def test_a_root_that_matches_nothing_is_told_so():
    s = pp.suggest_pathway({"axivity": _report(FAIL), "aou": _report(FAIL)}, has_recordings=False)
    assert (s.kind, s.key) == (pp.SUGGEST_NONE, None)


def test_a_bucket_is_offered_no_pathway_that_reads_recordings():
    bucket = ("aou", pp.OWN_TABLES) if AOU else (pp.OWN_TABLES,)  # All of Us only where it is installed
    assert pp.offered_pathways("gs://bucket/root") == bucket
    assert pp.offered_pathways("s3://bucket/root") == bucket
    assert pp.is_remote is paths.is_remote  # the one definition, not a second spelling
    assert "e4" in pp.offered_pathways("/local/root")


def test_a_crashing_check_is_a_finding_not_an_exception(tmp_path, monkeypatch):
    from riseup.preprocessing import datasets

    def boom(root, **_kwargs):
        raise RuntimeError("unreadable header")

    monkeypatch.setattr(datasets, "get_root_check", lambda name: boom)
    report = pp.check_pathway("e4", tmp_path)
    assert not report.ok and "unreadable header" in report.failures[0].detail


def _without_short_name(root, acronym=None):
    """``root`` with its description's Acronym taken out, or set to ``acronym`` (a blank one, say)."""
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    description.pop("Acronym", None)
    if acronym is not None:
        description["Acronym"] = acronym
    path.write_text(json.dumps(description), encoding="utf-8", newline="\n")
    return root


@pytest.mark.parametrize("acronym", [None, "", "   "])
def test_a_device_folder_without_a_short_name_passes_step_one_and_asks_for_the_source(tmp_path, acronym):
    """Step ① runs the folder check without a source: a folder whose description gives no usable short name (none,
    or a blank one, as ``provenance.compose_source`` reads it) passes with a warning in the tab's words, and step ②
    asks for the rows' source. The command keeps its own check: without a source it still refuses the folder."""
    from riseup.preprocessing import datasets

    from ..preprocessing.datasets.e4 import _fixtures as e4fx

    root = _without_short_name(e4fx.write_release_root(tmp_path / "release", hours=0.05), acronym)
    report = pp.check_pathway("e4", root)
    assert report.ok, report.format()
    [warning] = [c for c in report.warnings if c.name == canonical.DESCRIPTION_NAME]
    assert warning.detail == pp.NO_SHORT_NAME_WORDS and "--source" not in warning.detail
    assert pp.asks_for_source(report)
    assert pp.suggest_pathway({"e4": report}, has_recordings=True).key == "e4"
    command_check = datasets.get_root_check("e4")
    assert not command_check(root).ok
    assert not command_check(root, source=" ").ok
    assert command_check(root, source="mystudy_E4").ok


def test_a_folder_with_a_short_name_is_not_asked_for_the_source(tmp_path):
    from ..preprocessing.datasets.e4 import _fixtures as e4fx

    report = pp.check_pathway("e4", e4fx.write_release_root(tmp_path / "release", hours=0.05))
    assert report.ok and not pp.asks_for_source(report)
    assert not [c for c in report.warnings if c.name == canonical.DESCRIPTION_NAME]
    assert not pp.asks_for_source(None)


def test_the_source_asked_for_is_the_first_setting_needing_a_decision():
    settings = pp.settings_for("e4", importlib.import_module("riseup.run.e4").build_parser())
    source = next(s for s in settings if s.dest == pp.SOURCE_SETTING)
    assert source.group == pp.GROUP_ADVANCED
    asked = pp.with_source_asked(settings)
    assert asked[0].dest == pp.SOURCE_SETTING and asked[0].group == pp.GROUP_REQUIRED
    assert [s.dest for s in asked[1:]] == [s.dest for s in settings if s.dest != pp.SOURCE_SETTING]
    assert pp.missing_required(asked, {}) == (source.label,)
    assert pp.missing_required(asked, {pp.SOURCE_SETTING: "mystudy_E4"}) == ()


def test_the_stranger_root_is_suggested_its_own_tables(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    reports = {k: pp.check_pathway(k, root) for k in pp.offered_pathways(root)}
    assert pp.suggest_pathway(reports, has_recordings=False).key == pp.OWN_TABLES


# --- the store ------------------------------------------------------------------------


def test_a_finished_store_is_complete_and_its_build_unknown(tmp_path):
    summary = pp.store_summary(fx.write_root(tmp_path / "nk"))
    assert summary.state == pp.STORE_COMPLETE
    assert summary.build is None and summary.build_id is None


def test_an_empty_root_is_absent(tmp_path):
    assert pp.store_summary(fx.write_root(tmp_path / "nk", with_store=False)).state == pp.STORE_ABSENT


def test_a_stale_table_makes_the_store_stale(tmp_path):
    assert pp.store_summary(fx.write_root(tmp_path / "nk", stale=True)).state == pp.STORE_STALE


def test_a_missing_table_beside_finished_ones_is_unfinished(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "daily").unlink()
    assert pp.store_summary(root).state == pp.STORE_PARTIAL


def test_a_store_built_before_the_coverage_table_is_finished_and_says_what_it_lacks(tmp_path):
    """The derived table missing is not an unfinished run: the store reads complete, and
    the summary names the resolution to bring forward."""
    root = fx.write_root(tmp_path / "nk")
    assert pp.store_summary(root).needs_coverage == ()
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    summary = pp.store_summary(root)
    assert summary.state == pp.STORE_COMPLETE
    assert summary.needs_coverage == (60,)


def test_a_coverage_table_part_way_through_its_backfill_leaves_the_store_finished(tmp_path):
    """Between two chunks of a backfill the derived table is partial: the store still reads
    complete, and the summary keeps naming the resolution to bring forward."""
    root = fx.write_root(tmp_path / "nk")
    single = canonical.canonical_path(root, "coverage", epoch_length_s=60)
    shards = single.parent / "coverage_60s"
    shards.mkdir()
    pd.DataFrame({"participant_id": ["p1"], "shard_idx": [0]}).to_parquet(shards / "index.parquet")
    single.rename(shards / "shard_00000.parquet")
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_PARTIAL
    summary = pp.store_summary(root)
    assert summary.state == pp.STORE_COMPLETE
    assert summary.needs_coverage == (60,)


def test_the_coverage_command_is_the_one_every_message_names(tmp_path, monkeypatch):
    """The button runs what every message tells a user to type, and a root with a space stays one word."""
    monkeypatch.setattr(processes, "python_word", lambda: "python")  # the interpreter's word: test_processes
    root = tmp_path / "a folder with spaces"
    command = pp.command_text(pp.COVERAGE_RUNNER, pp.coverage_argv(root))
    assert command == canonical.derive_coverage_command(root)
    assert command == processes.join_for_shell(
        ["python", "-m", "riseup.run.coverage", "--data-root", str(root), "--apply"])
    importlib.import_module("riseup.run.coverage").build_parser().parse_args(pp.coverage_argv(root))


def test_deriving_coverage_is_priced_as_the_runner_prices_it(tmp_path, monkeypatch):
    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    cost = pp.coverage_cost(root)
    [task] = canonical.plan_coverage(root, epoch_length_s=60)
    assert cost.n_bytes == canonical.coverage_source_bytes([task], tabular_format="parquet") > 0
    assert cost.refusal is None and not cost.chunked

    from riseup.preprocessing.io import budget

    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    assert pp.coverage_cost(root).refusal is not None


def test_a_sharded_store_counts_coverage_shards_as_progress(tmp_path):
    from tests.run.test_coverage import _store_without_coverage

    _store_without_coverage(tmp_path, persons_per_shard=1)
    assert pp.coverage_cost(tmp_path).chunked
    assert pp.coverage_progress(tmp_path) == pp.Progress(n_done=0, n_total=3)
    canonical.derive_coverage(tmp_path, epoch_length_s=60, shards=[0, 2], progress=False)
    assert pp.coverage_progress(tmp_path) == pp.Progress(n_done=2, n_total=3)
    assert pp.coverage_cost(tmp_path).n_bytes == canonical.coverage_source_bytes(
        canonical.plan_coverage(tmp_path, epoch_length_s=60), tabular_format="parquet"
    )


def _sets_read_from(root: pathlib.Path, reads: dict[str, str | None]) -> None:
    """A feature set's ``config.json`` per slug, naming the build it read (none where ``None``)."""
    for slug, read in reads.items():
        folder = root / "features" / slug
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({} if read is None else {"canonical_build_id": read}),
                                            encoding="utf-8", newline="\n")


def test_feature_sets_from_an_earlier_build_are_named_and_unknown_is_not_outdated(tmp_path):
    """The current build is the store's last recorded one, finished or not, as a model reading the set judges it
    (``tabular.check_store``): a set swept from finished build A is from an earlier build while build B has not
    recorded itself as finished. Only a set or a store with no build recorded is unknown, never outdated."""
    root = fx.write_root(tmp_path / "nk")
    before = canonical.start_build(root, command="test", overwrite=True)
    canonical.finish_build(root, before)
    build = canonical.start_build(root, command="test", overwrite=True)
    _sets_read_from(root, {"E60_L1_S1_enmo": build, "E60_L2_S1_enmo": before, "E60_L3_S1_enmo": None})
    unfinished = pp.store_summary(root)
    assert {f.slug: f.from_earlier_build for f in unfinished.feature_sets} == {
        "E60_L1_S1_enmo": False, "E60_L2_S1_enmo": True, "E60_L3_S1_enmo": None}
    assert unfinished.outdated_feature_sets == ("E60_L2_S1_enmo",)
    canonical.finish_build(root, build)
    summary = pp.store_summary(root)
    marks = {f.slug: f.from_earlier_build for f in summary.feature_sets}
    assert marks == {"E60_L1_S1_enmo": False, "E60_L2_S1_enmo": True, "E60_L3_S1_enmo": None}
    assert summary.outdated_feature_sets == ("E60_L2_S1_enmo",)


def test_features_wait_for_the_last_build_only_where_it_left_the_epochs_table_unfinished(tmp_path):
    """The sweep's own rule (``canonical.epochs_await_build``), in words: while a build is running and over a
    half-rebuilt epochs table, never over a whole one, whether or not its build recorded itself as finished."""
    from riseup.preprocessing.io import run_marker

    root = fx.write_root(tmp_path / "nk")

    def said(length=60):
        return pp.feature_build_words(root, pp.store_summary(root), length)

    assert said() is None  # no build record
    canonical.start_build(root, command="test", overwrite=True)  # every table whole, the record never closed
    assert said() is None and pp.store_summary(root).epochs_finished(60)
    with run_marker.hold(root, command="a rebuild"):
        assert "a run is writing this dataset now" in said()

    canonical.discard_for_rebuild(root, [60])  # what a rebuild does before its first batch
    for words in (said(), said(None)):
        assert "did not finish" in words and words.endswith(pp.FEATURES_AFTER_BUILD_STEP)
    assert "may be from an earlier build" not in said(None)  # there is no table to speak of
    assert not pp.store_summary(root).epochs_finished(60)


def test_a_set_that_would_record_no_finished_build_says_so_above_its_button(tmp_path):
    """Over a whole store whose build never recorded itself as finished; a set resumed with a build recorded keeps it."""
    from riseup.viz.views import dataset as dataset_view

    root = fx.write_root(tmp_path / "nk")

    def said(stored=None):
        target = pp.feature_target(root, "E60_L1_S1_enmo", {"epoch_length_s": 60})
        if stored is not None:
            target = dataclasses.replace(target, exists=True, differs=(), stored=stored)
        return pp.feature_caveat_words(target, pp.feature_action(target, live=False))

    assert said() is None
    build = canonical.start_build(root, command="test", overwrite=True)
    assert said() == dataset_view.UNFINISHED_BUILD_CAVEAT == said({"canonical_build_id": None})
    assert said({"canonical_build_id": build}) is None
    canonical.finish_build(root, build)
    assert said() is None


def test_a_part_written_set_is_resumed_only_where_it_read_the_last_build_or_an_unknown_one(tmp_path):
    """Over a whole store whose build never recorded itself as finished, as the sweep's own resume: never two builds
    in one set. The unfinished build is known by its own id, so a set of another build is out of date meanwhile."""
    root = fx.write_root(tmp_path / "nk")
    build = canonical.start_build(root, command="test", overwrite=True)
    offered = {}
    finished, unfinished = "canonical_build_id", features_io.UNFINISHED_BUILD_KEY
    for slug, read in {"same": {finished: build}, "another": {finished: "older"}, "unknown": {finished: None},
                       "same-unfinished": {finished: None, unfinished: build},
                       "another-unfinished": {finished: None, unfinished: "older"}}.items():
        stored = {"epoch_length_s": 60, "circadian_definitions": CIRCADIAN_DEFINITIONS, **read}
        folder = root / "features" / slug
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(stored), encoding="utf-8", newline="\n")
        target = pp.feature_target(root, slug, {"epoch_length_s": 60})
        assert not target.differs
        assert target.from_earlier_build is (None if slug == "unknown" else slug.startswith("another"))
        offered[slug] = pp.feature_action(target, live=False).kind
        assert target.only_recomputed == slug.startswith("another")
    assert offered == {"same": pp.ACTION_RESUME, "another": pp.ACTION_RECOMPUTE, "unknown": pp.ACTION_RESUME,
                       "same-unfinished": pp.ACTION_RESUME, "another-unfinished": pp.ACTION_RECOMPUTE}


def test_a_set_from_another_build_is_only_recomputed_whether_complete_or_part_written_and_never_otherwise(tmp_path):
    """``FeatureTarget.only_recomputed`` is ``from_earlier_build``, against a last build unrecorded, unfinished or
    finished, and a set that recorded its build finished, unfinished or not at all. A part-written set that
    continuing would mix two builds (``mixes_builds``) is always one: the case a second clause once spelled out."""
    root = fx.write_root(tmp_path / "nk")
    finished, unfinished = "canonical_build_id", features_io.UNFINISHED_BUILD_KEY
    seen = set()
    build = None
    for last in ("unrecorded", "unfinished", "finished"):
        if last == "unfinished":
            build = canonical.start_build(root, command="test", overwrite=True)
        elif last == "finished":
            canonical.finish_build(root, build)
        for slug, read in {"same": {finished: build}, "another": {finished: "older"}, "unknown": {},
                           "same-unfinished": {finished: None, unfinished: build},
                           "another-unfinished": {finished: None, unfinished: "older"}}.items():
            folder = root / "features" / f"{last}-{slug}"
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps({"epoch_length_s": 60, **read}), encoding="utf-8",
                                                newline="\n")
            target = pp.feature_target(root, f"{last}-{slug}", {"epoch_length_s": 60})
            for complete in (False, True):
                held = dataclasses.replace(target, complete=complete)
                expected = slug.startswith("another") and last != "unrecorded"
                assert held.only_recomputed is expected, (last, slug, complete)
                assert held.only_recomputed or not (held.mixes_builds and not complete), (last, slug)
                seen.add((held.mixes_builds, complete, expected))
    assert {(True, False, True), (True, True, True), (False, True, False)} <= seen


def test_a_set_s_build_is_named_and_one_read_before_it_finished_is_marked_so():
    """The build a set read, finished or not (``features.build_read``), in the words of Settings of each feature set:
    never blank for a set swept while the build's record was open, and by its first twelve characters, as Settings
    used names the tables' build (``short_build_id``)."""
    finished, unfinished = "canonical_build_id", features_io.UNFINISHED_BUILD_KEY
    a, b = "9c1d2e3f4a5b" + "6" * 20, "3f2a5b6c7d8e" + "9" * 20
    assert pp.set_build_words({finished: a}) == "9c1d2e3f4a5b" == pp.short_build_id(a)
    assert pp.set_build_words({finished: None, unfinished: b}) == "3f2a5b6c7d8e (unfinished when this set began)"
    assert pp.set_build_words({finished: None}) == pp.SET_BUILD_UNKNOWN == pp.set_build_words({}) == "unknown"


def test_a_set_s_build_is_the_one_features_build_read_gives(monkeypatch):
    """One definition of which recorded build judges a set: the words follow ``features.build_read`` and tell finished
    from unfinished by the key that holds its answer, never by restating its precedence."""
    finished, unfinished = "canonical_build_id", features_io.UNFINISHED_BUILD_KEY
    both = {finished: "a" * 32, unfinished: "b" * 32}  # never written together; here to tell the readings apart
    assert pp.set_build_words(both) == "a" * 12
    monkeypatch.setattr(features_io, "build_read", lambda config: config.get(unfinished) or config.get(finished))
    assert pp.set_build_words(both) == "b" * 12 + " (unfinished when this set began)"


def test_the_target_set_is_from_an_earlier_build_against_the_last_recorded_one_finished_or_not(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    _sets_read_from(root, {"E60_L2_S1_enmo": "older"})
    assert pp.feature_target(root, "E60_L2_S1_enmo", {}).from_earlier_build is None  # no build recorded: unknown
    build = canonical.start_build(root, command="test", overwrite=True)
    assert pp.feature_target(root, "E60_L2_S1_enmo", {}).from_earlier_build is True
    canonical.finish_build(root, build)
    assert pp.feature_target(root, "E60_L2_S1_enmo", {}).from_earlier_build is True


# --- the action -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "state, kind, overwrite, reuses",
    [
        (pp.STORE_ABSENT, pp.ACTION_BUILD, False, False),
        (pp.STORE_PARTIAL, pp.ACTION_RESUME, False, True),
        (pp.STORE_STALE, pp.ACTION_FINISH, False, True),
        (pp.STORE_COMPLETE, pp.ACTION_REBUILD, True, False),
    ],
)
def test_the_action_follows_the_state(state, kind, overwrite, reuses):
    action = pp.action_for(state, live=False)
    assert (action.kind, action.overwrite, action.reuses_settings) == (kind, overwrite, reuses)


def test_a_live_run_means_monitoring_whatever_the_state():
    for state in (pp.STORE_ABSENT, pp.STORE_COMPLETE, pp.STORE_PARTIAL):
        assert pp.action_for(state, live=True).kind == pp.ACTION_MONITOR


def test_a_build_stopped_before_writing_a_table_is_resumed_not_built_afresh():
    """Built afresh from the form, it would lose the participants it was started for."""
    action = pp.action_for(pp.STORE_ABSENT, live=False, stopped=True)
    assert (action.kind, action.button, action.overwrite, action.reuses_settings) == (
        pp.ACTION_RESUME, "Resume", False, True)


def test_a_stopped_build_whose_tables_all_read_as_finished_is_rebuilt_where_its_command_cannot_be_asked():
    """Without what its own command would do (a record that does not say which tables its build writes), nothing
    tells its tables from an earlier build's: the page offers the rebuild, never a record of them."""
    action = pp.action_for(pp.STORE_COMPLETE, live=False, stopped=True)
    assert (action.kind, action.button, action.overwrite, action.reuses_settings) == (
        pp.ACTION_REBUILD, "Rebuild…", True, False)
    assert pp.action_for(pp.STORE_COMPLETE, live=True, stopped=True).kind == pp.ACTION_MONITOR
    assert pp.action_for(pp.STORE_COMPLETE, live=False).kind == pp.ACTION_REBUILD  # a finished or unknown build


def _open(kind: str) -> canonical.StaysOpen:
    return canonical.StaysOpen(kind, canonical.WHY_UNDATED, "Why.", "What to do.")


@pytest.mark.parametrize("rerun, kind, overwrite, reuses", [
    (pp.StoppedNext(True), pp.ACTION_RESUME, False, True),
    (pp.StoppedNext(False), pp.ACTION_RECORD_FINISHED, False, True),
    (pp.StoppedNext(False, _open(canonical.OPEN_REBUILD)), pp.ACTION_REBUILD, True, False),
    (pp.StoppedNext(False, _open(canonical.OPEN_DERIVE)), pp.ACTION_DERIVE_FIRST, False, True),
])
def test_a_stopped_builds_action_is_what_its_own_command_would_do_whatever_the_folders_tables_read_as(
        rerun, kind, overwrite, reuses):
    """The tables' states cover every resolution the folder holds; the command tests its own build's tables."""
    for state in (pp.STORE_ABSENT, pp.STORE_PARTIAL, pp.STORE_COMPLETE):
        action = pp.action_for(state, live=False, stopped=True, rerun=rerun)
        assert (action.kind, action.overwrite, action.reuses_settings) == (kind, overwrite, reuses), state
    assert pp.action_for(pp.STORE_COMPLETE, live=True, stopped=True, rerun=rerun).kind == pp.ACTION_MONITOR
    # A rebuild stopped part-way is finished, as its resume is.
    assert pp.action_for(pp.STORE_STALE, live=False, stopped=True, rerun=pp.StoppedNext(True)).kind == pp.ACTION_FINISH
    # A build that holds nobody is built again from the form, whatever its command would do.
    assert pp.action_for(pp.STORE_PARTIAL, live=False, stopped=True, nobody=True,
                         rerun=rerun).kind == pp.ACTION_BUILD_AGAIN


def _recorded(root, runner="e4", *, epoch_length_s=60, aggregate_to="off", software=None, **settings):
    """Open a build record on ``root`` with the settings a raw-sensor runner records, and the software installed."""
    from riseup.preprocessing import build_settings

    made = build_settings.BuildSettings(
        runner=runner, settings={"epoch_length_s": epoch_length_s, "aggregate_to": aggregate_to, **settings},
        software=software or build_settings.software_versions(), commit=None)
    command = f"python -m riseup.run.{runner} --data-root {root} --epoch-length-s {epoch_length_s}"
    return canonical.start_build(root, command=command, overwrite=False, settings=made)


def _tables_written_after_it_started(directory):
    """A folder whose build was recorded first and wrote its tables after (60 s, no aggregate)."""
    root = fx.write_root(directory, with_store=False)
    _recorded(root)
    canonical.write_canonical_tables(fx.make_tables(fx.participant_ids(6), n_days=3, epoch_length_s=60, seed=17), root)
    return root


def _started_later(root):
    """Move the record's start after its tables were written, as a rebuild stopped before it removed them leaves it."""
    path = canonical.build_record_path(root)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["started_utc"] = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat(timespec="seconds")
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")


def test_a_build_at_another_resolution_that_stopped_before_its_first_table_is_resumed_not_recorded(tmp_path):
    """The 60 s tables are complete, and a build at 300 s stopped in its first batch. Its command builds
    (``canonical.store_is_written`` at 300 s is false), so the page resumes it rather than recording it."""
    root = fx.write_root(tmp_path / "nk")
    canonical.finish_build(root, canonical.start_build(root, command="x", overwrite=True))
    _recorded(root, epoch_length_s=300)
    summary = pp.store_summary(root)
    assert summary.state == pp.STORE_COMPLETE and summary.last_build.state == canonical.BUILD_STOPPED
    rerun = pp.stopped_next(root, summary.last_build)
    assert rerun == pp.StoppedNext(True)
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_RESUME
    assert pp.last_build_words(summary, rerun=rerun).endswith(pp.BUILD_RESUME_STEP)
    # Without the prediction, the folder's tables alone are never recorded: they are rebuilt.
    assert pp.action_for(summary.state, live=False, stopped=True).kind == pp.ACTION_REBUILD
    assert pp.last_build_words(summary).endswith(pp.BUILD_REBUILD_STEP)


def test_a_stopped_build_whose_command_would_close_it_is_recorded_and_one_it_would_not_says_why(tmp_path):
    root = _tables_written_after_it_started(tmp_path / "nk")
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert rerun == pp.StoppedNext(False, None)
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_RECORD_FINISHED
    assert pp.last_build_words(summary, rerun=rerun).endswith(pp.BUILD_RECORD_STEP)
    before = canonical.build_record_path(root).read_bytes()

    # A shard directory of one of its tables: the command resumes it, a stale table finishing the rebuild.
    shards = pathlib.Path(canonical.canonical_shard_dir(root, "daily"))
    shards.mkdir(parents=True)
    rerun = pp.stopped_next(root, pp.store_summary(root).last_build)
    assert rerun == pp.StoppedNext(True)
    assert pp.action_for(pp.store_summary(root).state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_FINISH
    shards.rmdir()

    # Its coverage table to derive first.
    coverage = pathlib.Path(canonical.canonical_path(root, "coverage", epoch_length_s=60))
    kept = coverage.read_bytes()
    coverage.unlink()
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert rerun.stays_open.kind == canonical.OPEN_DERIVE and summary.needs_coverage == (60,)
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_DERIVE_FIRST
    assert rerun.stays_open.reason == canonical.WHY_TABLE_UNFINISHED
    assert pp.last_build_words(summary, rerun=rerun).endswith(
        f"The coverage (60 s) table is missing. {pp.BUILD_DERIVE_STEP}")
    coverage.write_bytes(kept)

    # Tables an earlier build wrote: only a rebuild makes them one build's.
    _started_later(root)
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert rerun.stays_open.kind == canonical.OPEN_REBUILD
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_REBUILD
    assert rerun.stays_open.reason == canonical.WHY_TABLE_EARLIER
    assert pp.last_build_words(summary, rerun=rerun).endswith(
        f"table was written before it started, by an earlier build. {pp.BUILD_REBUILD_STEP}")
    assert canonical.build_record_path(root).read_bytes() != before  # moved by the test, never by the page
    after = canonical.build_record_path(root).read_bytes()
    pp.stopped_next(root, canonical.last_build(root))
    assert canonical.build_record_path(root).read_bytes() == after  # the page reads only


def test_a_stopped_build_made_with_other_software_is_rebuilt_since_its_command_can_neither_close_nor_resume_it(
        tmp_path):
    """Written, its command leaves the record open; not written, its resume is refused (``canonical.start_build``'s
    ``BuildSettingsMismatch``), unless the folder holds nobody, which the command starts afresh. The tab says so in
    its own words, the terminal's kept for the terminal."""
    from riseup.preprocessing import build_settings

    root = fx.write_root(tmp_path / "nk", with_store=False)
    _recorded(root, software={**build_settings.software_versions(), "riseup": "0.0.0"})
    # Nothing written yet: the command starts afresh, and nothing refuses it.
    assert pp.stopped_next(root, canonical.last_build(root)) == pp.StoppedNext(True)
    canonical.write_canonical_tables(fx.make_tables(fx.participant_ids(6), n_days=3, epoch_length_s=60, seed=17), root)
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert (rerun.resumes, rerun.stays_open.kind, rerun.stays_open.reason) == (
        False, canonical.OPEN_REBUILD, canonical.WHY_OTHER_SETTINGS)
    assert "riseup: started with 0.0.0, now " in rerun.stays_open.found  # the terminal's words
    words = pp.last_build_words(summary, rerun=rerun)
    assert f"(RISE UP 0.0.0 then, {build_settings.software_versions()['riseup']} now)" in words
    assert "riseup:" not in words and "this command" not in words and words.endswith(pp.BUILD_REBUILD_STEP)
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_REBUILD

    # Stopped after some batches: the resume its command would make is refused, so the page rebuilds.
    pathlib.Path(canonical.canonical_shard_dir(root, "daily")).mkdir(parents=True)
    pathlib.Path(canonical.canonical_path(root, "daily")).unlink()
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert (rerun.resumes, rerun.stays_open.reason) == (False, canonical.WHY_OTHER_SETTINGS)
    now = build_settings.BuildSettings(runner="e4", settings={"epoch_length_s": 60, "aggregate_to": "off"},
                                       commit=None)
    with pytest.raises(build_settings.BuildSettingsMismatch) as refused:
        canonical.start_build(root, command="x", overwrite=False, settings=now)
    assert str(refused.value) == f"{rerun.stays_open.found}\n{rerun.stays_open.todo}"
    assert pp.action_for(summary.state, live=False, stopped=True, rerun=rerun).kind == pp.ACTION_REBUILD


def test_embraceplus_tables_made_from_an_index_built_since_are_rebuilt(tmp_path):
    """``riseup.run.eplus`` refuses them (exit 1) before it would close the record."""
    from riseup.preprocessing.datasets.eplus import materialize

    root = fx.write_root(tmp_path / "nk", with_store=False)
    _recorded(root, "eplus", index_built_at="2026-12-01T00:00:00+00:00")
    canonical.write_canonical_tables(fx.make_tables(fx.participant_ids(6), n_days=3, epoch_length_s=60, seed=17), root)
    manifest = root / materialize.MANIFEST_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"built_at": "2026-12-01T00:00:00+00:00"}), encoding="utf-8", newline="\n")
    # The index it was made from: the tables an EmbracePlus build writes are checked, its sessions table among them.
    stays_open = pp.stopped_next(root, canonical.last_build(root)).stays_open
    assert (stays_open.reason, stays_open.table, stays_open.state) == (
        canonical.WHY_TABLE_UNFINISHED, "sessions", canonical.STATE_ABSENT)
    manifest.write_text(json.dumps({"built_at": "2026-12-12T00:00:00+00:00"}), encoding="utf-8", newline="\n")
    summary = pp.store_summary(root)
    rerun = pp.stopped_next(root, summary.last_build)
    assert rerun.stays_open == materialize.index_rebuilt("2026-12-01T00:00:00+00:00", root)
    assert (rerun.stays_open.kind, rerun.stays_open.reason) == (canonical.OPEN_REBUILD, canonical.WHY_INPUT_REBUILT)
    said = materialize.rebuilt_since("2026-12-01T00:00:00+00:00", root)
    assert rerun.stays_open.found == f"{said[:1].upper()}{said[1:]}."  # the command's words, from the one reason
    assert "indexed 2026-12-01 00:00 UTC, and the recordings were indexed again 2026-12-12 00:00 UTC" in (
        pp.last_build_words(summary, rerun=rerun))
    assert pp.optional_tables_of("eplus") == importlib.import_module("riseup.run.eplus").OPTIONAL_TABLES
    assert pp.optional_tables_of("e4") == ()

    # Stopped after some batches: its resume is refused too, by the fingerprint that holds the index's time.
    pathlib.Path(canonical.canonical_shard_dir(root, "daily")).mkdir(parents=True)
    rerun = pp.stopped_next(root, canonical.last_build(root))
    assert (rerun.resumes, rerun.stays_open.reason) == (False, canonical.WHY_INPUT_REBUILT)


def test_a_record_that_does_not_say_which_tables_its_build_writes_leaves_the_page_to_the_tables_states(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    assert pp.recorded_resolutions(canonical.read_build_record(root)) is None
    assert pp.stopped_next(root, canonical.last_build(root)) is None
    assert pp.recorded_resolutions({"settings": {"epoch_length_s": 60, "aggregate_to": "3600"}}) == [60, 3600]
    assert pp.recorded_resolutions({"settings": {"epoch_length_s": 60, "aggregate_to": "off"}}) == [60]
    assert pp.recorded_resolutions({"settings": {"epoch_length_s": "x", "aggregate_to": "off"}}) is None
    assert pp.recorded_resolutions({"settings": {"epoch_length_s": 60}}) is None


@needs_aou
def test_an_all_of_us_record_holds_no_resolution_and_is_read_as_its_caches_own():
    from riseup.preprocessing.datasets.aou import adapt

    assert pp.recorded_resolutions({"runner": "aou", "settings": {"wear_rule": "hr_coverage"}}) == [
        adapt.CACHE_EPOCH_LENGTH_S]


def test_a_run_that_recorded_its_build_as_finished_is_told_from_its_times():
    """Without a key in the outcome: the record's ``finished_utc`` falls within the run."""
    finished = canonical.LastBuild(canonical.BUILD_FINISHED, record={"started_utc": "2026-12-09T09:00:00+00:00",
                                                                    "finished_utc": "2026-12-09T10:00:03+00:00"})
    outcome = {"exit_code": 3, "finished_utc": "2026-12-09T10:00:04+00:00"}
    assert pp.recorded_during("e4", "2026-12-09T10:00:01+00:00", outcome, finished)
    assert pp.recorded_during("e4", "2026-12-09T10:00:03.600000+00:00", outcome, finished)  # read to the second
    assert not pp.recorded_during("e4", "2026-12-09T10:00:05+00:00", outcome, finished)  # recorded before it began
    assert not pp.recorded_during("e4", "2026-12-09T09:30:00+00:00",
                                  {**outcome, "finished_utc": "2026-12-09T09:40:00+00:00"},
                                  finished)  # an earlier run, which ended before
    stopped = canonical.LastBuild(canonical.BUILD_STOPPED, record={"started_utc": "2026-12-09T09:00:00+00:00"})
    assert not pp.recorded_during("e4", "2026-12-09T10:00:01+00:00", outcome, stopped)
    assert not pp.recorded_during("e4", "2026-12-09T10:00:01+00:00", None, finished)
    # Only a build's runner that found its tables complete (exit 3) records a build.
    assert not pp.recorded_during("e4", "2026-12-09T10:00:01+00:00", {**outcome, "exit_code": 0}, finished)
    for other in ("eplus_materialize", pp.COVERAGE_RUNNER, pp.FEATURES_RUNNER, "check_tables"):
        assert not pp.recorded_during(other, "2026-12-09T10:00:01+00:00", outcome, finished), other
        assert not pp.left_open_by(other, outcome, stopped), other

    assert pp.left_open_by("e4", outcome, stopped)
    assert not pp.left_open_by("e4", {**outcome, "exit_code": 1}, stopped)
    assert not pp.left_open_by("e4", outcome, finished)
    assert not pp.left_open_by("e4", outcome, canonical.LastBuild(canonical.BUILD_STOPPED,
                                                                 record={"started_utc": "2026-12-09T11:00:00+00:00"}))
    assert {"axivity", "e4", "eplus"} <= pp.BUILD_RUNNERS and not {"check_tables", "eplus_materialize",
                                                                  pp.COVERAGE_RUNNER} & pp.BUILD_RUNNERS


#: The outcome of a table build that went through every participant and wrote none (``io.batch_run``'s
#: "No participant produced a canonical table" branch, recorded by ``_entry.report_batches``).
NOBODY = {"runner": "e4", "exit_code": 1, "finished_utc": "2026-12-09T10:05:00+00:00", "n_written": 0,
          "refused": [{"participant_id": "sub-001", "reason": "no accelerometer recording"}], "failed": [],
          "n_batches": 1, "n_batches_pending": 0, "complete": False}


def test_a_build_that_wrote_nobody_is_told_from_its_outcome():
    assert pp.wrote_nobody(NOBODY)
    # Its resume finds every batch done and refuses nobody again, and still leaves the tables unfinished.
    assert pp.wrote_nobody({**NOBODY, "refused": []})
    for changed in ({"complete": True}, {"n_written": 3},
                    {"failed": [{"participant_id": "sub-002", "message": "boom"}]},
                    {"exit_code": 130}, {"exit_code": 143}, {"out_of_memory": True}):
        assert not pp.wrote_nobody({**NOBODY, **changed}), changed
    assert not pp.wrote_nobody(None) and not pp.wrote_nobody({"exit_code": 1})  # an ending with no batch record


def test_a_stopped_build_holds_nobody_when_a_run_that_wrote_nobody_left_it():
    def stopped(started):
        return canonical.LastBuild(canonical.BUILD_STOPPED, record={"started_utc": started})

    assert pp.built_nobody(NOBODY, stopped("2026-12-09T10:00:00+00:00"))
    assert pp.built_nobody(NOBODY, stopped("2026-12-01T09:00:00+00:00"))  # a build it resumed
    assert not pp.built_nobody(NOBODY, stopped("2026-12-09T11:00:00+00:00"))  # begun after it ended
    assert not pp.built_nobody(NOBODY, canonical.LastBuild(canonical.BUILD_FINISHED,
                                                         record={"started_utc": "2026-12-09T10:00:00+00:00"}))
    assert not pp.built_nobody({**NOBODY, "n_written": 2}, stopped("2026-12-09T10:00:00+00:00"))
    assert not pp.built_nobody(NOBODY, stopped(None))


def test_a_build_that_holds_nobody_is_built_again_from_the_form_never_resumed():
    for state in (pp.STORE_ABSENT, pp.STORE_PARTIAL):
        action = pp.action_for(state, live=False, stopped=True, nobody=True)
        assert (action.kind, action.button, action.overwrite, action.reuses_settings) == (
            pp.ACTION_BUILD_AGAIN, "Build again", True, False)
    assert pp.action_for(pp.STORE_ABSENT, live=True, stopped=True, nobody=True).kind == pp.ACTION_MONITOR
    assert pp.action_for(pp.STORE_PARTIAL, live=False, stopped=True).kind == pp.ACTION_RESUME


def test_the_summary_of_a_build_that_holds_nobody_says_to_build_again(tmp_path):
    empty = fx.write_root(tmp_path / "empty", with_store=False)
    canonical.start_build(empty, command="x", overwrite=True)
    summary = pp.store_summary(empty)
    words = pp.last_build_words(summary, nobody=True)
    assert "did not finish" in words and words.endswith(f"{pp.NOBODY_WRITTEN_WORDS} {pp.BUILD_AGAIN_STEP}")
    assert pp.last_build_words(summary).endswith(pp.BUILD_RESUME_STEP)


def test_a_stopped_build_is_resumed_with_its_own_recorded_command(tmp_path):
    root = fx.write_root(tmp_path / "nk", with_store=False)
    command = f"python -m riseup.run.axivity --data-root '{root}' --participants sub-001 sub-003 --overwrite"
    canonical.start_build(root, command=command, overwrite=True)
    last = canonical.last_build(root)
    assert pp.resume_argv(last, "axivity", root) == ["--data-root", str(root), "--participants", "sub-001", "sub-003"]
    assert pp.resume_argv(last, "e4", root) is None  # another runner's build
    canonical.finish_build(root, last.record["build_id"])
    assert pp.resume_argv(canonical.last_build(root), "axivity", root) is None  # nothing to resume


def test_a_copied_folders_resume_runs_on_the_folder_shown_not_the_one_it_was_built_in(tmp_path):
    """The record keeps the folder its build was started in; resumed from a copy, the command names the copy."""
    import shutil

    built = fx.write_root(tmp_path / "built in", with_store=False)
    canonical.start_build(built, command=f"python -m riseup.run.axivity --data-root '{built}' --participants sub-001",
                          overwrite=True)
    copy = pathlib.Path(shutil.copytree(built, tmp_path / "copy"))
    assert pp.resume_argv(canonical.last_build(copy), "axivity", copy) == ["--data-root", str(copy),
                                                                          "--participants", "sub-001"]

    def record(command):
        return canonical.LastBuild(canonical.BUILD_STOPPED, record={"command": command})

    assert pp.resume_argv(record(f"python -m riseup.run.e4 --data-root='{built}' --sensors accelerometer"), "e4",
                          copy) == [f"--data-root={copy}", "--sensors", "accelerometer"]
    # A command that names no folder (All of Us's finds its own) is given the folder shown.
    assert pp.resume_argv(record("python -m riseup.run.aou --local --wear-rule hr_coverage"), "aou", copy) == [
        "--local", "--wear-rule", "hr_coverage", "--data-root", str(copy)]
    for unreadable in ("python -m riseup.run.e4 --sensors accelerometer",  # none to replace, and not All of Us's
                       "python -m riseup.run.e4",  # the bare command of a runner called in-process
                       "python -m riseup.run.aou --overwrite",  # nothing of its settings
                       f"python -m riseup.run.e4 --data-root '{built}' --data-root='{built}'",  # two
                       "python -m riseup.run.e4 --data-root",  # no value
                       f"python -m riseup.run.e4 --data '{built}'"):  # abbreviated
        runner = unreadable.split()[2].removeprefix("riseup.run.")
        assert pp.resume_argv(record(unreadable), runner, copy) is None, unreadable


def test_an_all_of_us_resume_on_a_local_folder_is_named_local_unless_its_command_names_where(tmp_path):
    """Without ``--local``, the runner takes a local folder for a bucket where the buckets resolve (the Workbench):
    the resume names it, as the page's own build command does (``compose_argv``)."""
    def record(command):
        return canonical.LastBuild(canonical.BUILD_STOPPED, record={"command": command})

    folder = tmp_path / "copy"
    assert pp.resume_argv(record("python -m riseup.run.aou --wear-rule hr_coverage"), "aou", folder) == [
        "--wear-rule", "hr_coverage", "--data-root", str(folder), "--local"]
    assert pp.resume_argv(record("python -m riseup.run.aou --data-root x --wear-rule hr_coverage"), "aou",
                          folder) == ["--data-root", str(folder), "--wear-rule", "hr_coverage", "--local"]
    for named in ("--local", "--workbench", "--loc"):  # abbreviated as argparse reads it
        argv = pp.resume_argv(record(f"python -m riseup.run.aou {named} --wear-rule hr_coverage"), "aou", folder)
        assert argv == [named, "--wear-rule", "hr_coverage", "--data-root", str(folder)], named
    bucket = "gs://a-bucket/AoU"  # a bucket shown: never named local
    assert pp.resume_argv(record("python -m riseup.run.aou --wear-rule hr_coverage"), "aou", bucket) == [
        "--wear-rule", "hr_coverage", "--data-root", bucket]
    assert pp.compose_argv("aou", folder, (), {})[:3] == ["--data-root", str(folder), "--local"]


# --- the last recorded build --------------------------------------------------------------


def test_the_summary_says_a_build_that_did_not_finish_and_what_the_page_offers_next(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    summary = pp.store_summary(root)
    assert summary.state == pp.STORE_COMPLETE and summary.last_build.state == canonical.BUILD_STOPPED
    words = pp.last_build_words(summary)
    assert "did not finish" in words and words.endswith(pp.BUILD_REBUILD_STEP)
    assert pp.last_build_words(summary, rerun=pp.StoppedNext(False)).endswith(pp.BUILD_RECORD_STEP)
    reason = canonical.StaysOpen(canonical.OPEN_REBUILD, canonical.WHY_TABLE_UNFINISHED, "The daily table is partial.",
                                 "Rebuild with --overwrite.", table="daily", state=canonical.STATE_PARTIAL)
    assert pp.last_build_words(summary, rerun=pp.StoppedNext(False, reason)).endswith(
        f"The daily table is unfinished. {pp.BUILD_REBUILD_STEP}")
    assert "below" not in pp.BUILD_RECORD_STEP  # a folder read as the user's own tables offers no build step

    empty = fx.write_root(tmp_path / "empty", with_store=False)
    canonical.start_build(empty, command="x", overwrite=True)
    words = pp.last_build_words(pp.store_summary(empty))
    assert words.endswith(pp.BUILD_RESUME_STEP) and "tables here" not in words  # there are none to speak of

    # A run the page sees writing the dataset, before it holds the marker: said as running, never as stopped.
    live = pp.last_build_words(summary, live=True)
    assert "a run is writing this dataset now" in live and "did not finish" not in live

    canonical.finish_build(root, summary.last_build.record["build_id"])
    assert pp.last_build_words(pp.store_summary(root)) is None
    assert pp.last_build_words(pp.store_summary(fx.write_root(tmp_path / "old"))) is None  # no record: unknown


def test_on_a_folder_read_as_the_users_own_tables_the_next_step_names_the_command_never_a_place_below(tmp_path):
    """The page for the user's own tables checks them and offers no build step, so the summary of a stopped build
    says to run its command again; every other pathway keeps the build pathways' words."""
    own = pp.OWN_TABLES
    for step in (pp.OWN_TABLES_RESUME_STEP, pp.OWN_TABLES_REBUILD_STEP, pp.OWN_TABLES_AGAIN_STEP):
        assert "below" not in step and "command again" in step

    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    summary = pp.store_summary(root)
    assert pp.last_build_words(summary, pathway=own).endswith(pp.OWN_TABLES_REBUILD_STEP)
    assert pp.last_build_words(summary, pathway="axivity").endswith(pp.BUILD_REBUILD_STEP)
    assert pp.last_build_words(summary, rerun=pp.StoppedNext(True), pathway=own).endswith(pp.OWN_TABLES_RESUME_STEP)
    assert pp.last_build_words(summary, rerun=pp.StoppedNext(False), pathway=own).endswith(pp.BUILD_RECORD_STEP)
    reason = canonical.StaysOpen(canonical.OPEN_REBUILD, canonical.WHY_TABLE_UNFINISHED, "The daily table is partial.",
                                 "Rebuild with --overwrite.", table="daily", state=canonical.STATE_PARTIAL)
    assert pp.last_build_words(summary, rerun=pp.StoppedNext(False, reason), pathway=own).endswith(
        f"The daily table is unfinished. {pp.OWN_TABLES_REBUILD_STEP}")

    empty = fx.write_root(tmp_path / "empty", with_store=False)
    canonical.start_build(empty, command="x", overwrite=True)
    summary = pp.store_summary(empty)
    assert pp.last_build_words(summary, pathway=own).endswith(pp.OWN_TABLES_RESUME_STEP)
    assert pp.last_build_words(summary, nobody=True, pathway=own).endswith(
        f"{pp.NOBODY_WRITTEN_WORDS} {pp.OWN_TABLES_AGAIN_STEP}")
    assert pp.last_build_words(summary, nobody=True, pathway="e4").endswith(pp.BUILD_AGAIN_STEP)


# --- progress -------------------------------------------------------------------------


@needs_aou
def test_progress_counts_the_shards_written_against_the_plan(tmp_path):
    from tests.preprocessing.datasets.aou.conftest import build_local_root
    import riseup.run.aou as aou

    root = build_local_root(tmp_path / "aou", n_persons=6, n_days=3, persons_per_shard=2)
    assert pp.progress(root) is None  # no plan yet
    aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage", "--no-qc",
              "--batch-size", "2"])
    done = pp.progress(root)
    assert (done.n_done, done.n_total) == (3, 3)
    shard = sorted((canonical.canonical_shard_dir(root, "daily")).glob("shard_*"))[0]
    shard.unlink()
    assert pp.progress(root).n_done == 2


def test_time_left_waits_for_two_batches_and_counts_only_this_runs():
    start = dt.datetime(2026, 9, 19, 10, 0, tzinfo=dt.timezone.utc)
    now = start + dt.timedelta(hours=1)
    assert pp.time_left(started=start, now=now, done_at_start=10, done=11, total=20) is None
    # Resumed at 10, wrote 2 in an hour: 8 left at 30 min each.
    left = pp.time_left(started=start, now=now, done_at_start=10, done=12, total=20)
    assert left == dt.timedelta(hours=4)


# --- settings and the command -----------------------------------------------------------

RUNNERS = ("axivity", "e4", "eplus_materialize", "eplus", "aou")


def _runners():
    """:data:`RUNNERS` as parameters, All of Us's marked to skip where its pathway is not installed."""
    return [pytest.param(runner, marks=needs_aou) if runner == "aou" else runner for runner in RUNNERS]


def _parser(runner):
    return importlib.import_module(f"riseup.run.{runner}").build_parser()


@pytest.mark.parametrize("runner", _runners())
def test_the_groups_cover_the_parser_and_hide_what_the_pane_manages(runner):
    parser = _parser(runner)
    settings = pp.settings_for(runner, parser)
    dests = {s.dest for s in settings}
    for action in parser._actions:
        if action.option_strings and action.dest not in pp.managed_settings(runner):
            assert (action.dest in dests) == (action.help != argparse.SUPPRESS), action.dest
    assert "with_features" not in dests and "overwrite" not in dests
    # A required flag the pane manages (``--data-root``: the open dataset) is passed by the pane, never asked for.
    assert {s.dest for s in settings if s.group == pp.GROUP_REQUIRED} == {
        a.dest for a in parser._actions if a.required and a.dest not in pp.managed_settings(runner)
    }


def test_the_undefaulted_settings_are_the_ones_the_design_names():
    installed = [r for r in RUNNERS if AOU or r != "aou"]  # All of Us's runner only where it is installed
    required = {r: {s.dest for s in pp.settings_for(r, _parser(r)) if s.group == pp.GROUP_REQUIRED}
                for r in installed}
    designed = {
        "axivity": set(), "e4": set(), "eplus_materialize": {"gap_hours", "join_tolerance_days"},
        "eplus": {"min_block_s"}, "aou": {"wear_rule"},
    }
    assert required == {r: designed[r] for r in installed}


FILLED = {"gap_hours": 6, "join_tolerance_days": 7, "min_block_s": 60, "wear_rule": "hr_coverage"}


@pytest.mark.parametrize("runner", _runners())
@pytest.mark.parametrize("overwrite", [False, True])
def test_the_composed_command_is_one_the_runner_accepts(runner, overwrite, tmp_path):
    parser = _parser(runner)
    settings = pp.settings_for(runner, parser)
    argv = pp.compose_argv(runner, tmp_path, settings, FILLED, overwrite=overwrite,
                           cache_root=tmp_path / "cache" if runner == "aou" else None)
    args = parser.parse_args(argv)
    assert str(args.data_root) == str(tmp_path)
    assert getattr(args, "overwrite", False) is overwrite
    assert "--with-features" not in argv
    for setting in settings:
        if setting.group != pp.GROUP_ADVANCED and not setting.is_switch:
            assert setting.flag in argv  # stated, even at its default


def test_a_missing_undefaulted_setting_is_named():
    settings = pp.settings_for("eplus_materialize", _parser("eplus_materialize"))
    missing = pp.missing_required(settings, {"gap_hours": 6})
    assert missing == (pp.SETTINGS_GUIDE["join_tolerance_days"].label,)


def test_the_command_reads_as_a_user_types_it_and_a_resume_drops_overwrite(monkeypatch):
    monkeypatch.setattr(processes, "python_word", lambda: "python")  # the interpreter's word: test_processes
    assert pp.command_text("e4", ["--data-root", "my data"]) == \
        "python -m riseup.run.e4 --data-root 'my data'"
    assert pp.without_overwrite(["--data-root", "x", "--overwrite"]) == ["--data-root", "x"]


@needs_aou
def test_aou_is_told_where_it_is_rather_than_left_to_detect_it(tmp_path):
    settings = pp.settings_for("aou", _parser("aou"))
    local = pp.compose_argv("aou", tmp_path, settings, FILLED, cache_root=tmp_path / "cache")
    assert "--local" in local and "--cache-root" in local
    remote = pp.compose_argv("aou", "gs://b", settings, FILLED, cache_root="gs://c")
    assert "--workbench" in remote


# --- features -----------------------------------------------------------------------------


def _aou_store(tmp_path):
    require_aou()
    from tests.preprocessing.datasets.aou.conftest import build_local_root
    import riseup.run.aou as aou

    root = build_local_root(tmp_path / "aou", n_persons=6, n_days=10, persons_per_shard=3)
    assert aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage",
                     "--no-qc", "--batch-size", "3"]) == 0
    return root


def test_mad_and_the_quality_channels_are_never_offered(tmp_path, monkeypatch):
    from riseup.viz.views import dataset as dataset_view

    populated = ("enmo", "mad", "steps", "n_valid_minutes", "eda_valid_fraction",
                 "bvp_quality_mean", "wear_flag", "source")
    monkeypatch.setattr(dataset_view, "epoch_columns", lambda *a, **k: (populated, ()))
    assert pp.sweepable_signals(tmp_path, epoch_length_s=60) == ("enmo", "steps")


def test_the_pairings_offer_only_what_the_sweep_accepts():
    assert pp.cosinor_transforms_for("enmo") == ("log_mg_plus_1", "raw")
    assert pp.cosinor_transforms_for("steps") == ("log1p", "raw")
    assert pp.cosinor_transforms_for("hr_avg") == ("raw",)
    assert pp.hourly_wear_rules_for("steps") == ("flag", "flag_or_signal")
    assert pp.hourly_wear_rules_for("enmo") == ("flag",)


def test_a_config_becomes_a_command_the_runner_accepts_and_that_names_the_same_set(tmp_path):
    config = {"epoch_length_s": 3600, "length": 7, "step_size": 1, "signal_column": "steps",
              "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16,
              "min_valid_days_per_window": 7, "min_populated_profile_bins": 16,
              "cosinor_transform": "log1p", "max_gap_days": 1, "respect_sessions": False,
              "descriptive_gate": "observed", "hourly_wear_rule": "flag_or_signal",
              "max_signal_value": None, "timezone": "Europe/London"}
    parser = _parser("windowing")
    values = pp.config_values(config)
    argv = pp.compose_argv("windowing", tmp_path, pp.settings_for("windowing", parser), values)
    args = parser.parse_args(argv)
    assert (args.window_length, args.signal_column, args.max_signal_value) == (7, "steps", None)
    assert args.no_respect_sessions is True and args.timezone == "Europe/London"
    assert pp.feature_slug(epoch_length_s=args.epoch_length_s, length=args.window_length,
                           step_size=args.window_step_size, signal=args.signal_column) \
        == "E3600_L7_S1_steps"


def test_the_wanted_config_is_config_values_inverted_over_every_compared_key():

    config = {"epoch_length_s": 3600, "length": 7, "step_size": 1, "signal_column": "steps",
              "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16,
              "min_valid_days_per_window": 7, "min_populated_profile_bins": 16,
              "cosinor_transform": "log1p", "max_gap_days": 1, "respect_sessions": False,
              "descriptive_gate": "observed", "hourly_wear_rule": "flag_or_signal",
              "max_signal_value": None}
    settings = pp.settings_for("windowing", _parser("windowing"))
    for zone in ("Europe/London", None):
        config["timezone"] = zone
        wanted = pp.wanted_config(pp.config_values(config), settings)
        assert set(wanted) | {"circadian_definitions"} == {*features_io.CONFIG_KEYS, "timezone"}
        assert wanted == config
    assert pp.wanted_config({"timezone": ""})["timezone"] is None  # the form's empty box: the command names none
    # An option the page does not set is what the runner runs with: its parser's default.
    unset = pp.wanted_config({k: v for k, v in pp.config_values(config).items() if k != "no_respect_sessions"},
                             settings)
    assert unset["respect_sessions"] is True and pp.wanted_config({"max_signal_value": "15000"})["max_signal_value"] == 15000.0


@needs_aou
def test_a_compared_key_the_caller_leaves_out_reads_as_a_difference(tmp_path):
    root = _aou_store(tmp_path)
    folder = root / "features" / "E3600_L1_S1_steps"
    folder.mkdir(parents=True)
    stored = {"epoch_length_s": 3600, "length": 1, "step_size": 1, "signal_column": "steps", "max_gap_days": 1,
              "circadian_definitions": CIRCADIAN_DEFINITIONS}
    (folder / "config.json").write_text(json.dumps(stored), encoding="utf-8", newline="\n")
    target = pp.feature_target(root, "E3600_L1_S1_steps", {k: v for k, v in stored.items() if k != "max_gap_days"})
    assert target.differs == (("max_gap_days", 1, None),)


@needs_aou
def test_the_target_and_the_action(tmp_path):
    root = _aou_store(tmp_path)
    wanted = {"epoch_length_s": 3600, "length": 1, "step_size": 1, "signal_column": "steps",
              "max_gap_days": 1}
    absent = pp.feature_target(root, "E3600_L1_S1_steps", wanted)
    assert not absent.exists and pp.feature_action(absent, live=False).kind == pp.ACTION_COMPUTE
    folder = root / "features" / "E3600_L1_S1_steps"
    folder.mkdir(parents=True)
    # What `store_config` writes: the formulas' version comes from the code.
    on_disk = {**wanted, "circadian_definitions": CIRCADIAN_DEFINITIONS}
    (folder / "config.json").write_text(json.dumps({**on_disk, "max_gap_days": 0}), encoding="utf-8", newline="\n")
    unfinished = pp.feature_target(root, "E3600_L1_S1_steps", wanted)
    assert unfinished.differs == (("max_gap_days", 0, 1),)
    action = pp.feature_action(unfinished, live=False)
    assert action.kind == pp.ACTION_RECOMPUTE and action.overwrite
    (folder / "config.json").write_text(json.dumps(on_disk), encoding="utf-8", newline="\n")
    same = pp.feature_target(root, "E3600_L1_S1_steps", wanted)
    assert pp.feature_action(same, live=False).kind == pp.ACTION_RESUME
    assert pp.feature_action(same, live=True).kind == pp.ACTION_MONITOR
    # A set computed under other formulas -- or before they were recorded --
    # is a recompute, whatever the controls say.
    (folder / "config.json").write_text(json.dumps(wanted), encoding="utf-8", newline="\n")
    older = pp.feature_target(root, "E3600_L1_S1_steps", wanted)
    assert older.differs == (("circadian_definitions", None, CIRCADIAN_DEFINITIONS),)
    assert pp.feature_action(older, live=False).kind == pp.ACTION_RECOMPUTE
    # So is one whose windows were not checked for a change of the clocks, where this run would check them, or
    # computed while the dataset declared another regime: the runner refuses to resume either.
    regime = canonical.dataset_deployment_regime(root)
    held = {**on_disk, "timezone": None, "deployment_regime": regime}
    (folder / "config.json").write_text(json.dumps(held), encoding="utf-8", newline="\n")
    assert pp.feature_target(root, "E3600_L1_S1_steps", {**wanted, "timezone": None}).differs == ()
    zoned = pp.feature_target(root, "E3600_L1_S1_steps", {**wanted, "timezone": "Europe/London"})
    assert zoned.differs == (("timezone", None, "Europe/London"),)
    assert pp.feature_action(zoned, live=False).kind == pp.ACTION_RECOMPUTE
    (folder / "config.json").write_text(json.dumps({**held, "deployment_regime": "episodic"}), encoding="utf-8",
                                        newline="\n")
    assert pp.feature_target(root, "E3600_L1_S1_steps", wanted).differs == (
        ("deployment_regime", "episodic", regime),)


@needs_aou
def test_the_gap_preview_and_the_window_fit_agree_with_what_the_sweep_writes(tmp_path):
    import riseup.run.windowing as windowing

    root = _aou_store(tmp_path)
    preview = pp.gap_preview(root, epoch_length_s=3600, length=1, step_size=1)
    assert preview.refusal is None and preview.n_sampled == preview.n_participants == 6
    assert list(preview.rows["max_gap_days"]) == list(pp.GAP_PREVIEW_BUDGETS)
    fit = pp.window_fit(root, epoch_length_s=3600, length=1, step_size=1, max_gap_days=1,
                        respect_sessions=True)
    assert windowing.main(["--data-root", str(root), "--signal-column", "steps",
                           "--window-length", "1", "--max-gap-days", "1",
                           "--descriptive-gate", "observed", "--hourly-wear-rule", "flag",
                           "--max-signal-value", "none", "--cosinor-transform", "log1p"]) == 0
    from riseup.preprocessing.io import features

    written = features.read_feature_tables(root, "E3600_L1_S1_steps")["windowed_features"]
    at_one = int(preview.rows.loc[preview.rows["max_gap_days"] == 1, "windows"].iloc[0])
    assert at_one == len(written)
    assert fit.measured and fit.n_windows == len(written) and fit.n_participants == 6
    assert f"**{len(written):,} windows** for 6 of 6 people" in pp.window_fit_words(
        fit, length=1, gap_chosen=True)
    done = pp.feature_progress(root, "E3600_L1_S1_steps")
    assert done.n_done == done.n_total

    longest = max(fit.whole_days)
    none = pp.window_fit(root, epoch_length_s=3600, length=longest + 1, step_size=1, max_gap_days=1,
                         respect_sessions=True)
    assert none.measured and none.n_windows == 0
    assert f"**No {longest + 1}-day window fits**" in pp.window_fit_words(
        none, length=longest + 1, gap_chosen=True)
    absent = pp.window_fit(root, epoch_length_s=60, length=1, step_size=1, max_gap_days=1,
                           respect_sessions=True)
    assert not absent.measured and pp.window_fit_words(absent, length=1, gap_chosen=True) is None


def test_the_window_fit_in_words():
    nothing = pp.WindowFit(whole_days=(0, 1, 1, 2), n_windows=0, n_people=0, n_participants=3)
    words = pp.window_fit_words(nothing, length=7, gap_chosen=False)
    assert "holds 0 to 2 whole days (most: 1)" in words and "before any gap is bridged" in words
    assert "**No 7-day window fits**, so nothing would be computed" in words
    assert "the longest any stretch holds is 2 days" in words
    some = pp.WindowFit(whole_days=(0, 1, 1, 2), n_windows=4, n_people=3, n_participants=3)
    words = pp.window_fit_words(some, length=1, gap_chosen=True)
    assert "**4 windows** for 3 of 3 people" in words
    assert "1 of 4 stretches hold fewer than 1 whole day and give none" in words
    # One wording for Preprocess ▸ Features and Study design ③: people, and "to", no dash.
    assert "participants" not in words and "\u2013" not in words
    assert "bridged" not in words
    empty = pp.WindowFit(whole_days=(0, 0), n_windows=0, n_people=0, n_participants=2)
    assert "no stretch holds a whole day" in pp.window_fit_words(empty, length=1, gap_chosen=True)
    assert pp.window_fit_words(pp.WindowFit((), 0, 0, 0, "absent"), length=1, gap_chosen=True) is None


def test_a_command_the_runner_would_refuse_is_said_in_one_wording():
    """RISE UP, never "the runner", on Preprocess and on the commands of Study design."""
    assert pp.refused_command_words("--length: invalid int value: 'x'") == (
        "RISE UP would refuse this command: --length: invalid int value: 'x'")
    # One definition: Preprocess (``tabs.preprocess._render_command``) and the commands the Study design, Models and
    # Results tabs show (``pane.show_command``) say it through it, and nothing else writes it.
    import pathlib

    import riseup

    base = pathlib.Path(riseup.__file__).parent
    holders = sorted(p.relative_to(base).as_posix() for p in base.rglob("*.py")
                     if "would refuse this command:" in p.read_text(encoding="utf-8"))
    assert holders == ["viz/views/preprocess.py"]
    for module in ("dashboard/pane.py", "dashboard/tabs/preprocess.py"):
        assert "pp.refused_command_words(problem)" in (base / module).read_text(encoding="utf-8"), module


def test_a_refused_commands_error_line_is_its_message_alone():
    """Exit 2 prints the usage block, then ``<program>: error: <message>``: the reader acts on the message."""
    printed = ("usage: e4.py [-h] --data-root DATA_ROOT\n"
               "              [--eda-max-slew X]\n"
               "e4.py: error: --eda-max-slew: max_slew_us_per_s must be positive, got 0.0\n")
    assert pp.command_error(printed) == "--eda-max-slew: max_slew_us_per_s must be positive, got 0.0"
    assert pp.command_error(printed.splitlines()) == pp.command_error(printed)
    assert pp.command_error(["error: --old-option is retired: drop the flag."]) == (
        "--old-option is retired: drop the flag.")
    assert pp.command_error(["x.py: error: the first line", "  and its second"]) == "the first line and its second"
    assert pp.command_error("Checking the folder: passes\nREFUSED: another plan") is None
    assert pp.command_error([]) is None


def test_the_controls_never_offer_0_for_a_setting_the_commands_refuse_at_0():
    for dest in ("eda_max_slew", "eda_max_gap_s"):
        low, high = pp.SETTING_BOUNDS[dest]
        assert low == pp.ABOVE_ZERO and 0 < low and high is None


def test_a_finished_sweep_says_what_its_quality_check_speaks_for():
    short = pp.feature_run_words({"n_windows": 250, "n_windows_passing_qc": 0},
                                 {"window_length": [1], "min_valid_days_per_window": 5})
    assert short.startswith("250 windows, each with the average and variability")
    assert "need at least 5 valid days, more than a 1-day window holds" in short
    assert "passing" not in short
    week = pp.feature_run_words({"n_windows": 40, "n_windows_passing_qc": 31},
                                {"window_length": 7, "min_valid_days_per_window": 7})
    assert week == "40 windows; the circadian features are usable in 31 of them."
    assert pp.feature_run_words({}, {}) == ""


def test_the_features_choices_and_the_ceiling_are_in_words(tmp_path):
    from types import SimpleNamespace

    from riseup.preprocessing.windowing import classical
    from riseup.preprocessing.windowing.features.circadian import cosinor

    for dest, values in (("descriptive_gate", classical.DESCRIPTIVE_GATES),
                         ("hourly_wear_rule", classical.HOURLY_WEAR_RULES),
                         ("cosinor_transform", cosinor.TRANSFORMS)):
        assert all(pp.choice_words(dest, v) != v for v in values), dest
    assert pp.ceiling_label("enmo", 60) == "Ceiling on movement (ENMO, g), per 1 minute"
    assert pp.ceiling_label("steps", 3600) == "Ceiling on steps, per 1 hour"
    summaries = [SimpleNamespace(name="a_v1", sets={"pretrain_fit": 3, "pretrain_held_out": 2, "(none)": 1}, problem=None,
                                 frozen=True),
                 SimpleNamespace(name="broken", sets={}, problem="unreadable", frozen=False)]
    assert pp.split_choices(summaries) == {"a_v1": ("pretrain_fit", "pretrain_held_out")}
    (tmp_path / "dataset_description.json").write_text(json.dumps(
        {"Name": "x", "BIDSVersion": "1.9.0", "DeploymentRegime": "episodic"}), encoding="utf-8", newline="\n")
    assert pp.sessions_bound_windows(tmp_path)
    assert pp.feature_slug(epoch_length_s=60, length=1, step_size=1, signal="enmo",
                           split="a_v1", split_set="pretrain_held_out") == "E60_L1_S1_enmo__a_v1-pretrain_held_out"


def test_a_retired_flag_is_never_a_setting(monkeypatch):
    """A hidden option (``run._entry.add_retired_flags``) is no setting the pane offers."""
    from riseup.run import _entry

    monkeypatch.setitem(_entry.RETIRED_FLAGS, "--old-option", "--old-option is retired: drop the flag.")
    for runner in ("windowing", "pretrain"):
        parser = importlib.import_module(f"riseup.run.{runner}").build_parser()
        _entry.add_retired_flags(parser, "--old-option")
        hidden = {a.dest for a in parser._actions if a.help == argparse.SUPPRESS}
        assert "retired_old_option" in hidden
        assert not hidden & {s.dest for s in pp.settings_for(runner, parser)}


def test_a_generic_layout_e4_root_preselects_the_e4_pathway(tmp_path):
    # A root in the generic layout (sourcedata/sub-*/ses-*/wearable/, lowercase CSVs):
    # its sub-* folders give the Axivity check a passing line too, but only
    # the E4 check passes whole, so the suggestion is E4 alone.
    from ..preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_release_root(tmp_path / "release", hours=0.05)
    reports = {k: pp.check_pathway(k, root) for k in pp.offered_pathways(root)}
    assert reports["e4"].ok, reports["e4"].format()
    assert not reports["axivity"].ok
    suggestion = pp.suggest_pathway(reports, has_recordings=True)
    assert (suggestion.kind, suggestion.key) == (pp.SUGGEST_ONE, "e4")


# --- every setting editable, in a clinical researcher's words ----------------------------------

@pytest.mark.parametrize("runner", _runners())
def test_every_shown_setting_has_words_of_its_own_and_a_section(runner):
    settings = pp.settings_for(runner, _parser(runner))
    assert all(pp.guide_for(runner, s.dest) is not None for s in settings), (
        [s.flag for s in settings if pp.guide_for(runner, s.dest) is None])
    advanced = [s for s in settings if s.group == pp.GROUP_ADVANCED]
    assert all(s.section != pp.SECTION_OTHER for s in advanced), (
        [s.flag for s in advanced if s.section == pp.SECTION_OTHER])


def test_every_docs_link_names_a_page_of_the_site_and_a_heading_on_it():
    from riseup.viz.views import qc_record, study_design

    guides = [*pp.SETTINGS_GUIDE.values(), *(g for by in pp.RUNNER_GUIDE.values() for g in by.values())]
    links = ({g.docs for g in guides if g.docs} | set(pp.SECTION_DOCS.values())
             | {pp.METHODS_PAGE, pp.REPORTING_PAGE, pp.FEATURES_METHODS_PAGE, pp.GAP_METHODS_PAGE,
                pp.WINDOWING_PAGE, qc_record.CALIBRATION_PAGE, qc_record.CLIPPED_PAGE,
                study_design.SEGMENTATION_PAGE, study_design.CURATED_LABELS_PAGE})
    for link in sorted(links):
        check_link(link)


def test_what_the_documentation_does_not_describe_has_no_link():
    """All of Us's own settings are on no page of the site: they send their reader nowhere."""
    assert pp.SETTINGS_GUIDE["wear_rule"].docs is None
    assert all(guide.docs is None for guide in pp.RUNNER_GUIDE.get("aou", {}).values())


@pytest.mark.parametrize("runner", _runners())
def test_a_setting_left_at_its_default_adds_no_flag(runner):
    settings = pp.settings_for(runner, _parser(runner))
    # As the controls hand them back: a list where the parser holds a list, a float where it holds a float.
    values = {s.dest: (list(s.default) if isinstance(s.default, (list, tuple)) else s.default) for s in settings}
    assert pp.changed_settings(settings, values) == ()
    argv = pp.compose_argv(runner, "/tmp/root", settings, values)
    advanced_flags = {s.flag for s in settings if s.group == pp.GROUP_ADVANCED}
    assert not advanced_flags & set(argv)


def test_a_changed_setting_is_named_and_written_once():
    settings = pp.settings_for("e4", _parser("e4"))
    values = {"eda_range_us": (0.05, 100.0), "min_session_hours": 6, "no_prv": True}
    changed = pp.changed_settings(settings, values)
    assert [s.dest for s in changed] == ["eda_range_us", "no_prv"]  # 6 is the default 6.0
    argv = pp.compose_argv("e4", "/tmp/root", settings, values)
    assert argv[argv.index("--eda-range-us"):][:3] == ["--eda-range-us", "0.05", "100"]
    assert "--no-prv" in argv and "--min-session-hours" not in argv
    pp_args = _parser("e4").parse_args(argv)
    assert pp_args.eda_range_us == [0.05, 100.0]


@pytest.mark.parametrize("runner", ["axivity", "e4", "eplus", "windowing"])
def test_the_minimum_of_valid_hours_is_a_whole_number_from_1_to_24(runner):
    """The commands refuse 0 or below (a day with no wear would count as valid), so the control starts at 1; and it
    is drawn as a number, though the option is parsed by a function of its own rather than ``int``."""
    (setting,) = [s for s in pp.settings_for(runner, _parser(runner)) if s.dest == "min_valid_hours_per_day"]
    assert (setting.kind, setting.widget, setting.bounds) == (int, pp.WIDGET_NUMBER, (1, 24))


def test_the_coarser_table_offers_only_what_coarsens_and_says_it_in_words():
    choices = ["60", "300", "900", "1800", "3600", "off"]
    assert pp.aggregate_choices(choices, 60) == ["300", "900", "1800", "3600", "off"]
    assert pp.aggregate_choices(choices, 30) == choices
    assert [pp.choice_words("aggregate_to", c) for c in ("60", "900", "3600", "off")] == [
        "1 minute", "15 minutes", "1 hour", "Off: only the main table"]


def test_movement_is_always_among_the_sensors():
    choices = ("accelerometer", "eda", "bvp")
    assert pp.with_required_sensor(["bvp"], choices) == ["accelerometer", "bvp"]
    assert pp.with_required_sensor([], choices) == ["accelerometer"]


# --- what a build was made with, in words -------------------------------------------------------


def test_each_temperature_range_has_one_label_in_both_panes():
    """The range averaged into ``temp_avg`` (25 to 40 °C on a skin sensor) and the sensor-fault check's (10 to 45 °C)
    are two quantities: each has one label in the settings and in the quality record, and neither is called the
    plausible temperature, which would name the wrong one."""
    from riseup.viz.views import qc_record

    def unitless(label):
        return label.removesuffix(" (°C)")

    averaged = unitless(pp.SETTINGS_GUIDE["temp_avg_range_c"].label)
    fault = unitless(pp.SETTINGS_GUIDE["raw_signal_temperature_range_c"].label)
    assert averaged == qc_record.KEY_WORDS["raw_signal_qc.temp_avg_range_c"] == "Temperatures averaged into each epoch"
    assert fault == qc_record.KEY_WORDS["raw_signal_qc.temperature_range_c"] == "Range of the sensor-fault check"
    assert qc_record.KEY_WORDS["raw_signal_qc.frac_temperature_out_of_range"] == "Readings outside the sensor-fault range"
    said = [g.label + g.plain for g in pp.SETTINGS_GUIDE.values()] + list(qc_record.KEY_WORDS.values())
    assert not [w for w in said if "plausible temperature" in w.lower() or "temperature outside the plausible" in w.lower()]


def test_a_recorded_build_says_every_setting_in_the_panes_words_and_order():
    from riseup.preprocessing.sensors.accelerometer import calibration
    from riseup.run import _entry, e4

    pytest.importorskip("neurokit2")  # an E4 build's default sensors include EDA and BVP, which need it

    build = _entry.build_settings("e4", e4.get_args(["--data-root", "/tmp/x", "--eda-max-slew", "12"]),
                                  constants={**calibration.BUILD_SETTINGS,
                                             **_entry.device_settings("Empatica E4", "skin")}).record()
    build["sampling_rates_hz"] = {"accelerometer": [32.0], "eda": [4.0], "bvp": [64.0]}  # as a finished build adds
    rows = dict(pp.settings_used(build))
    labels = [label for label, _ in pp.settings_used(build)]
    assert labels[:4] == ["Device", "Signals to process", "Epoch length (seconds)", "Also build a coarser table"]
    assert rows["Device"] == "Empatica E4"
    assert rows["Temperatures averaged into each epoch (°C)"] == "25 to 40"
    assert rows["Share of an epoch's readings needed for its temperature"] == "0.5"
    assert rows["Range of the sensor-fault check (°C)"] == "10 to 45"
    assert (rows["Sampling rate of the movement signal (Hz)"], rows["Sampling rate of skin conductance (Hz)"],
            rows["Sampling rate of the pulse (Hz)"]) == ("32", "4", "64")
    assert rows["Also build a coarser table"] == "1 hour"
    assert rows["Fastest plausible change (µS per second)"] == "12"
    assert rows["Plausible skin conductance (µS)"] == "0.05 to 60"
    assert rows["Longest pause treated as continuous (seconds)"] == "automatic (1.5 sampling intervals)"
    assert rows["Skip pulse-quality scoring"] == "no"
    assert rows["Size of a still reading for the calibration to use it (g)"] == "0.5 to 1.5"
    assert rows["Furthest from 1 a calibration fit's scale may be"] == "0.2"
    assert rows["Least data a calibration is fitted on (hours)"] == "12"
    assert rows["Apply a last calibration fit that missed its target"] == "yes"
    assert all(not label.islower() or " " in label for label in labels), labels  # no bare dest names
    assert pp.software_words(build).startswith("RISE UP ")


def test_a_build_that_recorded_no_settings_says_where_some_of_them_are():
    assert pp.settings_used({"build_id": "x", "command": "python -m riseup.run.e4"}) is None
    assert pp.settings_used(None) is None
    assert "wearables/qc/" in pp.SETTINGS_NOT_RECORDED


# --- a resumed build, under "Settings used" (resumed_words) -----------------------------------------------------------

#: The commit that started the build, and two others, each told apart by its first seven characters.
_STARTED, _OTHER, _THIRD = "1a2b3c4" + "0" * 33, "c0ffee1" + "1" * 33, "5eed5ee" + "2" * 33


def _resumed(*commits: str | None, started: str | None = _STARTED) -> dict:
    """A build record as ``canonical.start_build`` leaves it, started by ``started`` and resumed by ``commits``."""
    return {"build_id": "b" * 32, "complete": True, "commit": started,
            canonical.RESUMED: [{"commit": c, "utc": f"2026-12-16T10:0{i}:00+00:00"} for i, c in enumerate(commits)]}


def test_a_build_never_resumed_gives_no_resume_line():
    """The key is absent from a build never resumed (``canonical.start_build``), so its record is as it was."""
    assert pp.resumed_words({"build_id": "b" * 32, "complete": True, "commit": _STARTED}) is None
    assert pp.resumed_words(_resumed()) is None
    assert pp.resumed_words(None) is None
    assert pp.resumed_words(_resumed(_STARTED) | {canonical.RESUMED: "not a list"}) is None  # not RISE UP's


def test_a_build_resumed_by_the_commit_that_started_it_says_how_many_times_and_names_no_commit():
    assert pp.resumed_words(_resumed(_STARTED)) == "**Resumed** once, by the same version of the code."
    assert pp.resumed_words(_resumed(_STARTED, _STARTED)) == "**Resumed** twice, by the same version of the code."
    assert pp.resumed_words(_resumed(*[_STARTED] * 3)) == "**Resumed** 3 times, by the same version of the code."


def test_a_build_resumed_twice_once_by_another_commit_names_it_by_its_short_commit_and_never_the_times():
    said = pp.resumed_words(_resumed(_STARTED, _OTHER))
    assert said == "**Resumed** twice; once by another version of the code (`c0ffee1`)."
    assert "2026" not in said and _OTHER not in said
    # Each distinct commit once, in the order it first resumed the build; resumes by the starting one are counted.
    assert pp.resumed_words(_resumed(_OTHER, _STARTED, _OTHER)) == (
        "**Resumed** 3 times; twice by another version of the code (`c0ffee1`).")
    assert pp.resumed_words(_resumed(_THIRD, _OTHER, _THIRD)) == (
        "**Resumed** 3 times, by other versions of the code (`5eed5ee`, `c0ffee1`).")
    # A run with uncommitted changes is another version, as the warning at the resume says
    # (canonical.resumed_on_another_commit compares the commits as written).
    assert pp.resumed_words(_resumed(f"{_STARTED}-dirty")) == (
        "**Resumed** once, by another version of the code (`1a2b3c4-dirty`).")


def test_two_commits_with_the_same_first_seven_characters_are_named_once():
    """The line names commits by their short form, so it counts and names them by that form too: a reader sees one."""
    twin = _OTHER[:7] + "9" * 33  # another commit, the same first seven characters
    assert twin != _OTHER
    assert pp.resumed_words(_resumed(_OTHER, twin)) == "**Resumed** twice, by another version of the code (`c0ffee1`)."
    # A -dirty one is told apart by its ending, which the short form keeps.
    assert pp.resumed_words(_resumed(_OTHER, f"{twin}-dirty")) == (
        "**Resumed** twice, by other versions of the code (`c0ffee1`, `c0ffee1-dirty`).")


def test_a_build_started_with_uncommitted_changes_and_resumed_on_the_same_dirty_commit_is_never_the_same_version():
    """Two runs on the same ``-dirty`` commit are not told apart (``canonical.resumed_on_another_commit``): their
    uncommitted changes may differ, so such a resume is said to be by the same commit, with uncommitted changes,
    alone or beside other resumes."""
    dirty = f"{_STARTED}-dirty"
    assert pp.resumed_words(_resumed(dirty, started=dirty)) == (
        "**Resumed** once, by the same commit, with uncommitted changes.")
    assert pp.resumed_words(_resumed(dirty, _OTHER, dirty, started=dirty)) == (
        "**Resumed** 3 times; once by another version of the code (`c0ffee1`); twice by the same commit, with "
        "uncommitted changes.")
    assert pp.resumed_words(_resumed(_STARTED, started=dirty)) == (  # the clean commit is another version
        "**Resumed** once, by another version of the code (`1a2b3c4`).")
    assert "same version" not in pp.resumed_words(_resumed(dirty, dirty, started=dirty))


def test_a_resume_of_unknown_commit_is_neither_the_same_version_nor_another():
    """``None``: the code was not run from a copy of RISE UP's repository (``build_settings.code_version``). Beside a
    known commit, the build's own or a resume's, it is said to be unknown. Unknown is never a mismatch, so a known
    commit beside an unknown start is named, never called another version."""
    assert pp.resumed_words(_resumed(None)) == "**Resumed** once, by code whose commit is unknown."
    assert pp.resumed_words(_resumed(_STARTED, None, _OTHER)) == (
        "**Resumed** 3 times; once by another version of the code (`c0ffee1`); once by code whose commit is unknown.")
    # The two short commits as variables: the release guard reads a hash after "commit" as one of this repository's.
    other, third = _OTHER[:7], _THIRD[:7]
    assert pp.resumed_words(_resumed(_OTHER, started=None)) == f"**Resumed** once, by the code at commit `{other}`."
    assert pp.resumed_words(_resumed(_OTHER, _THIRD, None, started=None)) == (
        f"**Resumed** 3 times; twice by the code at commits `{other}`, `{third}`; once by code whose commit is "
        "unknown.")


def test_a_build_with_no_commit_known_anywhere_gives_the_count_alone():
    """RISE UP installed as a package records no commit, the build's own nor any resume's: nothing tells the resumes
    apart, so the line says how many there were and nothing of the code."""
    assert pp.resumed_words(_resumed(None, started=None)) == "**Resumed** once."
    assert pp.resumed_words(_resumed(None, None, started=None)) == "**Resumed** twice."
    assert pp.resumed_words({"build_id": "b" * 32, canonical.RESUMED: [{"commit": None}] * 3}) == (
        "**Resumed** 3 times.")  # a record without settings has no "commit" key at all


def test_the_resume_line_reads_the_record_a_resume_writes(tmp_path):
    """Through ``canonical.start_build`` itself: the starting commit, then a resume by it and one by another."""
    import warnings

    from riseup.preprocessing.build_settings import BuildSettings

    def start(commit, *, overwrite=False):
        settings = BuildSettings(runner="e4", settings={"epoch_length_s": 60}, commit=commit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", canonical.ResumedOnAnotherCommit)
            return canonical.start_build(tmp_path, command="test", overwrite=overwrite, settings=settings)

    build = start(_STARTED, overwrite=True)
    assert pp.resumed_words(canonical.read_build_record(tmp_path)) is None
    start(_STARTED)
    start(_OTHER)
    canonical.finish_build(tmp_path, build)
    assert pp.resumed_words(canonical.read_build_record(tmp_path)) == (
        "**Resumed** twice; once by another version of the code (`c0ffee1`).")


def test_the_people_offered_are_the_participants_file_or_else_the_recordings(tmp_path):
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    release = e4fx.write_release_root(tmp_path / "release", hours=0.05)
    assert pp.participant_choices(release, "e4") == pp.ParticipantChoices(
        ("sub-001", "sub-002"), "your participants file")
    axivity = tmp_path / "axivity"
    for subject in ("sub-002", "sub-001"):
        (axivity / "sourcedata" / subject / "wearable").mkdir(parents=True)
        (axivity / "sourcedata" / subject / "wearable" / "a.cwa").write_bytes(b"")
    assert pp.participant_choices(axivity, "axivity") == pp.ParticipantChoices(("sub-001", "sub-002"), "the recordings")
    assert pp.participant_choices("gs://bucket/root", "e4").ids == ()


def test_a_pasted_list_is_split_as_a_spreadsheet_column_copies_and_checked():
    assert pp.split_ids("a, b;c\nd  a\te") == ["a", "b", "c", "d", "e"]
    assert pp.sort_pasted("sub-002 x sub-001", ["sub-001", "sub-002"]) == (["sub-002", "sub-001"], ["x"])
    words = pp.unknown_ids_words([f"x{i}" for i in range(12)], "your participants file")
    assert words.startswith("Not in your participants file, so not added: x0,")
    assert words.endswith("x9 and 2 more.")
    assert pp.chosen_people_words(3, 5) == "3 of 5 participants chosen. The tables built will hold these 3 only."


# --- the participants a build made without a sensor -------------------------------------------------------------------


def test_the_participants_made_without_a_sensor_are_said_from_the_build_record(tmp_path):
    recorded = {"eda": {"every_session": ["sub-002"], "some_sessions": ["sub-001", "sub-002"]}}
    view = pp.without_sensors_words(recorded)
    assert view.title == "2 participants were built without a sensor in some or all of their sessions"
    assert view.rows == (
        {"Participant": "sub-002", "Sensor": pp.SECTION_EDA, "Missing in": "every session"},
        {"Participant": "sub-001", "Sensor": pp.SECTION_EDA, "Missing in": "some sessions"},
        {"Participant": "sub-002", "Sensor": pp.SECTION_EDA, "Missing in": "some sessions"},
    )
    assert "quality record" in view.caption and "no file" in view.caption
    assert view.caption.startswith("As the folder's latest build record lists them.")
    one = pp.without_sensors_words({"bvp": {"every_session": [], "some_sessions": ["sub-001"]}})
    assert one.title.startswith("1 participant was built")
    assert pp.without_sensors_words({}) is None
    assert pp.without_sensors_words({"eda": {"every_session": [], "some_sessions": []}}) is None


def test_the_participants_made_without_a_sensor_are_read_from_the_record_or_said_to_be_none(tmp_path):
    assert pp.without_sensors(tmp_path) is None  # no build record
    path = pathlib.Path(canonical.build_record_path(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"build_id": "b", "participants_refused": []}), encoding="utf-8", newline="\n")
    assert pp.without_sensors(tmp_path) is None  # a build that never kept the key
    path.write_text(json.dumps({"build_id": "b", canonical.PARTICIPANTS_WITHOUT_SENSORS: {
        "bvp": {"every_session": ["sub-001"], "some_sessions": []}}}), encoding="utf-8", newline="\n")
    assert pp.without_sensors(tmp_path).rows == (
        {"Participant": "sub-001", "Sensor": pp.SECTION_PULSE, "Missing in": "every session"},)
    path.write_text("{not json", encoding="utf-8", newline="\n")
    assert pp.without_sensors(tmp_path) is None


def test_a_build_left_open_whose_fingerprint_alone_differs_is_said_without_a_change_to_undo():
    """No setting or version differs, so the words name none and say the code computing the fingerprint changed."""
    stays_open = canonical.StaysOpen(canonical.OPEN_REBUILD, canonical.WHY_OTHER_SETTINGS, "found", "todo",
                                     differences=())
    words = pp.stays_open_words(stays_open, "axivity")
    assert words.startswith("It was started by another version of RISE UP's code")
    assert "()" not in words and "other settings or software" not in words

