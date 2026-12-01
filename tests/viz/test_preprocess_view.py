"""``views.preprocess``: the pathway suggestion, the store's state, settings and command."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import pathlib
import re

import pandas as pd

import pytest

from riseup.preprocessing.datasets.compliance import FAIL, PASS, WARN, Check, ComplianceReport
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import processes
from riseup.viz import docs
from riseup.viz.views import preprocess as pp
from riseup.preprocessing.windowing.features.circadian import CIRCADIAN_DEFINITIONS
from tests._requires import AOU, needs_aou, needs_path, require_aou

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

    def boom(root):
        raise RuntimeError("unreadable header")

    monkeypatch.setattr(datasets, "get_root_check", lambda name: boom)
    report = pp.check_pathway("e4", tmp_path)
    assert not report.ok and "unreadable header" in report.failures[0].detail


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


def test_feature_sets_from_an_earlier_build_are_named_and_unknown_is_not_outdated(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="test", overwrite=True)
    build = canonical.read_build_record(root)["build_id"]
    for slug, read in (("E60_L1_S1_enmo", build), ("E60_L2_S1_enmo", "older"), ("E60_L3_S1_enmo", None)):
        folder = root / "features" / slug
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({} if read is None else {"canonical_build_id": read}), encoding="utf-8", newline="\n")
    summary = pp.store_summary(root)
    marks = {f.slug: f.from_earlier_build for f in summary.feature_sets}
    assert marks == {"E60_L1_S1_enmo": False, "E60_L2_S1_enmo": True, "E60_L3_S1_enmo": None}
    assert summary.outdated_feature_sets == ("E60_L2_S1_enmo",)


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
    # Finished tables are rebuilt: run again without --overwrite, the runner finds them there and stops (exit 3).
    assert pp.action_for(pp.STORE_COMPLETE, live=False, stopped=True).kind == pp.ACTION_REBUILD


def test_a_stopped_build_is_resumed_with_its_own_recorded_command(tmp_path):
    root = fx.write_root(tmp_path / "nk", with_store=False)
    command = f"python -m riseup.run.axivity --data-root '{root}' --subjects sub-001 sub-003 --overwrite"
    canonical.start_build(root, command=command, overwrite=True)
    last = canonical.last_build(root)
    assert pp.resume_argv(last, "axivity") == ["--data-root", str(root), "--subjects", "sub-001", "sub-003"]
    assert pp.resume_argv(last, "e4") is None  # another runner's build
    canonical.finish_build(root, last.record["build_id"])
    assert pp.resume_argv(canonical.last_build(root), "axivity") is None  # nothing to resume


# --- the last recorded build --------------------------------------------------------------


def test_the_summary_says_a_build_that_did_not_finish_and_what_the_page_offers_next(tmp_path):
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    summary = pp.store_summary(root)
    assert summary.state == pp.STORE_COMPLETE and summary.last_build.state == canonical.BUILD_STOPPED
    words = pp.last_build_words(summary)
    assert "did not finish" in words and words.endswith(pp.BUILD_REBUILD_STEP)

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
            assert action.dest in dests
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
    from riseup.preprocessing.io import features as features_io

    config = {"epoch_length_s": 3600, "length": 7, "step_size": 1, "signal_column": "steps",
              "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16,
              "min_valid_days_per_window": 7, "min_populated_profile_bins": 16,
              "cosinor_transform": "log1p", "max_gap_days": 1, "respect_sessions": False,
              "descriptive_gate": "observed", "hourly_wear_rule": "flag_or_signal",
              "max_signal_value": None}
    settings = pp.settings_for("windowing", _parser("windowing"))
    wanted = pp.wanted_config(pp.config_values(config), settings)
    assert set(wanted) | {"circadian_definitions"} == set(features_io.CONFIG_KEYS)
    assert wanted == config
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


def test_a_retired_flag_is_never_a_setting():
    """A hidden option (``run._entry.add_retired_flags``) is no setting the pane offers."""
    for runner in ("windowing", "pretrain"):
        parser = importlib.import_module(f"riseup.run.{runner}").build_parser()
        hidden = {a.dest for a in parser._actions if a.help == argparse.SUPPRESS}
        assert hidden, f"riseup.run.{runner} parses no retired flag"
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

DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"


def _slug(heading: str) -> str:
    """A heading's anchor as the docs build makes it (Python-Markdown's toc slugify)."""
    text = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


@pytest.mark.parametrize("runner", _runners())
def test_every_shown_setting_has_words_of_its_own_and_a_section(runner):
    settings = pp.settings_for(runner, _parser(runner))
    assert all(pp.guide_for(runner, s.dest) is not None for s in settings), (
        [s.flag for s in settings if pp.guide_for(runner, s.dest) is None])
    advanced = [s for s in settings if s.group == pp.GROUP_ADVANCED]
    assert all(s.section != pp.SECTION_OTHER for s in advanced), (
        [s.flag for s in advanced if s.section == pp.SECTION_OTHER])


@needs_path("docs", what="the docs pages")
def test_every_docs_link_names_a_page_and_section_that_exist():
    guides = [*pp.SETTINGS_GUIDE.values(), *(g for by in pp.RUNNER_GUIDE.values() for g in by.values())]
    links = ({g.docs for g in guides if g.docs} | set(pp.SECTION_DOCS.values())
             | {pp.METHODS_PAGE, pp.REPORTING_PAGE, pp.FEATURES_METHODS_PAGE, pp.GAP_METHODS_PAGE,
                pp.WINDOWING_PAGE})
    for link in sorted(links):
        page, anchor = docs.split_anchor(link)
        path = DOCS / page
        assert path.is_file(), link
        if anchor:
            headings = {_slug(line.lstrip("#").strip().replace("`", ""))
                        for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#")}
            assert anchor in headings, link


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


def test_a_recorded_build_says_every_setting_in_the_panes_words_and_order():
    from riseup.run import _entry, e4

    pytest.importorskip("neurokit2")  # an E4 build's default sensors include EDA and BVP, which need it

    build = _entry.build_settings("e4", e4.get_args(["--data-root", "/tmp/x", "--eda-max-slew", "12"])).record()
    rows = dict(pp.settings_used(build))
    labels = [label for label, _ in pp.settings_used(build)]
    assert labels[:3] == ["Signals to process", "Epoch length (seconds)", "Also build a coarser table"]
    assert rows["Also build a coarser table"] == "1 hour"
    assert rows["Fastest plausible change (µS per second)"] == "12"
    assert rows["Plausible skin conductance (µS)"] == "0.05 to 60"
    assert rows["Longest pause treated as continuous (seconds)"] == "automatic (1.5 sampling intervals)"
    assert rows["Skip pulse-quality scoring"] == "no"
    assert all(not label.islower() or " " in label for label in labels), labels  # no bare dest names
    assert pp.software_words(build).startswith("RISE UP ")


def test_a_build_that_recorded_no_settings_says_where_some_of_them_are():
    assert pp.settings_used({"build_id": "x", "command": "python -m riseup.run.e4"}) is None
    assert pp.settings_used(None) is None
    assert "wearables/qc/" in pp.SETTINGS_NOT_RECORDED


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
