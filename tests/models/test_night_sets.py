"""Night sets and the ``nights:<set>`` source; a root's ``UnusableColumns``.

A **night set**, declared in the experiment spec's ``night_sets``, names columns of the
canonical ``intervals`` table (one row per night), the statistics each unit's nights are
summarised by (``mean``, ``sd``, ``n``) and ``min_nights``; a table rung reads it as the
source ``nights:<set>``, whose columns are ``night__<column>__<statistic>``. What is
pinned here:

- the spec: a set checked at load against the closed lists, recorded (and hashed) only
  when present, every read set declared and every declared set read, ``--rungs``
  narrowing the sets, two sets giving one column refused naming both;
- planning, ``--dry-run`` included: ``sd`` over one-day units, ``min_nights`` above the
  unit's length, a column the root declares unusable, no intervals table, a column no
  usable night carries ("not available on this root"), a statistic no unit reaches;
  the intervals read once and priced; the plan's counts of units reaching ``min_nights``;
- the run ids carry the set (a changed ``min_nights`` is a new learner), the missing
  report keys per column, the values those of ``windowing.nights.summarise``;
- a kept model reading a night set records it and rebuilds it on another root;
- ``UnusableColumns``: read, refused malformed, and refused where a column is named (a night
  set's column, an array rung's channel, a feature store's signal).

The roots are invented (``tests/models/_episodic.py``, ``tests/models/_kept_root.py``).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models import kept as kept_mod
from riseup.models.data import tabular
from riseup.models.io import runs
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from riseup.preprocessing.io import canonical
from riseup.preprocessing.windowing import nights
from tests._requires import needs_aou, symlink_or_skip
from tests.models import _episodic

pytest.importorskip("sklearn")

SLEEP = {"columns": ["TST", "WASO", "sleep_onset"], "statistics": ["mean", "sd", "n"], "min_nights": 4}
NIGHT_SETS = {"sleep": SLEEP}
HGB = {"max_iter": 10, "early_stopping": False}
RUNGS = {"dummy": {"model": "dummy_random", "sources": []},
         "sleep": {"model": "hgb", "params": HGB, "sources": ["nights:sleep"]}}
OBS = list(task_units.OBSERVATION_COLUMNS)
REASON = "this fixture's device reports the column with no meaning"


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> pathlib.Path:
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("night-sets") / "root", nights=True)


@pytest.fixture(scope="module")
def bare(tmp_path_factory) -> pathlib.Path:
    """The same root without an intervals table."""
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("night-sets-bare") / "root")


def _spec(directory: pathlib.Path, *, rungs=RUNGS, night_sets=NIGHT_SETS, name="experiment.json", overrides=(),
          only_rungs=None, **fields) -> ex.ExperimentSpec:
    directory.mkdir(parents=True, exist_ok=True)
    if night_sets is not None:
        fields["night_sets"] = night_sets
    path = _episodic.experiment_spec(directory, rungs=rungs, name=name, **fields)
    return ex.load_experiment(path, overrides=overrides, only_rungs=only_rungs)


def _linked(root: pathlib.Path, directory: pathlib.Path, description: dict) -> pathlib.Path:
    """A root linking every entry of ``root`` but its ``dataset_description.json``, which gains ``description``."""
    directory.mkdir(parents=True)
    for entry in root.iterdir():
        if entry.name not in ("dataset_description.json", "runs", "analysis"):
            symlink_or_skip(directory / entry.name, entry)
    body = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    (directory / "dataset_description.json").write_text(json.dumps({**body, **description}), encoding="utf-8", newline="\n")
    return directory


# --- the spec --------------------------------------------------------------------------------------


def test_a_night_set_is_read_and_recorded_only_when_present(tmp_path):
    spec = _spec(tmp_path)
    assert spec.night_sets == {"sleep": ex.NightSet(name="sleep", columns=("TST", "WASO", "sleep_onset"),
                                                    statistics=("mean", "sd", "n"), min_nights=4)}
    assert spec.raw["night_sets"] == NIGHT_SETS and spec.night_sets["sleep"].record() == SLEEP
    plain = _spec(tmp_path, rungs={"dummy": RUNGS["dummy"]}, night_sets=None, name="plain.json")
    # A spec reading no night set records none, so its analysis_id is the one it had before night sets.
    assert plain.night_sets == {} and "night_sets" not in plain.raw


@pytest.mark.parametrize("night_sets, message", [
    ({"sleep": {"columns": ["TST"], "statistics": ["mean"]}}, r"missing \['min_nights'\]"),
    ({"sleep": {**SLEEP, "limit": 3}}, r"unknown field\(s\) \['limit'\]"),
    ({"sleep": {**SLEEP, "columns": ["midpoint_x"]}}, "unknown night column.*the nameable ones are"),
    ({"sleep": {**SLEEP, "columns": ["night_qc_flags"]}}, "unknown night column"),
    ({"sleep": {**SLEEP, "columns": ["prv_rmssd_sd"]}}, "unknown night column"),
    ({"sleep": {**SLEEP, "statistics": ["median"]}}, "unknown statistic"),
    ({"sleep": {**SLEEP, "columns": []}}, "name at least one night column"),
    ({"sleep": {**SLEEP, "columns": "TST"}}, "a list of names"),
    ({"sleep": {**SLEEP, "columns": ["TST", "TST"]}}, r"\['TST'\] named twice"),
    ({"sleep": {**SLEEP, "min_nights": 0}}, "at least 1"),
    ({"sleep": {**SLEEP, "min_nights": True}}, "at least 1"),
    ({"bad name": SLEEP}, "a night set's name"),
    (["sleep"], "night_sets must map set names"),
])
def test_a_malformed_night_set_is_refused(tmp_path, night_sets, message):
    rungs = {"sleep": RUNGS["sleep"]} if isinstance(night_sets, dict) and "sleep" in night_sets else RUNGS
    with pytest.raises(ex.ExperimentError, match=message):
        _spec(tmp_path, rungs=rungs, night_sets=night_sets)


def test_a_nights_source_needs_its_set_and_a_set_needs_a_reader(tmp_path):
    with pytest.raises(ex.ExperimentError, match="read nights:other, which night_sets does not declare"):
        _spec(tmp_path, rungs={**RUNGS, "other": {"model": "hgb", "params": HGB, "sources": ["nights:other"]}})
    with pytest.raises(ex.ExperimentError, match=r"night set\(s\) \['spare'\] are read by no rung"):
        _spec(tmp_path, night_sets={**NIGHT_SETS, "spare": SLEEP})
    narrowed = _spec(tmp_path, only_rungs=["dummy"])
    assert narrowed.night_sets == {} and "night_sets" not in narrowed.raw


def test_two_night_sets_giving_one_column_are_refused_naming_both(tmp_path):
    sets = {"a": {"columns": ["TST"], "statistics": ["mean"], "min_nights": 4},
            "b": {"columns": ["TST", "WASO"], "statistics": ["mean", "n"], "min_nights": 2}}
    apart = {"r1": {"model": "hgb", "params": HGB, "sources": ["nights:a"]},
             "r2": {"model": "hgb", "params": HGB, "sources": ["nights:b"]}}
    with pytest.raises(ex.ExperimentError, match="night sets 'a' and 'b' both give the column 'night__TST__mean'"):
        _spec(tmp_path, rungs=apart, night_sets=sets)
    together = {"r": {"model": "hgb", "params": HGB, "sources": ["nights:a", "nights:b"]}}
    with pytest.raises(ex.ExperimentError, match="both give the column 'night__TST__mean'"):
        _spec(tmp_path, rungs=together, night_sets=sets)
    disjoint = {"a": sets["a"], "b": {**sets["b"], "columns": ["WASO"]}}
    spec = _spec(tmp_path, rungs=together, night_sets=disjoint)
    # A rung may read several sets; the kept-weights estimate counts columns x statistics per set.
    assert ex._n_columns(spec.rungs[0], spec) == 1 + 2


# --- planning ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("night_sets, task, message", [
    (NIGHT_SETS, {"unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 1}},
     "a one-day unit holds one night; name mean \\(and n\\) only"),
    ({"sleep": {**SLEEP, "min_nights": 8}}, {}, "holds at most 7 night"),
    ({"sleep": {**SLEEP, "columns": ["TST", "midpoint"]}}, {}, "'midpoint' is not available on this root"),
    ({"sleep": {**SLEEP, "columns": ["prv_sdnn_mean"]}}, {}, "'prv_sdnn_mean' is not available on this root"),
    ({"sleep": {"columns": ["prv_rmssd_mean"], "statistics": ["mean", "n"], "min_nights": 7}}, {},
     "prv_rmssd_mean mean has no value for any unit: no unit holds min_nights=7 usable nights"),
])
def test_planning_refuses_what_the_root_cannot_give(root, tmp_path, night_sets, task, message):
    spec = _spec(tmp_path, night_sets=night_sets, task={**_episodic.TASK, **task})
    with pytest.raises(ex.ExperimentError, match=message):
        ex.plan_experiment(root, spec)


def test_planning_refuses_a_root_without_intervals_and_a_column_it_declares_unusable(root, bare, tmp_path):
    with pytest.raises(ex.ExperimentError, match="canonical intervals table .*this root's is absent"):
        ex.plan_experiment(bare, _spec(tmp_path))
    declared = _linked(root, tmp_path / "declared", {"UnusableColumns": {"intervals": {"WASO": REASON}}})
    with pytest.raises(ex.ExperimentError, match=f"names 'WASO', and .*declares intervals.WASO unusable: {REASON}"):
        ex.plan_experiment(declared, _spec(tmp_path))


def test_the_plan_reads_the_intervals_once_and_counts_who_reaches_min_nights(root, tmp_path, capsys):
    spec = _spec(tmp_path)
    plan = ex.plan_experiment(root, spec)
    assert tabular.NIGHTS_PRICE_KEY in plan.priced and plan.priced[tabular.NIGHTS_PRICE_KEY] > 0
    assert set(plan.intervals.columns) == {*nights.READ_COLUMNS, "TST", "WASO", "sleep_onset"}
    n_units = len(plan.task_units.units)
    assert set(plan.night_counts["sleep"]) == set(SLEEP["columns"])
    assert all(0 < n <= n_units for n in plan.night_counts["sleep"].values())
    # The run ids carry the set; a changed min_nights (--set, recorded with the spec) is another learner.
    assert plan.run_specs[("sleep", 0)].inputs == [{"source": "nights:sleep", "set": SLEEP}]
    other = ex.plan_experiment(root, _spec(tmp_path, overrides=["night_sets.sleep.min_nights=5"]))
    first, second = (runs.level_hashes(p.run_specs[("sleep", 0)]) for p in (plan, other))
    assert first["learner"] != second["learner"] and first["task"] == second["task"]
    assert runs.level_hashes(plan.run_specs[("dummy", 0)]) == runs.level_hashes(other.run_specs[("dummy", 0)])
    from riseup.run import experiment as runner

    path = _episodic.experiment_spec(tmp_path, rungs=RUNGS, night_sets=NIGHT_SETS, name="dry.json")
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nights sleep" in out and "min_nights 4" in out and "TST " in out


# --- the source --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def units(root) -> pd.DataFrame:
    return support.build_task(root, task_spec.load(_episodic.TASK)).units


def test_the_source_gives_the_summaries_and_counts_missing_per_column(root, units):
    built = tabular.assemble(units[OBS], ["nights:sleep"], root, unit=task_spec.load(_episodic.TASK).unit,
                             night_sets={"sleep": SLEEP})
    expected = [f"night__{c}__{s}" for c in SLEEP["columns"] for s in SLEEP["statistics"]]
    assert built.columns == expected and built.source_columns["nights:sleep"] == expected
    assert set(built.absent) == {f"nights:sleep[{c}]" for c in SLEEP["columns"]}
    # The values are the one definition's, read over every unit.
    intervals = canonical.read_canonical_tables(root, tables=["intervals"])["intervals"]
    summary = nights.summarise(intervals, units[list(nights.WINDOW_COLUMNS)], columns=SLEEP["columns"],
                               statistics=SLEEP["statistics"], min_nights=4)
    taken = built.take(units)
    for c in SLEEP["columns"]:
        for s in SLEEP["statistics"]:
            assert np.array_equal(taken[f"night__{c}__{s}"].to_numpy(), summary[f"{c}__{s}"].to_numpy(),
                                  equal_nan=True)
        flags = built.absent[f"nights:sleep[{c}]"]
        assert np.array_equal(flags, summary[f"{c}__mean"].isna().to_numpy())
    report = built.missing_by_class(units)
    assert set(report["source"]) == set(built.absent)
    # A set naming only n has no missing flags: a count is never missing.
    counts = tabular.assemble(units[OBS], ["nights:n"], root, unit=task_spec.load(_episodic.TASK).unit,
                              night_sets={"n": {"columns": ["TST"], "statistics": ["n"], "min_nights": 1}})
    assert counts.columns == ["night__TST__n"] and counts.absent == {}


def test_the_source_needs_its_set_declared(root, units):
    with pytest.raises(ValueError, match="which night_sets does not declare"):
        tabular.assemble(units[OBS], ["nights:sleep"], root, unit=task_spec.load(_episodic.TASK).unit)


# --- kept and applied --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kept_on_nights(tmp_path_factory):
    """A kept hgb reading a night set (single_split, the kept-models fixture), and its reference."""
    from riseup import experiments
    from tests.models import _kept_root as kr

    directory = tmp_path_factory.mktemp("kept-nights")
    source = kr.write_root(directory / "source", seed=0, nights=True)
    path = kr.spec(directory / "specs", rungs={"sleep": RUNGS["sleep"]}, night_sets=NIGHT_SETS)
    run = experiments.run(source, path, progress=False)
    return source, f"{run.scored['analysis_id']}/sleep", directory


def test_a_kept_model_reading_a_night_set_records_it_and_rebuilds_it_elsewhere(kept_on_nights):
    from riseup.models import apply as apply_mod
    from tests.models import _kept_root as kr

    source, reference, directory = kept_on_nights
    found = kept_mod.resolve(reference, kept_root=source, target_root=source)
    assert found.record["inputs"]["night_sets"] == NIGHT_SETS
    target = kr.write_root(directory / "target", seed=1, acronym="kept_fixture_other", nights=True)
    application = apply_mod.apply(target, reference, kept_root=source, representative="all")
    predictions = pd.read_parquet(pathlib.Path(application.directory) / "predictions.parquet")
    assert len(predictions) and predictions["value"].between(0, 1).all()
    assert application.plan.spec.data["inputs"]["night_sets"] == NIGHT_SETS
    # Refused on a root without intervals, and on one declaring a column of the set unusable.
    without = kr.write_root(directory / "without", seed=2, acronym="kept_fixture_other")
    with pytest.raises(kept_mod.KeptRefused, match="night set.*intervals table .*this root's is absent"):
        apply_mod.plan(without, reference, kept_root=source)
    declared = _linked(target, directory / "declared", {"UnusableColumns": {"intervals": {"TST": REASON}}})
    with pytest.raises(kept_mod.KeptRefused, match=f"declares intervals.TST unusable: {REASON}"):
        apply_mod.plan(declared, reference, kept_root=source)


# --- UnusableColumns ----------------------------------------------------------------------------------


def test_unusable_columns_are_read_and_a_malformed_declaration_refused(tmp_path):
    assert canonical.dataset_unusable_columns(tmp_path) == {}  # no file
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Acronym": "x"}), encoding="utf-8", newline="\n")
    assert canonical.dataset_unusable_columns(tmp_path) == {}  # no field
    declared = {"intervals": {"sleep_latency": REASON}, "epochs": {}}
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Acronym": "x", "UnusableColumns": declared}), encoding="utf-8", newline="\n")
    assert canonical.dataset_unusable_columns(tmp_path) == declared
    for bad, message in [(["sleep_latency"], "must be an object of tables"),
                         ({"features": {"IS": REASON}}, "'features' is not one of the tables"),
                         ({"intervals": ["sleep_latency"]}, "holds"),
                         ({"intervals": {"sleep_latency": " "}}, "non-empty sentence")]:
        (tmp_path / "dataset_description.json").write_text(json.dumps({"Acronym": "x", "UnusableColumns": bad}), encoding="utf-8", newline="\n")
        with pytest.raises(ValueError, match=message):
            canonical.dataset_unusable_columns(tmp_path)
    assert canonical.unusable_message("r", "intervals", "c", "why") == (
        "r's dataset_description.json declares intervals.c unusable: why")


@needs_aou
def test_all_of_us_declares_sleep_latency_unusable():
    from riseup.preprocessing.datasets.aou import synthetic

    reason = synthetic.DATASET_DESCRIPTION["UnusableColumns"]["intervals"]["sleep_latency"]
    assert "minute_to_fall_asleep" in reason


def test_an_array_rungs_channel_declared_unusable_is_refused(root, tmp_path):
    pytest.importorskip("torch")
    from riseup.models import apply as apply_mod

    declared = _linked(root, tmp_path / "declared", {"UnusableColumns": {"epochs": {"hr_avg": REASON}}})
    spec = _spec(tmp_path, night_sets=None, rungs={"mlp": {"model": "mlp", "params": {"max_epochs": 1},
                                                           "channels": ["steps", "hr_avg"]}})
    with pytest.raises(ex.ExperimentError, match=f"reads channel 'hr_avg', and .*declares epochs.hr_avg unusable"):
        ex.plan_experiment(declared, spec)
    record = {"inputs": {"kind": "array", "channels": ["steps", "hr_avg"], "epoch_length_s": 3600}}
    with pytest.raises(kept_mod.KeptRefused, match=f"declares epochs.hr_avg unusable: {REASON}"):
        apply_mod.check_inputs(declared, record, spec.task, filesystem=None)


def test_a_feature_store_of_a_signal_declared_unusable_is_refused(tmp_path):
    from tests.models import _kept_root as kr

    root = kr.write_root(tmp_path / "root", seed=0)
    store = kr.build_features(root)
    unit = task_spec.load(kr.TASK).unit
    assert tabular.check_store(root, store, unit)["signal_column"] == "steps"
    declared = _linked(root, tmp_path / "declared", {"UnusableColumns": {"epochs": {"steps": REASON}}})
    with pytest.raises(ValueError, match=f"summarises the signal 'steps', and .*declares epochs.steps unusable"):
        tabular.check_store(declared, store, unit)


def test_the_night_set_limits_are_plannings_own_and_its_messages_are_unchanged(tmp_path):
    """``night_set_limits`` is the rule ``_check_named_columns`` refuses by, moved into a function a form can read:
    the two refusals read as they did before it, to the byte."""
    import types

    assert ex.night_set_limits(1) == ex.NightSetLimits(
        {"sd": "the task's unit is one day: a one-day unit holds one night; name mean (and n) only"}, 1)
    assert ex.night_set_limits(7) == ex.NightSetLimits({}, 7)
    (tmp_path / "dataset_description.json").write_text("{}", encoding="utf-8", newline="\n")

    def refused(statistics, min_nights, length) -> str:
        sets = {"sleep": types.SimpleNamespace(statistics=statistics, min_nights=min_nights, columns=("TST",))}
        with pytest.raises(ex.ExperimentError) as raised:
            ex._check_named_columns(tmp_path, None, sets, types.SimpleNamespace(length=length), filesystem=None)
        return str(raised.value)

    assert refused(("mean", "sd"), 1, 1) == (
        "night set 'sleep' names sd, and the task's unit is one day: a one-day unit holds one night; "
        "name mean (and n) only")
    assert refused(("mean",), 8, 7) == (
        "night set 'sleep' asks for min_nights=8, and the task's unit of 7 day(s) holds at most 7 night(s): "
        "lower min_nights (--set night_sets.sleep.min_nights=...)")
    assert refused(("mean", "sd"), 2, 1).startswith("night set 'sleep' names sd")  # the statistic first, as before


def test_a_set_split_by_measure_and_summary_gives_the_columns_and_values_of_the_whole_set(root, units):
    """``experiments.compose.disjoint_inputs`` writes a night set as one set per measure and summary where two
    models' sets would give a column in common: a model must read exactly what it read."""
    unit = task_spec.load(_episodic.TASK).unit
    whole = tabular.assemble(units[OBS], ["nights:sleep"], root, unit=unit, night_sets={"sleep": SLEEP})
    pieces = {f"{c}.{s}.min4": {"columns": [c], "statistics": [s], "min_nights": 4}
              for c in SLEEP["columns"] for s in SLEEP["statistics"]}
    apart = tabular.assemble(units[OBS], [f"nights:{name}" for name in pieces], root, unit=unit, night_sets=pieces)
    assert apart.columns == whole.columns
    pd.testing.assert_frame_equal(apart.take(units), whole.take(units))
