"""Explaining a kept model end to end: ``models.explain.explanations`` and ``python -m riseup.run.explain``.

A model is kept on the kept-models fixture root (``tests/models/_kept_root.py``: ``unwell`` people walk
less, so a steps feature store and the ``steps`` channel carry the signal; ``hr_avg`` is noise) by a
``single_split`` experiment (``hgb``, ``logreg``, ``mlp`` on both channels, the ``dummy_prior`` floor) and a
``nested_cv`` one (an ``hgb`` that keeps every setting's select-round weights, the same with two seeds, and
one that keeps nothing but its final round). What it pins:

- **on whom**: a ``single_split`` model on ``task_evaluate`` alone, not in sample; ``--subset`` select,
  fit and all marked in sample; a ``nested_cv`` final round explained by its outer rounds' kept models, each
  on its own evaluate part, or in sample when they kept nothing, with ``in_sample: true`` in the manifest and
  every figure's sidecar, a network's outer rounds each standardised with its own round's
  statistics, a replicate rung's outer rounds found under its kept seed's name; a ``nested_cv`` model has no
  select or fit people;
- **the run**: ``runs/explain-<h16>/`` with its manifest, tables (gated) and ``metrics.json``; the same
  command twice gives a byte-identical ``importance.parquet``; a complete run is refused
  (exit 3) without ``--overwrite``;
- **nothing else moves**: no file of the experiment's records and no run it read changes,
  and no round is added to the run tree;
- **the dry run** prints the people, units and methods and writes nothing;
- **the methods**: the steps feature leads the table models, the ``steps`` channel the network, each with
  its family's group; a floor explained against another model's inputs loses exactly nothing, and with no
  inputs has nothing to permute; a method that does not apply, or a missing extra, is refused naming it;
- **figures**: saved under ``figures/explain/<run id>/``, each with a sidecar naming the model, the
  rung and the run;
- **another root**: explained through ``models.apply``, on its labelled units.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from tests.models import _kept_root as kr

pytest.importorskip("shap")
pytest.importorskip("captum")
pytest.importorskip("torch")

RUNGS = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps", "hr_avg"]},
    "prior": {"model": "dummy_prior", "sources": []},
}
NESTED = {
    "kept_outer": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES], "keep_weights": "all"},
    "kept_seeded": {"model": "hgb", "params": dict(kr.HGB, max_iter=12), "sources": [kr.FEATURES],
                    "keep_weights": "all", "seeds": [0, 1]},
    "final_only": {"model": "hgb", "params": dict(kr.HGB, max_iter=14), "sources": [kr.FEATURES]},
}
EXPLAIN_DIR = "explain-"


@dataclasses.dataclass(frozen=True)
class Source:
    root: pathlib.Path
    single: str
    nested: str


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Source:
    directory = tmp_path_factory.mktemp("explain-source")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    single = experiments.run(root, kr.spec(directory / "specs", rungs=RUNGS, name="single.json"), progress=False)
    nested = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "holdout", rungs=NESTED,
                                           name="nested.json"), progress=False)
    return Source(root, single.scored["analysis_id"], nested.scored["analysis_id"])


def _explain(root: pathlib.Path, kept: str, *extra) -> int:
    from riseup.run import explain as runner

    try:
        code = runner.main(["--data-root", str(root), "--kept", kept, *[str(e) for e in extra]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


def _runs(root: pathlib.Path) -> list[pathlib.Path]:
    base = root / "runs"
    return sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith(EXPLAIN_DIR))


def _newest(root: pathlib.Path, before: list[pathlib.Path]) -> pathlib.Path:
    added = [p for p in _runs(root) if p not in before]
    assert len(added) == 1, added
    return added[0]


def _manifest(run: pathlib.Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def _importance(run: pathlib.Path) -> pd.DataFrame:
    return pd.read_parquet(run / "importance.parquet")


def _snapshot(root: pathlib.Path) -> dict[str, str]:
    """Every file of the root but explanations and their figures, with a hash of its bytes."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or rel.startswith("runs/explain-") or rel.startswith("figures/explain"):
            continue
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def hgb_run(source) -> pathlib.Path:
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/hgb") == 0
    return _newest(source.root, before)


def test_a_single_split_model_is_explained_on_test_evaluate_and_not_in_sample(source, hgb_run):
    manifest = _manifest(hgb_run)
    assert manifest["status"] == "complete" and manifest["verb"] == "explain"
    assert manifest["subset"] == "evaluate" and manifest["in_sample"] is False
    split = pd.read_parquet(source.root / "splits" / f"{kr.SPLIT}.parquet")
    evaluate = set(split.loc[split["task_set"] == "task_evaluate", "participant_id"].astype(str))
    attributions = pd.read_parquet(hgb_run / "attributions.parquet")
    assert set(attributions["participant_id"]) == evaluate
    assert manifest["methods"] == ["permutation", "shap", "ale"]
    assert manifest["checks"]["additivity_max_error"] < 1e-6


def test_the_steps_feature_leads_and_its_family_is_a_group(hgb_run):
    importance = _importance(hgb_run)
    permuted = importance.loc[(importance["method"] == "permutation") & (importance["kind"] == "input")]
    assert permuted.set_index("input")["value"].idxmax() == "steps__mean"
    groups = importance.loc[importance["kind"] == "group", "input"]
    assert set(groups) == {f"features:{kr.STORE}[descriptive]"}
    metrics = json.loads((hgb_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metric"] == "auroc" and metrics["n_people"] == 12


def test_the_same_command_twice_gives_byte_identical_importance(source, hgb_run):
    first = (hgb_run / "importance.parquet").read_bytes()
    assert _explain(source.root, f"{source.single}/hgb") == 3  # complete: refused without --overwrite
    assert _explain(source.root, f"{source.single}/hgb", "--overwrite") == 0
    assert (hgb_run / "importance.parquet").read_bytes() == first


def _files(run: pathlib.Path) -> dict[str, bytes]:
    """Every file of a run directory but its run marker, with its bytes."""
    from riseup.preprocessing.io import run_marker

    return {p.relative_to(run).as_posix(): p.read_bytes()
            for p in run.rglob("*") if p.is_file() and p.name != run_marker.MARKER}


def test_an_overwrite_discards_a_complete_explanation_only_once_it_holds_the_marker(source, monkeypatch):
    """The marker is taken before any model is read: another run holding it leaves the complete explanation whole,
    and the other run's marker too, with nothing loaded; holding the marker, the overwrite discards all of it."""
    from riseup.models.explain import explanations
    from riseup.preprocessing.io import run_marker
    from riseup.run import _entry

    command = (source.root, f"{source.single}/hgb", "--methods", "shap", "--subset", "select", "--no-figures")
    before = _runs(source.root)
    assert _explain(*command) == 0
    run = _newest(source.root, before)
    stray = run / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    whole = _files(run)
    real, loaded = explanations._load, []

    def held_here(*args, **kwargs):
        loaded.append(run_marker.read_marker(run)["command"])
        return real(*args, **kwargs)

    another = run_marker.hold(run, command="another run")
    another.__enter__()
    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_load", held_here)
        assert _explain(*command, "--overwrite") == _entry.EXIT_RUN_IN_PROGRESS
        assert _files(run) == whole and loaded == []
        assert run_marker.read_marker(run)["command"] == "another run"
        another.__exit__(None, None, None)

        assert _explain(*command, "--overwrite") == 0
    assert loaded and all("riseup.run.explain" in held for held in loaded)  # each load under this run's marker
    assert not stray.exists() and not (run / run_marker.MARKER).exists()
    assert _manifest(run)["status"] == "complete"


def test_an_explanation_completed_before_this_one_held_the_marker_is_read_back(source, monkeypatch):
    """What the directory holds under the marker decides: one another process completed after this one first looked
    is never written again without ``overwrite``. Its own people, so that no other test on the shared fixture
    has asked for this explanation."""
    from riseup.models.explain import explanations
    from riseup.models.io import runs

    planned = explanations.plan(source.root, f"{source.single}/hgb", methods=["shap"], subset="fit")
    written = explanations.run(planned, progress=False)
    assert written.state == "explained"
    before = _files(pathlib.Path(written.directory))
    with monkeypatch.context() as patch:
        patch.setattr(runs, "run_state", lambda *args, **kwargs: "absent")  # the first look, before it was complete
        assert explanations.run(planned, progress=False).state == "skipped"
    assert _files(pathlib.Path(written.directory)) == before


def test_explaining_moves_nothing_of_the_experiment_or_its_runs(source, hgb_run):
    before = _snapshot(source.root)
    rounds = {r.rel for r in kr.tree(source.root)}
    assert _explain(source.root, f"{source.single}/logreg") == 0
    assert _snapshot(source.root) == before
    assert {r.rel for r in kr.tree(source.root)} == rounds


def test_a_dry_run_says_on_whom_and_how_and_writes_nothing(source, capsys):
    before = _snapshot(source.root), _runs(source.root)
    figures = sorted((source.root / "figures").rglob("*")) if (source.root / "figures").exists() else []
    assert _explain(source.root, f"{source.single}/mlp", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "people" in out and "units" in out and "permutation, integrated_gradients" in out
    assert (_snapshot(source.root), _runs(source.root)) == before
    assert (sorted((source.root / "figures").rglob("*")) if (source.root / "figures").exists() else []) == figures


def test_a_network_leans_on_steps_not_hr_avg_and_its_maps_are_written(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/mlp") == 0
    run = _newest(source.root, before)
    importance = _importance(run).set_index(["method", "input"])
    assert importance.loc[("permutation", "steps"), "value"] > importance.loc[("permutation", "hr_avg"), "value"]
    attributions = pd.read_parquet(run / "attributions.parquet")
    assert set(attributions["axis"]) == {"channel", "hour", "day", "person_day_hour"}
    assert _manifest(run)["checks"]["completeness_max_delta"] < 1e-3
    names = {p.stem for p in (source.root / "figures" / "explain" / run.name).glob("*.png")}
    assert {"ig_hours_unwell", "ig_days_unwell"} <= names


def test_a_networks_arrays_over_the_memory_limit_are_refused_naming_this_runners_flag(source, capsys, monkeypatch):
    from riseup.models.explain import explanations

    assert _explain(source.root, f"{source.single}/mlp", "--memory-limit-gib", "0.000001", "--methods",
                    "permutation", "--no-figures", "--overwrite") == 1
    err = capsys.readouterr().err
    assert "above the limit of" in err and "riseup.run.explain" in err
    with pytest.raises(SystemExit) as stop:  # a limit is a positive number of GiB
        from riseup.run import explain as runner

        runner.main(["--data-root", str(source.root), "--kept", f"{source.single}/mlp", "--memory-limit-gib", "0"])
    assert stop.value.code == 2
    seen = {}

    def record(*args, **kwargs):
        seen.update(kwargs)
        raise explanations.ExplainRefused("stopped here")

    monkeypatch.setattr(explanations, "run", record)
    assert _explain(source.root, f"{source.single}/mlp", "--memory-limit-gib", "0.5", "--methods",
                    "permutation", "--overwrite") == 1
    assert seen["memory_limit_bytes"] == 512 * 1024**2


def test_a_slice_of_the_attributions_is_the_whole_tables_rows_whichever_way_the_file_was_written(source, tmp_path,
                                                                                               monkeypatch):
    """``runs.read_attributions`` with filters or columns reads only those rows or columns, in the file's order and
    each column as the whole read holds it: on a file gathered from its pieces (``write_attributions_from_pieces``,
    dictionary-encoded, a row group per piece and per method, axis and output) and on the same table written whole
    (``write_attributions``, as every explanation already on disk was). A column the table does not hold is
    refused. On a bucket root the file is opened in place, never fetched whole, and gives the same slices."""
    import pyarrow.parquet as pq

    from riseup.models.explain import explanations, tables
    from riseup.models.io import runs

    planned = explanations.plan(source.root, f"{source.single}/mlp", methods=["integrated_gradients", "occlusion"],
                                subset="all")
    whole = explanations.run(planned, progress=False, overwrite=True).attributions
    assert len(whole) and set(whole["axis"]) == {"channel", "hour", "day", "person_day_hour"}
    runs.write_attributions(tmp_path, planned.run_id, whole)  # the same table, written whole
    person = str(whole["participant_id"].iloc[len(whole) // 2])
    asked = [[("method", "==", "occlusion"), ("axis", "==", "hour")], [("participant_id", "==", person)],
             [("axis", "in", ["day", "channel"]), ("output", "==", str(whole["output"].iloc[0]))]]
    for base in (source.root, tmp_path):
        assert runs.read_attributions(base, planned.run_id).equals(whole)
        for filters in asked:
            keep = np.ones(len(whole), dtype=bool)
            for column, op, value in filters:
                keep &= (whole[column].isin(value) if op == "in" else whole[column] == value).to_numpy(dtype=bool)
            got = runs.read_attributions(base, planned.run_id, filters=filters)
            pd.testing.assert_frame_equal(got, whole.loc[keep].reset_index(drop=True))
        columns = runs.read_attributions(base, planned.run_id, columns=["participant_id", "value"])
        pd.testing.assert_frame_equal(columns, whole[["participant_id", "value"]])
        with pytest.raises(ValueError, match="not \\['round'\\]"):
            runs.read_attributions(base, planned.run_id, filters=[("round", "==", "all")])
    from pyarrow import fs

    from riseup.preprocessing.io import paths

    bucket, real = fs.SubTreeFileSystem(str(source.root.parent), fs.LocalFileSystem()), paths.read_bytes

    def fetched(path, filesystem):
        assert not str(path).endswith(runs.ATTRIBUTIONS_NAME), "a slice fetched the whole file"
        return real(path, filesystem)

    with monkeypatch.context() as patch:
        patch.setattr(paths, "read_bytes", fetched)
        for filters in asked:
            pd.testing.assert_frame_equal(
                runs.read_attributions(f"gs://{source.root.name}", planned.run_id, filters=filters,
                                       filesystem=bucket),
                runs.read_attributions(source.root, planned.run_id, filters=filters))
    layout = pq.ParquetFile(source.root / "runs" / planned.run_id / "attributions.parquet").metadata
    names = [layout.schema.column(i).name for i in range(layout.num_columns)]
    held = set()
    for g in range(layout.num_row_groups):  # each row group one method, axis and output: a filter skips the rest
        stats = {c: layout.row_group(g).column(names.index(c)).statistics for c in runs.ATTRIBUTION_ROW_GROUP_COLUMNS}
        assert all(s.has_min_max and s.min == s.max for s in stats.values())
        held.add(tuple(stats[c].min for c in runs.ATTRIBUTION_ROW_GROUP_COLUMNS))
    assert held == set(whole[list(runs.ATTRIBUTION_ROW_GROUP_COLUMNS)].astype(str).itertuples(index=False, name=None))
    encodings = {layout.schema.column(i).name: layout.row_group(0).column(i).encodings
                 for i in range(layout.num_columns)}
    assert all("RLE_DICTIONARY" in encodings[c] for c in runs.ATTRIBUTION_DICTIONARY_COLUMNS)
    assert "RLE_DICTIONARY" not in encodings["value"] and set(tables.ATTRIBUTION_COLUMNS) == set(encodings)


@pytest.mark.parametrize("batch_rows", [None, 7], ids=["one-batch-a-row-group", "batches-of-seven-rows"])
def test_the_attribution_index_names_the_rows_the_whole_table_holds_whichever_way_the_file_was_written(
        source, tmp_path, monkeypatch, batch_rows):
    """``runs.attribution_index`` holds each distinct method, axis, output, input and person of the attributions, and
    each unit of the rows with a window, as the whole table gives them, sorted: on the file gathered from pieces
    (many row groups, each with its own dictionaries), on the same table written whole, and on a bucket root; and
    read a few rows at a time, each batch's distinct rows folded into those before, it is the same index."""
    from pyarrow import fs

    from riseup.models.explain import explanations
    from riseup.models.io import runs

    if batch_rows is not None:
        monkeypatch.setattr(runs, "ATTRIBUTION_INDEX_BATCH_ROWS", batch_rows)

    planned = explanations.plan(source.root, f"{source.single}/mlp", methods=["integrated_gradients", "occlusion"],
                                subset="all")
    whole = explanations.run(planned, progress=False, overwrite=True).attributions
    runs.write_attributions(tmp_path, planned.run_id, whole)  # the same table, written whole
    words, unit = list(runs.ATTRIBUTION_INDEX_COLUMNS), list(runs.ATTRIBUTION_UNIT_COLUMNS)
    items = whole[words].drop_duplicates().sort_values(words).reset_index(drop=True)
    units = (whole.loc[whole["window_start"].notna(), unit].drop_duplicates().sort_values(unit)
             .reset_index(drop=True))
    assert whole["window_start"].isna().any() and len(units) < len(whole)  # a person's map is no unit
    bucket = fs.SubTreeFileSystem(str(source.root.parent), fs.LocalFileSystem())
    for base, filesystem in ((source.root, None), (tmp_path, None), (f"gs://{source.root.name}", bucket)):
        index = runs.attribution_index(base, planned.run_id, filesystem=filesystem)
        pd.testing.assert_frame_equal(index.items, items)
        pd.testing.assert_frame_equal(index.units, units)
    with pytest.raises(FileNotFoundError, match="attributions.parquet"):
        runs.attribution_index(tmp_path, "explain-0000000000000000")


def test_a_slice_of_the_attributions_is_the_whole_tables_rows_holding_the_values_asked_and_only_its_columns(source):
    """``runs.read_attribution_slice``: a string keeps the rows holding it, a list the rows holding any of its values,
    ``None`` leaves the column free; ``columns`` keeps only those, a filter's column among them or not; the rows are
    the whole table's, in its order."""
    from riseup.models.explain import explanations
    from riseup.models.io import runs

    planned = explanations.plan(source.root, f"{source.single}/mlp", methods=["integrated_gradients", "occlusion"],
                                subset="all")
    explanations.run(planned, progress=False, overwrite=True)
    whole = runs.read_attributions(source.root, planned.run_id)
    channels = sorted(set(whole["input"]))[:1]
    keep = ((whole["method"] == "occlusion") & (whole["axis"] == "hour") & whole["input"].isin(channels)).to_numpy()
    read = runs.read_attribution_slice(source.root, planned.run_id, columns=("input", "position", "value"),
                                       method="occlusion", axis="hour", input=channels, participant_id=None)
    expected = whole.loc[keep, ["input", "position", "value"]].reset_index(drop=True)
    assert 0 < len(read) < len(whole)
    pd.testing.assert_frame_equal(read.reset_index(drop=True), expected)


def test_a_networks_arrays_are_priced_at_planning_as_the_run_prices_them(source, capsys):
    """The plan prices every round's arrays as ``data.arrays.assemble`` will when the round is loaded, keeps the
    largest, and the dry run and its record state it; a table model's plan prices none."""
    from riseup.models import apply as apply_mod
    from riseup.models.data import memory
    from riseup.models.explain import explanations
    from riseup.run import explain as runner

    planned = runner.plan_reference(source.root, f"{source.single}/mlp", methods=["permutation"])
    arrays = planned.arrays
    assert arrays["n_bytes"] > 0 and arrays["limit"] == memory.MEMORY_LIMIT_BYTES and arrays["round"] == "all"
    [piece] = planned.pieces
    assembled = apply_mod.array_inputs(planned.kept.record, explanations._observed(piece.units), source.root,
                                       round_id=piece.round_id)
    assert assembled.allocation.endswith(arrays["statement"])  # the price the run's own assembly states
    record = runner.plan_record(planned, metric_seconds=None)
    assert record["estimate"]["n_array_bytes"] == arrays["n_bytes"] and record["arrays"] == arrays
    assert 0 < arrays["gathered_bytes"] < arrays["n_bytes"]  # the gathered arrays, beside the hydration
    channels = len(planned.inputs_record["channels"])
    assert arrays["standardise_bytes"] == explanations._standardise_bytes(arrays["gathered_bytes"],
                                                                          n_channels=channels)
    assert _explain(source.root, f"{source.single}/mlp", "--methods", "permutation", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "arrays           : ~" in out and "the arrays alone" in out
    assert "on top: up to ~" in out and "while they are standardised" in out
    assert "second copy" not in out and "permutation importance runs" not in out  # it moves a channel in place
    table = runner.plan_reference(source.root, f"{source.single}/hgb", methods=["permutation"])
    assert table.arrays is None and "n_array_bytes" not in table.estimate()


@pytest.mark.parametrize("transforms", [("raw", "log1p"), ("raw", "log_mg_plus_1", "raw"), ("log1p", "raw"),
                                        ("log1p",)], ids=["log_second", "log_mg_second", "raw_second", "one_channel"])
def test_what_standardising_holds_beside_the_arrays_is_priced_as_it_allocates(transforms):
    """``models.apply.array_inputs`` standardises in place, a chunk of one channel at a time: the plan's price of it
    bounds what the function allocates, every slot observed, holds no second copy of the values, and is the price of
    one chunk, not of the whole channel, once the arrays hold more rows than a chunk."""
    import tracemalloc

    from riseup.models.data import arrays, normalise
    from riseup.models.explain import explanations
    from riseup.preprocessing.windowing import dense

    names = ("steps", "hr_avg", "enmo")[:len(transforms)]
    n, days, per_day = arrays._GATHER_CHUNK * 3 + 100, 7, 24
    values = np.random.default_rng(0).gamma(2.0, 50.0, size=(n, days, per_day, len(names))).astype("float32")
    native = values.copy()
    inputs = arrays.ArrayInputs(level="unit", values=values, mask=np.ones(values.shape, dtype=bool),
                                index=pd.DataFrame({"participant_id": ["p"] * n}), channels=names,
                                epoch_length_s=3600, window_len=days)
    transform = normalise.ChannelTransform(channels=names, transforms=transforms, mean=(1.0,) * len(names),
                                           std=(2.0,) * len(names))
    gathered = dense.allocation_bytes(n * days * per_day, n_channels=len(names), dtype=arrays.VALUE_DTYPE)
    priced = explanations._standardise_bytes(gathered, n_channels=len(names), n_rows=n)
    whole_channel = explanations._standardise_bytes(gathered, n_channels=len(names))
    tracemalloc.start()
    try:
        standardised = arrays.standardise(inputs, transform, in_place=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert standardised.values is values  # in place: no second copy of the values
    assert peak <= priced + 64 * 1024
    assert peak >= 0.5 * priced  # the price is of one chunk, close to what it holds
    assert priced < whole_channel / 2
    expected = arrays.standardise(dataclasses.replace(inputs, values=native, normalisation=None), transform)
    np.testing.assert_array_equal(standardised.values, expected.values)  # the same values as a standardised copy


def test_a_round_whose_people_are_all_sampled_hands_the_local_methods_its_own_arrays():
    """The local methods read the round's arrays themselves where every person is sampled, in order, and a copy of
    the rows sampled otherwise; the rows' keys are renumbered from 0 either way."""
    from riseup.models.data import arrays
    from riseup.models.explain import explanations

    values = np.arange(4 * 2 * 24 * 2, dtype="float32").reshape(4, 2, 24, 2)
    mask = values % 3 > 0
    index = pd.DataFrame({"participant_id": ["a", "a", "b", "c"]}, index=[10, 11, 12, 13])
    inputs = arrays.ArrayInputs(level="unit", values=values, mask=mask, index=index, channels=("steps", "hr_avg"),
                                epoch_length_s=3600, window_len=2)
    every = explanations._take_arrays(inputs, np.arange(4))
    assert every.values is values and every.mask is mask
    pd.testing.assert_frame_equal(every.index, index.reset_index(drop=True))
    for rows in (np.array([0, 2]), np.array([1, 0, 2, 3])):
        taken = explanations._take_arrays(inputs, rows)
        assert not np.shares_memory(taken.values, values) and not np.shares_memory(taken.mask, mask)
        np.testing.assert_array_equal(taken.values, values[rows])
        np.testing.assert_array_equal(taken.mask, mask[rows])
        pd.testing.assert_frame_equal(taken.index, index.iloc[rows].reset_index(drop=True))


def test_a_networks_round_holds_its_arrays_once_and_writes_what_copying_them_wrote(source, monkeypatch):
    """Permutation importance shuffles a channel in the round's arrays and puts it back, and the local methods read
    the arrays themselves where every person is sampled: the tables and the score are byte for byte, the
    attributions frame for frame and the manifest field for field (but its times) those the copying loops write."""
    from riseup.models.explain import explanations, permutation
    from riseup.models.io import runs
    from riseup.run import explain as runner
    from tests.models.explain import _known

    planned = runner.plan_reference(source.root, f"{source.single}/mlp",
                                    methods=["permutation", "integrated_gradients", "occlusion"], n_draws=20, seed=3)
    [piece] = planned.pieces
    assert len(planned.sample[0]) == piece.units["participant_id"].nunique()  # every person sampled

    def explain():
        done = explanations.run(planned, score_for=runner.lent_score_for(planned), pool=runner.lent_pool(),
                                progress=False, overwrite=True)
        run = pathlib.Path(done.directory)
        files = {name: (run / name).read_bytes()
                 for name in (runs.IMPORTANCE_NAME, runs.EFFECTS_NAME, runs.METRICS_NAME)}
        manifest = {k: v for k, v in _manifest(run).items() if k not in ("created_utc", "finished_utc", "seconds")}
        return files, done.attributions, manifest

    files, attributions, manifest = explain()
    with monkeypatch.context() as patch:
        patch.setattr(permutation, "channels", _known.copying_channels)
        patch.setattr(explanations, "_take_arrays", lambda inputs, rows: dataclasses.replace(
            inputs, values=inputs.values[rows], mask=inputs.mask[rows],
            index=inputs.index.iloc[rows].reset_index(drop=True), unit_mask=None, day_offset=None, members=None))
        copied_files, copied_attributions, copied_manifest = explain()
    assert files == copied_files
    pd.testing.assert_frame_equal(attributions, copied_attributions)
    assert manifest == copied_manifest


def test_a_round_over_the_memory_limit_is_refused_at_planning_before_any_model_is_read(source, capsys, monkeypatch):
    """A network's round whose arrays exceed the limit is refused by the plan, the dry run's included, naming the
    largest round's price and this runner's flag, before any model is loaded or anything written."""
    from riseup.models.data import arrays
    from riseup.models.explain import explanations
    from riseup.run import explain as runner

    def never(*args, **kwargs):
        raise AssertionError("a model was loaded")

    monkeypatch.setattr(explanations, "_load", never)
    with pytest.raises(arrays.MemoryLimitExceeded, match="above the limit of.*--memory-limit-gib on riseup.run.explain"):
        runner.plan_reference(source.root, f"{source.single}/mlp", methods=["permutation"], memory_limit_bytes=1)
    # A table model holds no arrays: nothing to price, whatever the limit.
    assert runner.plan_reference(source.root, f"{source.nested}/kept_outer", methods=["permutation"],
                                 memory_limit_bytes=1).arrays is None
    before = _runs(source.root)
    for extra in (["--dry-run"], ["--no-figures"]):
        assert _explain(source.root, f"{source.single}/mlp", "--memory-limit-gib", "0.000001", "--methods",
                        "permutation", *extra) == 1
        err = capsys.readouterr().err
        assert "REFUSED: its arrays would hold" in err and "nothing was explained" in err
    assert _runs(source.root) == before


def test_a_table_models_feature_effects_are_saved_as_a_figure_of_their_own(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/logreg", "--methods", "permutation,ale") == 0
    run = _newest(source.root, before)
    assert len(pd.read_parquet(run / "effects.parquet"))
    names = {p.stem for p in (source.root / "figures" / "explain" / run.name).glob("*.png")}
    assert [n for n in names if n.startswith("ale_")], names


@pytest.mark.parametrize("subset", ["select", "fit", "all"])
def test_anything_but_evaluate_is_marked_in_sample(source, subset):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/logreg", "--subset", subset, "--methods", "linear") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is True and "in sample: these people were fitted" in manifest["in_sample_reason"]


def test_a_nested_final_round_without_kept_outer_weights_is_in_sample_and_every_sidecar_says_so(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.nested}/final_only") == 0
    run = _newest(source.root, before)
    manifest = _manifest(run)
    assert manifest["in_sample"] is True and len(manifest["pieces"]) == 1
    sidecars = list((source.root / "figures" / "explain" / run.name).glob("*.json"))
    assert sidecars
    for path in sidecars:
        body = json.loads(path.read_text(encoding="utf-8"))
        assert body["in_sample"] is True and body["in_sample_mark"] == "in sample: these people were fitted"
        assert body["run_id"] == run.name and body["rung"] == "final_only" and body["model"] == "hgb"


def test_a_nested_final_round_is_explained_by_its_kept_outer_rounds_each_on_its_own_part(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.nested}/kept_outer") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is False
    parts = sorted(p["part"] for p in manifest["pieces"])
    assert parts == list(range(kr.N_PARTS))
    assert all("-select-" in p["round"] for p in manifest["pieces"])
    assert sum(p["n_people"] for p in manifest["pieces"]) == kr.N_PEOPLE


def test_each_outer_rounds_network_is_standardised_with_its_own_rounds_statistics(tmp_path, monkeypatch):
    """A network's outer rounds were fitted on inputs standardised by statistics fitted on their own fit parts
    (``model/spec.json``), never by the final round's, fitted on every part; a round recording none is refused,
    naming it."""
    from riseup.models import apply as apply_mod
    from riseup.models.explain import explanations
    from riseup.models import kept as kept_mod
    from riseup.models.io import artifacts
    from riseup.run import explain as runner

    root = kr.write_root(tmp_path / "root")
    rungs = {"mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"], "keep_weights": "all"}}
    ran = experiments.run(root, kr.spec(tmp_path / "specs", "nested_cv", "holdout", rungs=rungs,
                                        selection={"metric": "brier", "level": "participant"}), progress=False)
    planned = runner.plan_reference(root, f"{ran.scored['analysis_id']}/mlp", methods=["integrated_gradients"])
    assert len(planned.pieces) == kr.N_PARTS and planned.in_sample is False
    final = planned.kept.record["normalisation"]["statistics"]
    used: dict[str, dict] = {}
    real = apply_mod.array_inputs

    def spy(record, units, root_, *, round_id, **kwargs):
        used[round_id] = (record["normalisation"] or {}).get("statistics")
        return real(record, units, root_, round_id=round_id, **kwargs)

    monkeypatch.setattr(apply_mod, "array_inputs", spy)
    for piece in planned.pieces:
        explanations._load(planned, piece, device="cpu", byte_budget=None, force_full_read=False)
        own = artifacts.read_spec(kept_mod.model_dir(root, piece.round_id))["normalisation"]["statistics"]
        assert own != final and used[piece.round_id] == own, piece.round_id

    piece = planned.pieces[0]
    spec_path = kept_mod.model_dir(root, piece.round_id) / artifacts.SPEC_NAME
    spec_path.write_text(json.dumps({**json.loads(spec_path.read_text(encoding="utf-8")), "normalisation": None}), encoding="utf-8", newline="\n")
    # A round's model is held to the checksum its round recorded: changed files are refused before they are read.
    with pytest.raises(artifacts.WeightsMismatch, match="spec.json"):
        explanations._load(planned, piece, device="cpu", byte_budget=None, force_full_read=False)
    # A round written without its statistics (and so without that checksum) is refused, naming the round.
    unchecked = dataclasses.replace(piece, weights_sha256=None)
    with pytest.raises(kept_mod.KeptRefused, match=piece.round_id):
        explanations._load(planned, unchecked, device="cpu", byte_budget=None, force_full_read=False)


def test_a_replicate_rung_is_explained_by_its_kept_seeds_outer_rounds(source):
    """The record keys a replicate's rounds by ``<rung>@seed<k>`` and the reference names ``<rung>``: the outer
    rounds are those of the seed the rung kept, so its final round is explained out of sample."""
    from riseup.analysis.io import results
    from riseup.run import explain as runner

    record = results.read_record(source.root, source.nested)
    assert "kept_seeded" not in record["runs"] and record["kept"]["kept_seeded"]["rung"] == "kept_seeded@seed0"
    planned = runner.plan_reference(source.root, f"{source.nested}/kept_seeded", methods=["permutation"])
    assert planned.in_sample is False, planned.in_sample_reason
    assert sorted(p.part for p in planned.pieces) == list(range(kr.N_PARTS))


def test_a_nested_model_has_no_select_or_fit_people(source, capsys):
    assert _explain(source.root, f"{source.nested}/final_only", "--subset", "select") == 1
    assert "no select people" in capsys.readouterr().err


def test_a_floor_loses_nothing_on_another_models_inputs_and_has_nothing_of_its_own(source):
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/prior", "--inputs-of", f"{source.single}/hgb") == 0
    importance = _importance(_newest(source.root, before))
    assert len(importance) and (importance["value"] == 0).all()
    assert (importance["ci_low"] <= 0).all() and (importance["ci_high"] >= 0).all()
    before = _runs(source.root)
    assert _explain(source.root, f"{source.single}/prior") == 0
    run = _newest(source.root, before)
    assert _importance(run).empty and any("nothing to permute" in n for n in _manifest(run)["notes"])


@pytest.mark.parametrize("methods, named", [("shap", "do not apply"), ("saliency", "unknown method")])
def test_a_method_that_does_not_apply_is_refused_naming_it(source, capsys, methods, named):
    assert _explain(source.root, f"{source.single}/mlp", "--methods", methods) == 1
    assert named in capsys.readouterr().err


def test_a_missing_extra_is_a_refusal_naming_it(source, capsys, monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "shap" else real(name, *a))
    assert _explain(source.root, f"{source.single}/hgb", "--seed", "7") == 1
    assert "riseup[explain]" in capsys.readouterr().err


def test_another_root_is_explained_on_its_labelled_units_through_apply(source, tmp_path):
    other = kr.write_root(tmp_path / "other", seed=1, acronym="kept_fixture_other")
    kr.build_features(other)
    assert _explain(other, f"{source.single}/hgb", "--kept-root", source.root) == 0
    run = _runs(other)[0]
    manifest = _manifest(run)
    assert manifest["in_sample"] is False and manifest["pieces"][0]["n_people"] == kr.N_PEOPLE
    assert any("another root" in n for n in manifest["notes"])
    assert _explain(other, f"{source.single}/hgb", "--kept-root", source.root, "--subset", "select") == 1


def test_a_round_directory_on_a_root_named_relatively_is_the_kept_root(source, monkeypatch):
    """A kept model named by its round's absolute path, on a ``--data-root`` given relative to the working
    directory, is explained on its own root's split (not as another root's application), scored by the default
    scoring (a directory names no experiment). Its own seed, so that no other test on the shared fixture has
    written the same explanation already."""
    monkeypatch.chdir(source.root.parent)
    directory = kr.kept_round(source.root, source.single, "hgb").path
    before = _runs(source.root)
    assert _explain(pathlib.Path(source.root.name), str(directory), "--n-draws", "20", "--seed", "17") == 0
    manifest = _manifest(_newest(source.root, before))
    assert manifest["in_sample"] is False and manifest["scoring"]["source"] == "default"
    assert not any("another root" in n for n in manifest["notes"])


def test_an_explanation_registers_while_it_reads_and_none_starts_while_a_run_writes_the_dataset(source, capsys,
                                                                                                monkeypatch):
    from riseup.models.explain import explanations
    from riseup.preprocessing.io import run_marker

    kept = f"{source.single}/logreg"
    before = _runs(source.root)
    with run_marker.hold(source.root, command="python -m riseup.run.windowing --overwrite"):
        assert _explain(source.root, kept, "--overwrite") == 4
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert _runs(source.root) == before
    seen = []
    run = explanations.run

    def watched(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(source.root))
        return run(*args, **kwargs)

    monkeypatch.setattr(explanations, "run", watched)
    assert _explain(source.root, kept, "--overwrite") == 0
    ((record),) = seen
    assert record["reads"]["tables"] is True and record["reads"]["features"]
    assert not (source.root / run_marker.READING).exists()


def test_a_round_whose_checksum_is_unknown_on_disk_does_not_make_an_explanation_an_orphan(tmp_path, monkeypatch):
    """While a round is being written again its checksum is unknown (``written.json`` not yet back): unknown is not
    different, so an explanation of it is not swept then; one whose round's checksum is known and differs is."""
    import types

    from riseup.models.explain import explanations
    from riseup.models.io import artifacts

    recorded = {"model.pt": "a" * 64}
    kept = types.SimpleNamespace(kept_id="kept-1", root=tmp_path, filesystem=None, weights_sha256=recorded)
    plan_ = types.SimpleNamespace(kept=kept)
    manifest = {"spec": {"source": {"kept_id": "kept-1", "weights_sha256": recorded,
                                    "rounds_weights": {"outer-0": recorded, "outer-1": recorded}}},
                "source": {"root": str(tmp_path)}}
    on_disk = {"outer-0": recorded, "outer-1": None}
    monkeypatch.setattr(artifacts, "weights_checksum", lambda directory, filesystem=None: on_disk[directory.name])
    monkeypatch.setattr(explanations.kept_mod, "model_dir", lambda root, round_id: tmp_path / round_id)
    assert explanations._orphaned(plan_, manifest) is False
    on_disk["outer-1"] = {"model.pt": "b" * 64}
    assert explanations._orphaned(plan_, manifest) is True
