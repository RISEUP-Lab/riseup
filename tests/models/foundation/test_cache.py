"""The embeddings cache on a weight-free embedder: the spec, the parts, resuming, the budget."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.foundation import base, cache
from riseup.models.io import runs
from tests.models.foundation import _fake

CHANNELS = ["steps", "hr_avg"]
TRANSFORMS = {"steps": "log1p", "hr_avg": "raw"}


@pytest.fixture(autouse=True)
def _registered(monkeypatch):
    _fake.register(monkeypatch)


def _units(n_people: int = 2, n_windows: int = 5, days: int = 7) -> pd.DataFrame:
    starts = pd.date_range("2025-01-06", periods=n_windows, freq=f"{days}D")
    frame = pd.DataFrame({
        "participant_id": np.repeat([f"sub-{i}" for i in range(n_people)], n_windows),
        "window_start": np.tile(starts, n_people),
    })
    frame["window_end"] = frame["window_start"] + pd.Timedelta(days=days)
    return frame


class Assembler:
    """Deterministic arrays per window; counts its calls; can fail on a chosen call."""

    def __init__(self, fail_on: int | None = None, unobserved_hr: int = 0):
        self.calls = 0
        self.fail_on = fail_on
        self.unobserved_hr = unobserved_hr

    def __call__(self, units, root, *, channels, epoch_length_s, filesystem):
        self.calls += 1
        if self.fail_on is not None and self.calls == self.fail_on:
            raise RuntimeError("simulated crash")
        days = int((units["window_end"] - units["window_start"]).dt.days.iloc[0])
        seeds = pd.util.hash_pandas_object(units, index=False).to_numpy() % 2**32
        values = np.stack([_fake.arrays(1, days=days, seed=int(s))[0][0] for s in seeds])
        mask = np.ones(values.shape, dtype=bool)
        mask[: self.unobserved_hr, :, :, 1] = False
        return values, mask


def _declare(root) -> None:
    """The root's description, with the Acronym every run records (``runs.require_cohort``)."""
    import json
    import pathlib

    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(json.dumps({"Acronym": "cachefixture"}), encoding="utf-8", newline="\n")


def _plan(root, units=None, **overrides):
    _declare(root)
    kwargs = dict(embedder=_fake.KEY, params={"pooling": "summary"}, channels=CHANNELS,
                  epoch_length_s=3600, transforms=TRANSFORMS, part_units=4)
    kwargs.update(overrides)
    return cache.plan(root, _units() if units is None else units, **kwargs)


def test_compute_writes_the_table_a_probe_reads(tmp_path):
    plan = _plan(tmp_path)
    manifest = cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    assert manifest["status"] == "complete" and not manifest["cached"]
    assert manifest["output_kind"] == "embedding" and manifest["n_parts"] == 3 == plan.n_parts
    table = cache.read(tmp_path, plan.run_id)
    assert list(table.columns) == list(schema.EMBEDDING_KEY) + schema.embedding_columns(6)
    assert len(table) == 10
    keys = table[list(schema.EMBEDDING_KEY)].astype(schema.EMBEDDING_KEY_DTYPES)
    pd.testing.assert_frame_equal(keys, cache.unit_grid(_units()))


def test_a_second_compute_of_the_same_spec_is_a_cache_hit(tmp_path):
    plan = _plan(tmp_path)
    cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    again = Assembler()
    manifest = cache.compute(_plan(tmp_path), batch_size=5, assemble=again, progress=False)
    assert manifest["cached"] and again.calls == 0


def test_a_cache_hit_made_under_other_versions_warns(tmp_path):
    """Reused as it is, said (``runs.VersionDrift``), never refused."""
    import json
    import warnings

    plan = _plan(tmp_path)
    cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    path = runs.run_dir(tmp_path, plan.run_id) / runs.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["packages"] == runs.package_versions()
    manifest["packages"]["numpy"] = "0.0.1"
    path.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    with pytest.warns(runs.VersionDrift, match="a cached embedding run.*numpy 0.0.1 -> "):
        assert cache.compute(_plan(tmp_path), batch_size=3, assemble=Assembler(), progress=False)["cached"]


def test_a_checkpoint_given_by_hand_is_recorded_unverified_outside_the_id(tmp_path):
    """A folder given by hand is taken as given, so the manifest says so (``weights.provenance``); the Hugging Face
    cache's copy, found under the pinned commit, is verified. Neither moves the run id."""
    from riseup.models.foundation import weights

    folder = tmp_path / "checkpoint"
    folder.mkdir()
    plan = _plan(tmp_path / "root")
    by_hand = cache.compute(plan, batch_size=3, assemble=Assembler(), weights_dir=folder, progress=False)
    assert by_hand["weights"] == {"repo_id": "test/fake", "revision": "0" * 40, "verified": False,
                                  "from": "a folder given by hand"} == weights.provenance(_fake.KEY, weights_dir=folder)
    cached = cache.compute(plan, batch_size=3, assemble=Assembler(), overwrite=True, progress=False)
    assert cached["weights"] == {"repo_id": "test/fake", "revision": "0" * 40, "verified": True,
                                 "from": "the Hugging Face cache, at the pinned commit"}
    assert by_hand["run_id"] == cached["run_id"] == plan.run_id == runs.compute_run_id(plan.spec)
    assert "verified" not in json.dumps(plan.spec.payload())


def test_a_resume_of_a_run_begun_on_a_checkpoint_given_by_hand_stays_unverified(tmp_path):
    """Its first parts came from the folder, whatever the resume loads."""
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    plan = _plan(tmp_path / "root")
    with pytest.raises(RuntimeError, match="simulated"):
        cache.compute(plan, batch_size=3, assemble=Assembler(fail_on=2), weights_dir=folder, progress=False)
    manifest = cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    assert manifest["status"] == "complete"
    assert manifest["weights"]["verified"] is False and manifest["weights"]["from"] == "a folder given by hand"


def test_the_embedders_libraries_are_recorded_by_distribution_and_drift_is_said(tmp_path, monkeypatch):
    """The libraries computing the numbers join every run's packages (``catalogue.LIBRARIES``), one not installed
    left out as every recorded package is; the run id does not move; and a cache hit made under another release of
    one of them warns (``runs.version_drift``)."""
    import importlib.metadata

    from riseup.models.foundation import catalogue

    pytest.importorskip("safetensors")  # the models extra's
    plan = _plan(tmp_path)
    plain = cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    assert plain["packages"] == runs.package_versions()
    monkeypatch.setitem(catalogue.LIBRARIES, _fake.KEY, ("safetensors", "a-distribution-installed-nowhere"))
    manifest = cache.compute(plan, batch_size=3, assemble=Assembler(), overwrite=True, progress=False)
    assert manifest["packages"] == {**runs.package_versions(),
                                    "safetensors": importlib.metadata.version("safetensors")}
    assert "a-distribution-installed-nowhere" not in manifest["packages"]
    assert manifest["run_id"] == plain["run_id"] == plan.run_id
    assert cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)["cached"]  # nothing to say
    path = runs.run_dir(tmp_path, plan.run_id) / runs.MANIFEST_NAME
    written = json.loads(path.read_text(encoding="utf-8"))
    written["packages"]["safetensors"] = "0.0.1"
    path.write_text(json.dumps(written), encoding="utf-8", newline="\n")
    with pytest.warns(runs.VersionDrift, match="a cached embedding run.*safetensors 0.0.1 -> "):
        assert cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)["cached"]


def test_overwrite_recomputes(tmp_path):
    plan = _plan(tmp_path)
    cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    again = Assembler()
    manifest = cache.compute(plan, batch_size=3, assemble=again, overwrite=True, progress=False)
    assert not manifest["cached"] and again.calls == plan.n_parts


def test_a_crashed_run_resumes_at_the_part_it_died_on(tmp_path):
    plan = _plan(tmp_path)
    with pytest.raises(RuntimeError, match="simulated"):
        cache.compute(plan, batch_size=3, assemble=Assembler(fail_on=2), progress=False)
    assert runs.read_manifest(runs.run_dir(tmp_path, plan.run_id))["status"] == "failed"
    with pytest.raises(ValueError, match="not a complete"):
        cache.read(tmp_path, plan.run_id)
    resumed = Assembler()
    manifest = cache.compute(plan, batch_size=3, assemble=resumed, progress=False)
    assert manifest["status"] == "complete" and resumed.calls == plan.n_parts - 1
    assert manifest["n_windows"] == 10 and len(cache.read(tmp_path, plan.run_id)) == 10


def test_a_resume_with_another_part_size_is_refused(tmp_path):
    with pytest.raises(RuntimeError):
        cache.compute(_plan(tmp_path), batch_size=3, assemble=Assembler(fail_on=2), progress=False)
    with pytest.raises(base.EmbedderError, match="part_units"):
        cache.compute(_plan(tmp_path, part_units=3), batch_size=3, assemble=Assembler(), progress=False)


def test_windows_that_cannot_be_embedded_get_no_row_and_are_counted(tmp_path):
    plan = _plan(tmp_path)
    manifest = cache.compute(plan, batch_size=3, assemble=Assembler(unobserved_hr=1), progress=False)
    # one window per part has no observed heart rate
    assert manifest["n_not_embeddable"] == plan.n_parts
    assert manifest["n_channel_unobserved"] == {"steps": 0, "hr_avg": plan.n_parts}
    assert len(cache.read(tmp_path, plan.run_id)) == 10 - plan.n_parts


def test_a_table_priced_over_the_budget_is_refused_unless_forced(tmp_path):
    plan = _plan(tmp_path)
    assert plan.estimated_bytes == cache.price(10, 6) == 10 * (4 * 6 + cache.KEY_BYTES_PER_ROW)
    with pytest.raises(cache.EmbeddingsOverBudget, match="budget"):
        cache.compute(plan, batch_size=3, assemble=Assembler(), byte_budget=100, progress=False)
    manifest = cache.compute(plan, batch_size=3, assemble=Assembler(), byte_budget=100, force=True,
                             progress=False)
    assert manifest["status"] == "complete"


def test_what_decides_an_embedding_moves_the_run_id_and_throughput_does_not(tmp_path):
    reference = _plan(tmp_path).run_id
    assert _plan(tmp_path, transforms={"steps": "raw", "hr_avg": "raw"}).run_id != reference
    assert _plan(tmp_path, channels=["hr_avg", "steps"]).run_id != reference
    assert _plan(tmp_path, units=_units(n_windows=4)).run_id != reference
    assert _plan(tmp_path, part_units=7).run_id == reference
    shuffled = _units().sample(frac=1.0, random_state=0)
    assert _plan(tmp_path, units=shuffled).run_id == reference


def test_the_spec_names_the_weights_and_the_grid_not_the_labels(tmp_path):
    units = _units().assign(target="case", outer_fold=0)
    spec = _plan(tmp_path, units=units).spec
    assert spec.verb == "predict" and spec.source["output_kind"] == "embedding"
    assert spec.source["weights"] == {"repo_id": "test/fake", "revision": "0" * 40}
    assert spec.model == {"key": _fake.KEY, "pooling": "summary"}
    assert spec.normalisation["transforms"] == TRANSFORMS
    relabelled = units.assign(target="control", outer_fold=3)
    assert _plan(tmp_path, units=relabelled).run_id == _plan(tmp_path, units=units).run_id


def test_a_window_drawn_into_two_matched_sets_is_embedded_once():
    units = _units()
    doubled = pd.concat([units.assign(set_id=1), units.iloc[:3].assign(set_id=2)], ignore_index=True)
    assert len(cache.unit_grid(doubled)) == len(units)


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(transforms={"steps": "log1p"}), "one transform per channel"),
        (dict(params={"pooling": "summary", "gap_fill": "linear"}), "takes"),
        (dict(epoch_length_s=7000), "does not divide a day"),
    ],
)
def test_a_bad_setting_is_refused_before_anything_is_read(tmp_path, overrides, match):
    with pytest.raises(base.EmbedderError, match=match):
        _plan(tmp_path, **overrides)


def test_units_of_two_lengths_are_refused(tmp_path):
    mixed = pd.concat([_units(days=7), _units(days=14).assign(participant_id="sub-9")], ignore_index=True)
    with pytest.raises(base.EmbedderError, match="lengths"):
        _plan(tmp_path, units=mixed)


def test_a_transform_bound_to_another_column_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _plan(tmp_path, transforms={"steps": "log_mg_plus_1", "hr_avg": "raw"})


def test_a_root_declaring_no_acronym_is_refused_before_anything_is_read(tmp_path, monkeypatch):
    """An embedding run records its cohort; a root declaring none is refused at planning."""
    monkeypatch.setattr(cache, "unit_grid", lambda *a, **k: pytest.fail("read past the Acronym check"))
    with pytest.raises(runs.NoCohort, match="no Acronym in dataset_description.json"):
        cache.plan(tmp_path, _units(), embedder=_fake.KEY, params={"pooling": "summary"}, channels=CHANNELS,
                   epoch_length_s=3600, transforms=TRANSFORMS, part_units=4)
    assert not (tmp_path / runs.RUNS_DIRNAME).exists()


def test_the_cohort_recorded_is_the_declared_acronym(tmp_path):
    assert _plan(tmp_path).spec.cohort == "cachefixture"


def test_overwrite_clears_a_half_finished_run_and_starts_it_again(tmp_path):
    """``--overwrite`` starts a run again, a half-finished one included: no part is kept."""
    plan = _plan(tmp_path)
    with pytest.raises(RuntimeError, match="simulated"):
        cache.compute(plan, batch_size=3, assemble=Assembler(fail_on=2), progress=False)
    again = Assembler()
    manifest = cache.compute(plan, batch_size=3, assemble=again, progress=False, overwrite=True)
    assert manifest["status"] == "complete" and again.calls == plan.n_parts  # every part, the first one too


def test_overwrite_leaves_a_complete_run_whole_until_it_holds_the_marker(tmp_path, monkeypatch):
    """An overwrite discards a complete run only once it holds the run marker: a refusal before then (over the byte
    budget; another run taking the marker first) leaves the complete run whole, and the run holding the marker
    discards all of it."""
    from riseup.preprocessing.io import run_marker

    plan = _plan(tmp_path)
    cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    directory = runs.run_dir(tmp_path, plan.run_id)
    files = sorted(p.relative_to(directory) for p in directory.rglob("*"))

    def whole() -> bool:
        return runs.read_manifest(directory)["status"] == "complete" and sorted(
            p.relative_to(directory) for p in directory.rglob("*") if p.name != run_marker.MARKER) == files

    with pytest.raises(cache.EmbeddingsOverBudget):
        cache.compute(plan, batch_size=3, assemble=Assembler(), overwrite=True, byte_budget=1, progress=False)
    assert whole()

    real = cache.budget.refusal
    taken = []

    def another_run_starts(*args, **kwargs):
        # Another run takes the marker while this one prices its read.
        held = run_marker.hold(directory, command="another run")
        held.__enter__()
        taken.append(held)
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cache.budget, "refusal", another_run_starts)
        with pytest.raises(run_marker.RunInProgress):
            cache.compute(plan, batch_size=3, assemble=Assembler(), overwrite=True, progress=False)
    assert whole()
    taken[0].__exit__(None, None, None)

    # Holding the marker, it discards the run whole: nothing of the old directory survives.
    stray = directory / "left-over-from-before.txt"
    stray.write_text("x", encoding="utf-8", newline="\n")
    again = Assembler()
    manifest = cache.compute(plan, batch_size=3, assemble=again, overwrite=True, progress=False)
    assert manifest["status"] == "complete" and again.calls == plan.n_parts
    assert not stray.exists() and not (directory / run_marker.MARKER).exists()


def test_a_run_completed_before_this_one_held_the_marker_is_read_back_not_redone(tmp_path, monkeypatch):
    """What the directory holds under the marker decides: a run another process completed after this one first
    looked is the cached run, never computed again without ``overwrite``."""
    plan = _plan(tmp_path)
    cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    monkeypatch.setattr(cache.runs, "run_state", lambda *args, **kwargs: "absent")  # the first look, before it
    again = Assembler()
    manifest = cache.compute(plan, batch_size=3, assemble=again, progress=False)
    assert manifest["cached"] and manifest["status"] == "complete" and again.calls == 0


def test_a_plan_needs_no_model_package_and_compute_refuses_before_the_marker(tmp_path, monkeypatch):
    """Planning builds the class, never the weights (no torch, no package: a complete run is read without the
    extra); computing refuses an embedder whose package is absent before it takes the run marker."""
    from riseup.models import registry
    from riseup.models.foundation import catalogue

    missing = registry.Entry(**{**{f: getattr(_fake.ENTRY, f) for f in ("key", "builder", "summary", "spec", "params")},
                                "requires": ("a_package_nobody_installed",)})
    monkeypatch.setitem(catalogue.EMBEDDERS._entries, _fake.KEY, missing)
    plan = _plan(tmp_path)
    assert plan.run_id.startswith("predict-")
    with pytest.raises(cache.EmbedderUnavailable, match="a_package_nobody_installed"):
        cache.compute(plan, batch_size=3, assemble=Assembler(), progress=False)
    assert not runs.run_dir(tmp_path, plan.run_id).exists()


@pytest.mark.parametrize("params, match", [
    ({}, r"takes exactly \['pooling'\]; \['pooling'\] missing"),
    ({"pooling": "summary", "gap_fill": "linear"}, r"not \['gap_fill'\]"),
])
def test_build_embedder_refuses_a_missing_or_extra_setting(params, match):
    with pytest.raises(base.EmbedderError, match=match):
        cache.build_embedder(_fake.KEY, params, channels=CHANNELS, transforms=TRANSFORMS, epoch_length_s=3600,
                             window_len=7)


def test_build_embedder_refuses_an_unknown_embedder_and_a_channel_twice():
    with pytest.raises(base.EmbedderError, match="unknown embedder 'nope'"):
        cache.build_embedder("nope", {}, channels=CHANNELS, transforms=TRANSFORMS, epoch_length_s=3600, window_len=7)
    with pytest.raises(base.EmbedderError, match="none twice"):
        cache.build_embedder(_fake.KEY, {"pooling": "summary"}, channels=["steps", "steps"],
                             transforms={"steps": "raw"}, epoch_length_s=3600, window_len=7)
    model, transforms = cache.build_embedder(_fake.KEY, {"pooling": "summary"}, channels=["hr_avg", "steps"],
                                             transforms=TRANSFORMS, epoch_length_s=3600, window_len=7)
    assert list(transforms) == ["hr_avg", "steps"] and model.d == 6 and cache.PART_UNITS == 4096


#: The run ids of the embedders with no fitted input step, pinned: the fitted step moves none of them, so a
#: cache made without it is still found.
PINNED_RUN_IDS = {
    "chronos2": "predict-07162c669f74fa29",
    "mantis_v2": "predict-7fc560a13a3b9f16",
    "moment_small": "predict-9a9afba0af335962",
}


@pytest.mark.parametrize("key", sorted(PINNED_RUN_IDS))
def test_an_embedder_with_no_fitted_step_keeps_its_run_id(tmp_path, key):
    from riseup.experiments import compose

    plan_ = _plan(tmp_path, embedder=key, params=dict(compose.EMBEDDING_FIXED[key]))
    assert plan_.spec.normalisation == {"transforms": TRANSFORMS, "standardisation": "none"}
    assert plan_.run_id == PINNED_RUN_IDS[key]


def _record_build(root, build_id: str, *, complete: bool) -> None:
    from riseup.preprocessing.io import canonical

    path = canonical.build_record_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"build_id": build_id, "complete": complete}), encoding="utf-8", newline="\n")


#: An embedding run planned on a finished build of a fixed id, pinned: as it was before a build that never recorded
#: itself as finished had a field of its own.
FINISHED_BUILD_RUN_ID = "predict-57fa64c99f39d5a0"


def test_an_embedding_run_on_a_finished_build_keeps_its_id(tmp_path):
    root = tmp_path / "root"
    _declare(root)
    _record_build(root, "0123456789abcdef0123456789abcdef", complete=True)
    finished = _plan(root)
    assert finished.run_id == FINISHED_BUILD_RUN_ID and "unfinished_build_id" not in finished.spec.payload()


def test_an_embedding_run_on_an_unfinished_build_names_it(tmp_path):
    """One on a build that never recorded itself as finished names that build under its own field, so two such
    builds are two runs, never one cache hit."""
    root = tmp_path / "root"
    _declare(root)
    ids = set()
    for build_id in ("a" * 32, "b" * 32):
        _record_build(root, build_id, complete=False)
        planned = _plan(root)
        assert planned.spec.canonical_build_id is None and planned.spec.unfinished_build_id == build_id
        ids.add(planned.run_id)
    assert len(ids) == 2 and FINISHED_BUILD_RUN_ID not in ids


# --- a fitted input step (foundation/standardise.py) -----------------------------------------------------------


def _fitted_plan(root, fit_ids=("sub-0",), **overrides):
    return _plan(root, embedder=_fake.FITTED_KEY, fit_ids=list(fit_ids), **overrides)


def test_a_fitted_embedder_needs_its_fit_people_and_an_unfitted_one_refuses_them(tmp_path, monkeypatch):
    _fake.register_fitted(monkeypatch)
    with pytest.raises(base.EmbedderError, match="give the people they are fitted on"):
        _plan(tmp_path, embedder=_fake.FITTED_KEY)
    with pytest.raises(base.EmbedderError, match="give it no fit_ids"):
        _plan(tmp_path, fit_ids=["sub-0"])
    with pytest.raises(base.EmbedderError, match="none of the 1 people .* has a window to embed"):
        _fitted_plan(tmp_path, fit_ids=["sub-9"])
    planned = _fitted_plan(tmp_path, fit_ids=["sub-1", "sub-0", "sub-0"])
    assert planned.fit_ids == ("sub-0", "sub-1") and planned.fitted
    assert planned.spec.normalisation["standardisation"] == {
        "method": "per_position_zscore", "weighting": "person", "fitted_on": runs.people_fingerprint(["sub-0", "sub-1"])}
    assert _fitted_plan(tmp_path, fit_ids=["sub-0"]).run_id != planned.run_id  # other people: another run
    assert len(planned.grid) == 10  # every window is embedded under the statistics, not only the fit people's


def test_a_fitted_run_fits_on_its_people_after_the_transform_stores_and_hands_over_the_statistics(
        tmp_path, monkeypatch):
    from riseup.models.foundation import standardise

    _fake.register_fitted(monkeypatch)
    planned = _fitted_plan(tmp_path, fit_ids=["sub-1"])
    assembler = Assembler()
    manifest = cache.compute(planned, batch_size=3, assemble=assembler, progress=False)
    assert manifest["status"] == "complete" and manifest["n_embedded"] == 10
    stored = runs.read_standardisation(tmp_path, planned.run_id)
    statistics = standardise.from_frame(stored, CHANNELS, 7 * 24)
    # Expected: sub-1's five windows only (each its own day-of-week slots), after log1p on steps.
    windows = planned.grid.loc[planned.grid["participant_id"] == "sub-1"]
    values, _ = Assembler()(windows, tmp_path, channels=CHANNELS, epoch_length_s=3600, filesystem=None)
    series = values.astype(np.float64).transpose(0, 3, 1, 2).reshape(len(windows), 2, 7 * 24)
    series[:, 0] = np.log1p(series[:, 0])
    np.testing.assert_allclose(statistics.mean, series.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(statistics.sd, series.std(axis=0), rtol=1e-5)
    assert stored["n_people"].eq(1).all()
    assert [s.digest() for s in _fake.SEEN] == [statistics.digest()] == [manifest["standardisation"]["digest"]]
    assert manifest["standardisation"] == {"method": "per_position_zscore", "weighting": "person", "n_people": 1,
                                           "digest": statistics.digest()}


def test_a_run_whose_clear_was_killed_fits_its_statistics_again(tmp_path, monkeypatch):
    """A clear killed midway leaves files and no manifest: a later run never reads that run's statistics back."""
    _fake.register_fitted(monkeypatch)
    planned = _fitted_plan(tmp_path, fit_ids=["sub-1"])
    digest = cache.compute(planned, batch_size=3, assemble=Assembler(), progress=False)["standardisation"]["digest"]
    directory = runs.run_dir(tmp_path, planned.run_id)
    stale = runs.read_standardisation(tmp_path, planned.run_id)
    runs.write_standardisation(tmp_path, planned.run_id, stale.assign(mean=stale["mean"] + 1))
    (directory / runs.MANIFEST_NAME).unlink()  # what clear_run_dir removes first
    manifest = cache.compute(planned, batch_size=3, assemble=Assembler(), progress=False)
    assert manifest["status"] == "complete" and manifest["standardisation"]["digest"] == digest


def test_a_resumed_fitted_run_reads_its_statistics_back(tmp_path, monkeypatch):
    _fake.register_fitted(monkeypatch)
    planned = _fitted_plan(tmp_path, fit_ids=["sub-0", "sub-1"], part_units=4)
    # The statistics pass reads sub-0's and sub-1's 10 windows in 3 calls; the crash is on the first embedding part.
    with pytest.raises(RuntimeError, match="simulated crash"):
        cache.compute(planned, batch_size=2, assemble=Assembler(fail_on=4), progress=False)
    first = runs.read_standardisation(tmp_path, planned.run_id)
    assert first is not None and not runs.list_embedding_parts(tmp_path, planned.run_id)
    resumed = Assembler()
    manifest = cache.compute(planned, batch_size=2, assemble=resumed, progress=False)
    assert manifest["status"] == "complete" and resumed.calls == planned.n_parts  # no second statistics pass
    pd.testing.assert_frame_equal(runs.read_standardisation(tmp_path, planned.run_id), first)
    assert len({s.digest() for s in _fake.SEEN}) == 1


def test_a_channel_the_embedder_does_not_read_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(_fake.FakeEmbedder, "READS", ("steps",))
    with pytest.raises(base.EmbedderError, match=r"fake_embedder reads only \['steps'\]; not \['hr_avg'\]"):
        _plan(tmp_path)
    assert _plan(tmp_path, channels=["steps"], transforms={"steps": "log1p"}).channels == ("steps",)
