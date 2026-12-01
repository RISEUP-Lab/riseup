"""``riseup.dashboard.cache``: what a refresh drops, the one raw recording kept, and the figure images kept.

- **Every cached function taking a root is dropped by** ``forget_root``, found by introspection over every module of
  the dashboard, so a cache added later cannot be forgotten; the figure images are dropped with them.
- **The comparisons kept of a clustering** are read through their reader once, and again after a refresh.
- **The whole raw recording is one shared object**, read once, never a copy per rerun, and dropped with the root.
- **A figure's kept image is the figure encoded afresh**, byte for byte, as ``st.pyplot`` encodes it; and any
  change to what the picture is drawn from draws it again.
- **The live check of an experiment** (``check_experiment``) says what the loaders say, and runs once per pair of
  specs.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pathlib
import pkgutil
import sys

import pandas as pd
import pytest
from streamlit.runtime.caching.cache_utils import CachedFunc

import riseup.dashboard
from riseup.dashboard import cache
from riseup.preprocessing import rawsignal
from riseup.viz.render import mpl
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import raw as raw_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import split_example
from riseup.viz.views import split_use
from riseup.viz.views import windowing_example

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

#: The modules that are not imported to look for caches: the Streamlit script, which draws the app when imported,
#: and ``python -m riseup.dashboard``'s entry point.
_NOT_IMPORTED = {"riseup.dashboard.app", "riseup.dashboard.__main__"}

#: The figure images, which take no root and are dropped by ``forget_root`` all the same.
_IMAGES = ("_actigram_png", "windowing_sketch_png", "split_sketch_png")


def _cached_functions() -> dict[str, CachedFunc]:
    """Every ``st.cache_data`` and ``st.cache_resource`` function defined in a module of ``riseup.dashboard``."""
    found = {}
    for info in pkgutil.walk_packages(riseup.dashboard.__path__, "riseup.dashboard."):
        if info.name in _NOT_IMPORTED:
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if isinstance(value, CachedFunc) and value.__wrapped__.__module__ == module.__name__:
                found[f"{module.__name__}.{name}"] = value
    return found


def test_every_cached_function_taking_a_root_is_dropped_when_the_root_is_forgotten(monkeypatch):
    """A cache keyed on a root and left out of ``forget_root`` would show the dataset as it was after a run or a
    refresh changed it: seven were, before this test (``column_words``, ``summarise_sessions``,
    ``longest_stretches``, ``session_values``, ``label_rows``, ``participant_column_kinds``, ``results_count``)."""
    cached = _cached_functions()
    taking_a_root = {name for name, f in cached.items() if "root" in inspect.signature(f).parameters}
    assert len(taking_a_root) > 50  # the search found the caches, not nothing
    images = {f"riseup.dashboard.cache.{name}" for name in _IMAGES}
    assert images <= set(cached)

    cleared = set()
    for name, f in cached.items():
        monkeypatch.setattr(f, "clear", lambda *_a, _name=name, **_k: cleared.add(_name))
    cache.forget_root("any-root")
    assert sorted((taking_a_root | images) - cleared) == []


def test_the_comparisons_kept_are_read_once_through_the_reader_and_again_after_a_refresh(monkeypatch):
    """``cluster_comparisons`` wraps the comparisons' reader, ``experiments.readers.cluster_comparisons``, and holds
    what it returned until the root is forgotten (a comparison just written, or a label file rewritten, is then
    read)."""
    from riseup.experiments import readers

    calls = []

    def read(root, analysis_id, *, filesystem=None):
        calls.append((root, analysis_id, filesystem))
        return [{"comparison_id": "cc-0123456789abcdef", "stale": False, "label_file": "current"}]

    monkeypatch.setattr(readers, "cluster_comparisons", read, raising=False)
    cache.cluster_comparisons.clear()
    first = cache.cluster_comparisons("root", "ex-00000000000000aa")
    assert cache.cluster_comparisons("root", "ex-00000000000000aa") == first
    assert calls == [("root", "ex-00000000000000aa", None)]
    cache.forget_root("root")
    cache.cluster_comparisons("root", "ex-00000000000000aa")
    assert len(calls) == 2
    cache.cluster_comparisons.clear()


# --- the one raw recording ---------------------------------------------------------------------------------------


def _frames(n: int = 600) -> raw_view.RawFrames:
    time = pd.date_range("2026-03-02 12:00", periods=n, freq="1s")
    frame = pd.DataFrame({"time": time, "x": [float(i) for i in range(n)], "y": 0.0, "z": 1.0})
    return raw_view.RawFrames("P1", "ses-01", "axivity", {rawsignal.MODALITY_ACCELEROMETER: frame},
                              {rawsignal.MODALITY_ACCELEROMETER: 1.0}, {rawsignal.MODALITY_ACCELEROMETER: []},
                              "recorded", "AX3")


def test_the_whole_raw_recording_is_read_once_and_shared_not_copied_per_rerun(monkeypatch):
    """``st.cache_data`` handed back a fresh unpickled copy of the whole recording on every rerun; a resource is the
    one object, and forgetting the root reads it again."""
    reads = []
    monkeypatch.setattr(raw_view, "read_session", lambda *a: reads.append(a) or _frames())
    cache.raw_session_frames.clear()
    args = ("root", "axivity", "P1", "ses-01")
    first = cache.raw_session_frames(*args)
    assert cache.raw_session_frames(*args) is first
    assert len(reads) == 1
    cache.forget_root("root")
    assert cache.raw_session_frames(*args) is not first
    assert len(reads) == 2
    cache.raw_session_frames.clear()


# --- the figure images -------------------------------------------------------------------------------------------


def test_the_images_are_encoded_as_st_pyplot_encodes_a_figure():
    """The kept bytes stand in for ``st.pyplot``'s own, so its encoding options are the same ones."""
    from streamlit.elements import pyplot

    assert cache.PYPLOT_SAVEFIG == pyplot._DEFAULT_SAVEFIG_OPTIONS


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    root = fx.write_recording_root(tmp_path_factory.mktemp("rec") / "rec")
    return root, recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


@pytest.fixture
def drawn(monkeypatch):
    """The figure functions, counting how often each draws."""
    counts = {"actigram": 0, "windowing": 0, "split": 0}
    for key, name in (("actigram", "actigram_figure"), ("windowing", "windowing_example_figure"),
                      ("split", "split_example_figure")):
        original = getattr(mpl, name)

        def counted(*args, _original=original, _key=key, **kwargs):
            counts[_key] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(mpl, name, counted)
    for name in _IMAGES:
        getattr(cache, name).clear()
    yield counts
    for name in _IMAGES:
        getattr(cache, name).clear()


def test_a_kept_actigram_image_is_the_figure_encoded_afresh_byte_for_byte(recording, drawn):
    _, rec = recording
    gram = actigram_view.actigram(rec, "hr_avg")
    kept = cache.actigram_png(gram, title=fx.RECORDING_ID)
    assert kept == cache.figure_png(mpl.actigram_figure(gram, title=fx.RECORDING_ID))
    assert kept.startswith(b"\x89PNG")
    # Read again from scratch, as a rerun reads it, the same picture is the kept one.
    root, _ = recording
    again = actigram_view.actigram(recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600),
                                   "hr_avg")
    drawn["actigram"] = 0
    assert cache.actigram_png(again, title=fx.RECORDING_ID) == kept
    assert drawn["actigram"] == 0


def test_any_change_to_what_the_actigram_shows_draws_it_again(recording, drawn):
    """Each control on the tab changes the view model or the title, and each is a new picture."""
    _, rec = recording
    base = cache.actigram_png(actigram_view.actigram(rec, "hr_avg"), title=fx.RECORDING_ID)
    session = recording_view.only_session(rec, "ses-02")
    changed = {
        "channel": (actigram_view.actigram(rec, "temp_avg"), fx.RECORDING_ID),
        "scale": (actigram_view.actigram(rec, "hr_avg", scale=actigram_view.SCALE_FIXED_KIND), fx.RECORDING_ID),
        "log": (actigram_view.actigram(rec, "hr_avg", log=True), fx.RECORDING_ID),
        "dates": (actigram_view.actigram(recording_view.only_dates(rec, rec.first_date, 14), "hr_avg"),
                  fx.RECORDING_ID),
        "session": (actigram_view.actigram(session, "hr_avg"), fx.RECORDING_ID),
        "title": (actigram_view.actigram(rec, "hr_avg"), f"{fx.RECORDING_ID} · ses-02"),
    }
    assert drawn["actigram"] == 1
    images = {}
    for what, (gram, title) in changed.items():
        before = drawn["actigram"]
        images[what] = cache.actigram_png(gram, title=title)
        assert drawn["actigram"] == before + 1, f"a change of {what} was served the kept image"
        assert images[what] != base, what
    assert len(set(images.values())) == len(images)


def test_a_kept_windowing_sketch_is_the_figure_encoded_afresh_and_each_setting_draws_it_again(drawn):
    settings = dict(windowing_example.EXAMPLE_SETTINGS)
    kept = cache.windowing_sketch_png(**settings)
    fresh = cache.figure_png(mpl.windowing_example_figure(windowing_example.windowing_example(**settings)))
    assert kept == fresh
    drawn["windowing"] = 0
    assert cache.windowing_sketch_png(**settings) == kept and drawn["windowing"] == 0
    for n, name in enumerate(("length", "step_size", "max_gap_days"), start=1):
        other = {**settings, name: settings[name] + 1}
        # Drawn again, whether or not the example's few gaps let this value move a window.
        assert cache.windowing_sketch_png(**other) == cache.figure_png(
            mpl.windowing_example_figure(windowing_example.windowing_example(**other))), name
        assert drawn["windowing"] == 2 * n, f"a change of {name} was served the kept image"
    assert cache.windowing_sketch_png(**{**settings, "length": settings["length"] + 1}) != kept


def test_a_kept_split_sketch_is_the_figure_encoded_afresh_and_other_designs_draw_it_again(drawn):
    designs = (split_use.HOLD_OUT, split_use.NESTED)
    kept = cache.split_sketch_png(designs)
    assert kept == cache.figure_png(mpl.split_example_figure(split_example.split_example(designs)))
    drawn["split"] = 0
    assert cache.split_sketch_png(designs) == kept and drawn["split"] == 0
    assert cache.split_sketch_png((split_use.HOLD_OUT,)) != kept
    assert drawn["split"] == 1


def test_forgetting_a_root_draws_the_figures_again(recording, drawn):
    _, rec = recording
    gram = actigram_view.actigram(rec, "hr_avg")
    cache.actigram_png(gram, title=fx.RECORDING_ID)
    cache.windowing_sketch_png(**windowing_example.EXAMPLE_SETTINGS)
    cache.split_sketch_png((split_use.HOLD_OUT,))
    cache.forget_root("any-root")
    cache.actigram_png(gram, title=fx.RECORDING_ID)
    cache.windowing_sketch_png(**windowing_example.EXAMPLE_SETTINGS)
    cache.split_sketch_png((split_use.HOLD_OUT,))
    assert drawn == {"actigram": 2, "windowing": 2, "split": 2}


# --- the live check of an experiment ------------------------------------------------------------------------------


def _specs(protocol: str = "single_split") -> tuple[str, str]:
    """A task and an experiment as Models composes them, each as the sorted JSON the live check is keyed by."""
    from riseup.experiments import compose

    task = compose.task_dict(labelling="z", labelling_mode="session", level="session",
                             unit={"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0},
                             split="mine_v1", target_kind="classes", classes={"a": ["a"], "b": ["b"]},
                             positive_class="b")
    rungs = {"floor": compose.rung_body("dummy_prior"),
             "logreg": compose.rung_body("logreg", sources=["features:E60_L1_S1_enmo[descriptive]"])}
    experiment = compose.experiment_dict(target_kind="classes", protocol=protocol, inner=None, seed=0,
                                         metric="auroc", rungs=rungs, task=task)
    return json.dumps(task, sort_keys=True), json.dumps(experiment, sort_keys=True)


def test_the_live_check_passes_an_experiment_the_loaders_accept_and_words_a_refusal_as_they_do():
    from riseup.experiments import specs

    assert cache.check_experiment(*_specs()) is None
    task_json, experiment_json = _specs(protocol="holdout")
    said = cache.check_experiment(task_json, experiment_json)
    with pytest.raises(specs.SpecsRefused) as refused:
        specs.check_specs(json.loads(task_json), json.loads(experiment_json))
    assert said == str(refused.value) and "retired" in said


def test_the_live_check_runs_once_per_pair_of_specs(monkeypatch):
    from riseup.experiments import specs

    calls = []
    monkeypatch.setattr(specs, "check_specs", lambda task, experiment: calls.append(task))
    cache.check_experiment.clear()
    pair = _specs()
    assert cache.check_experiment(*pair) is None and cache.check_experiment(*pair) is None
    assert len(calls) == 1
    cache.check_experiment.clear()
