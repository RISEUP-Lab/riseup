"""Models ② and ⑤ with foundation models for time series (batch 3), through ``AppTest``.

On the minute stranger root (``_journey.labelled_root``: one-day windows of 1,440 values per measure) and the hourly
kept-models root (``tests.models._kept_root``: weeks of 168 values per measure, steps and pulse rate):

- the fourth kind is offered; on a minute day Chronos-2, Chronos-3 and MantisV2 are offered and the three MOMENT
  models listed with what would unlock them, the three PAT models too (no movement measure on this root); on an hourly
  week every model but PAT is offered, and PAT is listed with how to get windows of minutes; on a minute day with
  movement, PAT is offered under Hold-out and under nested cross-validation choosing on the next fold, and listed
  under cross-validation over the remaining folds with the answer that unlocks it (the loader's rule); under nested
  cross-validation it waits for ① like every kind, and one added on the next fold has a warning beside it once ①
  turns to cross-validation over the remaining folds;
- a model's card opens from its option, its sentences follow its facts and the study's windows, and adding it writes
  its embedding set and the rung reading it, both named by its catalogue key, into the saved experiment;
- after Plan, ⑤ says what each model must read with a button running ``riseup.run.embed`` for its set alone (with
  ``--download-weights`` where its weights are not on this machine), and Launch waits; once read (a run computed here
  by a stand-in for the network, no weights), a fresh plan lets Launch go;
- on a governed root the page shows the reading's command beside the experiment's and no button.

Nothing here downloads or computes with a real network.
"""

from __future__ import annotations

import datetime as dt
import json
import types

import numpy as np
import pytest
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.experiments import compose
from riseup.viz.views import foundation as foundation_view
from riseup.dashboard.tabs import models_launch
from riseup.viz.views import models_view
from tests.dashboard import _journey as j
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

#: Each target kind's readout learner, as the page hands them to the card (``compose.READOUT_FIXED``).
READOUTS = {kind: fixed[0] for kind, fixed in compose.READOUT_FIXED.items()}


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    st.cache_data.clear()


@pytest.fixture
def weights_here(monkeypatch):
    """Every model's weights taken as on this machine, or none: ``weights_here["all"] = False`` flips them."""
    state = {"all": True}
    monkeypatch.setattr(cache, "foundation_weights_here",
                        lambda: {key: state["all"] for key in cache.foundation_models()})
    return state


def _designed(root):
    """Study design on the stranger root (one-day minute windows, Hold-out), Models with a metric and no cut-off."""
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.models_step(app, root, 2)  # where a model is added
    return j.ok(app)


def _with_movement(root):
    """The stranger root given a movement measure: ``enmo`` recorded wherever pulse rate is (its epoch table rewritten
    with the same schema), so a model reading movement at one value a minute can be offered on it."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    (path,) = sorted((root / "wearables" / "epochs").glob("*.parquet"))
    table = pq.read_table(path)
    hr = table.column("hr_avg")
    enmo = pc.if_else(pc.is_null(hr), pa.scalar(None, pa.float64()), pc.divide(pc.cast(hr, pa.float64()), 1000.0))
    index = table.schema.get_field_index("enmo")
    table = table.set_column(index, table.schema.field("enmo"), enmo.cast(table.schema.field("enmo").type))
    pq.write_table(table, path)
    return root


def _minute_designed(root, design: str, inner: str | None):
    """Study design on the stranger root with movement, one-day minute windows, under ``design``; Models ① answered
    with ``inner`` under nested cross-validation; a metric and no cut-off."""
    app = j.design_classification(j.run(root, "Study design"), root, design=design)
    j.go(app, "Models")
    if inner is not None:
        j.by_key(app.radio, j.models_key("classification.inner", root)).set_value(inner).run()
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.models_step(app, root, 2)  # where a model is added
    return j.ok(app)


def _hourly_designed(root):
    """Study design on the kept-models root: unwell against well, weeks of hours, results per person, Hold-out."""
    k = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.run(root, "Study design")
    j.by_key(app.radio, k("analysis")).set_value("classification").run()
    j.design_step(app, root, 2)
    j.by_key(app.selectbox, k("labelling")).select(kr.LABELLING).run()
    j.pick_groups(app, root, kr.LABELLING, ["unwell", "well"], positive="unwell")
    j.set_windows_by_hand(app, root, epoch_length_s=3600, length=7, step_size=7, max_gap_days=1)
    j.set_level(app, root, "participant")
    j.use_dataset(app, root, "hold_out", split=kr.SPLIT, recruitment="all")
    j.go(app, "Models")
    j.models_step(app, root, 3)
    j.by_key(app.selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    j.models_step(app, root, 2)  # where a model is added
    return j.ok(app)


def _foundation(app, root):
    j.by_key(app.radio, j.models_key("add.kind", root)).set_value(foundation_view.KIND).run()
    return j.ok(app)


def _add(app, root, key: str, channels: list[str]):
    j.by_key(app.selectbox, j.models_key("add.model.foundation", root)).select(key).run()
    j.by_key(j.ok(app).multiselect, j.models_key(f"add.channels.foundation.{key}", root)).set_value(channels).run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.foundation.go.{root}").click().run()
    return j.ok(app)


def _save(app, root, name: str):
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input(name).run()
    j.save(app, root)
    return j.ok(app)


def _plan(app, root):
    assert j.plan_of(app, root) is not None
    return j.ok(app)


def _captions(app) -> list[str]:
    return [c.value for c in app.caption]


def test_on_a_minute_day_chronos_and_mantis_are_offered_and_moment_and_pat_listed_with_their_unlock(tmp_path,
                                                                                                    weights_here):
    root = j.labelled_root(tmp_path)
    app = _foundation(_designed(root), root)
    kind = j.by_key(app.radio, j.models_key("add.kind", root))
    assert list(kind.options)[-1] == "Foundation models for time series"
    assert kind.proto.captions[-1] == foundation_view.KIND_CAPTION
    models = cache.foundation_models()
    picker = j.by_key(app.selectbox, j.models_key("add.model.foundation", root))
    assert list(picker.options) == [foundation_view.option(models[key])
                                    for key in ("chronos2", "chronos3_small", "chronos3_tiny", "mantis_v2",
                                                "timesfm_2p5")]
    for key in ("moment_small", "moment_base", "moment_large"):
        assert any(c.startswith(f"**{foundation_view.option(models[key])}**: Not offered for these windows: it reads "
                                "at most 512 values per measure and these have 1,440.") for c in _captions(app)), key
    for key in ("pat_small", "pat_medium", "pat_large"):  # minutes, but no movement measure on this root
        assert f"**{foundation_view.option(models[key])}**: Not offered on this dataset: it reads only movement (enmo), " \
               "steps, and this dataset holds none of them at this resolution. It is offered on a dataset that " \
               "does." in _captions(app), key
    picker.select("mantis_v2").run()
    app = j.ok(app)
    mantis = models["mantis_v2"]
    said = _captions(app)
    assert foundation_view.gives_words(mantis, learner="logreg") in said
    assert foundation_view.resample_words(mantis, slots=1440) in said and "about one value in 3" in " ".join(said)
    assert foundation_view.gap_words(mantis) in said and foundation_view.as_recorded_words(mantis) in said
    assert any(c.startswith("The readout's regularisation strength is chosen from six values") for c in said)
    (card,) = [e for e in app.expander if e.label == foundation_view.card_heading(mantis)]
    assert foundation_view.card_markdown(mantis, slots=1440, readouts=READOUTS) in [m.value for m in card.markdown]
    measures = j.by_key(app.multiselect, j.models_key("add.channels.foundation.mantis_v2", root))
    assert measures.value == [] and foundation_view.measure_option("hr_avg") in measures.options  # none preselected
    assert j.by_key(app.button, f"riseup.models.add.do.foundation.go.{root}").disabled
    app = _add(app, root, "mantis_v2", ["hr_avg"])
    line = foundation_view.readout_line(mantis, readout="logreg", channels=["hr_avg"])
    assert line in [m.value for m in app.markdown]
    # Removed and added again with another measure: the set is replaced, never left behind.
    j.by_key(app.button, f"riseup.models.do.remove.mantis_v2.{root}").click().run()
    assert line not in [m.value for m in j.ok(app).markdown]
    # A model added, the form is back at its first question: the kind is chosen again.
    app = _add(_foundation(j.ok(app), root), root, "mantis_v2", ["hr_avg", "temp_avg"])
    j.by_key(app.button, f"riseup.models.do.remove.mantis_v2.{root}").click().run()
    app = _add(_foundation(j.ok(app), root), root, "mantis_v2", ["hr_avg"])
    app = _save(app, root, "fm_minute")
    saved = json.loads((root / "specs" / "experiments" / "fm_minute.json").read_text(encoding="utf-8"))
    assert saved["embedding_sets"] == {"mantis_v2": compose.embedding_set("mantis_v2", channels=["hr_avg"])}
    assert saved["rungs"]["mantis_v2"] == compose.readout_body("classes", "mantis_v2")


def test_on_an_hourly_week_every_model_but_pat_is_offered(tmp_path, weights_here):
    root = kr.write_root(tmp_path / "root")
    app = _foundation(_hourly_designed(root), root)
    picker = j.by_key(app.selectbox, j.models_key("add.model.foundation", root))
    models = cache.foundation_models()
    pats = [key for key in models if models[key].epochs_per_day == 1440]
    assert sorted(pats) == ["pat_large", "pat_medium", "pat_small"]
    assert list(picker.options) == [foundation_view.option(models[k]) for k in models if k not in pats]
    refused = [c for c in _captions(app) if "Not offered" in c]
    assert refused == [f"**{foundation_view.option(models[k])}**: Not offered for these windows: it reads one value a "
                       "minute, the resolution it was trained on, and these windows have one value an hour. Build the "
                       "tables at one value a minute on **Preprocess**, from recordings that have it, and choose that "
                       "resolution in step ③ of the Study design tab." for k in pats]
    picker.select("chronos2").run()
    app = j.ok(app)
    assert foundation_view.resample_words(cache.foundation_models()["chronos2"], slots=168) is None
    measures = j.by_key(app.multiselect, j.models_key("add.channels.foundation.chronos2", root))
    assert {foundation_view.measure_option("steps"), foundation_view.measure_option("hr_avg")} <= set(measures.options)


@pytest.mark.parametrize("design, inner, offered", [("hold_out", None, True),
                                                     ("nested_cross_validation", "holdout", True),
                                                     ("nested_cross_validation", "cv", False)])
def test_a_model_fitted_on_people_is_offered_by_the_design_the_loader_accepts(tmp_path, weights_here, design, inner,
                                                                             offered):
    """On a minute day with movement: PAT under Hold-out and on the next fold is in the picker, its measures ENMO
    alone; under cross-validation over the remaining folds it is listed as not offered, with its reason and the
    answer in ① that unlocks it, from the loader's one rule (``models.experiment.fitted_input_refusal``)."""
    from tests.viz.test_foundation_view import PAT_UNDER_INNER_CV

    root = _with_movement(j.labelled_root(tmp_path))
    app = _foundation(_minute_designed(root, design, inner), root)
    models = cache.foundation_models()
    pats = ["pat_large", "pat_medium", "pat_small"]
    picker = j.by_key(app.selectbox, j.models_key("add.model.foundation", root))
    listed = [c for c in _captions(app) if c.startswith("**PAT-")]
    if offered:
        assert {foundation_view.option(models[k]) for k in pats} <= set(picker.options)
        assert listed == []
        picker.select("pat_small").run()
        measures = j.by_key(j.ok(app).multiselect, j.models_key("add.channels.foundation.pat_small", root))
        assert list(measures.options) == [foundation_view.measure_option("enmo")]
        return
    assert not {foundation_view.option(models[k]) for k in pats} & set(picker.options)
    assert {foundation_view.option(models[k]) for k in ("chronos2", "mantis_v2")} <= set(picker.options)
    assert listed == [f"**{foundation_view.option(models[k])}**: "
                      + PAT_UNDER_INNER_CV.replace("PAT-S", models[k].name) for k in pats]


def test_a_model_fitted_on_people_waits_for_one_and_is_warned_when_one_turns_against_it(tmp_path, weights_here):
    """Under nested cross-validation with ① unanswered, ② cannot be opened, so no model is added before it. PAT added
    on the next fold, then ① turned to cross-validation over the remaining
    folds: a warning beside it in the list says why it cannot run and how to unlock it, or to remove it
    (``viz.views.foundation.design_refusal_words``, the not-offered line's wording); back on the next fold, it goes."""
    from riseup.dashboard import steps as steps_ui
    from riseup.models import experiment

    root = _with_movement(j.labelled_root(tmp_path))
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    assert j.by_key(app.button, steps_ui.button_key("riseup.models", str(root), 2)).disabled
    inner = j.by_key(app.radio, j.models_key("classification.inner", root))
    inner.set_value("holdout").run()
    app = j.ok(app)
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    app = _add(_foundation(j.models_step(app, root, 2), root), root, "pat_small", ["enmo"])
    pat = cache.foundation_models()["pat_small"]
    assert foundation_view.readout_line(pat, readout="logreg", channels=["enmo"]) in [m.value for m in app.markdown]
    assert not [w for w in app.warning if w.value.startswith("PAT-S cannot run")]
    j.by_key(j.models_step(app, root, 1).radio, j.models_key("classification.inner", root)).set_value("cv").run()
    app = j.models_step(app, root, 2)
    warned = foundation_view.design_refusal_words(pat, experiment.FITTED_INPUT_INNER_CV, in_experiment=True)
    assert warned in [w.value for w in app.warning]
    assert warned.endswith(", or remove it.")
    j.by_key(j.models_step(app, root, 1).radio, j.models_key("classification.inner", root)).set_value("holdout").run()
    assert warned not in [w.value for w in j.models_step(app, root, 2).warning]


def test_the_reading_step_comes_before_launch_and_launch_waits_for_a_fresh_plan(tmp_path, weights_here, monkeypatch):
    """⑤'s checklist: what Chronos-2 must read, a button running the reader for its set alone (the experiment
    saved first); Launch waits. Once the windows are read (computed here by a stand-in for the network), the plan
    made again lets Launch go."""
    from riseup.models import experiment as ex
    from riseup.models.foundation import cache as embeddings
    from riseup.models.foundation import chronos2

    root = j.labelled_root(tmp_path)
    app = _add(_foundation(_designed(root), root), root, "chronos2", ["hr_avg"])
    app = _plan(_save(app, root, "fm_read"), root)
    chronos = cache.foundation_models()["chronos2"]
    texts = j.texts(app)
    assert foundation_view.READING_HEADING in texts and "Chronos-2 must first read " in texts
    assert "**Launch** waits for: every foundation model to have read the windows." in _captions(app)
    assert foundation_view.READING_NOT_LAUNCH_WORDS in j.texts(app)  # reading is not the launch
    assert j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled
    launched = []
    monkeypatch.setattr(jobs, "launch", lambda runner, argv, **_: launched.append((runner, list(argv))))
    button = j.by_key(app.button, f"riseup.models.do.read.chronos2.{root}")
    assert button.label == foundation_view.read_label(chronos)
    button.click().run()
    spec = root / "specs" / "experiments" / "fm_read.json"
    assert launched[-1] == ("embed", ["--data-root", str(root), "--experiment", str(spec), "--sets", "chronos2"])
    weights_here["all"] = False
    app = j.ok(app.run())
    download = j.by_key(app.button, f"riseup.models.do.read.chronos2.{root}")
    assert download.label == foundation_view.download_label(chronos)
    download.click().run()
    assert launched[-1][1][-1] == "--download-weights"
    # The windows read, as riseup.run.embed would: the network's place taken by a stand-in giving zeros.
    monkeypatch.setattr(chronos2.Chronos2Embedder, "load",
                        lambda self, **_: setattr(self, "_model", object()) or setattr(self, "_device", "cpu"))
    monkeypatch.setattr(chronos2.Chronos2Embedder, "_embed_batch",
                        lambda self, series, observed: np.zeros((series.shape[0], self.d), dtype=np.float32))
    planned = ex.embedding_plans(root, ex.load_experiment(spec))["chronos2"][None]
    manifest = embeddings.compute(planned, batch_size=16, progress=False)
    weights_here["all"] = True
    # A reading this app started has ended: the plan is made again by itself, and Launch may go.
    monkeypatch.setattr(models_launch, "_ended_since_planned", lambda _root: True)
    app = j.ok(app.run())
    monkeypatch.setattr(models_launch, "_ended_since_planned", lambda _root: False)
    assert foundation_view.read_words(chronos, n_windows=manifest["n_windows"], n_runs=1) in j.checklist(
        app, models_view.CHECK_PASSED)
    assert not j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled
    assert not j.has_key(app.button, f"riseup.models.do.read.chronos2.{root}")


def test_five_says_how_long_reading_takes_on_the_device_it_would_use_and_no_time_where_unmeasured(
        tmp_path, weights_here, monkeypatch):
    """⑤'s reading line carries the time (``viz.views.embed_estimate``, said as Preprocess says a build's) for the
    measures the model reads and the device this computer would read on, and none on a device not measured (a CUDA
    GPU)."""
    from riseup.models import experiment as ex
    from riseup.viz.views import embed_estimate
    from riseup.viz.views import machine as machine_view

    rates = embed_estimate.ReadRates(fixed_s=30.0, per_window_s={168: 0.01, 1440: 0.1},
                                     per_channel_s={168: 0.04, 1440: 0.4})
    monkeypatch.setitem(embed_estimate.EMBED_RATES, "chronos2", embed_estimate.EmbedRates(
        devices={"cpu": rates}, channels=(1, 2, 3), measured="a test", checked="a test"))
    engine = {"type": "cpu"}
    monkeypatch.setattr(cache, "this_machine", lambda: machine_view.Machine(
        cores=8, memory_bytes=16 * 1024 ** 3, within_limit=False, engine=engine["type"]))
    root = j.labelled_root(tmp_path)
    app = _plan(_save(_add(_foundation(_designed(root), root), root, "chronos2", ["hr_avg"]), root, "fm_time"), root)
    planned = ex.embedding_plans(root, ex.load_experiment(root / "specs" / "experiments" / "fm_time.json"))["chronos2"][None]
    assert planned.embedder.series_length == 1440  # a day of minutes
    n_windows, chronos = len(planned.grid), cache.foundation_models()["chronos2"]
    once = {"n_windows": n_windows, "n_bytes": planned.estimated_bytes, "n_runs": 1, "n_runs_done": 0}
    plain = foundation_view.reading_needed_words(chronos, **once)
    timed = foundation_view.reading_needed_words(chronos, **once,
                                                 seconds=30.0 + (0.1 + 0.4 * 1) * n_windows)  # one measure: hr_avg
    as_two = foundation_view.reading_needed_words(chronos, **once, seconds=30.0 + (0.1 + 0.4 * 2) * n_windows)
    assert len(planned.channels) == 1 and timed != plain and timed != as_two
    assert timed in j.texts(app) and as_two not in j.texts(app)
    engine["type"] = "cuda"
    app = j.ok(app.run())
    assert plain in j.texts(app) and timed not in j.texts(app)


def test_a_governed_root_shows_the_readings_command_and_no_button(tmp_path, weights_here, monkeypatch):
    root = j.labelled_root(tmp_path)
    monkeypatch.setattr(guards, "is_governed_root", lambda _root: True)
    weights_here["all"] = False
    app = _foundation(_designed(root), root)
    j.by_key(app.selectbox, j.models_key("add.model.foundation", root)).select("chronos2").run()
    chronos = cache.foundation_models()["chronos2"]
    assert foundation_view.weights_words(chronos, governed=True) in [i.value for i in j.ok(app).info]
    app = _add(app, root, "chronos2", ["hr_avg"])
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input("fm_gov").run()
    app = j.ok(app)
    commands = [c.value for c in app.code if "riseup.run." in c.value]
    assert any("riseup.run.embed" in c and "fm_gov.json" in c for c in commands), commands
    assert any("riseup.run.experiment" in c for c in commands)
    assert foundation_view.governed_reading_words([chronos]) in [i.value for i in app.info]
    assert not [b for b in app.button if b.key and (".do.read." in b.key or b.key.endswith(f"do.plan.{root}"))]


# --- the fresh-state flow, on fabricated runs of the reader (as tests/dashboard/test_tab_links.py does) -------------


def _reader_record(root, *, started: dt.datetime, set_name: str = "chronos2") -> types.SimpleNamespace:
    """A run of ``riseup.run.embed`` as ``dashboard.jobs`` records it, for one set."""
    argv = ["--data-root", str(root), "--experiment", str(root / "specs" / "experiments" / "fm.json"),
            "--sets", set_name]
    return types.SimpleNamespace(run_id="r1", runner="embed", root=str(root), argv=tuple(argv), started=started,
                                 started_utc=started.isoformat(timespec="seconds"), pid=1, folder=root,
                                 command="python -m riseup.run.embed " + " ".join(argv), done_at_start=0,
                                 outcome_path=root / "no_outcome_yet.json")


def _reader_ran(monkeypatch, record, *, state: str, outcome: dict | None = None, tail=("",)):
    """The reader's record as the latest run of the dataset, in ``state``; no other run of the app."""
    monkeypatch.setattr(jobs, "latest_for", lambda _root, runner=None: record if runner == "embed" else None)
    monkeypatch.setattr(jobs, "runs_for", lambda _root, limit=None: [record] if state == jobs.RUNNING else [])
    monkeypatch.setattr(jobs, "state", lambda _r: state)
    monkeypatch.setattr(jobs, "outcome", lambda _r: outcome)
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30, **_: list(tail))


def _planned(tmp_path):
    """The stranger root, Chronos-2 added on pulse rate, saved as ``fm`` and planned: its set not read yet."""
    root = j.labelled_root(tmp_path)
    app = _add(_foundation(_designed(root), root), root, "chronos2", ["hr_avg"])
    return root, _plan(_save(app, root, "fm"), root)


def _read_with_a_stand_in(root, monkeypatch) -> dict:
    """Compute the saved experiment's set, as ``riseup.run.embed`` would, the network's place taken by zeros."""
    from riseup.models import experiment as ex
    from riseup.models.foundation import cache as embeddings
    from riseup.models.foundation import chronos2

    monkeypatch.setattr(chronos2.Chronos2Embedder, "load",
                        lambda self, **_: setattr(self, "_model", object()) or setattr(self, "_device", "cpu"))
    monkeypatch.setattr(chronos2.Chronos2Embedder, "_embed_batch",
                        lambda self, series, observed: np.zeros((series.shape[0], self.d), dtype=np.float32))
    spec = root / "specs" / "experiments" / "fm.json"
    return embeddings.compute(ex.embedding_plans(root, ex.load_experiment(spec))["chronos2"][None], batch_size=16,
                              progress=False)


def test_a_reading_ended_since_the_plan_lets_launch_go_with_no_plan_click(tmp_path, weights_here, monkeypatch):
    """The plan shown is made again once a reading this app started has ended after it: Launch reads a fresh
    state, with no click on Plan."""
    root, app = _planned(tmp_path)
    assert j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled
    manifest = _read_with_a_stand_in(root, monkeypatch)
    _reader_ran(monkeypatch, _reader_record(root, started=dt.datetime.now(dt.UTC)), state=jobs.FINISHED,
                outcome={"exit_code": 0, "sets": {"chronos2": {"status": "complete"}}})
    app = j.ok(app.run())
    chronos = cache.foundation_models()["chronos2"]
    assert foundation_view.read_words(chronos, n_windows=manifest["n_windows"], n_runs=1) in j.checklist(
        app, models_view.CHECK_PASSED)
    assert not j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled
    # Reading the windows is not running the experiment: the page says Launch is next.
    assert foundation_view.launch_now_words(["Chronos-2"]) in [i.value for i in app.info]


def test_a_reading_still_running_has_its_own_panel_and_a_stop(tmp_path, weights_here, monkeypatch):
    root = j.labelled_root(tmp_path)
    _reader_ran(monkeypatch, _reader_record(root, started=dt.datetime.now(dt.UTC)), state=jobs.RUNNING,
                tail=("embed chronos2: 1/3 parts",))
    app = j.ok(j.run(root, "Models"))
    assert foundation_view.READING_LIVE_HEADING in [h.value for h in app.subheader]
    assert foundation_view.READING_LIVE_WORDS in _captions(app)
    assert j.has_key(app.button, "riseup.models.do.stop")


def test_an_experiment_running_says_its_count_is_of_fits_not_time(tmp_path, weights_here, monkeypatch):
    from riseup.viz.views import machine as machine_view

    root = j.labelled_root(tmp_path)
    record = _reader_record(root, started=dt.datetime.now(dt.UTC))
    record.runner = "experiment"
    monkeypatch.setattr(jobs, "latest_for", lambda _root, runner=None: record if runner == "experiment" else None)
    monkeypatch.setattr(jobs, "runs_for", lambda _root, limit=None: [record])
    monkeypatch.setattr(jobs, "state", lambda _r: jobs.RUNNING)
    monkeypatch.setattr(jobs, "outcome", lambda _r: None)
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30, **_: ["rounds:  67%|######6   | 12/18 [00:05<00:02]"])
    machine = machine_view.Machine(cores=8, memory_bytes=None, within_limit=False, engine="cpu")
    monkeypatch.setattr(cache, "this_machine", lambda: machine)
    app = j.ok(j.run(root, "Models"))
    assert "An experiment is running" in [h.value for h in app.subheader]
    assert machine_view.progress_words(machine) in _captions(app)
    # The command and the runner's lines are there to open, folded in one closed box, not spread over the page.
    (box,) = [e for e in app.expander if e.label == machine_view.RUN_DETAILS_LABEL]
    assert not box.proto.expanded
    assert [c.value for c in box.code] == [record.command, "rounds:  67%|######6   | 12/18 [00:05<00:02]"]


def test_a_reading_that_failed_says_so_with_its_last_lines(tmp_path, weights_here, monkeypatch):
    root, app = _planned(tmp_path)
    _reader_ran(monkeypatch, _reader_record(root, started=dt.datetime.now(dt.UTC)), state=jobs.FINISHED,
                outcome={"exit_code": 1, "sets": {"chronos2": {"status": "failed"}}},
                tail=("FAILED: set chronos2: out of memory",))
    app = j.ok(app.run())
    assert foundation_view.reading_failed_words(["Chronos-2"]) in [e.value for e in app.error]
    assert "FAILED: set chronos2: out of memory" in [c.value for c in app.code]
    assert j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled  # still not read


def test_a_reading_that_ran_out_of_memory_says_so_plainly(tmp_path, weights_here, monkeypatch):
    from riseup.run import _entry

    root, app = _planned(tmp_path)
    _reader_ran(monkeypatch, _reader_record(root, started=dt.datetime.now(dt.UTC)), state=jobs.FINISHED,
                outcome={"exit_code": _entry.EXIT_OUT_OF_MEMORY, _entry.OUT_OF_MEMORY_KEY: True,
                         "sets": {"chronos2": {"status": "failed"}}},
                tail=("OUT OF MEMORY: set chronos2",))
    app = j.ok(app.run())
    errors = [e.value for e in app.error]
    assert foundation_view.reading_out_of_memory_words(["Chronos-2"]) in errors
    assert foundation_view.reading_failed_words(["Chronos-2"]) not in errors


def test_a_reading_that_left_no_outcome_names_memory_first(tmp_path, weights_here, monkeypatch):
    root, app = _planned(tmp_path)
    _reader_ran(monkeypatch, _reader_record(root, started=dt.datetime.now(dt.UTC)), state=jobs.FINISHED,
                outcome=None)
    app = j.ok(app.run())
    assert foundation_view.reading_no_outcome_words() in [w.value for w in app.warning]


def test_a_missing_library_is_said_at_five_with_no_button(tmp_path, weights_here, monkeypatch):
    root, app = _planned(tmp_path)
    monkeypatch.setattr(cache, "foundation_library_missing",
                        lambda: {key: True for key in cache.foundation_models()})
    app = j.ok(app.run())
    chronos = cache.foundation_models()["chronos2"]
    assert foundation_view.LIBRARY_WORDS.format(name=chronos.name) in _captions(app)
    assert not j.has_key(app.button, f"riseup.models.do.read.chronos2.{root}")
    assert j.by_key(app.button, f"riseup.models.do.launch.{root}").disabled


# --- a saved experiment holding a foundation model, opened again -------------------------------------------------


def test_a_saved_experiment_with_a_foundation_model_opens_again_and_saves_the_same_bytes(tmp_path, weights_here):
    """Study design ▸ Open a saved experiment (``study_design.open_saved``, through ``models.load``): the embedding set
    comes back with its rung, the list names it, and the page composes the very file that was saved: ⑤ says it is
    saved and asks no tick, since saving it again would write the same file."""
    root = j.labelled_root(tmp_path)
    app = _add(_foundation(_designed(root), root), root, "mantis_v2", ["hr_avg"])
    _save(app, root, "fm_again")
    path = root / "specs" / "experiments" / "fm_again.json"
    before = path.read_bytes()
    app = j.run(root, "Study design")
    j.by_key(j.ok(app).selectbox, j.design_key("open_name", root)).select("fm_again").run()
    j.by_key(j.ok(app).button, f"riseup.design.do.open.{root}").click().run()
    j.go(j.ok(app), "Models")
    mantis = cache.foundation_models()["mantis_v2"]
    line = foundation_view.readout_line(mantis, readout="logreg", channels=["hr_avg"], key="mantis_v2")
    assert line in [m.value for m in j.models_step(app, root, 2).markdown]  # opened on ⑤; the list is ②'s
    j.models_step(app, root, 5)
    assert j.by_key(app.text_input, j.models_key("name", root)).value == "fm_again"
    assert models_view.saved_words("fm_again") in [s.value for s in j.ok(app).success], j.texts(app)
    assert not [c for c in app.checkbox if c.label == models_view.REPLACE_LABEL]
    assert j.by_key(app.button, f"riseup.models.do.save.{root}").disabled  # nothing more to save
    assert path.read_bytes() == before
