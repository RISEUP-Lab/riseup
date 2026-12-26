"""Array rungs searchable, at toy size.

A search on an array rung runs through the
same service as a table rung's, with **early stopping by the target** (an array rung stops
on the experiment's ``selection.metric`` whenever ``selection`` is set) and **the
chosen epoch count carried to the refit**; an array search **hydrates once per
round** -- the round's arrays are built once and every trial (and the refit) reads them --
and frees each trial's network before the next. What it pins, on the invented root
(``_root``; the planted step deficit makes the signal findable):

- a ``random`` search of two trials on ``mlp`` under ``single_split`` runs to a search
  record (two visits, the target and the tracked metrics in each) and an experiment record;
- each trial's network is fitted with the select part as its tuning data and the target
  as its selection rule (rising, for AUROC), so its early stopping reads the target;
- the refit is fitted once, without tuning data, for exactly the epoch count the chosen
  trial stopped at (its best epoch);
- the round's arrays are assembled once (``models.data.arrays.assemble``), not once per
  trial; under ``nested_cv`` with ``inner: "holdout"`` once per outer round (the final
  round may add one).

Seen through two spies that change nothing: ``SupervisedArrayModel.fit`` (every network a
fit builds is fitted through it, ``models/supervised/base.py``) and
``models.data.arrays.assemble``. Conventions these tests assume: a trial's
selection rule reaches ``fit`` as a ``Selection`` or as a ``(callable, "max" | "min")``
pair (``base.as_selection`` reads both); "the chosen epoch count" is the chosen trial's
``best_epoch_``.
"""

from __future__ import annotations

import inspect

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from riseup import experiments  # noqa: E402
from riseup.models.data import arrays  # noqa: E402
from riseup.models.supervised import base  # noqa: E402
from tests.models.search import _root  # noqa: E402

SEARCH = {"method": "random", "seed": 0, "n_trials": 2,
          "parameters": {"lr": {"distribution": "log_uniform_values", "min": 0.001, "max": 0.03},
                         "hidden_dim": {"values": [8, 16]}}}
RUNG = {"model": "mlp", "params": _root.MLP, "channels": ["steps", "hr_avg"], "search": SEARCH}


class Spies:
    """Every network fit (with its tuning data, selection rule, epoch budget and best epoch), every assembly."""

    def __init__(self, monkeypatch):
        self.fits: list[dict] = []
        self.assembled = 0
        real_fit = base.SupervisedArrayModel.fit
        signature = inspect.signature(real_fit)
        real_assemble = arrays.assemble
        spies = self

        def fit(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            out = real_fit(self, *args, **kwargs)
            spies.fits.append({"tune": bound.arguments.get("tune") is not None,
                               "selection": bound.arguments.get("selection"),
                               "max_epochs": int(bound.arguments["max_epochs"]),
                               "best_epoch": int(self.best_epoch_)})
            return out

        def assemble(*args, **kwargs):
            spies.assembled += 1
            return real_assemble(*args, **kwargs)

        monkeypatch.setattr(base.SupervisedArrayModel, "fit", fit)
        monkeypatch.setattr(arrays, "assemble", assemble)


def test_an_array_rung_searched_under_single_split(tmp_path, monkeypatch):
    spies = Spies(monkeypatch)
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs={"network": RUNG})
    experiments.run(root, path, device="cpu", progress=False)

    (record,) = _root.search_records(root, "mlp")
    assert record["outer_round"] == 0 and record["stopped_by"] == "n_trials"
    assert [v["status"] for v in record["visits"]] == ["ok", "ok"]
    assert all({"auroc", "brier"} <= set(v["scalars"]) for v in record["visits"])
    assert _root.analysis_records(root)

    trials = [f for f in spies.fits if f["tune"]]
    refits = [f for f in spies.fits if not f["tune"]]
    assert len(trials) == 2, spies.fits
    for trial in trials:
        rule = base.as_selection(trial["selection"])
        assert rule is not None and rule.greater_is_better is True, "early stopping reads the target (AUROC)"
        assert 1 <= trial["best_epoch"] <= trial["max_epochs"] == _root.MLP["max_epochs"]
    chosen = record["chosen"]["trial"]
    assert len(refits) == 1, spies.fits
    assert refits[0]["max_epochs"] == max(1, trials[chosen]["best_epoch"]), (refits, trials, chosen)

    assert spies.assembled == 1, "one hydration for the round, whatever its trials"


def test_an_array_rung_searched_under_nested_cv_hydrates_once_per_outer_round(tmp_path, monkeypatch):
    spies = Spies(monkeypatch)
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "nested_cv", "holdout", rungs={"network": RUNG})
    experiments.run(root, path, device="cpu", progress=False)
    records = [r for r in _root.search_records(root, "mlp") if not isinstance(r["outer_round"], str)]
    assert sorted(r["outer_round"] for r in records) == [0, 1, 2]
    assert all(len(r["visits"]) == 2 for r in records)
    assert _root.N_PARTS <= spies.assembled <= _root.N_PARTS + 1, spies.assembled
    trial_fits = [f for f in spies.fits if f["tune"]]
    assert len(trial_fits) == 2 * _root.N_PARTS


@pytest.mark.parametrize("written, at_two", [({}, 0.1), ({"dropout": 0.0}, 0.0)], ids=["left-out", "written-zero"])
def test_a_search_drawing_an_lstms_layers_gives_each_trial_its_own_dropout_default(tmp_path, monkeypatch, written,
                                                                                    at_two):
    """An LSTM's dropout, left out, is 0 with one layer and 0.1 above: a search drawing ``n_layers`` fits and records
    each trial with the default of its own count, not the rung's, and a dropout the rung wrote stands at every count.
    """
    import json

    built: list[tuple[int, float]] = []
    real = base.SupervisedArrayModel.fit

    def recording(self, *args, **kwargs):
        built.append((int(self.n_layers), float(self.dropout)))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(base.SupervisedArrayModel, "fit", recording)
    rung = {"model": "lstm", "params": {**_root.MLP, "hidden_dim": 8, **written}, "channels": ["steps", "hr_avg"],
            "search": {"method": "grid", "seed": 0, "parameters": {"n_layers": {"values": [1, 2]}}}}
    root = _root.write_root(tmp_path / "root")
    experiments.run(root, _root.spec(tmp_path, "single_split", rungs={"network": rung}), device="cpu", progress=False)
    expected = {1: 0.0, 2: at_two}
    assert {layers for layers, _ in built} == {1, 2} and all(d == expected[n] for n, d in built), built
    recorded = []
    for path in (root / "runs").rglob("manifest.json"):
        model = (json.loads(path.read_text(encoding="utf-8")).get("spec") or {}).get("model") or {}
        if "n_layers" in model:
            recorded.append((model["n_layers"], model["dropout"]))
    assert recorded and all(d == expected[n] for n, d in recorded), recorded
