"""The stream models in the registry."""

from __future__ import annotations

import pytest

from riseup.models import registry, schema
from riseup.models.novelty import models

KEYS = ("median_forecaster", "median_weekend_forecaster", "forecaster_ensemble", "directional_contrast",
        "population_reference", "recent_change")


def test_the_stream_models_are_per_person_label_free_novelty_rungs():
    assert registry.NOVELTY_TASK_KINDS == (schema.NOVELTY,)
    for key in KEYS:
        spec = registry.MODELS.get(key).spec
        assert spec.input_kind == "stream" and spec.level == "stream"
        assert not spec.needs_labels and not spec.fits_across_people and spec.accepts_weights is False
        assert spec.task_kinds == ("novelty",) and spec.output_kind == "novelty"
        assert registry.search_refusal(key) is None
    assert set(registry.rung_keys("novelty")) == set(KEYS)
    # fits_across_people defaults to True, so no earlier model changed.
    assert all(registry.MODELS.get(k).spec.fits_across_people for k in registry.MODELS.keys()
               if k not in KEYS and registry.MODELS.get(k).spec is not None)


def test_a_setting_reads_only_what_its_window_and_gate_read():
    full = {"window": "expanding", "gate": "none", "window_days": 60, "lag_days": 30, "q_update": 0.8,
            "direction": {"steps_total": "low"}}
    assert models.resolved_setting(full) == {"window": "expanding", "gate": "none", "direction": {"steps_total": "low"}}
    lagged = {**full, "window": "lagged", "gate": "vote"}
    assert models.resolved_setting(lagged) == lagged


@pytest.mark.parametrize("params, message", [
    ({"window": "sliding", "gate": "none"}, "window_days"),
    ({"window": "lagged", "gate": "none", "window_days": 60}, "lag_days"),
    ({"window": "expanding", "gate": "vote"}, "q_update"),
    ({"window": "weekly", "gate": "none"}, "window is one of"),
])
def test_a_setting_missing_what_it_reads_is_refused(params, message):
    with pytest.raises(ValueError, match=message):
        registry.MODELS.build("median_forecaster", **params)


def test_the_ensemble_runs_its_members_forecasters():
    model = registry.MODELS.build("forecaster_ensemble", members=["median_forecaster", "median_weekend_forecaster"],
                                  window="expanding", gate="none")
    assert model.members == (("median_forecaster", "median"), ("median_weekend_forecaster", "median_weekend"))
    config = model.config(domains={"activity": ["steps_total"]}, features=("steps_total",), min_history_days=30,
                          reset_after_days=14)
    assert config.forecasters == model.members and config.window == "expanding"
    with pytest.raises(ValueError, match="two or more"):
        registry.MODELS.build("forecaster_ensemble", members=["median_forecaster"], window="expanding", gate="none")
