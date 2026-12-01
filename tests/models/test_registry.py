"""The registries, ``ModelSpec`` and the capability matrix.

That importing the registry costs no torch is held by
``tests/models/test_import_purity.py``, in a subprocess.
"""

from __future__ import annotations

import inspect

import pytest

from riseup.models import registry


def _entry(**overrides) -> registry.Entry:
    base = dict(
        key="fake",
        builder="riseup.models.registry:Entry",
        summary="a test entry",
        spec=registry.ModelSpec(objectives=("next_token",)),
    )
    base.update(overrides)
    return registry.Entry(**base)


def test_every_spec_declares_a_licence():
    """Section 4.4: per model, and not uniform across a family."""
    assert all(registry.MODELS.get(k).spec.licence for k in registry.MODELS.keys())
    with pytest.raises(ValueError, match="licence"):
        registry.ModelSpec(objectives=("next_token",), licence="")


def test_registering_a_duplicate_key_is_refused():
    fresh = registry.Registry("model")
    fresh.register(_entry())
    with pytest.raises(ValueError, match="already registered"):
        fresh.register(_entry())


def test_an_unknown_key_is_refused_by_name():
    with pytest.raises(KeyError, match="unknown model"):
        registry.MODELS.get("no_such_model")


def test_an_unrecognised_integration_mode_is_refused():
    with pytest.raises(ValueError, match="integration must be one of"):
        registry.ModelSpec(objectives=(), integration="borrowed")


def test_a_spec_is_hashable_despite_its_transforms_dict():
    """Frozen with a mutable field: ``hash`` would raise unless the field is
    excluded. Latent until something puts a spec in a set."""
    assert hash(registry.ModelSpec(objectives=("x",), transforms={"steps": "log1p"}))


# --- the matrix ----------------------------------------------------------------


def test_a_cell_is_empty_for_a_stated_reason_never_silently():
    """🛑 Section 4.2: "unavailable" with no reason breaks the dashboard's own rule."""
    matrix = registry.capability(channels=["steps"], epoch_length_s=3600)
    assert set(matrix) == set(registry.MODELS.keys())
    assert set(matrix.values()) <= {None, *registry.UNAVAILABLE_REASONS}


def test_a_model_is_refused_under_an_objective_it_does_not_support_on_the_input_contract():
    assert registry.capability(objective="next_token")["masked_encoder"] == "input_contract"
    assert registry.capability(objective="next_token")["causal_transformer"] is None


def test_a_licence_the_context_forbids_is_reported_as_a_licence_reason():
    """A commercial user cannot use an academic-use-only model, and it says so --
    before a missing dependency, since installing it would not help."""
    entry = _entry(spec=registry.ModelSpec(objectives=(), licence="Oxford-Academic"),
                   requires=("no_such_package_xyz",))
    assert registry.check_fit(entry, permit_licences={"MIT"}) == "licence"
    assert registry.check_fit(entry, permit_licences={"Oxford-Academic"}) == "weights"


def test_a_missing_requirement_is_reported_as_weights_rather_than_raised():
    entry = _entry(requires=("no_such_package_xyz",))
    assert registry.check_fit(entry) == "weights"
    fresh = registry.Registry("model")
    fresh.register(entry)
    available, reason = fresh.availability("fake")
    assert not available and "no_such_package_xyz" in reason
    with pytest.raises(RuntimeError, match="unavailable"):
        fresh.build("fake")


def test_torch_is_a_requirement_of_an_entry_and_not_of_the_registry():
    """Training gradient boosting is the same verb, and it needs no torch.

    An entry that requires nothing is available whatever is installed; the
    registry adds no requirement of its own.
    """
    fresh = registry.Registry("model")
    fresh.register(_entry(requires=()))
    assert fresh.availability("fake") == (True, None)
    assert "torch" in registry.MODELS.get("causal_transformer").requires


def test_a_channel_the_root_does_not_carry_closes_the_cell():
    entry = _entry(spec=registry.ModelSpec(objectives=(), channels=("enmo",)))
    assert registry.check_fit(entry, channels=["steps", "hr_avg"]) == "input_contract"
    assert registry.check_fit(entry, channels=["enmo", "steps"]) is None


def test_a_resolution_mismatch_closes_the_cell():
    """🛑 Never upsample a coarser grain onto a finer grid."""
    entry = _entry(spec=registry.ModelSpec(objectives=(), epoch_length_s=60))
    assert registry.check_fit(entry, epoch_length_s=3600) == "input_contract"
    assert registry.check_fit(entry, epoch_length_s=60) is None


def test_an_entry_without_a_spec_fits_any_input():
    assert registry.check_fit(_entry(spec=None), channels=["x"], epoch_length_s=1) is None


# --- the parameters a part consumes ----------------------------------------------


def test_consumed_drops_the_parameters_a_part_ignores():
    """🛑 What the run spec hashes: two runs differing only in a flag the model
    ignores are the same run, and the builder never sees the flag."""
    offered = {"d_model": 16, "hidden_dim": 999, "dropout": 0.0}
    assert registry.MODELS.consumed("causal_transformer", offered) == {"d_model": 16, "dropout": 0.0}
    assert registry.OBJECTIVES.consumed("next_token", {"loss": "mse", "mask_ratio": 0.5}) == {"loss": "mse"}


def _keyword_parameters(builder: str) -> set[str]:
    module, _, attribute = builder.partition(":")
    target = getattr(__import__(module, fromlist=[attribute]), attribute)
    signature = inspect.signature(target)
    return {
        name for name, p in signature.parameters.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD) and name != "self"
    }


@pytest.mark.parametrize(
    "reg, supplied",
    [
        (registry.MODELS, set(registry.INPUT_SHAPE_KWARGS)),
        (registry.OBJECTIVES, set()),
        (registry.OPTIMISERS, {"model"}),
        (registry.SCHEDULERS, {"optimiser", "total_steps"}),
    ],
    ids=["models", "objectives", "optimisers", "schedulers"],
)
def test_the_declared_params_are_exactly_what_the_builder_accepts(reg, supplied):
    """The one list the CLI, the spec and the builder agree on -- held against the signature.

    A model's builder is supplied what its input kind gives (``SUPPLIED_KWARGS``):
    the input shape for an array model, nothing for a table model."""
    pytest.importorskip("torch")
    for key in reg.keys():
        entry = reg.get(key)
        given = supplied
        if reg is registry.MODELS and entry.spec is not None:
            given = set(registry.SUPPLIED_KWARGS[entry.spec.input_kind])
        assert _keyword_parameters(entry.builder) == given | set(entry.params), key


@pytest.mark.parametrize("reg", [registry.EPOCH_SCHEDULERS, registry.TRAINING_LOSSES], ids=["epoch", "losses"])
def test_the_training_menus_params_are_exactly_what_their_builders_accept(reg):
    """The training menus' registries, held as the four above: an epoch scheduler is
    supplied its optimiser, and the score's direction when it reads the score (SCORE_SCHEDULERS); a loss nothing."""
    pytest.importorskip("torch")
    for key in reg.keys():
        entry = reg.get(key)
        if reg is registry.EPOCH_SCHEDULERS:
            given = {"optimiser"} | ({"greater_is_better"} if key in registry.SCORE_SCHEDULERS else set())
        else:
            given = set()
        assert _keyword_parameters(entry.builder) == given | set(entry.params), key
    assert set(registry.SCORE_SCHEDULERS) <= set(registry.EPOCH_SCHEDULERS.keys())
    # Pre-training's --scheduler lists SCHEDULERS: an epoch scheduler there would change its choices.
    assert not set(registry.EPOCH_SCHEDULERS.keys()) & set(registry.SCHEDULERS.keys())


# --- input kinds -----------------------------------------------------------------------------


def test_an_unknown_input_kind_or_level_is_refused():
    with pytest.raises(ValueError, match="input_kind"):
        registry.ModelSpec(objectives=(), input_kind="image")
    with pytest.raises(ValueError, match="level"):
        registry.ModelSpec(objectives=(), level="episode")


def test_table_models_are_supervised_and_not_pretrainable():
    """A table model is fitted on labels by models/fit.py, never pre-trained, so
    the pre-training runner does not offer it and an experiment rung may name it."""
    table = registry.supervised_keys(input_kind="table")
    assert {"dummy_random", "logreg", "random_forest", "hgb", "xgboost", "sklearn"} <= set(table)
    assert {"random_forest_regressor", "xgboost_regressor", "sklearn_regressor"} <= set(table)
    assert all(registry.MODELS.get(k).spec.objectives == () for k in table)  # never offered to pretrain
    described = registry.describe_models()
    assert described["hgb"]["input_kind"] == "table" and described["causal_transformer"]["input_kind"] == "array"


def test_every_table_model_declares_whether_it_takes_weights():
    """A model that takes none is refused for a weighted fit, so the declaration
    must exist; the generic sklearn entries decide when their estimator is built."""
    for key in registry.supervised_keys(input_kind="table"):
        spec = registry.MODELS.get(key).spec
        assert spec.accepts_weights is not None or key in ("sklearn", "sklearn_regressor"), key


def test_every_supervised_array_models_domains_require_the_fit_budget():
    """``fit.ARRAY_FIT_SETTINGS`` is required by every supervised array rung (it decides the result, so it
    has no default): its ``params_model`` declares each of those names, required, so the gate checks it."""
    from riseup.models import fit

    for key in registry.supervised_keys(input_kind="array"):
        fields = registry.MODELS.get(key).spec.params_model.model_fields
        for name in fit.ARRAY_FIT_SETTINGS:
            assert name in fields and fields[name].is_required(), (key, name)
