"""``python -m riseup.run.learners``: every model and what it reads, how it is fitted, whether it searches."""

from __future__ import annotations

from riseup.models import registry
from riseup.run import learners


def test_the_list_holds_every_model_and_says_which_search(capsys):
    assert learners.main([]) == 0
    out = capsys.readouterr().out.splitlines()
    # Novelty detection adds the column "across": whether a model's fit learns from several people.
    assert out[0].split() == ["model", "input", "level", "labels", "weights", "searches", "across", "objectives"]
    rows = {line.split()[0]: line.split() for line in out[1:]}
    assert set(rows) == set(registry.MODELS.keys())
    # An array model searches like a table model; the dummy floors have nothing to search.
    assert rows["hgb"][5] == "yes" and rows["mlp"][5] == "yes" and rows["dummy_prior"][5] == "no"
    assert rows["masked_encoder"][3] == "no" and "masked_reconstruction" in rows["masked_encoder"][7]
    assert rows["median_forecaster"][1] == "stream" and rows["median_forecaster"][6] == "no"
    assert rows["hgb"][6] == "yes"


def test_supervised_lists_only_what_a_rung_may_name(capsys):
    assert learners.main(["--supervised"]) == 0
    keys = {line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]}
    assert keys == set(registry.supervised_keys())


def test_searches_has_one_definition():
    described = registry.describe_models()
    for key in registry.MODELS.keys():
        assert described[key]["searches"] == (registry.search_refusal(key) is None)


def test_the_help_explains_each_value_the_list_prints():
    """Every learner the help names for a column's value prints that value: ``?`` under weights for the networks, the
    pre-training models and the generic entries; ``no`` under labels for the clustering and the stream learners;
    and the night summaries among a table's columns."""
    help_text = " ".join(learners.__doc__.split())
    described = registry.describe_models()
    assert "night summaries" in help_text
    assert "no for a clustering learner, a stream learner, or a model pre-trained without labels" in help_text
    unlabelled = {d["level"] for d in described.values() if not d["needs_labels"]}
    assert {"key", "stream"} <= unlabelled
    assert "? where the list does not say: a network, a model for pre-training, or a generic scikit-learn learner" in help_text
    undeclared = {key for key, d in described.items() if d["accepts_weights"] is None}
    assert {"sklearn", "sklearn_regressor", "mlp", "cnn", "masked_encoder"} <= undeclared
    assert all(described[key]["input_kind"] == "array" or key.startswith("sklearn") for key in undeclared)
