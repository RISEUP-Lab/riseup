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
