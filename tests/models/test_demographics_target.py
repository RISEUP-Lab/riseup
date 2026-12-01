"""A demographics rung never reads the participants column its task's label file was built from.

A demographics source may name one role alone (``tabular.DEMOGRAPHICS_FORMS``),
so a sex task can ask what age alone gives. The same change makes ``demographics[sex=sex]`` on that
task expressible, a rung reading its own answer: the experiment refuses it at planning, naming the
column, from the label file's catalogue entry (``labels.built_from_columns``). The root is
``tests/models/_episodic.py``'s, its label file re-catalogued as built from the ``sex`` column.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.experiments import compose, design
from riseup.models import experiment
from riseup.preprocessing.outcomes import labels
from riseup.run import experiment as runner
from riseup.viz.views import model as model_view
from riseup.viz.views import models_view
from tests.models import _episodic

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    directory = _episodic.write_episodic_root(tmp_path_factory.mktemp("target") / "root", n_people=12)
    rows = pd.read_parquet(directory / "labels" / f"{_episodic.LABELLING}.parquet")
    labels.write_label_file(directory, _episodic.LABELLING, rows, mode="span", overwrite=True,
                            entry={"built_from": {"column": "sex", "qualifiers": [], "mode": "span"}})
    return directory


def _dry_run(root, tmp_path, source: str) -> int:
    rungs = {"demographics": {"model": "logreg", "sources": [source]}}
    spec = _episodic.experiment_spec(tmp_path, rungs=rungs, name="spec.json")
    return runner.main(["--data-root", str(root), "--experiment", str(spec), "--dry-run"])


def test_a_rung_reading_its_targets_column_is_refused_and_the_other_role_alone_is_not(root, tmp_path, capsys):
    assert _dry_run(root, tmp_path, "demographics[age=age,sex=sex]") != 0
    said = capsys.readouterr()
    assert "['sex']" in said.out + said.err and "its own target" in said.out + said.err
    assert _dry_run(root, tmp_path, "demographics[age=age]") == 0


def test_the_models_page_leaves_out_exactly_what_the_experiment_refuses(root, tmp_path, capsys):
    """The page's lists and the planning refusal read one definition (``experiment.demographics_target_columns``):
    the column withheld is refused, every column offered is not, and where no fit reads labels nothing is withheld."""
    preset = _episodic.TASK["task"]
    made_from = design.label_source_columns(root, preset, _episodic.LABELLING)
    assert made_from == experiment.demographics_target_columns(root, preset, _episodic.LABELLING) == ("sex",)
    offered = models_view.demographic_columns(model_view.participant_column_kinds(root), compose.demographics_roles(),
                                              made_from=made_from)
    assert "sex" not in offered["sex"] and offered["age"]
    assert _dry_run(root, tmp_path, "demographics[sex=sex]") != 0
    said = capsys.readouterr()
    assert "its own target" in said.out + said.err
    for column in offered["age"]:
        assert _dry_run(root, tmp_path, f"demographics[age={column}]") == 0
    assert design.label_source_columns(root, compose.CLUSTERING_PRESET, _episodic.LABELLING) == ()
    assert design.label_source_columns(root, preset, None) == ()


def test_an_unreadable_catalogue_leaves_the_page_to_draw_and_the_check_to_say_why(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "_CATALOGUE.json").write_text("{}", encoding="utf-8", newline="\n")
    assert design.label_source_columns(tmp_path, _episodic.TASK["task"], "any") == ()
    with pytest.raises(ValueError, match="no 'files' mapping"):
        experiment.demographics_target_columns(tmp_path, _episodic.TASK["task"], "any")


def test_a_label_file_records_the_columns_it_was_built_from():
    assert labels.built_from_columns({"built_from": {"column": "other_score", "qualifiers": ["phase"]}}) == ("other_score", "phase")
    assert labels.built_from_columns({"built_by": {"script": "s.py", "column": "score_total"}}) == ("score_total",)
    assert labels.built_from_columns({"built_by": "a study"}) == () and labels.built_from_columns(None) == ()
