"""A ``demographics[...]`` source's run ids know the participants file's content.

A fit run's id is a content hash of its ``RunSpec``
(``runs.level_hashes``), and a rerun skips a finished round by it, so an input that
changes while the id does not is silently reused. Before this step a ``demographics[...]``
source hashed its columns by role and its lookup rules only: two roots differing in every
``year_of_birth`` planned the same ids. Now its entry carries
``tabular.demographics_version``, a content hash over every row of the participants file's
key and the columns the source names, and over those columns' ``participants.json``
entries that decide how a value is read (``Levels`` keys, ``Units``, ``Format``):

- a named column's value moves the demographics learner's hash, and so the id of every
  round below it (a path through the four levels), never the task's, and never another
  rung's;
- an unread column moves nothing; nor does a description in ``participants.json``;
- a named column's ``Levels`` keys, ``Units`` or ``Format`` move it;
- applying a kept model that reads demographics, the target's participants content enters
  the application's id (``models.apply.plan``).

Each check plans on a scratch root of symlinks to a fixture root's entries, with its own
participants file. The roots
are invented (``tests/models/_episodic.py``, ``tests/models/_kept_root.py``).
"""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models.data import tabular
from riseup.models.io import runs
from tests._requires import symlink_or_skip
from tests.models import _episodic

pytest.importorskip("sklearn")

DEMOGRAPHICS = "demographics[age=age,sex=sex]"
HGB = {"max_iter": 5, "early_stopping": False}
RUNGS = {"demographics": {"model": "hgb", "params": HGB, "sources": [DEMOGRAPHICS]},
         "calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"]}}
DICTIONARY = {"age": {"Description": "Age at the visit", "Units": "years"},
              "sex": {"Description": "Sex", "Levels": {"F": "female", "M": "male"}}}
SUPPLIED = ("participants.parquet", "participants.json")


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> pathlib.Path:
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("demographics-version") / "root")


@pytest.fixture(scope="module")
def people(root) -> pd.DataFrame:
    return pd.read_parquet(root / "participants.parquet")


def _linked(root: pathlib.Path, directory: pathlib.Path, people: pd.DataFrame,
            dictionary: dict | None = None) -> pathlib.Path:
    """A root linking every entry of ``root`` but its supplied participants files, which it writes itself."""
    directory.mkdir(parents=True)
    for entry in root.iterdir():
        if entry.name not in SUPPLIED + ("runs", "analysis"):
            symlink_or_skip(directory / entry.name, entry)
    people.to_parquet(directory / "participants.parquet", index=False)
    if dictionary is not None:
        (directory / "participants.json").write_text(json.dumps(dictionary), encoding="utf-8", newline="\n")
    return directory


def _hashes(root: pathlib.Path, specs: pathlib.Path) -> dict[str, dict[str, str]]:
    """Each rung's level hashes on ``root`` (its first round's base spec) and that round's id, fitting nothing.

    A level's hash is its own content (``runs.level_contents``), so a changed input moves
    the learner's hash only; every round's id is a path through the four levels, so it
    moves with it (``round_id``)."""
    specs.mkdir(parents=True, exist_ok=True)
    spec = ex.load_experiment(_episodic.experiment_spec(specs, rungs=RUNGS))
    plan = ex.plan_experiment(root, spec)
    first = plan.jobs.loc[plan.jobs["round"] == 0].set_index("rung")["run_id"]
    return {rung: {**runs.level_hashes(base), "round_id": first[rung]}
            for (rung, index), base in plan.run_specs.items() if index == 0}


def _moved(base: dict, other: dict) -> dict[str, list[str]]:
    """Per rung, the levels whose hash differs, and ``round_id`` when the round's id does."""
    return {rung: [level for level in base[rung] if base[rung][level] != other[rung][level]] for rung in base}


#: What a changed input of the demographics rung moves: its learner's hash, and so every round id below it.
MOVED = {"demographics": ["learner", "round_id"], "calendar": []}


def test_a_named_columns_value_moves_the_demographics_learner_and_nothing_else(root, people, tmp_path):
    base = _hashes(_linked(root, tmp_path / "base", people), tmp_path / "s")
    older = people.assign(age=people["age"] + 5.0)
    moved = _moved(base, _hashes(_linked(root, tmp_path / "older", older), tmp_path / "s"))
    assert moved == MOVED
    # One person's value is enough: the version is over every row.
    one = people.copy()
    one.loc[0, "sex"] = "F" if one.loc[0, "sex"] == "M" else "M"
    assert _moved(base, _hashes(_linked(root, tmp_path / "one", one), tmp_path / "s"))["demographics"]


def test_an_unread_column_and_the_files_row_order_move_nothing(root, people, tmp_path):
    base = _hashes(_linked(root, tmp_path / "base", people), tmp_path / "s")
    taller = people.assign(height=170.0)
    assert _moved(base, _hashes(_linked(root, tmp_path / "taller", taller), tmp_path / "s")) == {
        "demographics": [], "calendar": []}
    shuffled = people.iloc[::-1].reset_index(drop=True)
    assert _moved(base, _hashes(_linked(root, tmp_path / "shuffled", shuffled), tmp_path / "s")) == {
        "demographics": [], "calendar": []}


@pytest.mark.parametrize("column, change", [
    pytest.param("sex", {"Levels": {"F": "female", "M": "male", "X": "another"}}, id="Levels-keys"),
    pytest.param("age", {"Units": "months"}, id="Units"),
    pytest.param("age", {"Format": "number"}, id="Format"),
])
def test_a_dictionary_entry_that_decides_a_reading_moves_it(root, people, tmp_path, column, change):
    base = _hashes(_linked(root, tmp_path / "base", people, DICTIONARY), tmp_path / "s")
    dictionary = {**DICTIONARY, column: {**DICTIONARY[column], **change}}
    moved = _moved(base, _hashes(_linked(root, tmp_path / "changed", people, dictionary), tmp_path / "s"))
    assert moved == MOVED


def test_a_description_decides_nothing_and_no_dictionary_is_its_own_version(root, people, tmp_path):
    base = _hashes(_linked(root, tmp_path / "base", people, DICTIONARY), tmp_path / "s")
    reworded = {**DICTIONARY, "sex": {**DICTIONARY["sex"], "Description": "Sex at birth",
                                      "Levels": {"F": "Female", "M": "Male"}}}
    assert not _moved(base, _hashes(_linked(root, tmp_path / "reworded", people, reworded), tmp_path / "s"))[
        "demographics"]
    assert _moved(base, _hashes(_linked(root, tmp_path / "none", people), tmp_path / "s"))["demographics"]


def test_the_version_is_recorded_in_the_demographics_entry(root, tmp_path):
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=RUNGS))
    plan = ex.plan_experiment(root, spec)
    entry = plan.run_specs[("demographics", 0)].inputs[0]
    people = pd.read_parquet(root / "participants.parquet")
    assert entry == {"source": DEMOGRAPHICS, "columns": {"age": "age", "sex": "sex"}, "lookup": ["person"],
                     "participants_version": tabular.demographics_version(
                         people, tabular.parse_source(DEMOGRAPHICS), None)}


def test_demographics_version_reads_the_key_and_the_named_columns():
    people = pd.DataFrame({"participant_id": ["a", "a", "b"], "session_id": ["s1", "s2", "s3"],
                           "age": [30.0, 31.0, None], "sex": ["F", "F", "M"], "site": ["x", "y", "z"]}).astype(
        {"participant_id": "string", "session_id": "string", "sex": "string", "site": "string"})
    source = tabular.parse_source(DEMOGRAPHICS)
    base = tabular.demographics_version(people, source, None)
    assert base.startswith("sha256:") and len(base) == len("sha256:") + 16
    assert tabular.demographics_version(people.assign(site="w"), source, None) == base
    # The key is read: another session for a row moves which row a unit reads.
    moved = people.assign(session_id=pd.array(["s1", "s9", "s3"], dtype="string"))
    assert tabular.demographics_version(moved, source, None) != base
    # A missing value is a value: filling it in moves the version.
    assert tabular.demographics_version(people.assign(age=[30.0, 31.0, 40.0]), source, None) != base
    # An entry with nothing that decides a reading is no entry.
    assert tabular.demographics_version(people, source, {"age": {"Description": "Age"}}) == base
    with pytest.raises(ValueError, match="no column 'sex'"):
        tabular.demographics_version(people.drop(columns="sex"), source, None)


# --- applying a kept model that reads demographics -------------------------------------------------


@pytest.fixture(scope="module")
def kept_demographics(tmp_path_factory):
    """A kept ``hgb`` on demographics only, on the kept-models fixture root, and another root to apply it to."""
    from riseup import experiments
    from tests.models import _kept_root as kr

    directory = tmp_path_factory.mktemp("apply-demographics")
    source = kr.write_root(directory / "source", seed=0)
    run = experiments.run(source, kr.spec(directory / "specs", rungs={"demographics": {
        "model": "hgb", "params": kr.HGB, "sources": [DEMOGRAPHICS]}}), progress=False)
    target = kr.write_root(directory / "target", seed=1, acronym="kept_fixture_other")
    return source, f"{run.scored['analysis_id']}/demographics", target


def test_an_applications_id_moves_with_the_targets_demographics_column(kept_demographics, tmp_path):
    from riseup.models import apply as apply_mod

    source, reference, target = kept_demographics
    people = pd.read_parquet(target / "participants.parquet")

    def run_id(root: pathlib.Path) -> str:
        planned = apply_mod.plan(root, reference, kept_root=source)
        assert planned.spec.data["inputs"]["participants_versions"] == {DEMOGRAPHICS: tabular.demographics_version(
            pd.read_parquet(root / "participants.parquet"), tabular.parse_source(DEMOGRAPHICS), None)}
        return planned.run_id

    base = run_id(_linked(target, tmp_path / "base", people))
    assert run_id(_linked(target, tmp_path / "older", people.assign(age=people["age"] + 5.0))) != base
    assert run_id(_linked(target, tmp_path / "taller", people.assign(height=170.0))) == base


def test_an_application_reading_no_demographics_hashes_no_participants_version(tmp_path):
    """The key enters an application's data only when a demographics source reads it."""
    from riseup.models import apply as apply_mod

    assert apply_mod._participants_versions(tmp_path, ["calendar", "features:E3600_L7_S7_steps"],
                                            filesystem=None) == {}
