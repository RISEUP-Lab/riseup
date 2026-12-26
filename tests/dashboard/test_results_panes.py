"""The Results tab's later panes through Streamlit's ``AppTest``.

**A clustering experiment** (the clustering root of :mod:`tests.experiments._analyse_roots`): its
clusters' sizes, its models' label-free criteria, and its overlap with **any** state label file on the
dataset -- those the experiment read first, a label file it never named readable all the same, a
number refused until banded -- each number the readers' (the page computes none); a descriptive
experiment says everything was fitted and read on the same people, and one comparing two typed
numbers of clusters shows its criteria one row per model with each number;
one with no labelling says nothing validates it; a nested one is read part by part. A label file the experiment
never named gets no AMI or ARI in the instant table, and the page points to a comparison.

**A comparison kept**: the form asks ⑥ of the label file picked (a marked part
only where the split has columns; the category the others are set against only under case-control with three or
more categories), and composes ``riseup.run.compare_clusters``' command, checked by its dry run, then launched; on a
governed root the command only; the study's own label file gets no form. The comparisons kept are listed from their
reader (hand-made comparison records): who could be read, AMI and ARI with the experiment's choice first, the table,
under case-control the spread and the odds ratios, the notes, and the label file changed since.

**A kept model's explanations** are the Explain tab's (``test_explain_tab``). The stranger root opens Results and
says what is missing, and Results shows experiments only: no view of its own, no word of applied
models.

**A readout of a frozen foundation model** (the readout root: the weight-free fake embedder, heart
rate never recorded for a few people): a row of the same tables named from
its card, wherever a model is named; under the results, the people it gave no score, counted as the
experiment counted them.

**Without the ``models`` extra** (``riseup[dashboard]`` alone): what each experiment found is shown, and the parts that
read its models back say what to install.

**Every cohort**: on the synthetic All of Us root (``_analyse_roots.aou_root``: no recording
sessions, some people with no heart-rate sensor), a classification experiment with a readout is read
with no control or word that only makes sense with sessions, the readout named and the people it
gave no score said.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import extras
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import navigation
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.experiments import readers
from tests.dashboard import _light_install
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

pytest.importorskip("sklearn")


@pytest.fixture(scope="module", autouse=True)
def _fake_embedder_in_the_catalogue():
    """The weight-free fake embedder registered for the module: the readout roots are built with it, and Results
    names a readout from its card (``foundation.catalogue.card_for``)."""
    from tests.models.foundation import _fake

    patch = pytest.MonkeyPatch()
    _fake.register(patch)
    yield
    patch.undo()

APP = str(pathlib.Path(cli.app_script_path()))


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return tmp_path_factory.mktemp("home")


@pytest.fixture(autouse=True)
def _home_and_fresh_caches(home, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(home))
    st.cache_data.clear()  # the tests write label files and runs between page loads


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> ar.ClusteringRoot:
    found = ar.clustering_root(tmp_path_factory.mktemp("analyse-clusters"))
    ar.write_sex_labels(found.root, name="sex_again")  # a label file no experiment named
    ar.write_value_labels(found.root, "a_number")  # a number: no grouping until banded
    _write_three_categories(found.root, "site_three")  # three categories: the reference category is asked
    return found


def _write_three_categories(root: pathlib.Path, name: str) -> None:
    """A state label file of three categories, ``south``, ``west`` and ``north``, dealt over the people in turn, its
    rows in the people's order: the file's own order (``south`` first) is not the sorted one (``north`` first)."""
    rows = pd.read_parquet(root / "labels" / f"{kr.LABELLING}.parquet")
    people = sorted(rows["participant_id"].unique())
    site = {p: ("south", "west", "north")[i % 3] for i, p in enumerate(people)}
    rows["label_state"] = pd.array([site[p] for p in rows["participant_id"]], dtype="string")
    rows = rows.sort_values("participant_id", kind="stable")
    rows.to_parquet(root / "labels" / f"{name}.parquet", index=False)


def _open(root, analysis_id: str | None = None, *, timeout: float = 300) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=timeout)
    app.session_state["riseup.tab"] = "Results"
    app.session_state[state.ROOT_KEY] = str(root)
    app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    _ok(app)
    if analysis_id is not None:
        _pick_experiment(app, root, analysis_id)
    return app


def _ok(app: AppTest) -> AppTest:
    assert not app.exception, app.exception
    return app


def _by_key(elements, key):
    return next(e for e in elements if e.key == key)


def _pick_experiment(app: AppTest, root, analysis_id: str) -> None:
    """Pick the question the experiment asks, then the experiment (a selectbox's ``options`` are its labels)."""
    from riseup.analysis import leaderboard

    for node in leaderboard.recorded_task_nodes(root)["task_node"]:
        if analysis_id in set(leaderboard.experiments_view(root, node)["analysis_id"]):
            _by_key(app.selectbox, f"riseup.results.node.{root}").select(node).run()
            _ok(app)
            _by_key(app.selectbox, f"riseup.results.experiment.{root}").select(analysis_id).run()
            _ok(app)
            return
    raise AssertionError(f"{analysis_id} is on no question of the root")


def _texts(app) -> str:
    parts = [m.value for m in app.markdown] + [e.value for e in app.info] + [e.value for e in app.warning] + \
        [e.value for e in app.success] + [e.value for e in app.error] + [c.value for c in app.caption] + \
        [s.value for s in app.subheader]
    return "\n".join(str(p) for p in parts)


def _frame(app, columns: set[str]) -> pd.DataFrame:
    return next(d.value for d in app.dataframe if columns <= set(d.value.columns))


def _columns(app, column: str) -> dict:
    """The ``column_config`` of the first table holding ``column``, as the page sent it."""
    import json

    return json.loads(next(d for d in app.dataframe if column in d.value.columns).proto.columns or "{}")


# --- a clustering experiment ----------------------------------------------------------------------


def _grouping_key(root, analysis_id):
    return f"riseup.results.clusters.grouping.{analysis_id}.{root}"


def test_a_clustering_shows_its_clusters_criteria_and_its_named_groupings_first(made):
    app = _open(made.root, made.single)
    texts = _texts(app)
    assert "The clusters" in texts and "Each model in detail" not in texts  # no ROC for a clustering
    assert "on **the evaluation set**" in texts and "task_evaluate" not in texts
    found = readers.clusters(made.root, made.single)
    sizes = _frame(app, {"model", "cluster 0", "cluster 1"})
    assert set(sizes["model"]) == {"kmeans", "gmm"}
    assert (sizes["cluster 0"] + sizes["cluster 1"]).eq(12).all()  # task_evaluate's twelve people, exactly
    criteria = _frame(app, {"model", "silhouette", "Davies–Bouldin", "Calinski–Harabasz"})
    assert set(criteria["model"]) == {"kmeans", "gmm"}
    box = _by_key(app.selectbox, _grouping_key(made.root, made.single))
    # The experiment's own first, marked, then the rest; a number is not a grouping until banded.
    assert box.options[:3] == [f"{kr.LABELLING} (compared by this experiment)", "sex (compared by this experiment)",
                               "sex_again"]
    assert not any("a_number" in o for o in box.options) and "`a_number`" in texts
    agreement = _frame(app, {"AMI", "ARI", "people read"})
    expected = readers.overlap_with(made.root, found, kr.LABELLING).scores
    for row in agreement.itertuples(index=False):
        mine = expected.loc[(expected["rung"] == row.model) & (expected["fold"] == "all")
                            & (expected["metric"] == "ami"), "value"]
        assert row.AMI == pytest.approx(float(mine.iloc[0]), abs=1e-12)
    table = _frame(app, {"unwell", "well"})
    assert int(table[["unwell", "well"]].to_numpy().sum()) == 12
    assert len(app.get("imagelist")) + len(app.get("image")) >= 1  # the contingency figure
    # The table of who is in which cluster opens on the experiment's choice, never on the trivial baseline.
    from riseup.analysis.io import results as results_io

    chosen = results_io.read_record(made.root, made.single)["overall_choice"]["chosen"]
    assert _by_key(app.selectbox, f"riseup.results.clusters.table_rung.{made.single}.{made.root}").value == chosen


def test_a_saved_contingency_figure_names_files_that_exist_on_the_root(made):
    """Its sidecar's record and label file are where their owners wrote them."""
    import json

    app = _open(made.root, made.single)
    next(b for b in app.button if b.label.startswith("Save to figures/analyse/")).click().run()
    _ok(app)
    [sidecar] = (made.root / "figures" / "analyse").glob("*clusters*.json")
    source = json.loads(sidecar.read_text(encoding="utf-8"))["source"]
    assert (made.root / source["record"]).is_file() and (made.root / source["label_file"]).is_file()


def test_a_label_file_the_experiment_never_named_gets_its_table_and_no_ami_pointing_to_a_comparison(made):
    """AMI and ARI against a file the experiment did not name come from a comparison, which
    asks how its people were chosen; the table of who is in which cluster is the same as for the file it named."""
    from riseup.viz.views import results as results_view

    app = _open(made.root, made.single)
    _by_key(app.selectbox, _grouping_key(made.root, made.single)).select("sex_again").run()
    _ok(app)
    texts = _texts(app)
    assert results_view.AGREEMENT_WITHHELD_WORDS["unnamed"] in texts
    assert not any({"AMI", "ARI", "people read"} <= set(d.value.columns) for d in app.dataframe)
    # Read as case-control: the people in one category and one cluster, how each category spreads over the
    # clusters, and the odds ratios against the file's first category, never said to be read by AMI and ARI.
    assert "People in one category and one cluster, by category: " in texts and "read by AMI and ARI, by" not in texts
    assert results_view.SHARES_HEADING in texts and results_view.SHARES_WORDS in texts
    odds = _frame(app, {"odds ratio", "95% interval", "against"})
    assert set(odds["category"]) | set(odds["against"]) == {"F", "M"} and odds["against"].nunique() == 1
    assert results_view.ENRICHMENT_HEADING not in texts
    again = _frame(app, {"F", "M"})
    _by_key(app.selectbox, _grouping_key(made.root, made.single)).select("sex").run()
    _ok(app)
    _frame(app, {"AMI", "ARI", "people read"})  # the file it named reads as it did
    pd.testing.assert_frame_equal(again.reset_index(drop=True), _frame(app, {"F", "M"}).reset_index(drop=True))


def test_a_descriptive_clustering_says_it_was_fitted_and_read_on_the_same_people(made):
    texts = _texts(_open(made.root, made.descriptive))
    assert "fitted and read on the same people: nothing was held out" in texts
    assert "on **everyone**" in texts


@pytest.fixture(scope="module")
def two_numbers(made) -> str:
    """A Describe clustering comparing two typed numbers of clusters: k-means with 2 and with 3."""
    from riseup import experiments

    rungs = {"kmeans": ar.KMEANS, "kmeans_k3": {**ar.KMEANS, "params": {"n_clusters": 3}}}
    path = ar._clustering_spec(made.root.parent / "specs_two_numbers", "two_numbers", rungs, protocol="descriptive")
    return experiments.run(made.root, path, progress=False).scored["analysis_id"]


def test_a_describe_clustering_compares_its_typed_numbers_by_the_criteria_reading_no_label(made, two_numbers):
    """One row per model with the number of clusters typed for it, beside the label-free criteria its round recorded
    (``readers.clustering_criteria``, exactly), said to read no label, each criterion's better direction said."""
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    app = _open(made.root, two_numbers)
    texts = _texts(app)
    assert results_view.DESCRIBE_CRITERIA_WORDS in texts
    assert "silhouette: from −1 to 1; higher means" in texts and "Davies–Bouldin: 0 or more; lower means" in texts
    table = _frame(app, {"model", "number of clusters", "silhouette", "Davies–Bouldin", "Calinski–Harabasz"})
    assert list(table.columns) == ["model", "number of clusters", "silhouette", "Davies–Bouldin", "Calinski–Harabasz"]
    assert table["model"].tolist() == ["kmeans", "kmeans_k3"]
    assert table["number of clusters"].tolist() == [2, 3]
    recorded = readers.clustering_criteria(results_io.read_record(made.root, two_numbers))
    for row in table.itertuples(index=False):
        mine = recorded.loc[recorded["rung"] == row.model].set_index("criterion")["value"]
        assert row.silhouette == pytest.approx(float(mine["silhouette"]), abs=1e-12)
        assert row[3] == pytest.approx(float(mine["davies_bouldin"]), abs=1e-12)
        assert row[4] == pytest.approx(float(mine["calinski_harabasz"]), abs=1e-12)


def test_a_held_out_clusterings_criteria_carry_no_typed_number(made):
    """Only Describe adds the number typed: elsewhere a search may have chosen it, and the table is as it was."""
    app = _open(made.root, made.single)
    table = _frame(app, {"model", "silhouette", "Davies–Bouldin", "Calinski–Harabasz"})
    assert "number of clusters" not in table.columns


def test_a_clustering_without_labelling_says_nothing_validates_it(made):
    app = _open(made.root, made.unlabelled)
    texts = _texts(app)
    assert "made without a label file" in texts and "not evidence" in texts
    # The warning and the comparison below it are one story: no label found the clusters, one may describe them.
    assert "No label was used to find them" in texts and "does not change them" in texts
    assert "AMI and ARI are not computed here" in texts  # no representative people to read them on
    assert int(_frame(app, {"unwell", "well"})[["unwell", "well"]].to_numpy().sum()) == 12


def test_a_nested_clustering_is_read_part_by_part(made):
    app = _open(made.root, made.nested)
    texts = _texts(app)
    assert "on **each part in turn**" in texts
    sizes = _frame(app, {"model", "part"})
    assert sorted(sizes["part"].unique().tolist()) == list(range(kr.N_PARTS))
    agreement = _frame(app, {"AMI", "part"})
    assert "mean over the parts" in set(agreement["part"])
    # Wide enough for those words: a table sets a cell far wider than the rest aside when it sizes a column.
    assert _columns(app, "AMI")["part"] == {"width": style.PART_COLUMN_WIDTH}
    part = _by_key(app.selectbox, f"riseup.results.clusters.table_part.{made.nested}.{made.root}")
    assert part.options == [str(p) for p in range(kr.N_PARTS)]


def test_a_nested_clustering_whose_parts_all_agree_shows_no_interval_across_the_parts(made):
    """Under ``nested_cv`` a clustering's pooled AMI and ARI get the interval across the parts beside their people
    interval only where the parts' own values differ: on this root every held-out part is clustered perfectly (AMI and
    ARI 1 in each), so Nadeau and Bengio's corrected interval is computed for none (an interval of no width would read
    as certainty), and neither the found tables nor the agreement table show one, nor the caption its words (a
    clustering with no permutation control says the people interval's caution only beside it); the people interval
    stays. Where the parts differ, the agreement table shows it (the kept comparison
    read part by part, the next test) and so do the found tables (the nested supervised root's Brier score, further
    down)."""
    from riseup.analysis.io import results as results_io
    from riseup.experiments import results as experiment_results
    from riseup.models import schema as models_schema
    from riseup.viz.views import results as rv

    found = readers.clusters(made.root, made.nested)
    reading = readers.overlap_with(made.root, found, kr.LABELLING)
    parts = reading.scores.loc[reading.scores["fold"].astype(str) != models_schema.FOLD_ALL]
    assert len(parts) and (parts["value"] == 1.0).all()  # the root's premise: every part clustered perfectly
    record = results_io.read_record(made.root, made.nested)
    corrected = experiment_results.corrected_intervals(reading.scores, by=["rung", "metric"], round_column="fold",
                                                       pooled=models_schema.FOLD_ALL,
                                                       alpha=experiment_results.record_level(record))
    assert corrected[[rv.CORRECTED_LOW, rv.CORRECTED_HIGH]].isna().all().all()
    app = _open(made.root, made.nested)
    texts = _texts(app)
    assert "(Nadeau and Bengio's)" not in texts and "re-draws people only" not in texts
    assert not [d for d in app.dataframe if rv.ACROSS_PARTS_COLUMNS[0] in d.value.columns]
    agreement = _frame(app, {"AMI", "part"})
    assert "AMI interval" in agreement.columns
    assert not set(rv.AGREEMENT_ACROSS_PARTS.values()) & set(agreement.columns)
    assert rv.AGREEMENT_ACROSS_PARTS_WORDS not in texts


def test_a_kept_comparison_read_part_by_part_shows_its_interval_across_the_parts_at_its_own_level(monkeypatch):
    """A kept comparison read over the held-out parts (``side`` ``outer_rounds``) at its own level (``alpha`` 0.1),
    its parts' AMI 0.1, 0.2 and 0.3: the mean over the parts shows -0.067 to 0.467 across the parts (by hand:
    0.2 ± t(0.95, 2) × √((1/3 + 1/2) × 0.01) = 0.2 ± 2.920 × 0.0913), not the experiment's level's -0.193 to 0.593,
    and the caption says what it counts."""
    from riseup.dashboard.tabs import results_clusters
    from riseup.viz.views import results as rv

    frames: list[pd.DataFrame] = []
    captions: list[str] = []

    class _Page:
        def dataframe(self, frame, **_):
            frames.append(frame)

        def caption(self, text):
            captions.append(text)

        def info(self, *_, **__):
            raise AssertionError("not a comparison under case-control")

    monkeypatch.setattr(results_clusters, "st", _Page())
    scores = [{"rung": "kmeans", "fold": fold, "metric": "ami", "value": value, "ci_low": value - 0.05,
               "ci_high": value + 0.05, "n_participants": 30}
              for fold, value in (("0", 0.1), ("1", 0.2), ("2", 0.3), ("all", 0.2))]
    comparison = {"side": "outer_rounds", "representative": True, "bootstrap": {"n": 200, "seed": 0, "alpha": 0.1},
                  "scores": scores, "readings": []}
    experiment = {"spec": {"protocol": "nested_cv"},
                  "overall_choice": {"chosen": "kmeans", "rungs": {"kmeans": {"role": "learner"}}}}
    results_clusters._render_comparison_agreement(comparison, experiment)
    [table] = frames
    pooled = table.loc[table[rv.PART_COLUMN] == rv.POOLED_PART]
    assert pooled[rv.AGREEMENT_ACROSS_PARTS["ami"]].tolist() == ["-0.067 to 0.467"]
    assert table.loc[table[rv.PART_COLUMN] != rv.POOLED_PART, rv.AGREEMENT_ACROSS_PARTS["ami"]].eq("").all()
    assert rv.AGREEMENT_ACROSS_PARTS_WORDS in captions


# --- a clustering compared with a label file, and the comparisons kept ---------------------------------------------


def _ck(root, name: str) -> str:
    return f"riseup.results.clusters.{name}.{root}"


def _command(app) -> str:
    return next(c.value for c in app.code if "riseup.run.compare_clusters" in c.value)


def _compare_with(app, root, analysis_id: str, labelling: str, answer: str | None = None) -> AppTest:
    _by_key(app.selectbox, _grouping_key(root, analysis_id)).select(labelling).run()
    _ok(app)
    if answer is not None:
        _by_key(app.radio, _ck(root, f"compare.sampling.{analysis_id}.{labelling}")).set_value(answer).run()
        _ok(app)
    return app


def test_the_form_asks_how_the_files_people_were_chosen_and_composes_the_command(made):
    from riseup.viz.views import results as results_view
    from riseup.viz.views import split_use

    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again")
    radio = _by_key(app.radio, _ck(made.root, f"compare.sampling.{made.single}.sex_again"))
    assert radio.label == "How were the people in `sex_again` chosen?"
    # The fixture's split has a column of its own (``status``), so a marked part is offered.
    assert radio.options == [split_use.recruitment_answers("clustering")[k] for k in ("none", "all", "column")]
    texts = _texts(app)
    assert results_view.COMPARE_HEADING in texts and split_use.COMPARISON_RECRUITMENT_WORDS in texts
    assert results_view.ANSWER_FIRST_WORDS in texts and not any("compare_clusters" in c.value for c in app.code)
    # No comparison is kept yet.
    assert results_view.KEPT_HEADING in texts and results_view.NO_COMPARISONS_WORDS in texts
    radio.set_value("all").run()
    _ok(app)
    command = _command(app)
    assert f"--experiment-id {made.single}" in command and "--labelling sex_again" in command
    assert "--sampling population" in command and "--reference-category" not in command
    assert results_view.CHECK_FIRST_WORDS in _texts(app)
    keys = {b.key for b in app.button}
    assert _ck(made.root, f"compare.check.{made.single}") in keys
    assert _ck(made.root, f"compare.launch.{made.single}") not in keys  # not before a check
    _by_key(app.radio, _ck(made.root, f"compare.sampling.{made.single}.sex_again")).set_value("none").run()
    _ok(app)
    assert "--sampling case-control" in _command(app) and "--reference-category" not in _command(app)  # two
    assert not any(e.key == _ck(made.root, f"compare.reference.{made.single}.sex_again") for e in app.selectbox)


def test_with_three_categories_recruited_in_chosen_numbers_the_reference_category_is_asked(made):
    """🛑 The reference category is offered in the label file's own order, the engine's one definition
    (``labels.Labelling.category_order``), never sorted, and starts at the file's first category, the engine's
    default."""
    from riseup.preprocessing.outcomes import labels
    from riseup.viz.views import results as results_view

    app = _compare_with(_open(made.root, made.single), made.root, made.single, "site_three", "none")
    reference = _by_key(app.selectbox, _ck(made.root, f"compare.reference.{made.single}.site_three"))
    assert reference.label == results_view.REFERENCE_LABEL
    assert labels.read_labelling(made.root, "site_three").category_order == ("south", "west", "north")
    assert reference.options == ["south", "west", "north"] and reference.value == "south"  # the file's first
    assert "file's own order" in reference.help
    assert "--sampling case-control --reference-category south" in _command(app)
    reference.select("west").run()
    _ok(app)
    assert "--reference-category west" in _command(app)
    _by_key(app.radio, _ck(made.root, f"compare.sampling.{made.single}.site_three")).set_value("all").run()
    _ok(app)
    assert "--reference-category" not in _command(app)  # drawn from the population: none asked


def test_a_marked_part_is_offered_only_where_the_experiments_split_has_columns(made, monkeypatch):
    import types

    from riseup.dashboard import cache

    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again", "column")
    assert _by_key(app.selectbox, _ck(made.root, f"compare.column.{made.single}.sex_again")).value == "status"
    assert results_answer_first(app)  # nothing to run until a value is marked
    _by_key(app.multiselect, _ck(made.root, f"compare.values.{made.single}.sex_again")).select("included").run()
    _ok(app)
    assert "--sampling column --sampling-column status --sampling-value included" in _command(app)
    # A split with no column of its own: no marked part to offer.
    plain = types.SimpleNamespace(name=kr.SPLIT, columns={})
    monkeypatch.setattr(cache, "split_summaries", lambda root, filesystem=None: [plain])
    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again")
    assert len(_by_key(app.radio, _ck(made.root, f"compare.sampling.{made.single}.sex_again")).options) == 2


def results_answer_first(app) -> bool:
    from riseup.viz.views import results as results_view

    return results_view.ANSWER_FIRST_WORDS in _texts(app) and not any("compare_clusters" in c.value for c in app.code)


def test_the_studys_own_label_file_is_read_above_and_gets_no_form(made):
    from riseup.viz.views import results as results_view

    app = _open(made.root, made.single)  # opens on the experiment's own label file
    assert results_view.OWN_LABELLING_WORDS.format(file=kr.LABELLING) in _texts(app)
    assert not any(r.key == _ck(made.root, f"compare.sampling.{made.single}.{kr.LABELLING}") for r in app.radio)


def test_a_comparison_is_checked_by_its_dry_run_then_launched_as_the_page_shows_it(made, monkeypatch):
    """The check's outcome (``funnel``, ``bytes_to_read``) is said before the launch; a comparison already kept is
    said so and not launched again. Nothing runs: the dry run and the launch are stood in for."""
    from riseup.viz.views import results as results_view

    checked, launched = [], []
    state = {"state": "absent"}

    def run_now(runner, argv, *, timeout, module=None):
        checked.append((runner, list(argv)))
        return jobs.Finished(exit_code=0, output="the plan", errors="", outcome={
            "comparison_id": "cc-0123456789abcdef", "state": state["state"],
            "funnel": {"in_file": 36, "clustered": 12, "on_side": 12}, "bytes_to_read": 2048})

    monkeypatch.setattr(jobs, "run_now", run_now)
    monkeypatch.setattr(jobs, "launch", lambda runner, argv, **kw: launched.append((runner, list(argv), kw)))
    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again", "all")
    shown = _command(app)
    _by_key(app.button, _ck(made.root, f"compare.check.{made.single}")).click().run()
    _ok(app)
    [(runner, argv)] = checked
    assert runner == "compare_clusters" and argv[-1] == "--dry-run"
    texts = _texts(app)
    assert "**Who could be read**: 36 people hold a category in `sex_again`" in texts and "It reads" in texts
    _by_key(app.button, _ck(made.root, f"compare.launch.{made.single}")).click().run()
    _ok(app)
    [(runner, argv, kw)] = launched
    assert runner == "compare_clusters" and argv == checked[0][1][:-1] and kw["command"] == shown
    # Already kept: said, and nothing more to launch.
    state["state"] = "complete"
    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again", "all")
    _by_key(app.button, _ck(made.root, f"compare.check.{made.single}")).click().run()
    _ok(app)
    assert results_view.ALREADY_KEPT_WORDS in _texts(app)
    assert not any(b.key == _ck(made.root, f"compare.launch.{made.single}") for b in app.button)


def test_a_governed_root_shows_the_comparison_command_only(made, monkeypatch):
    from riseup.dashboard import pane

    monkeypatch.setattr(guards, "is_governed_root", lambda r: True)
    app = _compare_with(_open(made.root, made.single), made.root, made.single, "sex_again", "all")
    assert "--sampling population" in _command(app) and pane.GOVERNED_WORDS in _texts(app)
    keys = {b.key for b in app.button}
    assert _ck(made.root, f"compare.check.{made.single}") not in keys
    assert _ck(made.root, f"compare.launch.{made.single}") not in keys


def _kept_comparisons(made, analysis_id: str | None = None) -> list[dict]:
    """Two comparison records of the single-split clustering (or of ``analysis_id``), as their reader returns them,
    newest first: one drawn from the population, and one under case-control whose label file has changed since. Their
    readings are in the record's order of its models."""
    from riseup.analysis.io import results as results_io

    analysis_id = analysis_id or made.single
    record = results_io.read_record(made.root, analysis_id)
    rungs = list((record.get("overall_choice") or {}).get("rungs") or record.get("described") or {})
    cells = [{"cluster": 0, "state": "F", "n": 5}, {"cluster": 0, "state": "M", "n": 1},
             {"cluster": 1, "state": "F", "n": 1}, {"cluster": 1, "state": "M", "n": 5}]

    def overlap(**fields):
        return {"contingency": cells, "class_mix": {"F": 6, "M": 6}, "ami": None, "ari": None, "enrichment": [],
                "column_shares": [], "odds_ratios": [], "n_keys": 12, "n_mixed": 0, "n_unlabelled": 0, "n_read": 12,
                "n_participants": 12, "participants_by_state": {"F": 6, "M": 6}, "note": None, "n_people": 12,
                "n_split": 0, "read_per": "participant", "n_representative": None, **fields}

    common = {"kind": "cluster_comparison", "analysis_id": analysis_id, "task": "trait_unsupervised",
              "experiment": "single", "protocol": "single_split", "units_hash": "u", "labelling": "sex_again",
              "label_source_version": "v1", "labelling_mode": "session", "side": "evaluate",
              "funnel": {"in_file": 36, "clustered": 12, "on_side": 12}, "notes": [], "software": {},
              "bootstrap": {"n": 20, "seed": 0, "alpha": 0.05}}
    population = {**common, "comparison_id": "cc-00000000000000a1", "created": "2026-11-20T15:00:00+00:00",
                  "sampling": "population", "representative": "all", "reference_category": None,
                  "readings": [{"rung": r, "model": r, "fold": 0, "overlap": overlap(
                      ami=0.4, ari=0.3, ami_interval=[0.1, 0.6], ari_interval=[0.05, 0.5],
                      enrichment=[{"cluster": 0, "class": "F", "n": 5, "n_cluster": 6, "share": 5 / 6,
                                   "odds_ratio": 25.0}])} for r in rungs],
                  "scores": [{"rung": r, "fold": "all", "metric": m, "value": v, "ci_low": lo, "ci_high": hi,
                              "n_participants": 12}
                             for r in rungs for m, v, lo, hi in (("ami", 0.4, 0.1, 0.6), ("ari", 0.3, 0.05, 0.5))],
                  "label_file": "current", "stale": False}
    case_control = {**common, "comparison_id": "cc-00000000000000b2", "created": "2026-11-20T14:00:00+00:00",
                    "sampling": "case-control", "representative": None, "reference_category": "M", "scores": [],
                    "readings": [{"rung": r, "model": r, "fold": 0, "overlap": overlap(
                        note=results_view_note(),
                        column_shares=[{"cluster": c, "category": k, "n": n, "n_category": 6, "share": n / 6}
                                       for c, k, n in ((0, "F", 5), (0, "M", 1), (1, "F", 1), (1, "M", 5))],
                        odds_ratios=[{"cluster": 0, "category": "F", "reference": "M", "a": 5, "b": 1, "c": 1, "d": 5,
                                      "odds_ratio": 25.0, "ci_low": 1.2, "ci_high": 520.0},
                                     {"cluster": 1, "category": "F", "reference": "M", "a": 1, "b": 5, "c": 5, "d": 1,
                                      "odds_ratio": 0.04, "ci_low": 0.002, "ci_high": 0.8}])} for r in rungs],
                    "label_file": "changed", "stale": True}
    return [population, case_control]


def results_view_note() -> str:
    from riseup.viz.views import results as results_view

    return results_view.NO_REPRESENTATIVE_GROUPING


def test_the_comparisons_kept_are_listed_from_their_records_newest_first(made, monkeypatch):
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    kept = _kept_comparisons(made)
    asked = []
    monkeypatch.setattr(readers, "cluster_comparisons",
                        lambda root, analysis_id, *, filesystem=None: asked.append(analysis_id) or kept, raising=False)
    app = _open(made.root, made.single)
    assert made.single in asked
    picker = _by_key(app.selectbox, _ck(made.root, f"kept.{made.single}"))
    assert picker.options == [results_view.comparison_label(c) for c in kept]
    assert picker.options[1].endswith("the label file has changed since")
    texts = _texts(app)
    assert results_view.CHOOSES_NOTHING_WORDS in texts
    assert "**Who could be read**: 36 people hold a category in `sex_again`" in texts
    # AMI and ARI, the experiment's own choice first and marked, no best model marked.
    chosen = results_io.read_record(made.root, made.single)["overall_choice"]["chosen"]
    table = _frame(app, {results_view.CHOICE_COLUMN, "AMI", "ARI"})
    assert table["model"].iloc[0] == chosen and table[results_view.CHOICE_COLUMN].iloc[0] == results_view.CHOICE_MARK
    assert "best" not in table.columns
    assert table["AMI interval"].iloc[0] == "0.100 to 0.600"
    # The model's reading: who it read, the table of who is where, and each cluster against the rest.
    assert "Of the 12 people of this file this model put in clusters, 12 are read" in texts
    assert int(_frame(app, {"F", "M"})[["F", "M"]].to_numpy().sum()) == 12
    assert _frame(app, {"odds ratio against the other clusters"})["people"].tolist() == [5]
    # An odds ratio written as text, right-aligned as the numbers beside it are.
    assert _columns(app, "odds ratio against the other clusters")["odds ratio against the other clusters"] == \
        {"alignment": "right", "type_config": {"type": "text"}}
    # The older one: case-control, its label file changed since.
    picker.set_value(kept[1]["comparison_id"]).run()
    _ok(app)
    texts = _texts(app)
    assert results_view.label_file_words(kept[1]) in "\n".join(w.value for w in app.warning)
    assert "**AMI and ARI are not computed**" in "\n".join(i.value for i in app.info)
    assert not any(results_view.CHOICE_COLUMN in d.value.columns for d in app.dataframe)
    odds = _frame(app, {"odds ratio", "95% interval", "against"})
    assert odds["against"].tolist() == ["M", "M"] and odds["95% interval"].iloc[0] == "1.200 to 520.000"
    # The four counts two to a cell, in this cluster / in the others; the odds ratio and the counts right-aligned.
    category, against = results_view.ODDS_RATIO_COUNT_COLUMNS
    assert odds[category].tolist() == ["5 / 1", "1 / 5"] and odds[against].tolist() == ["1 / 5", "5 / 1"]
    config = _columns(app, "odds ratio")
    for column in ("odds ratio", category, against):
        assert config[column] == {"alignment": "right", "type_config": {"type": "text"}}
    assert "95% interval" not in config
    assert _frame(app, {"F", "M"}).shape[0] >= 2
    assert results_view.ODDS_RATIO_WORDS.format(reference="M") in texts and results_view.SHARES_WORDS in texts
    assert "significant" not in texts.lower()


def test_under_describe_who_is_where_opens_on_the_first_model_that_is_not_the_trivial_baseline(made, monkeypatch):
    """Describe chooses no model, and a kept comparison's table of who is in which cluster opened on the trivial
    baseline, listed first, so the first clusters a reader saw were drawn at random. Both pickers, the instant table's
    and a kept comparison's, open by the one rule (``detail_first``) on the first model that is not the baseline."""
    from riseup.analysis.io import results as results_io

    record = results_io.read_record(made.root, made.descriptive)
    assert not (record.get("overall_choice") or {}).get("chosen")  # Describe chooses nothing
    roles = {r: info["role"] for r, info in record["described"].items()}
    kept = _kept_comparisons(made, made.descriptive)
    monkeypatch.setattr(readers, "cluster_comparisons",
                        lambda root, analysis_id, *, filesystem=None: kept, raising=False)
    app = _open(made.root, made.descriptive)
    instant = _by_key(app.selectbox, f"riseup.results.clusters.table_rung.{made.descriptive}.{made.root}")
    picked = _by_key(app.selectbox, _ck(made.root, f"kept_rung.{made.descriptive}.{kept[0]['comparison_id']}"))
    assert picked.options[0] == "dummy" and roles["dummy"] == "reference"  # listed first, as the record lists it
    for box in (instant, picked):
        assert "dummy" in box.options
        assert box.value == next(r for r in box.options if roles[r] != "reference")


def test_a_comparison_is_checked_run_and_listed_with_its_numbers_by_the_real_runner(made, home):
    """End to end on the Describe experiment (read on everyone, in sample): drawn from the population, then
    case-control, each checked by ``riseup.run.compare_clusters --dry-run``, launched from the page and finished; both
    are then listed, newest first, the first with AMI and ARI exactly as recorded, the second with its odds ratios."""
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    def compare(answer: str) -> jobs.RunRecord:
        app = _compare_with(_open(made.root, made.descriptive), made.root, made.descriptive, "sex_again", answer)
        _by_key(app.button, _ck(made.root, f"compare.check.{made.descriptive}")).click().run()
        _ok(app)
        assert "**Who could be read**" in _texts(app) and "It reads" in _texts(app)
        _by_key(app.button, _ck(made.root, f"compare.launch.{made.descriptive}")).click().run()
        _ok(app)
        record = jobs.latest_for(str(made.root), "compare_clusters")
        assert record is not None and f"--sampling {'population' if answer == 'all' else 'case-control'}" in \
            record.command
        jobs.wait(record, timeout=600)
        assert jobs.outcome(record)["exit_code"] == 0, jobs.tail(record)
        st.cache_data.clear()
        return record

    compare("all")
    compare("none")
    kept = readers.cluster_comparisons(made.root, made.descriptive)
    assert [c["sampling"] for c in kept] == ["case-control", "population"]  # newest first
    app = _open(made.root, made.descriptive)
    texts = _texts(app)
    assert "finished: it is listed below" in texts
    picker = _by_key(app.selectbox, _ck(made.root, f"kept.{made.descriptive}"))
    assert picker.options == [results_view.comparison_label(c) for c in kept]
    # The newest, case-control: no AMI or ARI, its odds ratios against the file's first category, in sample.
    assert "**AMI and ARI are not computed**" in "\n".join(i.value for i in app.info)
    odds = _frame(app, {"odds ratio", "95% interval", "against"})
    # The reading the page opens on: Describe chooses nothing, so the first model that is not the trivial baseline.
    record = results_io.read_record(made.root, made.descriptive)
    readings = results_view.readings_of(kept[0], record)
    rungs = list(dict.fromkeys(str(r["rung"]) for r in readings))
    opened = rungs[results_view.detail_first(rungs, record)]
    first = next(r for r in readings if str(r["rung"]) == opened)["overlap"]
    assert odds["odds ratio"].tolist() == [results_view.ratio_words(r["odds_ratio"]) for r in first["odds_ratios"]]
    category, _ = results_view.ODDS_RATIO_COUNT_COLUMNS
    assert odds[category].tolist() == [f"{r['a']:,} / {r['b']:,}" for r in first["odds_ratios"]]
    assert results_view.IN_SAMPLE_WORDS in texts
    # The older, drawn from the population: AMI and ARI as recorded.
    picker.set_value(kept[1]["comparison_id"]).run()
    _ok(app)
    table = _frame(app, {results_view.CHOICE_COLUMN, "AMI", "ARI"})
    scores = pd.DataFrame(kept[1]["scores"])
    for row in table.itertuples(index=False):
        mine = scores.loc[(scores["rung"] == row.model) & (scores["metric"] == "ami"), "value"]
        assert row.AMI == pytest.approx(float(mine.iloc[0]), abs=1e-12)
    assert set(table[results_view.CHOICE_COLUMN]) == {""}  # Describe chooses nothing
    assert results_view.BASELINE_CHECK_WORDS in _texts(app)  # its trivial baseline is read, as a check


# --- a kept model's explanations --------------------------------------------------------------------


@pytest.fixture(scope="module")
def supervised(tmp_path_factory):
    return ar.supervised_root(tmp_path_factory.mktemp("analyse-explain"))


def _rung(app, root, analysis_id: str, rung: str) -> AppTest:
    _by_key(app.selectbox, f"riseup.results.rung.{analysis_id}.{root}").select(rung).run()
    return _ok(app)


def test_a_kept_model_points_to_the_explain_tab_and_offers_no_explanation_here(supervised, monkeypatch):
    from riseup.viz.views import model as model_view

    monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, "1")
    root, analysis_id = supervised
    app = _rung(_open(root, analysis_id), root, analysis_id, "hgb")
    texts = _texts(app)
    assert "What this model relies on is on the **Explain** tab." in texts
    assert "Explain this model" not in texts and "What this model relies on**" not in texts
    keys = {w.key for w in (*app.button, *app.multiselect, *app.radio, *app.selectbox)}
    assert not [k for k in keys if k and ".explain." in k], keys


@pytest.fixture(scope="module")
def case_control(tmp_path_factory):
    """The supervised root's people under case-control: the task names no representative sample (``representative``
    ``None``), so nothing that depends on how common each class is may be read."""
    from riseup import experiments

    base = tmp_path_factory.mktemp("results-case-control")
    root = kr.write_root(base / "root")
    kr.build_features(root)
    task = {**kr.TASK, "representative": None}
    path = kr.spec(base / "specs", rungs={"logreg": ar.SUPERVISED["logreg"]}, task=task, metrics=("auroc",),
                   name="case_control.json")
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def test_a_calibration_curve_is_drawn_for_people_drawn_from_the_population_and_not_under_case_control(
        supervised, case_control):
    """Drawn from the population, the curve and its bins; under case-control, no curve and the page says why, as no
    Brier score is reported (``analysis.experiment.prevalence_rows`` decides; the tab only shows)."""
    from riseup.viz.views import results as results_view

    root, analysis_id = supervised
    app = _rung(_open(root, analysis_id), root, analysis_id, "logreg")
    assert [s for s in app.slider if s.label == "Bins"]
    assert "No calibration curve" not in _texts(app)
    root, analysis_id = case_control
    app = _rung(_open(root, analysis_id), root, analysis_id, "logreg")
    assert not [s for s in app.slider if s.label == "Bins"]
    assert results_view.calibration_not_drawn_words(None, kr.POSITIVE) in _texts(app)


@pytest.fixture(scope="module")
def voted(tmp_path_factory):
    """The supervised root's logreg deciding by a vote of its windows at a fixed 0.5 (a representative sample, so only
    the vote keeps the curve undrawn)."""
    from riseup import experiments

    base = tmp_path_factory.mktemp("results-vote")
    root = kr.write_root(base / "root")
    kr.build_features(root)
    path = kr.spec(base / "specs", rungs={"logreg": ar.SUPERVISED["logreg"]}, metrics=("auroc", "recall"),
                   threshold_policy={"policy": "fixed", "value": 0.5}, name="vote.json",
                   level_aggregation={"units": "majority_vote", "blocks": "mean"})
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def test_under_a_vote_no_calibration_curve_is_drawn_and_the_page_says_why(voted):
    """A vote's scores are shares of windows, not probabilities: no curve, no bins, and the reason
    (``viz.views.results.vote_calibration_words`` decides; the tab only shows)."""
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    root, analysis_id = voted
    app = _rung(_open(root, analysis_id), root, analysis_id, "logreg")
    assert not [s for s in app.slider if s.label == "Bins"]
    record = results_io.read_record(root, analysis_id)
    assert results_view.vote_calibration_words(record, kr.POSITIVE) in _texts(app)


# --- under nested cross-validation -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nested(tmp_path_factory):
    return ar.nested_supervised_root(tmp_path_factory.mktemp("analyse-nested"))


def test_under_nested_cv_the_choice_and_the_kept_model_are_said_in_the_pages_words(nested):
    """The choice says which model each round chose, the score said as the average it is; the record's sentences
    are said in the page's words, never as the runner prints them; the kept model's paragraph names no part of the
    code."""
    from riseup.analysis.io import results as results_io
    from riseup.viz.views import results as results_view

    root, analysis_id = nested
    app = _open(root, analysis_id)
    choice = results_io.read_record(root, analysis_id)["overall_choice"]
    texts = _texts(app)
    assert results_view.choice_words(choice) in texts
    assert "Round by round, each round choosing on its own: " in texts and "averaged over the 3 rounds" in texts
    for printed in ("no permutation control was run for this task", "(b)'s row", "on the selection data",
                    "each outer round's select part", "the rung chosen"):
        assert printed not in texts, printed
    app = _rung(app, root, analysis_id, "logreg")
    kept = [c.value for c in app.caption if c.value.startswith("This kept model")]
    assert kept and kept[0].startswith("This kept model was trained on everyone in the split")
    words = "\n".join([*kept, *(m.value for m in app.markdown if m.value.startswith("Fitted as"))])
    for internal in ("nested_cv", "final round", "rung", "leaderboard (b)", "inner holdout", "select parts",
                     "mean_probability"):
        assert internal not in words, internal


def test_each_model_in_detail_opens_on_the_choice_and_a_floor_is_not_said_to_have_had_a_setting_chosen(nested):
    """The section opens on the model chosen, not the first one listed, and the floor's kept model never reads "Its
    setting was chosen on every model-selection fold", a floor having no setting."""
    from riseup.analysis.io import results as results_io

    root, analysis_id = nested
    app = _open(root, analysis_id)
    chosen = results_io.read_record(root, analysis_id)["overall_choice"]["chosen"]
    model = _by_key(app.selectbox, f"riseup.results.rung.{analysis_id}.{root}")
    assert list(model.options).index(chosen) > 0  # the choice is not simply the first listed
    assert model.value == chosen
    app = _rung(app, root, analysis_id, "prior")
    [kept] = [c.value for c in app.caption if c.value.startswith("This kept model")]
    assert "setting" not in kept and "cautious" not in kept
    app = _rung(app, root, analysis_id, "logreg")
    [kept] = [c.value for c in app.caption if c.value.startswith("This kept model")]
    assert "setting" not in kept  # one fixed setting: nothing was chosen for it either


def test_under_nested_cv_each_score_shows_the_interval_across_the_parts_beside_its_people_interval(nested):
    """Beside each pooled score's people interval, the interval across the held-out parts: Nadeau and Bengio's
    corrected interval of the parts' own scores, computed when the record is read, at the record's level; the people
    interval as the results hold it; the caption says what each counts. Read on the Brier score, whose parts differ:
    on this root every part ranks its people perfectly (AUROC 1, and the trivial baseline's 0.5), so the AUROC's
    parts all agree and its table shows no interval across them."""
    from riseup.analysis import bootstrap
    from riseup.analysis.io import results as results_io
    from riseup.experiments import results as experiment_results
    from riseup.viz.views import results as results_view

    root, analysis_id = nested
    app = _open(root, analysis_id)
    assert results_view.POOLED_INTERVAL_WORDS.strip() in _texts(app)
    low, high = results_view.ACROSS_PARTS_COLUMNS
    table = _frame(app, {low, high, *results_view.INTERVAL_COLUMNS, results_view.metric_name("brier")})
    ranked = _frame(app, {*results_view.INTERVAL_COLUMNS, results_view.metric_name("auroc")})
    assert low not in ranked.columns and high not in ranked.columns
    columns = list(table.columns)
    assert columns.index(low) == columns.index(results_view.INTERVAL_COLUMNS[1]) + 1
    found = results_io.read_experiment(root, analysis_id)
    results = found.results
    level = experiment_results.record_level(found.record)
    brier = results.loc[(results["metric"] == "brier") & (results["analysis"] == "unmatched")
                        & (results["stratum"] == results_view.HEADLINE_STRATA[True])]
    for rung in ("logreg", "logreg_kept"):
        mine = brier.loc[brier["rung"] == rung]
        parts = mine.loc[mine["fold"] != "all", "value"].to_numpy(dtype=float)
        assert len(set(parts.tolist())) > 1  # the parts differ, so the interval exists
        pooled = mine.loc[mine["fold"] == "all"].iloc[0]
        expected = bootstrap.corrected_t_interval(parts, level)
        [row] = table.loc[table["model"] == rung].itertuples(index=False)
        shown = dict(zip(columns, row))
        assert (shown[low], shown[high]) == pytest.approx(expected, abs=1e-12)
        # The people interval is the stored one.
        assert (shown[results_view.INTERVAL_COLUMNS[0]], shown[results_view.INTERVAL_COLUMNS[1]]) == pytest.approx(
            (pooled["ci_low"], pooled["ci_high"]), abs=1e-12)
    for name in results_view.ACROSS_PARTS_COLUMNS:
        assert name in style.RESULTS_COLUMNS  # a header and a width, as the people interval's


def test_under_a_single_split_no_interval_across_parts_is_shown(supervised):
    """One round, nothing pooled: the people interval alone, and no words of the other."""
    from riseup.viz.views import results as results_view

    root, analysis_id = supervised
    app = _open(root, analysis_id)
    assert any(results_view.INTERVAL_COLUMNS[0] in d.value.columns for d in app.dataframe)
    assert not [d for d in app.dataframe if set(results_view.ACROSS_PARTS_COLUMNS) & set(d.value.columns)]
    texts = _texts(app)
    assert "Nadeau" not in texts and "across the parts" not in texts


def test_results_on_everyone_are_named_by_the_stratum_analysis_declares(supervised):
    """The headline's stratum is read against ``analysis.evaluate.STRATUM_ALL``, its one definition, never a literal:
    in the tab, in ``experiments.results`` (which reads it) and in ``viz.views.results`` (which words it)."""
    import ast
    import inspect

    from riseup.dashboard.tabs import results
    from riseup.experiments import results as experiment_results
    from riseup.viz.views import results as results_view

    root, analysis_id = supervised
    assert "**: everyone scored" in _texts(_open(root, analysis_id))
    for module in (results, experiment_results, results_view):
        spelled = [ast.unparse(n) for n in ast.walk(ast.parse(inspect.getsource(module)))
                   if isinstance(n, ast.Compare)
                   and any(isinstance(o, ast.Constant) and o.value == "all" for o in (n.left, *n.comparators))]
        assert not spelled, (module.__name__, spelled)


def test_the_stranger_root_opens_results_and_says_what_is_missing(tmp_path):
    app = _open(fx.write_root(tmp_path / "nk"))
    assert "No experiment is recorded on this dataset yet" in _texts(app)
    assert "**Study design**" in _texts(app) and "**Models**" in _texts(app)


def test_results_shows_experiments_only_with_no_view_of_applied_models(tmp_path):
    """Testing a kept model on another dataset left the dashboard: Results draws no tabs of its
    own (the only ones are the app's strip), no word of applied models, and its introduction."""
    from riseup.viz.views import results as results_view

    app = _open(fx.write_root(tmp_path / "nk"))
    assert [t.label for t in app.tabs] == list(navigation.shown_titles())
    texts = _texts(app)
    assert results_view.INTRO in [c.value for c in app.caption]
    assert "Applied models" not in texts and "applied to this dataset" not in texts


# --- a readout of a frozen foundation model --------------------------------------------------------------


@pytest.fixture(scope="module")
def readout(tmp_path_factory) -> tuple[pathlib.Path, str]:
    return ar.readout_root(tmp_path_factory.mktemp("results-readout"))


#: The readout's name on the page, as ``viz.views.readouts.names`` gives it from the fake's card and the learner.
READOUT_NAME = "Fake with a logistic regression readout (probe)"


def _no_hr_on(subset: str) -> int:
    """How many of the people with no heart rate the readout root's split puts on ``subset``."""
    return sum(kr.SUBSET_OF_PART[kr.part_of(kr.people().index(pid))] == subset for pid in ar.NO_HR)


def test_a_readout_is_a_row_of_the_same_tables_named_from_its_card(readout):
    """Recognised from what its record says it read: the rung is called ``probe``; the feature model beside it
    (``steps_logreg``, a logistic regression too) keeps its own name. Its *people* are fewer by those it gave no
    score."""
    root, analysis_id = readout
    app = _open(root, analysis_id)
    tables = [d.value for d in app.dataframe if {"model", "people", "scored on"} <= set(d.value.columns)]
    assert tables
    for table in tables:
        assert READOUT_NAME in set(table["model"]) and {"prior", "steps_logreg"} <= set(table["model"])
        people = table.loc[table["scored on"] == "evaluation set"].set_index("model")["people"]
        assert people["prior"] - people[READOUT_NAME] == _no_hr_on("task_evaluate") == 2
    every = next(d.value for d in app.dataframe if "settings tried" in d.value.columns)
    # Every model by its name in its experiment, as the tables above name it; the control's by the readout's.
    assert READOUT_NAME in set(every["model"]) and "steps_logreg" in set(every["model"])
    assert "Fake with a logistic regression readout (probe_permuted)" in set(every["model"])
    assert READOUT_NAME in next(c for c in [m.value for m in app.markdown] if c.startswith("**The choice**"))


def test_under_the_results_the_people_a_readout_gave_no_score_are_counted_as_the_experiment_counted_them(readout):
    """Said once, for the model: never for each draw of its permutation control (two draws here), whose rows are
    still named as the readout they copy. *Each model in detail* opens on the experiment's choice, and says it beside
    the readout's curves when that is the readout; it is turned to another model here, so the count is the results'
    own."""
    root, analysis_id = readout
    app = _rung(_open(root, analysis_id), root, analysis_id, "steps_logreg")
    said = [c.value for c in app.caption if "no score from this model" in c.value]
    assert said == [f"**Fake with a logistic regression readout** (probe): {_no_hr_on('task_evaluate')} people in "
                    f"the evaluation set and {_no_hr_on('task_select')} in the model-selection set have no score from "
                    "this model, because Fake could not read their windows; its numbers are over the others."]
    named = {m for d in app.dataframe if {"model", "is"} <= set(d.value.columns) for m in d.value["model"]}
    draws = {m for m in named if "(probe_permuted" in m}
    assert draws and all(m.startswith("Fake with a logistic regression readout (probe_permuted") for m in draws)
    # The control is one row in each results table, the mean over its draws, said once above the tables.
    from riseup.viz.views import results as results_view

    assert "Fake with a logistic regression readout (probe_permuted), the mean over its draws" in named
    assert not any("@seed" in m for m in named)
    assert [c.value for c in app.caption].count(results_view.DRAWS_WORDS) == 1


def test_a_kept_model_says_nothing_of_explaining_it_where_the_explain_tab_is_not_shown(readout):
    """Neither the line and button to the tab, nor why a readout is not explained: without the tab, no answer to a
    question nobody asked."""
    from riseup.viz.views import readouts as readouts_view

    root, analysis_id = readout
    app = _open(root, analysis_id)
    for rung in ("probe", "steps_logreg"):
        app = _rung(app, root, analysis_id, rung)
        assert "**The kept model**" in _texts(app)
        assert "Explain" not in _texts(app) and "relies on" not in _texts(app)
        assert readouts_view.EXPLAIN_WORDS.format(model="Fake") not in [c.value for c in app.caption]
        assert navigation.button_key(navigation.EXPLAIN, f"results_kept_{rung}") not in {b.key for b in app.button}


def test_a_readouts_kept_model_says_why_it_is_not_explained_and_offers_no_way_to_the_explain_tab(
        readout, monkeypatch):
    """Results points to the Explain tab only where that tab explains the model, by the rule it refuses on
    (``viz.views.explain.not_explained_words``): a readout's kept model says why instead; a feature model beside it
    keeps the line and its button."""
    from riseup.viz.views import model as model_view
    from riseup.viz.views import readouts as readouts_view

    monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, "1")
    root, analysis_id = readout
    app = _rung(_open(root, analysis_id), root, analysis_id, "probe")
    assert readouts_view.EXPLAIN_WORDS.format(model="Fake") in [c.value for c in app.caption]
    assert "on the **Explain** tab" not in _texts(app)
    assert navigation.button_key("Explain", "results_kept_probe") not in {b.key for b in app.button}
    app = _rung(app, root, analysis_id, "steps_logreg")
    assert "What this model relies on is on the **Explain** tab." in _texts(app)
    assert navigation.button_key("Explain", "results_kept_steps_logreg") in {b.key for b in app.button}


# --- every cohort: the synthetic All of Us root ----------------------------------------------------------


@pytest.fixture(scope="module")
def aou(tmp_path_factory) -> tuple[pathlib.Path, str]:
    return ar.aou_root(tmp_path_factory.mktemp("results-aou"), readout=True)


def test_on_all_of_us_an_experiment_is_read_with_nothing_that_needs_sessions(aou):
    root, analysis_id = aou
    app = _open(root, analysis_id)
    texts = _texts(app)
    assert "**Results on area under the ROC curve (AUROC)**" in texts and "**The choice**" in texts
    assert "**People holding more than one label**: none" in texts
    assert "session" not in texts.lower() and "visit" not in texts.lower()
    labels = [w.label for w in (*app.selectbox, *app.radio, *app.multiselect, *app.slider)]
    assert not [label for label in labels if "session" in label.lower() or "visit" in label.lower()], labels
    assert [t.label for t in app.tabs] == list(navigation.shown_titles())  # an experiment drawn, and no view of its own


def test_on_all_of_us_a_readout_gives_the_people_with_no_heart_rate_sensor_no_score_and_says_so(aou):
    """Some synthetic All of Us people have no heart-rate sensor, so the fake reading steps and heart rate gives their
    windows no vector: the page counts them as the experiment did, the people on task_evaluate whose every row of
    the readout has no score."""
    from riseup.experiments import readers

    root, analysis_id = aou
    rows = readers.scored_rows(root, analysis_id)
    mine = rows.loc[((rows["rung"] == "probe") & (rows["task_set"] == "task_evaluate")).to_numpy(dtype=bool)]
    scored = mine.groupby(mine["participant_id"].astype(str))["value"].apply(lambda v: v.notna().any())
    n_unscored = int((~scored).sum())
    app = _open(root, analysis_id)
    tables = [d.value for d in app.dataframe if {"model", "people"} <= set(d.value.columns)]
    assert all(READOUT_NAME in set(t["model"]) for t in tables if "scored on" in t.columns)
    said = " ".join(c.value for c in app.caption if "no score from this model" in c.value)
    assert n_unscored > 0  # the generator's seed puts people with no sensor on task_evaluate (2 of them)
    assert f"{n_unscored:,} {'person' if n_unscored == 1 else 'people'} in the evaluation set" in said
    assert "session" not in said.lower()


# --- what the experiment found: every metric, and the people holding more than one label -------------------


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """The episodic root (``tests/models/_episodic``), scored per recording session: half its people hold two
    states, one per session, and are kept with the warning; a few seconds."""
    from riseup import experiments
    from tests.models import _episodic

    base = tmp_path_factory.mktemp("results-mixed")
    root = _episodic.write_episodic_root(base / "root", n_people=24)
    rungs = {"prior": {"model": "dummy_prior", "sources": []},
             "calendar": {"model": "hgb", "params": {"max_iter": 20, "early_stopping": False},
                          "sources": ["calendar"]}}
    (base / "specs").mkdir()
    path = _episodic.experiment_spec(base / "specs", rungs=rungs, name="mixed.json")
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def _markdowns(app) -> list[str]:
    return [str(m.value) for m in app.markdown]


def test_the_people_holding_more_than_one_label_are_counted_beside_the_result(mixed):
    from riseup.analysis.io import results as results_io

    root, analysis_id = mixed
    several = results_io.read_record(root, analysis_id)["several_states"]
    assert several["n_in_several_states"] > 0  # the fixture's point
    app = _open(root, analysis_id)
    marks = _markdowns(app)
    count = (f"**People holding more than one label**: {several['n_in_several_states']:,} of the "
             f"{several['n_people']:,} people in this analysis.")
    [where] = [i for i, m in enumerate(marks) if m.startswith(count)]
    first_result = next(i for i, m in enumerate(marks) if m.startswith("**Results on "))
    assert where < first_result  # beside the result, above its tables
    assert several["warning"] in "\n".join(w.value for w in app.warning)  # and the full list below, as before


def test_a_record_with_nobody_in_several_states_says_so_beside_the_result(supervised):
    root, analysis_id = supervised
    assert ("**People holding more than one label**: none; everyone in this analysis holds one throughout."
            in _markdowns(_open(root, analysis_id)))


def test_every_metric_the_experiment_reports_is_shown_the_selection_metric_first(supervised):
    from riseup.analysis.io import results as results_io

    root, analysis_id = supervised
    spec = results_io.read_record(root, analysis_id)["spec"]
    assert spec["selection"]["metric"] == "auroc" and spec["metrics"]["report"] == ["auroc", "brier"]
    app = _open(root, analysis_id)
    headings = [m for m in _markdowns(app) if m.startswith("**Results on ")]
    assert [h.split("**")[1] for h in headings] == ["Results on area under the ROC curve (AUROC)",
                                                         "Results on Brier score"]
    assert "higher is better; the choice was made on it" in headings[0] and "lower is better." in headings[1]
    for metric in ("area under the ROC curve (AUROC)", "Brier score"):  # each column named in the page's words
        table = _frame(app, {"model", "scored on", metric})
        assert set(table["model"]) == {"hgb", "logreg", "prior"}
    # Under each table, what its number can be held to: the AUROC's published scale, the Brier score's none.
    from riseup.viz.views import results as results_view

    captions = [c.value for c in app.caption]
    assert results_view.AUROC_SCALE in captions and results_view.scale_words("brier") in captions


# --- where an experiment's files are -----------------------------------------------------------------------------


def test_an_experiment_ends_with_where_its_files_are_from_their_writers(supervised):
    """The section's main lines are ``experiment_files``' words on ``places``' places; the folder names, with their
    codes, are in the expander, every training listed."""
    from riseup.experiments import places
    from riseup.viz.views import experiment_files as files_view

    root, analysis_id = supervised
    app = _open(root, analysis_id)
    assert [s.value for s in app.subheader][-1] == files_view.FILES_HEADING
    found = places.experiment_places(root, analysis_id)
    texts = _texts(app)
    for line in files_view.results_lines(found):
        assert line in texts, line
    codes = next(e for e in app.expander if e.label == files_view.CODES_LABEL)
    table = _frame(app, set(files_view.TABLE_COLUMNS))
    assert f"analysis/{analysis_id}/record.json" in set(table["folder or file"])
    # Every training is folded under its own label with the count, inside the codes' expander, closed at first.
    every = next(e for e in codes.expander if e.label == files_view.trainings_label(found))
    assert not every.proto.expanded and every.label == f"Every training folder ({len(found.trainings)})"
    assert len(every.dataframe[0].value) == len(found.trainings) > 0
    assert analysis_id not in "\n".join(files_view.results_lines(found))  # no code in the main lines


def test_a_clustering_ends_with_where_its_files_are_too(made):
    from riseup.viz.views import experiment_files as files_view

    app = _open(made.root, made.single)
    assert [s.value for s in app.subheader][-1] == files_view.FILES_HEADING
    assert "**The trained models**:" in _texts(app)


def test_forgetting_a_root_reads_where_an_experiments_files_are_again(tmp_path, monkeypatch):
    """An apply, an explanation, a rescore or an overwrite changes what the section says: ``cache.forget_root`` (and
    so ``forget_root_after_runs``) drops it with the root's other reads."""
    from riseup.dashboard import cache
    from riseup.experiments import places

    calls = []
    monkeypatch.setattr(places, "experiment_places", lambda *a, **k: calls.append(a) or len(calls))
    cache.experiment_places.clear()
    root = str(tmp_path)
    assert cache.experiment_places(root, "ex-" + "0" * 16) == cache.experiment_places(root, "ex-" + "0" * 16) == 1
    cache.forget_root(root)
    assert cache.experiment_places(root, "ex-" + "0" * 16) == 2


# --- a model that could not be scored on the model-selection data -------------------------------------------------


@pytest.fixture(scope="module")
def unscorable(tmp_path_factory) -> dict[str, tuple[pathlib.Path, str]]:
    """``tests.experiments._unscorable``'s records: ``gmm`` not scored in round 1 (``some_rounds``), and ``kmeans`` in
    round 0 with ``gmm`` in round 1, so nothing is chosen overall (``no_overall``)."""
    from tests.experiments import _unscorable as u

    base = u.base_root(tmp_path_factory.mktemp("unscorable") / "root")
    return {case: u.write_case(tmp_path_factory.mktemp(case), case, base=base) for case in ("some_rounds", "no_overall")}


def test_a_model_not_scored_in_a_round_is_said_once_left_out_of_every_reading_and_why(unscorable):
    from riseup.viz.views import results as results_view

    root, analysis_id = unscorable["some_rounds"]
    app = _open(root, analysis_id)
    warnings = [w.value for w in app.warning]
    assert any(w.startswith("**Not every model has results.** **gmm** could not be scored on the model-selection "
                            "data in round 1") for w in warnings), warnings
    captions = [c.value for c in app.caption]
    gmm_lines = [c for c in captions if c.startswith("gmm could not be scored")]
    assert gmm_lines == ["gmm could not be scored in round 1 (none of the 2 settings it tried could be scored: it put "
                         "these people all in one cluster, or each in a cluster of their own, where the silhouette is "
                         "undefined), so it did not compete there."]
    assert [c for c in captions if c.startswith("floor could not be scored")] == [
        "floor could not be scored in any of the 3 rounds (it gives no silhouette), so it did not compete."]
    texts = _texts(app)
    assert "rung gmm" not in texts and "has no selection score" not in texts
    assert "gmm tried 2 and 3 clusters; the rounds it could be scored in chose differently" in texts
    # The clusters pane leaves it out of every reading, and says so.
    assert "Not listed: gmm, which has no results" in texts
    sizes = _frame(app, {"model", "cluster 0"})  # the sizes, a column per cluster
    assert "gmm" not in set(sizes["model"].astype(str))
    picker = _by_key(app.selectbox, f"riseup.results.clusters.table_rung.{analysis_id}.{root}")
    assert "gmm" not in picker.options and "kmeans" in picker.options
    # Every setting tried says why the failed ones were not scored.
    trials = _frame(app, {results_view.WHY_COLUMN})
    failed = trials.loc[trials["status"] == results_view.TRIAL_STATUS_WORDS["failed"]]  # in words
    assert len(failed) and (failed["model"] == "gmm").all()
    assert failed[results_view.WHY_COLUMN].str.contains("where the silhouette is undefined").all()


def test_nothing_chosen_overall_is_said_in_words_with_both_models_left_out(unscorable):
    root, analysis_id = unscorable["no_overall"]
    app = _open(root, analysis_id)
    warning = next(w.value for w in app.warning if w.value.startswith("**Not every model has results.**"))
    assert "**gmm** could not be scored on the model-selection data in round 1" in warning
    assert "**kmeans** could not be scored on the model-selection data in round 0" in warning
    captions = [c.value for c in app.caption]
    assert any(c.startswith("Nothing was chosen overall: no model was scored on the model-selection data in every "
                            "round") for c in captions), captions
    assert "overall_choice@rounds" not in _texts(app)


def test_a_novelty_records_choice_is_labelled_across_detectors_and_no_other_is():
    """The Results tab hands the label of a choice across detectors (``models.novelty.experiment.ACROSS_DETECTORS``)
    to the words of a novelty record's choice and its line in the list of experiments; any other record's choice, or
    none, has no label, so its words are unchanged."""
    from riseup.dashboard.tabs import results as results_tab
    from riseup.models.novelty.experiment import ACROSS_DETECTORS

    novelty = {"units": {"task_kind": "novelty"}}
    assert readers.is_novelty(novelty) and not readers.is_clustering(novelty)
    assert results_tab._across_detectors(novelty) == ACROSS_DETECTORS
    for other in ({"units": {"task_kind": "binary"}}, {"units": {"task_kind": "clustering"}}, {}, None):
        assert results_tab._across_detectors(other) is None
        assert other is None or not readers.is_novelty(other)


# --- without the models extra ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("experiment", "heading", "part"),
                         [("supervised", "Each model in detail", "Reading each model in detail"),
                          ("made", "The clusters", "Reading the clusters")])
def test_without_the_models_extra_results_shows_what_was_found_and_says_what_to_install(request, experiment, heading,
                                                                                       part):
    """An experiment recorded where the extra is installed (a colleague's, say) and opened where it is not: the tables
    of what it found are drawn, the part reading its models back says what to install, and the page goes on to where
    its files are."""
    from riseup.viz.views import experiment_files as files_view
    from riseup.viz.views import machine as machine_view

    found = request.getfixturevalue(experiment)
    page = _light_install.draw(found.root if experiment == "made" else found[0], "Results")
    assert not page.errors
    assert ["What this experiment found", heading, files_view.FILES_HEADING] == page.subheaders[-3:]
    assert f"{part} {machine_view.NEEDS_MODELS_WORDS}" in page.warnings


def test_a_package_missing_from_any_other_install_is_raised_as_it_is():
    """What to install is said for the ``models`` extra's packages alone: installing it would not bring another."""
    with pytest.raises(ModuleNotFoundError, match="xgboost"), extras.needs_models("Reading each model in detail"):
        raise ModuleNotFoundError("No module named 'xgboost'", name="xgboost")
