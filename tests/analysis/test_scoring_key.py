"""The scoring key through ``riseup.analysis``.

Two promises are held here:

1. **At ``level: "participant"`` nothing moves.** The bootstrap's draws, the
   thresholds, the counts and the selection scores are bit-identical to what the
   code computed before the scoring key was added. The fingerprints
   below were computed by that code on the fixtures of this
   file; a second test shows the new stratum encoding gives the old draws. Since
   every aggregator's mean is ``first + mean(x - first)`` (``analysis.aggregate``,
   exact on a constant group), the
   ``binary`` case's cells moved in their last bits: under the plain mean that
   code took they are still :data:`BEFORE`'s, and :data:`EXACT_MEAN` pins them since.
2. **At ``level: "session"``** a person's sessions are scored once each, the
   participant stays the bootstrap's cluster, the stratum is the set of
   classes the person holds, and every count is of distinct people, none
   computed by subtraction.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import aggregate, balance as balance_mod, bootstrap, experiment, selection, thresholds
from riseup.models import schema
from riseup.models.tasks import spec as task_spec
from tests.analysis._rows import COLUMN_FORM, SCORING, scored_rows

# --- the fixtures the fingerprints were computed on ------------------------------------------


def _binary_rows():
    """Two rungs, three folds, nine people per class per fold, three units each; two kinds of control."""
    rng = np.random.default_rng(7)
    records = []
    for rung, lift in (("weak", 0.1), ("strong", 0.35)):
        for fold in range(3):
            for cls in ("case", "control"):
                for i in range(9):
                    pid = f"p{fold}-{cls}-{i}"
                    state = "present" if cls == "case" else ("control_b" if i % 2 else "control_a")
                    for _ in range(3):
                        value = min(1.0, rng.random() * 0.65 + (lift if cls == "case" else 0.0))
                        records.append({"rung": rung, "fold": fold, "participant_id": pid, "target": cls,
                                        "label_state": state, "value": value, "representative": i % 3 != 0})
    return scored_rows(records)


def _matched_rows():
    """Six sets per fold, each control reused by two sets; the unmatched reading of the same rows."""
    rng = np.random.default_rng(11)
    records = []
    for fold in range(2):
        for s in range(6):
            sid = 100 * fold + s
            for pid, role in [("c", "case"), (f"k{s}", "control"), (f"k{(s + 1) % 6}", "control")]:
                name = f"{pid}{s if role == 'case' else ''}-{fold}"
                for _ in range(2):
                    records.append({"analysis": "matched", "fold": fold, "set_id": sid, "participant_id": name,
                                    "role": role, "target": "case" if role == "case" else "control",
                                    "label_state": "present" if role == "case" else "control_b",
                                    "value": float(rng.random()), "representative": True})
    unmatched = [dict(r, analysis="unmatched", set_id=pd.NA, role=pd.NA) for r in records]
    return scored_rows(records + unmatched)


def _multiclass_rows():
    rng = np.random.default_rng(3)
    records = []
    for fold in range(2):
        for cls in ("a", "b", "c"):
            for i in range(5 + (cls == "a")):
                for out in ("a", "b", "c"):
                    records.append({"fold": fold, "participant_id": f"{cls}{i}-{fold}", "target": cls,
                                    "label_state": cls, "output": out, "value": float(rng.random()),
                                    "representative": i % 2 == 0})
    rows = scored_rows(records)
    total = rows.groupby(["fold", "participant_id"])["value"].transform("sum")
    return rows.assign(value=rows["value"] / total)


def _fingerprint(table: pd.DataFrame) -> str:
    """Every cell, floats exactly (``float.hex``), in a fixed row order.

    ``task_set`` (null on an experiment scored over outer folds, as every case here is) postdates
    the fingerprints and is left out, so they still compare every cell computed before it; so do
    leaderboard (b)'s marks, ``role`` and ``choice``, ``unmarked`` on rows scored outside an
    experiment's choice, as these are.
    """
    assert table["task_set"].isna().all()
    table = table.drop(columns="task_set")
    for column in ("role", "choice"):
        if column in table.columns:
            assert (table[column] == "unmarked").all(), column
            table = table.drop(columns=column)
    order = [c for c in ("rung", "rung_a", "analysis", "stratum", "metric", "fold") if c in table.columns]
    lines = []
    for row in table.sort_values(order).reset_index(drop=True).itertuples(index=False):
        lines.append("|".join(float(v).hex() if isinstance(v, float) else str(v) for v in row))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:20]


def _evaluate(rows, **kw):
    return experiment.evaluate(rows, progress=False, seed=0, **{**SCORING, **kw})


#: (results, paired) fingerprints computed by the code before this change. ``binary``'s were computed again when its
#: fixture's state names were renamed: a report group's name seeds its stratum's draws
#: (``bootstrap.draw_seed``), so its intervals moved with the names; the plain-mean test below still holds them.
BEFORE = {
    "binary": ("02db9c598aeab1d01470", "d7fb9766abad7158d105"),
    "binary_threshold": ("e3edb34b90c26baa386f", "d93fac47f60a8987ff33"),
    "matched": ("8e060af3bbf0e551acfb", None),
    "multiclass": ("66c342a7ffabdc43de8f", None),
}

#: The cases whose cells moved when every aggregator's mean became ``first + mean(x - first)``: their
#: fingerprints since, each cell within 1e-15 of :data:`BEFORE`'s (the plain-mean test below).
EXACT_MEAN = {
    "binary": ("7981af504e0fa025c796", "0c5479e48b26fcd45ff1"),
}

CASES = {
    "binary": lambda: dict(rows=_binary_rows(), task_kind="binary", positive_class="case",
                           metrics=["auroc", "auprc", "brier"], threshold_policy=None, matched=False,
                           report_groups={"control_b": ["control_b"],
                                          "control_a": ["control_a"]}, bootstrap_n=200),
    "binary_threshold": lambda: dict(rows=_binary_rows(), task_kind="binary", positive_class="case",
                                     metrics=["auroc", "recall", "specificity"],
                                     threshold_policy={"policy": "fixed", "value": 0.4}, matched=False,
                                     report_groups=None, bootstrap_n=100),
    "matched": lambda: dict(rows=_matched_rows(), task_kind="binary", positive_class="case",
                            metrics=["auroc", "auprc"], threshold_policy=None, matched=True, report_groups=None,
                            bootstrap_n=200),
    "multiclass": lambda: dict(rows=_multiclass_rows(), task_kind="multiclass", positive_class=None,
                               metrics=["auroc_ovr_macro", "auroc_ovr:b", "log_loss", "balanced_accuracy"],
                               threshold_policy=None, matched=False, report_groups=None, bootstrap_n=150),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_participant_level_results_are_bit_identical_to_before(case):
    """Estimates, intervals (so every bootstrap draw), counts and paired differences, exactly."""
    kw = CASES[case]()
    results, paired = _evaluate(kw.pop("rows"), **kw)
    want_results, want_paired = EXACT_MEAN.get(case, BEFORE[case])
    assert _fingerprint(results) == want_results
    if want_paired is not None:
        assert _fingerprint(paired.rename(columns={"rung_a": "rung"}).drop(columns="rung_b")) == want_paired


@pytest.mark.parametrize("case", sorted(CASES))
def test_under_the_plain_mean_the_results_are_still_those_of_before(case, monkeypatch):
    """The scoring key moved nothing: with the plain mean the code took before, every cell is BEFORE's, and the
    exact mean moves none by more than 1e-15."""
    real = aggregate.aggregate

    def plain(rows, *, level, method="mean_probability", threshold=None):
        out = real(rows, level=level, method=method, threshold=threshold)
        if method != "mean_probability":  # the only aggregator these cases take
            return out
        keys = [*aggregate.aggregation_key(level), "output"]
        means = rows.loc[rows["value"].notna()].groupby(keys, dropna=False, observed=True, sort=True)["value"].mean()
        return out.assign(value=means.to_numpy())

    kw = CASES[case]()
    rows = kw.pop("rows")
    exact, _ = _evaluate(rows, **kw)
    monkeypatch.setattr(aggregate, "aggregate", plain)
    results, paired = _evaluate(rows, **kw)
    want_results, want_paired = BEFORE[case]
    assert _fingerprint(results) == want_results
    if want_paired is not None:
        assert _fingerprint(paired.rename(columns={"rung_a": "rung"}).drop(columns="rung_b")) == want_paired
    numbers = ["value", "ci_low", "ci_high"]
    np.testing.assert_allclose(exact[numbers].to_numpy(dtype="float64"), results[numbers].to_numpy(dtype="float64"),
                               rtol=0, atol=1e-15)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_class_set_stratum_draws_what_the_class_stratum_drew(case, monkeypatch):
    """At participant level the bitmask maps the class index monotonically, so the draws are the old ones."""
    kw = CASES[case]()
    rows = kw.pop("rows")
    new, _ = _evaluate(rows, **kw)
    monkeypatch.setattr(bootstrap, "cluster_strata", lambda clusters, labels, *, target_kind: np.asarray(labels))
    old, _ = _evaluate(rows, **kw)
    pd.testing.assert_frame_equal(new, old)


# --- the stratum -------------------------------------------------------------------------------


def test_the_class_set_is_a_bitmask_per_cluster():
    clusters = np.array(["a", "a", "b", "c", "c"])
    labels = np.array([0, 1, 1, 2, 2])
    assert bootstrap.cluster_strata(clusters, labels, target_kind="classes").tolist() == [3, 3, 2, 4, 4]
    # A value target has no stratum: every person in one; the reserved kind still has none.
    assert bootstrap.cluster_strata(clusters, labels, target_kind="value").tolist() == [0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="no bootstrap stratum"):
        bootstrap.cluster_strata(clusters, labels, target_kind="order")


def test_every_target_kind_has_a_stratum_rule():
    assert set(bootstrap._STRATUM_RULES) == set(task_spec.TARGET_KINDS)


def test_analysis_spells_the_representative_all_form_as_the_task_spec_does():
    assert experiment.REPRESENTATIVE_ALL == task_spec.REPRESENTATIVE_ALL


@pytest.mark.parametrize("labels", [np.array([0, 1, 0, 1, 1, 0, 0, 1]), np.array([0, 2, 1, 2, 1, 0, 2, 1])])
def test_the_weights_equal_the_unchanged_class_stratified_weights(labels):
    persons = np.array([f"p{i}" for i in range(len(labels))])
    strata = bootstrap.cluster_strata(persons, labels, target_kind="classes")
    a = bootstrap.stratified_cluster_weights(persons, strata, 300, np.random.default_rng(5))
    b = bootstrap.stratified_cluster_weights(persons, labels, 300, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_a_cluster_whose_stratum_varies_is_refused():
    with pytest.raises(ValueError, match="stratum varies"):
        bootstrap.stratified_cluster_weights(np.array(["a", "a"]), np.array([1, 2]), 5, np.random.default_rng(0))


# --- the aggregation key ----------------------------------------------------------------------


def test_the_aggregation_key_is_the_prefix_and_the_scoring_key():
    assert aggregate.aggregation_key("participant") == aggregate.PERSON_KEY == (
        "rung", "analysis", "fold", "set_id", "participant_id")
    assert aggregate.aggregation_key("session") == ("rung", "analysis", "fold", "set_id", "participant_id",
                                                    "session_id")
    assert aggregate.aggregation_key("occasion") == ("rung", "analysis", "fold", "set_id", "participant_id",
                                                     "occasion_id")
    with pytest.raises(ValueError, match="unknown level"):
        aggregate.aggregation_key("visit")


# --- the session level ------------------------------------------------------------------------


def _session_rows(*, n_switch: int = 4, n_stay: int = 4, folds: int = 2, seed: int = 0):
    """Per fold: ``n_switch`` people well in one session and unwell in the other, ``n_stay`` each class twice."""
    rng = np.random.default_rng(seed)
    records = []
    for fold in range(folds):
        people = ([(f"s{fold}-{i}", ("unwell", "well")) for i in range(n_switch)]
                  + [(f"u{fold}-{i}", ("unwell", "unwell")) for i in range(n_stay)]
                  + [(f"w{fold}-{i}", ("well", "well")) for i in range(n_stay)])
        for pid, states in people:
            for k, state in enumerate(states):
                start = pd.Timestamp("2031-01-05") + pd.Timedelta(70 * k, "D")
                for u in range(3):
                    records.append({"fold": fold, "participant_id": pid, "session_id": f"ses-{k + 1}",
                                    "window_start": start + pd.Timedelta(7 * u, "D"),
                                    "window_end": start + pd.Timedelta(7 * u + 7, "D"),
                                    "target": state, "label_state": state, "output": "unwell",
                                    "value": float(rng.random() * 0.6 + (0.3 if state == "unwell" else 0.0)),
                                    "representative": True})
    return scored_rows(records)


SESSION = dict(task_kind="binary", positive_class="unwell", level="session", representative="all",
               threshold_policy=None, matched=False, report_groups=None)


def test_at_session_level_each_session_is_scored_and_people_are_counted_once_per_class():
    rows = _session_rows()
    results, _ = _evaluate(rows, metrics=["auroc", "auprc"], bootstrap_n=50, **SESSION)
    row = results[(results["metric"] == "auroc") & (results["fold"] == "0") & (results["stratum"] == "all")].iloc[0]
    # 4 switchers + 4 unwell twice + 4 well twice = 12 people; 8 hold unwell, 8 hold well.
    assert (row["n_participants"], row["n_positive"], row["n_negative"]) == (12, 8, 8)
    assert row["n_positive"] + row["n_negative"] > row["n_participants"]
    people = aggregate.aggregate(rows, level="session")
    assert len(people) == 2 * 12 * 2  # folds x people x sessions
    with pytest.raises(schema.SchemaError, match="more than one target"):
        _evaluate(rows, metrics=["auroc"], bootstrap_n=0, **{**SESSION, "level": "participant"})


def test_at_session_level_the_participant_is_the_cluster_and_the_class_set_the_stratum():
    """A person's two sessions get one weight in every draw; a switcher is its own stratum."""
    rows = _session_rows()
    people = aggregate.aggregate(rows.loc[rows["fold"] == 0], level="session")
    keys, y, s = selection.person_arrays(people, task_kind="binary", positive_class="unwell",
                                         classes=["<negative>", "unwell"], level="session")
    persons = keys["participant_id"].to_numpy(dtype=object)
    strata = bootstrap.cluster_strata(persons, y, target_kind="classes")
    weights = bootstrap.stratified_cluster_weights(persons, strata, 200, np.random.default_rng(1))
    for pid in set(persons):
        mine = weights[:, persons == pid]
        assert (mine == mine[:, :1]).all()  # every session of the person moves together
    switchers = np.array([p.startswith("s") for p in persons])
    assert set(strata[switchers]) == {3} and set(strata[~switchers]) == {1, 2}
    # Each stratum keeps its number of people in every draw.
    per_draw = {k: weights[:, strata == k].sum(axis=1) for k in (1, 2, 3)}
    assert all(len(set(v.tolist())) == 1 for v in per_draw.values())


def test_unscored_people_are_counted_by_class_at_session_level():
    """A switcher with no scorable row is one person, counted in both classes."""
    rows = _session_rows()
    lost = rows["participant_id"] == "s0-0"
    rows.loc[lost, "value"] = np.nan
    results, _ = _evaluate(rows, metrics=["auroc"], bootstrap_n=0, **SESSION)
    row = results[(results["metric"] == experiment.N_UNSCORED) & (results["fold"] == "0")].iloc[0]
    assert (row["value"], row["n_participants"], row["n_positive"], row["n_negative"]) == (1, 1, 1, 1)


# --- the occasion level -----------------------------------------------------------------------------


def _occasion_rows(**kw):
    """:func:`_session_rows` with each session re-recorded as two (its first unit, then the rest), the
    original session's name becoming the occasion's: occasion ``ses-1`` held as sessions ``ses-1a`` and
    ``ses-1b``. (The bootstrap's seeds are drawn on the scoring key's values, so the same names give the
    same draws.)"""
    rows = _session_rows(**kw)
    first = rows.groupby(["fold", "participant_id", "session_id"], observed=True)["window_start"].transform("min")
    part = np.where(rows["window_start"] == first, "a", "b")
    return rows.assign(occasion_id=rows["session_id"].astype("string"),
                       session_id=(rows["session_id"] + part).astype("string"))


OCCASION = {**SESSION, "level": "occasion"}


def test_at_occasion_level_a_visit_held_as_two_sessions_is_scored_once():
    """An occasion level over visits split in two gives the session level's results over the unsplit visits."""
    by_session = _session_rows()
    by_occasion = _occasion_rows()
    assert by_occasion[["participant_id", "session_id"]].drop_duplicates().shape[0] == 2 * by_session[
        ["participant_id", "session_id"]].drop_duplicates().shape[0]
    people = aggregate.aggregate(by_occasion, level="occasion")
    assert len(people) == 2 * 12 * 2 and "session_id" not in people.columns  # folds x people x visits
    kw = dict(metrics=["auroc", "auprc"], bootstrap_n=50)
    got, _ = _evaluate(by_occasion, **kw, **OCCASION)
    want, _ = _evaluate(by_session, **kw, **SESSION)
    pd.testing.assert_frame_equal(got, want)
    # At session level the split visits are scored twice: other results, the same people.
    split, _ = _evaluate(by_occasion, **kw, **SESSION)
    assert not split["value"].equals(want["value"]) or not split["n_positive"].equals(want["n_positive"])
    assert split["n_participants"].equals(want["n_participants"])


def test_at_occasion_level_the_participant_is_still_the_cluster():
    """A person's occasions move together in every draw, as their sessions do."""
    people = aggregate.aggregate(_occasion_rows().pipe(lambda r: r.loc[r["fold"] == 0]), level="occasion")
    keys, y, _ = selection.person_arrays(people, task_kind="binary", positive_class="unwell",
                                         classes=["<negative>", "unwell"], level="occasion")
    assert {"participant_id", "occasion_id"} <= set(keys.columns) and "session_id" not in keys.columns
    persons = keys["participant_id"].to_numpy(dtype=object)
    strata = bootstrap.cluster_strata(persons, y, target_kind="classes")
    weights = bootstrap.stratified_cluster_weights(persons, strata, 50, np.random.default_rng(1))
    for pid in set(persons):
        mine = weights[:, persons == pid]
        assert mine.shape[1] == 2 and (mine == mine[:, :1]).all()


def test_occasion_level_rows_without_an_occasion_are_refused():
    with pytest.raises(schema.SchemaError, match="'occasion_id' has"):
        _evaluate(_session_rows(), metrics=["auroc"], bootstrap_n=0, **OCCASION)


# --- the representative forms --------------------------------------------------------------------


def test_under_all_the_all_stratum_carries_the_prevalence_dependent_metrics():
    rows = _session_rows()
    results, _ = _evaluate(rows, metrics=["auroc", "auprc"], bootstrap_n=0, **SESSION)
    auprc = results[results["metric"] == "auprc"]
    assert set(auprc["stratum"]) == {"all"} and set(auprc["analysis"]) == {"unmatched"}
    assert experiment.STRATUM_REPRESENTATIVE not in set(results["stratum"])


def test_without_a_representative_sample_a_prevalence_dependent_metric_is_refused():
    rows = _session_rows()
    with pytest.raises(schema.SchemaError, match="names none"):
        _evaluate(rows, metrics=["auprc"], bootstrap_n=0, **{**SESSION, "representative": None})
    results, _ = _evaluate(rows, metrics=["auroc"], bootstrap_n=0, **{**SESSION, "representative": None})
    assert experiment.STRATUM_REPRESENTATIVE not in set(results["stratum"])


def test_the_column_form_keeps_its_representative_stratum():
    rows = _binary_rows()
    results, _ = _evaluate(rows, task_kind="binary", positive_class="case", metrics=["auroc", "auprc"],
                           threshold_policy=None, matched=False, report_groups=None, bootstrap_n=0,
                           representative=COLUMN_FORM)
    assert set(results.loc[results["metric"] == "auprc", "stratum"]) == {"representative"}


# --- selection, thresholds, balance at the task's level -------------------------------------------


def test_participant_is_a_synonym_of_person_for_selection():
    rows = _binary_rows()
    rows = rows[(rows["rung"] == "weak") & (rows["fold"] == 1)]
    kw = dict(metric="auroc", task_level="participant", task_kind="binary", positive_class="case")
    assert selection.score(rows, level="participant", **kw) == selection.score(rows, level="person", **kw)


def test_a_session_level_selection_scores_each_session():
    rows = _session_rows()
    rows = rows[rows["fold"] == 0]
    kw = dict(metric="auroc", task_kind="binary", positive_class="unwell")
    by_session = selection.score(rows, level="person", task_level="session", **kw)
    people = aggregate.aggregate(rows, level="session")
    from sklearn.metrics import roc_auc_score

    assert by_session == roc_auc_score(people["target"] == "unwell", people["value"])


def test_a_multiclass_unit_level_selection_joins_each_units_classes():
    rows = _multiclass_rows()
    rows = rows[rows["fold"] == 0].copy()
    # one unit per person here: give each its dates
    rows["window_start"] = pd.Timestamp("2031-02-02")
    rows["window_end"] = pd.Timestamp("2031-02-09")
    rows = rows.astype(schema.SCORED_ROW_DTYPES)
    kw = dict(metric="auroc_ovr_macro", task_level="participant", task_kind="multiclass", positive_class=None)
    assert selection.score(rows, level="unit", **kw) == pytest.approx(selection.score(rows, level="person", **kw))
    with pytest.raises(schema.SchemaError, match="already reduced"):
        selection.score(_multiclass_rows(), level="unit", **kw)


def test_train_prevalence_at_session_level_is_the_share_of_sessions():
    units = pd.DataFrame({"participant_id": ["a", "a", "a", "b", "c"],
                          "session_id": ["1", "1", "2", "1", "1"],
                          "target": ["case", "case", "control", "control", "control"]})
    assert thresholds.train_prevalence_threshold(units, positive_class="case", level="session") == 0.25
    with pytest.raises(schema.SchemaError, match="more than one target"):
        thresholds.train_prevalence_threshold(units, positive_class="case", level="participant")


def test_the_balance_counts_people_on_each_side_at_session_level():
    rows = _session_rows()
    units = rows[["fold", "participant_id", "session_id", "representative", "label_state", "target"]].copy()
    units.insert(0, "analysis", "unmatched")
    units["set_id"] = pd.array([pd.NA] * len(units), dtype="Int64")
    units["role"] = pd.array([pd.NA] * len(units), dtype="string")
    units["x"] = np.arange(len(units), dtype="float64")
    table = balance_mod.balance(units.astype({"analysis": "string"}), positive_class="unwell", level="session",
                                representative="all")
    row = table[(table["fold"] == "0") & (table["stratum"] == "all")].iloc[0]
    assert (row["n_participants"], row["n_positive"], row["n_negative"]) == (12, 8, 8)
    assert set(table["stratum"]) == {"all"}
