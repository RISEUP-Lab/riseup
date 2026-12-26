"""``models/data/tabular.py``: a table model's input, one row per unit, from named sources."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.models.data import tabular
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import units as task_units
from riseup.preprocessing.io import canonical, features
from tests.models import _units
from tests.preprocessing.io.test_features import _config, _feature_rows, _qc_rows, _root

DEMOGRAPHICS = "demographics[birth_year=year_of_birth,sex=sex_at_birth]"
OBS = task_units.OBSERVATION_COLUMNS
UNIT = task_spec.UnitSpec(epoch_length_s=3600, length=7, step_size=7, max_gap_days=1, anchor="calendar")


def test_a_source_is_read_as_written():
    s = tabular.parse_source("features:E3600_L7_S7_steps[nonparametric,descriptive]")
    assert (s.kind, s.name, s.families) == ("features", "E3600_L7_S7_steps", ("descriptive", "nonparametric"))
    assert tabular.parse_source("features:E3600_L7_S7_steps").families == ("cosinor", "descriptive", "nonparametric")
    assert tabular.parse_source("window_qc:x").kind == "window_qc"
    demographics = tabular.parse_source("demographics[sex=sex_at_birth,birth_year=year_of_birth]")
    assert (demographics.kind, demographics.columns) == ("demographics", (("birth_year", "year_of_birth"),
                                                                          ("sex", "sex_at_birth")))
    assert tabular.parse_source("embeddings:predict-0123456789abcdef").name == "predict-0123456789abcdef"


@pytest.mark.parametrize("text, message", [
    ("weather", "unknown source"),
    ("features:x[spectral]", "unknown famil"),
    ("window_qc:x[cosinor]", "only a features source"),
    ("features:../etc", "unknown source"),
    ("demographics", "names the participants file's columns"),
    ("demographics[age=a,birth_year=b]", "names \\['age', 'birth_year'\\]"),
    ("demographics[age=a,birth_year=b,sex=c]", "write"),
    ("demographics[sex=a,sex=b]", "twice"),
    ("demographics[height=h,sex=s]", "write"),
    ("demographics[age=a b,sex=s]", "write"),
])
def test_a_malformed_source_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        tabular.parse_source(text)


def test_the_families_are_slices_of_the_feature_table():
    from riseup.preprocessing import schema

    every = [c for cols in tabular.FEATURE_FAMILIES.values() for c in cols]
    assert len(every) == len(set(every)) and set(every) <= set(schema.WINDOWED_FEATURE_COLUMNS)
    assert set(tabular.WINDOW_QC_FEATURES) <= set(schema.WINDOW_QC_COLUMNS)
    assert "n_epochs_implausible" not in tabular.WINDOW_QC_FEATURES  # it counts values above a bound


# --- a small root -------------------------------------------------------------------


def _store(root, units, *, slug="E3600_L7_S7_steps", drop=0, **config):
    """A complete feature store holding every unit but the first ``drop``."""
    ids = sorted(units["participant_id"].astype(str).unique())
    kept = units.iloc[drop:]
    frame = _feature_rows([ids[0]], n_windows=1).iloc[[0] * len(kept)].reset_index(drop=True)
    frame["participant_id"] = kept["participant_id"].astype(str).to_numpy()
    frame["window_start"] = kept["window_start"].to_numpy()
    frame["window_end"] = kept["window_end"].to_numpy()
    frame["IS"] = np.arange(len(kept), dtype=float)
    frame = frame.astype(_feature_rows([ids[0]], 1).dtypes.to_dict())
    plan = canonical.plan_shards(ids, persons_per_shard=len(ids))
    cfg = _config(step_size=7, **config)
    features.write_feature_shard({"windowed_features": frame, "window_qc": _qc_rows(frame)}, root, slug=slug,
                                 shard_idx=0, shard_index=plan, config=cfg)
    assert features.finalize_feature_store(root, slug, plan)
    return slug


def _people(root, units):
    ids = sorted(units["participant_id"].astype(str).unique())
    frame = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                          "year_of_birth": [1950 + i for i in range(len(ids))],
                          "sex_at_birth": pd.array(["Female" if i % 2 else "Male" for i in range(len(ids))],
                                                   dtype="string")})
    frame.loc[0, "sex_at_birth"] = pd.NA
    frame.to_parquet(root / "participants.parquet", index=False)


@pytest.fixture
def root_and_units(tmp_path):
    units = _units.units_table(n_people=8)
    root = _root(tmp_path)
    _people(root, units)
    return root, units


def test_every_source_gives_one_row_per_unit_in_the_units_order(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)

    def coverage(ids):
        firsts = units.groupby("participant_id", observed=True)["window_start"].min().reset_index()
        return firsts.rename(columns={"window_start": "date"})

    shuffled = units.sample(frac=1.0, random_state=0).reset_index(drop=True)
    built = tabular.assemble(shuffled[OBS], [f"features:{slug}[nonparametric]", f"window_qc:{slug}", DEMOGRAPHICS,
                                        "calendar"], root, unit=UNIT, coverage_reader=coverage)
    assert len(built.frame) == len(shuffled)
    assert {"steps__IS", "steps__qc__qc_pass", "age", "sex__Female", "sex__Male", "month_sin",
            "days_since_first_day"} <= set(built.columns)
    assert "steps__mean" not in built.columns  # a family filter takes only its family
    X = built.take(shuffled)
    assert list(X.columns) == built.columns and X.dtypes.eq("float64").all()
    # The age is the unit's start year minus the year of birth.
    age = shuffled["window_start"].dt.year - shuffled["participant_id"].map(
        {f"p{i:03d}": 1950 + i for i in range(8)}).astype(int)
    assert np.array_equal(X["age"].to_numpy(), age.to_numpy(dtype=float))
    # The first participant has no sex recorded: no indicator set, nothing invented.
    first = (shuffled["participant_id"] == "p000").to_numpy()
    assert (X.loc[first, ["sex__Female", "sex__Male"]] == 0).all().all()
    assert (X.loc[~first, "days_since_first_day"] >= 0).all()
    assert built.source_columns[DEMOGRAPHICS] == ["age", "sex__Female", "sex__Male"]
    assert built.select(["age"]).take(shuffled.iloc[:3]).shape == (3, 1)


@pytest.mark.parametrize("text, columns", [
    ("demographics[birth_year=year_of_birth]", ["age"]),
    ("demographics[sex=sex_at_birth]", ["sex__Female", "sex__Male"]),
])
def test_a_demographics_source_may_name_one_role_alone(root_and_units, text, columns):
    """An age-only rung on a sex task, a sex-only one on an age task."""
    root, units = root_and_units
    built = tabular.assemble(units[OBS], [text], root, unit=UNIT)
    assert built.source_columns[text] == columns
    assert list(built.take(units).columns) == columns


def test_a_demographics_source_naming_its_targets_column_is_found():
    """The experiment refuses it at planning; only the same column is caught."""
    both = tabular.parse_source("demographics[age=age,sex=sex]")
    assert tabular.demographics_reading_target(both, ("sex",)) == ["sex"]
    assert tabular.demographics_reading_target(tabular.parse_source("demographics[age=age]"), ("sex",)) == []
    assert tabular.demographics_reading_target(both, ()) == []


def test_a_unit_with_no_row_is_counted_per_class_never_dropped(root_and_units):
    root, units = root_and_units
    slug = _store(root, units, drop=3)
    built = tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)
    assert len(built.frame) == len(units)
    missing = built.missing_by_class(units)
    assert int(missing["n_missing"].sum()) == 3
    assert set(missing["target"]) == {"case", "control"}
    assert int(built.take(units)["steps__IS"].isna().sum()) == 3


def test_a_demographics_source_counts_the_units_with_no_value_per_role_and_class(tmp_path):
    """A unit counts under a role when its person has no value for that
    column, as a covariate measurement or a night column counts, so a sex left blank (every indicator 0, no
    value of the table shows it) and an age left blank are reported per class, and a person the file lacks is
    reported under every role."""
    units = _units.units_table(n_people=8)
    root = _root(tmp_path)
    source = "demographics[age=age,sex=sex]"
    ids = [f"p{i:03d}" for i in range(7)]  # p007, a control, is not in the file
    pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "age": pd.array([None, 41.0, None, 43.0, 44.0, 45.0, 46.0], dtype="Float64"),  # p000, p002: cases
        "sex": pd.array(["F", None, "M", "F", "M", "F", "M"], dtype="string"),  # p001: a control
    }).to_parquet(root / "participants.parquet", index=False)

    built = tabular.assemble(units[OBS], [source], root, unit=UNIT)

    pid = units["participant_id"].astype(str)
    no_age, no_sex = pid.isin(["p000", "p002", "p007"]).to_numpy(), pid.isin(["p001", "p007"]).to_numpy()
    X = built.take(units)
    assert np.array_equal(X["age"].isna().to_numpy(), no_age)
    assert np.array_equal((X[["sex__F", "sex__M"]] == 0).all(axis=1).to_numpy(), no_sex)
    assert set(built.absent) == {f"{source}[age]", f"{source}[sex]"}
    report = built.missing_by_class(units).set_index(["source", "target"])["n_missing"].to_dict()
    is_case = (units["target"] == "case").to_numpy()
    assert report == {(f"{source}[age]", "case"): int((no_age & is_case).sum()),
                      (f"{source}[age]", "control"): int((no_age & ~is_case).sum()),
                      (f"{source}[sex]", "case"): 0,
                      (f"{source}[sex]", "control"): int(no_sex.sum())}
    assert int((no_age & is_case).sum()) > 0 and int((no_age & ~is_case).sum()) > 0
    # A task without classes reads the same flags.
    counts = built.missing_counts().set_index("source")["n_missing"].to_dict()
    assert counts == {f"{source}[age]": int(no_age.sum()), f"{source}[sex]": int(no_sex.sum())}


def test_the_table_is_assembled_over_observation_columns_only(root_and_units):
    """The table covers the predicted units too, so it never holds a target; the per-class missing
    report is computed beside it, from the units that hold them."""
    root, units = root_and_units
    slug = _store(root, units, drop=3)
    with pytest.raises(ValueError, match="target column"):
        tabular.assemble(units, [f"features:{slug}"], root, unit=UNIT)
    built = tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)
    assert "target" not in built.frame.columns and set(built.absent) == {f"features:{slug}"}


@pytest.mark.parametrize("change, named", [({"length": 14}, "length"), ({"max_gap_days": 7}, "max_gap_days")])
def test_a_store_swept_on_another_grid_is_refused_naming_what_it_holds(root_and_units, change, named):
    root, units = root_and_units
    slug = _store(root, units, **change)
    with pytest.raises(ValueError, match=f"{named}: the store holds"):
        tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)


def test_an_absent_store_names_the_stores_there_are(root_and_units):
    root, units = root_and_units
    _store(root, units)
    with pytest.raises(ValueError, match="E3600_L7_S7_steps"):
        tabular.check_store(root, "E3600_L7_S7_hr_avg", UNIT)


def _build(root, build_id: str | None, *, complete: bool = True) -> None:
    """Record ``build_id`` as the root's last build, finished or, with ``complete`` false, never recorded as finished
    (``None``: no record, the build unknown)."""
    path = canonical.build_record_path(root)
    if build_id is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"build_id": build_id, "complete": complete}), encoding="utf-8", newline="\n")


#: A build that never recorded itself as finished: ``(its id, False)``, for the root; for a store, swept from it
#: (``features.UNFINISHED_BUILD_KEY``, beside a null ``canonical_build_id``).
def _unfinished(build_id: str) -> tuple[str, bool]:
    return build_id, False


@pytest.mark.parametrize("swept_from, root_build, refused", [
    ("a" * 32, "b" * 32, True),  # the tables were rebuilt after the sweep
    ("a" * 32, "a" * 32, False),
    (None, "b" * 32, False),  # swept before build records existed: unknown, accepted
    ("a" * 32, None, False),  # a root with no build record: unknown, accepted
    # A build that never recorded itself as finished is a build, on either side.
    ("a" * 32, _unfinished("b" * 32), True),  # a rebuild begun since the sweep, its record left open
    (_unfinished("a" * 32), "b" * 32, True),
    (_unfinished("a" * 32), _unfinished("b" * 32), True),
    (_unfinished("a" * 32), _unfinished("a" * 32), False),
    (_unfinished("a" * 32), "a" * 32, False),  # the same build, finished since
])
def test_a_store_swept_from_another_build_is_refused_naming_both(root_and_units, swept_from, root_build, refused):
    """Gap 1: the units come from the current tables, so the features must too."""
    root, units = root_and_units
    if isinstance(swept_from, tuple):
        swept_from = swept_from[0]
        slug = _store(root, units, canonical_build_id=None, **{features.UNFINISHED_BUILD_KEY: swept_from})
    else:
        slug = _store(root, units, **({} if swept_from is None else {"canonical_build_id": swept_from}))
    complete = True
    if isinstance(root_build, tuple):
        root_build, complete = root_build
    _build(root, root_build, complete=complete)
    if not refused:
        assert tabular.check_store(root, slug, UNIT)["signal_column"] == "steps"
        tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)
        return
    # Rebuilt where the root's build finished; started (the sweep's words) where it has not.
    since = "the tables have since been rebuilt" if complete else "another build of the tables has been started since"
    with pytest.raises(ValueError, match=f"build {swept_from}.*{since} \\(build {root_build}\\).*--overwrite"):
        tabular.check_store(root, slug, UNIT)
    with pytest.raises(ValueError, match=since):  # assembly reads through the same gate
        tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)


def test_two_sources_giving_one_column_are_refused(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)
    other = _store(root, units, slug="E3600_L7_S7_steps-copy")
    with pytest.raises(ValueError, match="already gives"):
        tabular.assemble(units[OBS], [f"features:{slug}[descriptive]", f"features:{other}[descriptive]"], root, unit=UNIT)


def test_an_embeddings_source_reads_its_run_and_a_unit_without_one_is_unscorable(root_and_units):
    """A window an embedder gave no row is unscorable for the probe -- never imputed."""
    from riseup.models import schema
    from riseup.models.io import runs

    root, units = root_and_units
    run_id = "predict-0123456789abcdef"
    with pytest.raises(ValueError, match="no embedding run"):
        tabular.assemble(units[OBS], [f"embeddings:{run_id}"], root, unit=UNIT)
    table = units[tabular.UNIT_KEY].iloc[1:].reset_index(drop=True).copy()
    table["participant_id"] = table["participant_id"].astype("string")
    for k in range(3):
        table[f"emb_{k}"] = np.float32(k)
    directory = runs.run_dir(root, run_id)
    (directory / runs.EMBEDDINGS_DIRNAME).mkdir(parents=True)
    table.to_parquet(directory / runs.EMBEDDINGS_DIRNAME / "part-00000.parquet", index=False)
    runs.write_manifest(directory, {"status": "complete", "output_kind": "embedding", "d": 3, "n_parts": 1,
                                    "run_id": run_id})
    built = tabular.assemble(units[OBS], [f"embeddings:{run_id}"], root, unit=UNIT)
    assert built.columns == ["emb_0", "emb_1", "emb_2"] and int(built.missing_by_class(units)["n_missing"].sum()) == 1
    ok = built.scorable(units)
    assert ok.sum() == len(units) - 1 and not ok[0]
    assert built.select_sources([]).scorable(units).all()


def test_scorable_refuses_a_unit_outside_the_assembled_table_as_take_does(root_and_units):
    """A unit the table was not assembled over is an error, never an unscorable unit dropped from the scoring."""
    from riseup.models.io import runs

    root, units = root_and_units
    run_id = "predict-0123456789abcdef"
    table = units[tabular.UNIT_KEY].reset_index(drop=True).copy()
    table["participant_id"] = table["participant_id"].astype("string")
    table["emb_0"] = np.float32(0)
    directory = runs.run_dir(root, run_id)
    (directory / runs.EMBEDDINGS_DIRNAME).mkdir(parents=True)
    table.to_parquet(directory / runs.EMBEDDINGS_DIRNAME / "part-00000.parquet", index=False)
    runs.write_manifest(directory, {"status": "complete", "output_kind": "embedding", "d": 1, "n_parts": 1,
                                    "run_id": run_id})
    built = tabular.assemble(units[OBS].iloc[:-1], [f"embeddings:{run_id}"], root, unit=UNIT)
    assert built.scorable(units.iloc[:-1]).all()
    for method in (built.take, built.scorable):
        with pytest.raises(ValueError, match="1 unit\\(s\\) are not in the assembled table"):
            method(units)


def test_a_read_over_the_byte_budget_is_refused(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)
    with pytest.raises(ValueError, match="budget"):
        tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT, byte_budget=10)


def test_an_unpriced_source_lifts_no_budget_refusal_of_a_priced_one(root_and_units, monkeypatch):
    """An absent source (priced None) is refused by its own reader; it never lets an over-budget store be read."""
    root, units = root_and_units
    slug = _store(root, units)
    reads = []
    real = features.read_feature_tables
    monkeypatch.setattr(features, "read_feature_tables", lambda *a, **k: reads.append(a[1]) or real(*a, **k))
    absent = "embeddings:predict-0123456789abcdef"
    with pytest.raises(ValueError, match="would read about") as caught:
        tabular.assemble(units[OBS], [f"features:{slug}[descriptive]", absent], root, unit=UNIT, byte_budget=10)
    assert "could not price" in str(caught.value) and reads == []
    # Within the budget, the absent source is refused by its reader, naming what is missing.
    with pytest.raises(ValueError, match="no embedding run"):
        tabular.assemble(units[OBS], [f"features:{slug}[descriptive]", absent], root, unit=UNIT)


def test_the_circadian_families_are_gated_by_their_stores_qc_pass(root_and_units):
    """Each family takes its own store's verdict: a window failing qc_pass has no usable
    circadian columns (rhythmometry.md), while its descriptive columns stand."""
    root, units = root_and_units
    slug = _store(root, units)
    qc_dir = features.feature_table_dir(root, slug, "window_qc")
    shard = next(qc_dir.glob("shard_*.parquet"))
    qc = pd.read_parquet(shard)
    qc.loc[qc.index[:4], "qc_pass"] = False
    qc.to_parquet(shard, index=False)
    built = tabular.assemble(units[OBS], [f"features:{slug}"], root, unit=UNIT)
    X = built.take(units)
    failing = units.iloc[:4]
    rows = X.iloc[:4]
    assert rows["steps__IS"].isna().all() and rows["steps__cosinor_series_mesor"].isna().all()
    assert rows["steps__mean"].notna().all()
    assert X.iloc[4:]["steps__IS"].notna().all()
    assert len(failing) == 4


# --- demographics: named columns and which row a unit reads ------------------------------------------------------


def _units_of(rows):
    """Units from ``(participant_id, session_id, window_start)``, one week each."""
    frame = pd.DataFrame(rows, columns=["participant_id", "session_id", "window_start"])
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    frame["window_end"] = frame["window_start"] + pd.Timedelta(7, "D")
    frame["target"] = "case"
    return frame.astype({"participant_id": "string", "session_id": "string"})


def _write_people(root, frame):
    frame.to_parquet(root / "participants.parquet", index=False)


def _demo(root, units, text="demographics[age=age,sex=sex]"):
    out, _, record = tabular._demographics(root, tabular.parse_source(text), units, filesystem=None)
    return out, record


def test_by_session_then_by_time_then_by_person(tmp_path):
    root = _root(tmp_path)
    people = pd.DataFrame({
        "participant_id": pd.array(["a", "a", "b", "b", "c"], dtype="string"),
        "session_id": pd.array(["s1", "s2", "s1", "s2", "s1"], dtype="string"),
        "timestamp": pd.to_datetime(["2022-01-01", "2022-06-01", "2022-01-01", "2022-06-01", "2022-01-01"]),
        "age": [30.0, 31.0, 50.0, None, 40.0],
        "sex": pd.array(["F", None, "M", None, "F"], dtype="string"),
    })
    _write_people(root, people)
    units = _units_of([("a", "s1", "2022-02-01"), ("a", "s2", "2022-07-01"), ("b", "s2", "2022-07-01"),
                       ("c", "s9", "2021-01-04")])
    out, record = _demo(root, units)
    assert out["age"].tolist() == [30.0, 31.0, 50.0, 40.0]
    # a's second session has no sex: by time, the last row at or before the unit holding one
    assert out["sex__F"].tolist() == [1.0, 1.0, 0.0, 1.0] and out["sex__M"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert record["lookup"] == ["session", "time", "person"]
    # c's unit starts before every row: it reads the earliest, and is counted as such
    assert record["lookup_counts"]["age"] == {"session": 2, "time": 1, "time_after_start": 1,
                                              "session_empty_person": 0, "session_empty_missing": 0,
                                              "person": 0, "missing": 0}


def test_several_rows_of_one_session_take_the_last_by_timestamp(tmp_path):
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a"], dtype="string"), "session_id": pd.array(["s1", "s1"], dtype="string"),
        "timestamp": pd.to_datetime(["2022-03-01", "2022-01-01"]), "age": [31.0, 30.0],
        "sex": pd.array(["F", "F"], dtype="string")}))
    out, _ = _demo(root, _units_of([("a", "s1", "2022-01-03")]))
    assert out["age"].tolist() == [31.0]


def test_several_distinct_values_with_nothing_to_choose_are_refused(tmp_path):
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a"], dtype="string"), "session_id": pd.array(["s1", "s2"], dtype="string"),
        "age": [30.0, 31.0], "sex": pd.array(["F", "M"], dtype="string")}))
    with pytest.raises(ValueError, match="several distinct values") as refused:
        _demo(root, _units_of([("a", "s9", "2022-01-03")]))
    # The remedy names the cause: the unit's session has no row in the file.
    assert "session_id has no row of theirs" in str(refused.value) and "and no timestamp" in str(refused.value)
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a"], dtype="string"), "session_id": pd.array(["s1", "s1"], dtype="string"),
        "visit": [1, 2], "age": [30.0, 31.0], "sex": pd.array(["F", "F"], dtype="string")}))
    with pytest.raises(ValueError, match="no timestamp says"):
        _demo(root, _units_of([("a", "s1", "2022-01-03")]))



def test_an_empty_row_of_the_units_own_session_reads_the_persons_one_value_or_is_missing(tmp_path):
    """A visit row holding no value is never refused for it. One distinct
    value across the person's rows is taken; several leave the unit missing."""
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a", "b", "b", "b"], dtype="string"),
        "session_id": pd.array(["s1", "s2", "s1", "s2", "s3"], dtype="string"),
        "age": [30.0, None, 50.0, 52.0, None],
        "sex": pd.array(["F", None, "M", None, "M"], dtype="string")}))
    units = _units_of([("a", "s1", "2022-01-03"), ("a", "s2", "2022-06-06"), ("b", "s1", "2022-01-03"),
                       ("b", "s3", "2022-09-05")])
    out, record = _demo(root, units)
    # a's s2 row has no age: a's one age; b's s3 row has no age and b has two: missing, not refused
    assert out["age"].tolist()[:3] == [30.0, 30.0, 50.0] and pd.isna(out["age"].iloc[3])
    assert out["sex__F"].tolist() == [1.0, 1.0, 0.0, 0.0] and out["sex__M"].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert record["lookup"] == ["session", "person"]
    assert record["lookup_counts"]["age"] == {"session": 2, "time": 0, "time_after_start": 0,
                                              "session_empty_person": 1, "session_empty_missing": 1,
                                              "person": 0, "missing": 0}
    assert record["lookup_counts"]["sex"]["session_empty_person"] == 1
    assert sum(record["lookup_counts"]["age"].values()) == len(units)


def test_the_person_rule_still_refuses_where_no_session_row_and_no_timestamp_resolve(tmp_path):
    """The refusal stays for a unit whose session has no row; its message names the file's
    lack of a session_id when that is the cause."""
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a"], dtype="string"), "age": [30.0, 31.0],
        "sex": pd.array(["F", "F"], dtype="string")}))
    with pytest.raises(ValueError, match="the participants file has no session_id, and no timestamp"):
        _demo(root, _units_of([("a", "s1", "2022-01-03")]))
    # A unit of a person with one value and no session row of theirs is resolved by person.
    _write_people(root, pd.DataFrame({
        "participant_id": pd.array(["a", "a"], dtype="string"), "session_id": pd.array(["s1", "s2"], dtype="string"),
        "age": [30.0, None], "sex": pd.array(["F", "F"], dtype="string")}))
    out, record = _demo(root, _units_of([("a", "s9", "2022-01-03")]))
    assert out["age"].tolist() == [30.0] and record["lookup_counts"]["age"]["person"] == 1

def test_a_date_of_birth_gives_its_year_and_a_column_with_no_value_is_refused(tmp_path):
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({"participant_id": pd.array(["a"], dtype="string"),
                                      "born": pd.to_datetime(["1980-05-17"]),
                                      "sex": pd.array([None], dtype="string")}))
    units = _units_of([("a", None, "2022-01-03")])
    with pytest.raises(ValueError, match="'sex' \\(sex\\) holds no value"):
        _demo(root, units, "demographics[birth_year=born,sex=sex]")
    with pytest.raises(ValueError, match="no column"):
        _demo(root, units, "demographics[birth_year=yob,sex=sex]")


def test_the_lookup_rules_follow_the_files_columns():
    source = tabular.parse_source("demographics[age=age,sex=sex]")
    plain = pd.DataFrame({"participant_id": ["a"], "age": [1], "sex": ["F"]})
    assert tabular.demographics_lookup(plain, source) == ["person"]
    assert tabular.demographics_lookup(plain.assign(timestamp=pd.Timestamp("2022-01-01")), source) == ["time", "person"]


def test_a_demographics_column_failing_its_dictionary_entry_is_refused(tmp_path):
    """A consumer reading a column refuses when the column fails its participants.json entry."""
    import json

    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({"participant_id": pd.array(["a"], dtype="string"), "age": [30.0],
                                      "sex": pd.array(["X"], dtype="string")}))
    units = _units_of([("a", None, "2022-01-03")])
    (root / "participants.json").write_text(json.dumps({"sex": {"Levels": {"F": "Female", "M": "Male"}}}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=r"'sex' holds value\(s\) 'X' that its Levels do not list"):
        _demo(root, units)
    (root / "participants.json").write_text(json.dumps({"sex": {"Levels": {"F": "Female", "M": "Male", "X": "?"}}}), encoding="utf-8", newline="\n")
    out, _ = _demo(root, units)
    assert out["sex__X"].tolist() == [1.0]


def test_a_demographics_role_refuses_a_column_whose_kind_does_not_fit_it(tmp_path):
    """An age column described by Levels (bands) must not pass the column check and then read every band as
    missing. Each role reads the kinds that fit it -- age a number, birth_year a number or a date, sex a category
    (Levels), a boolean or text -- and any other is refused, naming the role, the column, its kind and the remedy."""
    import json

    root = _root(tmp_path)
    units = _units_of([("a", None, "2022-01-03"), ("b", None, "2022-01-03")])
    _write_people(root, pd.DataFrame({"participant_id": pd.array(["a", "b"], dtype="string"),
                                      "age": pd.array(["18-29", "30-39"], dtype="string"),
                                      "born": pd.array(["1980-05-17", "1990-01-02"], dtype="string"),
                                      "code": [1, 2], "sex": pd.array(["F", "M"], dtype="string")}))
    levels = {"Levels": {"18-29": "18 to 29", "30-39": "30 to 39"}}
    (root / "participants.json").write_text(json.dumps({"age": levels}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=r"'age' \(age\) is a categorical column.*age reads a numeric"):
        _demo(root, units)
    # A date of birth written as text, with no Format: refused, the remedy being its Format.
    with pytest.raises(ValueError, match=r"'born' \(birth_year\) is a text column.*Format"):
        _demo(root, units, "demographics[birth_year=born,sex=sex]")
    (root / "participants.json").write_text(json.dumps({"born": {"Format": "date"}}), encoding="utf-8", newline="\n")
    out, _ = _demo(root, units, "demographics[birth_year=born,sex=sex]")
    assert out["age"].tolist() == [42.0, 32.0]
    # Sex coded as numbers with no Levels is a quantity by BIDS's rules: refused; its codes under Levels, read.
    with pytest.raises(ValueError, match=r"'code' \(sex\) is a numeric column.*Levels"):
        _demo(root, units, "demographics[birth_year=born,sex=code]")
    (root / "participants.json").write_text(json.dumps({"born": {"Format": "date"},
                                                        "code": {"Levels": {"1": "female", "2": "male"}}}), encoding="utf-8", newline="\n")
    out, _ = _demo(root, units, "demographics[birth_year=born,sex=code]")
    assert out["sex__1"].tolist() == [1.0, 0.0] and out["sex__2"].tolist() == [0.0, 1.0]


def test_a_malformed_dictionary_is_refused_naming_the_source(tmp_path):
    root = _root(tmp_path)
    _write_people(root, pd.DataFrame({"participant_id": pd.array(["a"], dtype="string"), "age": [30.0],
                                      "sex": pd.array(["F"], dtype="string")}))
    (root / "participants.json").write_text("{not json", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=r"source 'demographics\[age=age,sex=sex\]': participants.json is not valid"):
        _demo(root, _units_of([("a", None, "2022-01-03")]))


# --- columns named in a features source --------------------------------------------------------------------


def test_a_features_source_names_columns_as_well_as_families():
    named = tabular.parse_source("features:E3600_L7_S7_steps[IS,IV,mean]")
    assert (named.families, named.named) == ((), ("IS", "IV", "mean"))
    assert named.feature_columns == ["IS", "IV", "mean"]
    mixed = tabular.parse_source("features:E3600_L7_S7_steps[mean,nonparametric]")
    assert (mixed.families, mixed.named) == (("nonparametric",), ("mean",))
    assert mixed.feature_columns == [*tabular.FEATURE_FAMILIES["nonparametric"], "mean"]
    # The named columns in the feature table's order, whatever order the bracket writes them in.
    assert tabular.parse_source("features:s[mean,IV,IS]").feature_columns == ["IS", "IV", "mean"]
    # A family-only source's columns are as they were: families sorted, each in its order.
    assert tabular.parse_source("features:s[nonparametric,descriptive]").feature_columns == [
        *tabular.FEATURE_FAMILIES["descriptive"], *tabular.FEATURE_FAMILIES["nonparametric"]]
    assert tabular.parse_source("features:s").feature_columns == [
        c for f in sorted(tabular.FEATURE_FAMILIES) for c in tabular.FEATURE_FAMILIES[f]]
    assert named.circadian_families == ["nonparametric"] and mixed.circadian_families == ["nonparametric"]
    assert tabular.parse_source("features:s[mean]").circadian_families == []


@pytest.mark.parametrize("text, message", [
    ("features:s[IS,spectral]", "unknown famil\\(ies\\) or column\\(s\\) \\['spectral'\\]"),
    ("features:s[nonparametric,IS]", "beside their family \\['nonparametric'\\]"),
    ("features:s[IS,IS]", "names \\['IS'\\] twice"),
    ("features:s[descriptive,descriptive]", "names \\['descriptive'\\] twice"),
    ("features:s[coverage_fraction]", "unknown famil\\(ies\\) or column\\(s\\) \\['coverage_fraction'\\]"),
    ("features:s[cosinor_transform]", "unknown famil"),
    ("features:s[,]", "names nothing"),
    ("features:s[IS,]", "names nothing"),
    ("window_qc:s[IS]", "only a features source"),
])
def test_a_malformed_features_bracket_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        tabular.parse_source(text)


def test_named_columns_give_exactly_those_columns(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)
    built = tabular.assemble(units[OBS], [f"features:{slug}[IS,IV,mean]"], root, unit=UNIT)
    assert built.columns == ["steps__IS", "steps__IV", "steps__mean"]
    mixed = tabular.assemble(units[OBS], [f"features:{slug}[nonparametric,mean]"], root, unit=UNIT)
    assert mixed.columns == [f"steps__{c}" for c in tabular.FEATURE_FAMILIES["nonparametric"]] + ["steps__mean"]


def test_a_named_circadian_column_keeps_its_stores_qc_pass_gate(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)
    qc_dir = features.feature_table_dir(root, slug, "window_qc")
    shard = next(qc_dir.glob("shard_*.parquet"))
    qc = pd.read_parquet(shard)
    qc.loc[qc.index[:4], "qc_pass"] = False
    qc.to_parquet(shard, index=False)
    X = tabular.assemble(units[OBS], [f"features:{slug}[IS,mean]"], root, unit=UNIT).take(units)
    assert X.iloc[:4]["steps__IS"].isna().all() and X.iloc[4:]["steps__IS"].notna().all()
    assert X["steps__mean"].notna().all()  # the descriptive column has its own gate, the sweep's


def test_a_named_circadian_column_no_window_passes_gets_the_circadian_message(root_and_units):
    root, units = root_and_units
    slug = _store(root, units)
    shard = next(features.feature_table_dir(root, slug, "window_qc").glob("shard_*.parquet"))
    qc = pd.read_parquet(shard)
    qc["qc_pass"] = False
    qc.to_parquet(shard, index=False)
    for text in (f"features:{slug}[IS]", f"features:{slug}[nonparametric]"):
        with pytest.raises(ValueError, match="circadian famil\\(ies\\) \\['nonparametric'\\]"):
            tabular.assemble(units[OBS], [text], root, unit=UNIT)


def test_a_source_split_by_family_gives_the_columns_and_values_of_the_one_naming_them_together(root_and_units):
    """``experiments.compose.disjoint_inputs`` writes ``features:S[cosinor,descriptive]`` as one source per family
    where two rungs' sources would share columns: the rung must read exactly what it read, the circadian columns'
    ``qc_pass`` gate included."""
    root, units = root_and_units
    slug = _store(root, units, drop=1)
    qc_dir = features.feature_table_dir(root, slug, "window_qc")
    shard = next(qc_dir.glob("shard_*.parquet"))
    qc = pd.read_parquet(shard)
    qc.loc[qc.index[:4], "qc_pass"] = False
    qc.to_parquet(shard, index=False)
    for together, apart in [
        (f"features:{slug}[descriptive,cosinor]", [f"features:{slug}[cosinor]", f"features:{slug}[descriptive]"]),
        (f"features:{slug}", [f"features:{slug}[{f}]" for f in sorted(tabular.FEATURE_FAMILIES)]),
    ]:
        one = tabular.assemble(units[OBS], [together], root, unit=UNIT)
        several = tabular.assemble(units[OBS], apart, root, unit=UNIT)
        assert several.select_sources(apart).columns == one.columns
        pd.testing.assert_frame_equal(several.take(units), one.take(units))
        assert one.take(units).isna().any().any() and one.take(units).notna().any().any()  # the gate is exercised
        # A unit with no row in the store is missing from each family's source as from the one source.
        assert all(np.array_equal(several.absent[text], one.absent[together]) for text in apart)
