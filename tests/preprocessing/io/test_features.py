"""Tests for riseup.preprocessing.io.features -- the derived feature store.

Small hand-built frames, no cohort dependency. The properties under test are
the ones that make the store safe to resume into and safe to read back:
a configuration is identifiable from its path, a store cannot silently mix two
configurations, a half-written shard is not counted as done, and what comes
back out equals what went in.
"""

import json
import warnings

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, features


# --- fixtures ----------------------------------------------------------------


def _root(tmp_path, fmt="parquet"):
    root = tmp_path / "DS"
    root.mkdir()
    (root / "dataset_description.json").write_text(
        json.dumps({"Acronym": "ds", "TabularFileFormat": fmt}), encoding="utf-8", newline="\n"
    )
    return root


def _feature_rows(participant_ids, n_windows=2):
    rows = []
    for participant_id in participant_ids:
        for k in range(n_windows):
            start = pd.Timestamp("2026-01-01") + pd.Timedelta(k, "D")
            rows.append(
                {
                    "participant_id": participant_id,
                    "session_id": "ses-001",
                    "window_start": start,
                    "window_end": start + pd.Timedelta(7, "D"),
                    "coverage_fraction": 0.9,
                    "source": "test",
                    "cosinor_transform": "log_mg_plus_1",
                    **{
                        c: 1.0
                        for c in schema.WINDOWED_FEATURE_COLUMNS
                        if c
                        not in (
                            "participant_id", "session_id", "window_start", "window_end",
                            "coverage_fraction", "source", "cosinor_transform",
                        )
                    },
                }
            )
    return (
        pd.DataFrame(rows, columns=schema.WINDOWED_FEATURE_COLUMNS)
        .astype(schema.WINDOWED_FEATURE_DTYPES)
    )


def _qc_rows(features_df):
    """The 1:1 QC partner of a feature frame."""
    rows = []
    for _, row in features_df.iterrows():
        rows.append(
            {
                "participant_id": row["participant_id"],
                "session_id": row["session_id"],
                "window_start": row["window_start"],
                "window_end": row["window_end"],
                "length_days": 7,
                "step_size_days": 1,
                "min_wear_fraction_per_hour": 0.5,
                "min_valid_hours_per_day": 16,
                "min_valid_days_per_window": 7,
                "min_populated_profile_bins": 16,
                "n_hours_total": 168,
                "n_valid_hours": 150,
                "valid_hours_fraction": 0.9,
                "n_days_total": 7,
                "n_valid_days": 7,
                "n_populated_profile_bins": 24,
                "n_epochs_implausible": 0,
                "timezone": pd.NA,
                "n_dst_transition_days": 0,
                "dst_affected": False,
                "qc_pass": True,
                "qc_fail_reasons": "",
                "source": "test",
            }
        )
    return (
        pd.DataFrame(rows, columns=schema.WINDOW_QC_COLUMNS)
        .astype(schema.WINDOW_QC_DTYPES)
    )


def _tables(participant_ids, n_windows=2):
    f = _feature_rows(participant_ids, n_windows)
    return {"windowed_features": f, "window_qc": _qc_rows(f)}


def _config(**overrides):
    base = dict(
        epoch_length_s=3600, length=7, step_size=1, signal_column="steps",
        min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16,
        min_valid_days_per_window=7, min_populated_profile_bins=16,
        cosinor_transform="log_mg_plus_1", max_gap_days=1,
        # Exhaustive over CONFIG_KEYS on purpose: `store_config` raises
        # TypeError on a missing one, which is what keeps a store's sidecar
        # from quietly omitting the parameter that changed.
        descriptive_gate="observed", hourly_wear_rule="flag_or_signal",
        max_signal_value=15_000.0,
    )
    base.update(overrides)
    return features.store_config(**base)


def test_config_differences_compares_every_key_reading_an_absent_one_as_none():
    """The one comparison of two feature sets' settings (``features.config_differences``)."""
    held = _config()
    assert features.config_differences(held, dict(held)) == {}
    assert features.config_differences(held, {**held, "max_signal_value": 20_000.0}) == {
        "max_signal_value": (15_000.0, 20_000.0)}
    older = {k: v for k, v in held.items() if k != "respect_sessions"}
    assert features.config_differences(held, older) == {"respect_sessions": (True, None)}
    # Recorded, never compared: the build and anything else outside CONFIG_KEYS.
    assert features.config_differences(held, {**held, "canonical_build_id": "a" * 32, "timezone": "UTC"}) == {}


def test_a_resume_compares_the_time_zone_and_the_regime_where_both_record_them():
    """One set mixed windows checked for a change of the clocks with unchecked ones. Compared by the resume alone:
    ``config_differences``, whose keys an application's id hashes, is as it was."""
    held = _config(timezone=None, deployment_regime="continuous", canonical_build_id="a" * 32)
    assert features.resume_differences(held, dict(held)) == {}
    assert features.resume_differences(held, {**held, "timezone": "Europe/London", "canonical_build_id": "b" * 32}) == {
        "timezone": (None, "Europe/London")}
    assert features.resume_differences(held, {**held, "deployment_regime": "episodic"}) == {
        "deployment_regime": ("continuous", "episodic")}
    # A set written before they were recorded still resumes, and so does a caller that records neither...
    older = {k: v for k, v in held.items() if k not in features.RESUME_KEYS}
    assert features.resume_differences(older, held) == features.resume_differences(held, older) == {}
    # ... but a CONFIG_KEYS key the stored configuration lacks is a difference, as before.
    del older["respect_sessions"]
    assert features.resume_differences(older, held) == {"respect_sessions": (None, True)}
    assert not set(features.RESUME_KEYS) & set(features.CONFIG_KEYS)


@pytest.mark.parametrize("key, stored, now, says", [
    ("timezone", None, "Europe/London", "the recordings' time zone: started with none, now Europe/London"),
    ("deployment_regime", "continuous", "episodic",
     "DeploymentRegime in dataset_description.json: started with continuous, now episodic"),
])
def test_a_batch_written_under_another_time_zone_or_regime_is_refused(tmp_path, key, stored, now, says):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(_tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan,
                                 config=_config(**{key: stored}))
    with pytest.raises(ValueError) as refused:
        features.write_feature_shard(_tables(["sub-002"]), root, slug=slug, shard_idx=1, shard_index=plan,
                                     config=_config(**{key: now}))
    assert says in str(refused.value)
    assert features.read_config(root, slug)[key] == stored


# --- the slug ----------------------------------------------------------------


def test_config_slug_names_the_four_things_that_say_what_the_store_is_of():
    slug = features.config_slug
    assert slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps") == "E3600_L7_S1_steps"
    assert slug(epoch_length_s=60, length=1, step_size=1, signal_column="enmo") == "E60_L1_S1_enmo"
    assert slug(epoch_length_s=30, length=14, step_size=7, signal_column="hr_avg") == "E30_L14_S7_hr_avg"


def test_two_epoch_resolutions_get_two_directories():
    """Resolution is the fourth axis: were it in neither the slug nor
    CONFIG_KEYS, a 60 s and a 3600 s sweep of one root would write into one
    directory and `_sync_config` would accept the second."""
    a = features.config_slug(epoch_length_s=60, length=7, step_size=1, signal_column="enmo")
    b = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="enmo")
    assert a != b


def test_an_epoch_length_below_one_is_refused():
    with pytest.raises(ValueError, match="epoch_length_s must be >= 1"):
        features.config_slug(epoch_length_s=0, length=7, step_size=1, signal_column="steps")


def test_two_configurations_get_two_directories():
    # The defect this store was built to close: before it, a second run at
    # another length overwrote the first, because the length was nowhere in
    # the path.
    a = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    b = features.config_slug(epoch_length_s=3600, length=14, step_size=1, signal_column="steps")
    assert a != b


def test_a_signal_column_with_a_separator_is_refused():
    with pytest.raises(ValueError, match="legal directory name"):
        features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="a/b")


def test_config_dir_refuses_an_illegal_slug(tmp_path):
    with pytest.raises(ValueError, match="legal configuration slug"):
        features.config_dir(_root(tmp_path), "../escape")


# --- the checks --------------------------------------------------------------


def test_check_refuses_a_missing_column():
    frame = _feature_rows(["sub-001"]).drop(columns=["IS"])
    with pytest.raises(schema.SchemaError, match=r"^windowed_features: missing required column\(s\) IS\. "
                                                 r"Required: participant_id, session_id, ") as caught:
        features.check_feature_table(frame, "windowed_features")
    assert "[" not in str(caught.value)


def test_check_refuses_a_wrong_dtype():
    frame = _feature_rows(["sub-001"])
    frame["participant_id"] = frame["participant_id"].astype("object")
    with pytest.raises(schema.SchemaError, match="wrong dtype"):
        features.check_feature_table(frame, "windowed_features")


def test_the_two_tables_must_agree_one_to_one():
    tables = _tables(["sub-001"])
    tables["window_qc"] = tables["window_qc"].iloc[:1]
    with pytest.raises(schema.SchemaError, match="exactly one of each per window"):
        features.check_tables_agree(tables)


def test_mismatched_keys_are_refused_even_at_equal_length():
    # Equal row counts is the easy half; the link is about the keys.
    tables = _tables(["sub-001"])
    tables["window_qc"]["window_start"] = pd.Timestamp("2030-01-01")
    with pytest.raises(schema.SchemaError, match=r"share the same \(participant_id, window_start, window_end\) rows "
                                                 "-- the 1:1 link"):
        features.check_tables_agree(tables)


# --- writing and reading -----------------------------------------------------


def test_round_trip_returns_what_went_in(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=2)
    tables = _tables(["sub-001", "sub-002"])

    features.write_feature_shard(
        tables, root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    back = features.read_feature_tables(root, slug)

    for name in features.FEATURE_TABLES:
        expected = tables[name].sort_values(list(features.FEATURE_KEY)).reset_index(drop=True)
        got = back[name].sort_values(list(features.FEATURE_KEY)).reset_index(drop=True)
        pd.testing.assert_frame_equal(got, expected)


def test_shards_from_several_batches_read_back_as_one_table(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)

    for shard_idx, participant_id in enumerate(["sub-001", "sub-002"]):
        features.write_feature_shard(
            _tables([participant_id]), root, slug=slug, shard_idx=shard_idx,
            shard_index=plan, config=_config(),
        )

    back = features.read_feature_tables(root, slug)
    assert len(back["windowed_features"]) == 4
    assert set(back["windowed_features"]["participant_id"]) == {"sub-001", "sub-002"}


def test_a_participant_read_opens_only_their_shard(tmp_path, monkeypatch):
    # A per-participant view of a cohort-scale store must not read the cohort:
    # the index names the one shard that holds the person.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    people = ["sub-001", "sub-002", "sub-003"]
    plan = canonical.plan_shards(people, persons_per_shard=1)
    for shard_idx, participant_id in enumerate(people):
        features.write_feature_shard(
            _tables([participant_id]), root, slug=slug, shard_idx=shard_idx,
            shard_index=plan, config=_config(),
        )

    opened = []
    real = features._read_one
    monkeypatch.setattr(
        features, "_read_one", lambda path, *a, **k: opened.append(str(path)) or real(path, *a, **k)
    )
    back = features.read_feature_tables(root, slug, participant_ids=["sub-002"])

    for table in features.FEATURE_TABLES:
        assert set(back[table]["participant_id"]) == {"sub-002"}
    shards = [p for p in opened if "shard_" in p]
    assert len(shards) == len(features.FEATURE_TABLES)
    assert all("shard_00001" in p for p in shards)


def test_a_participant_absent_from_the_store_reads_as_empty(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    back = features.read_feature_tables(root, slug, participant_ids=["sub-999"])
    for table in features.FEATURE_TABLES:
        assert back[table].empty
        assert list(back[table].columns) == list(features._COLUMNS[table])


@pytest.mark.parametrize("argument, given, of", [("participant_ids", "sub-001", "participant ids"),
                                                 ("tables", "window_qc", "table names")])
def test_one_name_given_as_text_is_refused_asking_for_a_list(tmp_path, argument, given, of):
    """Read as its letters, ``participant_ids="sub-001"`` matched nobody and gave an empty table without a word.
    The words are the canonical reader's: one check serves both."""
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    with pytest.raises(TypeError) as refused:
        features.read_feature_tables(root, slug, **{argument: given})
    assert str(refused.value) == (f"{argument} must be a list of {of}, got the text {given!r}: "
                                  f"pass a list, such as [{given!r}]")


def test_a_participant_read_without_an_index_filters_the_listing(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=2)
    features.write_feature_shard(
        _tables(["sub-001", "sub-002"]), root, slug=slug, shard_idx=0,
        shard_index=plan, config=_config(),
    )
    features._index_path(root, slug, "parquet").unlink()
    back = features.read_feature_tables(root, slug, participant_ids=["sub-001"])
    assert set(back["window_qc"]["participant_id"]) == {"sub-001"}


def test_an_empty_batch_still_writes_a_shard(tmp_path):
    # A batch whose participants were all too short to yield a window is a fact
    # to record: without a file, the shard is pending for ever and finalize
    # never blesses the store.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    empty = {
        "windowed_features": _feature_rows([]).iloc[:0],
        "window_qc": _qc_rows(_feature_rows([])).iloc[:0],
    }

    features.write_feature_shard(
        empty, root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    assert features.pending_feature_shards(root, slug, plan) == set()
    assert features.read_feature_tables(root, slug)["windowed_features"].empty


def test_csv_round_trips_the_empty_qc_reason(tmp_path):
    # "" means "no criterion fired" and csv cannot tell it from a null.
    root = _root(tmp_path, fmt="csv")
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)

    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    back = features.read_feature_tables(root, slug)["window_qc"]
    assert (back["qc_fail_reasons"] == "").all()
    assert back["qc_fail_reasons"].notna().all()


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_identifiers_of_digits_alone_come_back_as_they_were_written(tmp_path, fmt):
    """A text file holds no types: read as numbers, ``007`` came back as ``7`` (and asking for ``["007"]`` found
    nobody), and a session ``01`` beside a missing one as ``1.0``."""
    root = _root(tmp_path, fmt=fmt)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["007", "010"], persons_per_shard=2)
    tables = _tables(["007", "010"])
    for frame in tables.values():
        frame["session_id"] = pd.array(["01", pd.NA, "02", "02"], dtype="string")
    features.write_feature_shard(tables, root, slug=slug, shard_idx=0, shard_index=plan, config=_config())

    back = features.read_feature_tables(root, slug)
    one = features.read_feature_tables(root, slug, participant_ids=["007"])
    for name in features.FEATURE_TABLES:
        assert back[name]["participant_id"].tolist() == ["007", "007", "010", "010"]
        assert back[name]["session_id"].tolist() == ["01", pd.NA, "02", "02"]
        assert one[name]["participant_id"].tolist() == ["007", "007"]
        # Every other column comes back with its declared type too.
        assert {c: str(t) for c, t in back[name].dtypes.items()} == features._DTYPES[name]


@pytest.mark.parametrize("declared, written", [("parquet", "parquet"), ("csv", "parquet"), ("parquet", "csv")])
def test_reading_an_unfinished_set_warns_and_a_finished_one_does_not(tmp_path, declared, written):
    """An unfinished set gave the people written so far without a word. Judged in the format the reader is given,
    not the one the folder declares: a finished parquet set in a folder declaring csv is finished."""
    root = _root(tmp_path, fmt=declared)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)

    def write(shard_idx, person):
        features.write_feature_shard(_tables([person]), root, slug=slug, shard_idx=shard_idx, shard_index=plan,
                                     config=_config(), tabular_format=written)

    write(0, "sub-001")
    with pytest.warns(RuntimeWarning, match=f"the feature set '{slug}' is not finished") as warned:
        back = features.read_feature_tables(root, slug, tabular_format=written)
    assert set(back["window_qc"]["participant_id"]) == {"sub-001"}
    assert warned[0].filename == __file__      # the caller's line, not RISE UP's

    write(1, "sub-002")
    assert features.finalize_feature_store(root, slug, plan, tabular_format=written)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = features.read_feature_tables(root, slug, tabular_format=written)
    assert set(back["window_qc"]["participant_id"]) == {"sub-001", "sub-002"}
    assert features.is_feature_store_complete(root, slug, tabular_format=written)


# --- resumption --------------------------------------------------------------


def test_pending_lists_unwritten_shards(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002", "sub-003"], persons_per_shard=1)

    assert features.pending_feature_shards(root, slug, plan) == {0, 1, 2}
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    assert features.pending_feature_shards(root, slug, plan) == {1, 2}


def test_a_shard_with_only_one_table_written_is_still_pending(tmp_path):
    # The two tables are written in sequence, so a kill between them leaves one
    # behind. Counting that shard as done would lose the other half for ever.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)

    features.write_feature_shard(
        {"windowed_features": _tables(["sub-001"])["windowed_features"]},
        root, slug=slug, shard_idx=0, shard_index=plan, config=_config(),
    )
    assert features.pending_feature_shards(root, slug, plan) == {0}


def test_writing_again_without_overwrite_leaves_the_shard_alone(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)

    written = features.write_feature_shard(
        _tables(["sub-001"], n_windows=2), root, slug=slug, shard_idx=0,
        shard_index=plan, config=_config(),
    )
    before = written["windowed_features"].read_bytes()

    features.write_feature_shard(
        _tables(["sub-001"], n_windows=5), root, slug=slug, shard_idx=0,
        shard_index=plan, config=_config(),
    )
    assert written["windowed_features"].read_bytes() == before

    features.write_feature_shard(
        _tables(["sub-001"], n_windows=5), root, slug=slug, shard_idx=0,
        shard_index=plan, config=_config(), overwrite=True,
    )
    assert written["windowed_features"].read_bytes() != before


def test_finalize_refuses_to_bless_a_partial_store(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)

    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    assert features.finalize_feature_store(root, slug, plan) is False
    assert features.is_feature_store_complete(root, slug) is False

    features.write_feature_shard(
        _tables(["sub-002"]), root, slug=slug, shard_idx=1, shard_index=plan, config=_config()
    )
    assert features.finalize_feature_store(root, slug, plan) is True
    assert features.is_feature_store_complete(root, slug) is True


# --- a resume keeps the batches the set was started with ----------------------
#
# A shard is known by its number alone, and the index says who a number holds. A
# plan cut into other batches would count a saved shard as written for people it
# does not hold, so every caller of the resume path compares the two plans.

FOUR_PEOPLE = ["sub-001", "sub-002", "sub-003", "sub-004"]


@pytest.fixture(params=["local", "bucket"])
def store(request, tmp_path):
    """A dataset folder as its caller addresses it, ``(root, filesystem)``: a local one, or a ``gs://`` one
    through a filesystem."""
    root = _root(tmp_path)
    if request.param == "local":
        return root, None
    from pyarrow import fs

    return f"gs://{root.name}", fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())


def _begun(root, filesystem=None, *, persons_per_shard=2, shards=(0,), people=tuple(FOUR_PEOPLE)):
    """A set with ``shards`` of its plan written, and the plan: ``(slug, plan)``."""
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(people, persons_per_shard=persons_per_shard)
    _write_shards(root, slug, plan, shards, filesystem)
    return slug, plan


def _write_shards(root, slug, plan, shards, filesystem=None):
    for shard_idx in shards:
        members = plan.loc[plan["shard_idx"] == shard_idx, "participant_id"].tolist()
        features.write_feature_shard(
            _tables(members), root, slug=slug, shard_idx=shard_idx, shard_index=plan, config=_config(),
            filesystem=filesystem,
        )


def test_a_resume_cut_into_other_batches_is_refused(store):
    """One batch of four people plans one shard, and shard 0 is there with two of them: counted as written, the
    set would be complete without the other two."""
    root, filesystem = store
    slug, _ = _begun(root, filesystem)
    other = canonical.plan_shards(FOUR_PEOPLE, persons_per_shard=25)
    with pytest.raises(ValueError, match="started with other batches") as refused:
        features.pending_feature_shards(root, slug, other, filesystem=filesystem)
    said = str(refused.value)
    assert "--batch-size: started with 2, now 4 or more" in said
    assert "--overwrite" in said and not any(person in said for person in FOUR_PEOPLE)


def test_a_resume_with_other_people_is_refused_counting_them(store):
    root, filesystem = store
    slug, _ = _begun(root, filesystem)
    other = canonical.plan_shards(["sub-000", *FOUR_PEOPLE[1:], "sub-005"], persons_per_shard=2)
    with pytest.raises(ValueError, match="participants: 2 added; 1 removed") as refused:
        features.pending_feature_shards(root, slug, other, filesystem=filesystem)
    assert "--batch-size:" not in str(refused.value) and "sub-0" not in str(refused.value)


def test_a_resume_with_the_same_batches_goes_on_where_it_stopped(store):
    root, filesystem = store
    slug, plan = _begun(root, filesystem)
    assert features.pending_feature_shards(root, slug, plan, filesystem=filesystem) == {1}
    # Cut at another size into the same batches, there is nothing to refuse.
    same = canonical.plan_shards(FOUR_PEOPLE, persons_per_shard=2).sample(frac=1, random_state=0)
    assert features.pending_feature_shards(root, slug, same, filesystem=filesystem) == {1}
    _write_shards(root, slug, plan, [1], filesystem)
    assert features.finalize_feature_store(root, slug, plan, filesystem=filesystem) is True
    assert features.is_feature_store_complete(root, slug, filesystem=filesystem) is True


def test_the_batches_of_one_set_of_a_split_are_not_said_to_have_a_batch_size(tmp_path):
    """Such a set has a batch for each shard of the epochs table that holds one of its people."""
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps",
                                population=features.population_slug("my_split", "pretrain_held_out"))
    plan = canonical.plan_shards(FOUR_PEOPLE, persons_per_shard=1)
    _write_shards(root, slug, plan, [0])
    moved = plan.assign(shard_idx=[0, 0, 1, 2])
    with pytest.raises(ValueError, match="started with other batches") as refused:
        features.pending_feature_shards(root, slug, moved)
    assert "--batch-size:" not in str(refused.value)
    assert "batches: started as 4 of up to 1 participant(s), now 3 of up to 2" in str(refused.value)


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_text_set_keeps_the_identifiers_its_batches_were_planned_with(tmp_path, fmt):
    """``007`` read back from a text index as the number 7 would be another person, and every resume refused."""
    root = _root(tmp_path, fmt=fmt)
    slug, plan = _begun(root, people=("001", "002", "003"), persons_per_shard=1)
    assert features.read_shard_index(root, slug)["participant_id"].tolist() == ["001", "002", "003"]
    assert features.pending_feature_shards(root, slug, plan) == {1, 2}
    _write_shards(root, slug, plan, [1, 2])
    assert features.finalize_feature_store(root, slug, plan) is True


def test_finalize_never_marks_a_set_whose_batches_are_others(store):
    root, filesystem = store
    slug, _ = _begun(root, filesystem)
    other = canonical.plan_shards(FOUR_PEOPLE, persons_per_shard=25)
    with pytest.raises(ValueError, match="started with other batches"):
        features.finalize_feature_store(root, slug, other, filesystem=filesystem)
    assert features.is_feature_store_complete(root, slug, filesystem=filesystem) is False


def test_a_set_marked_complete_without_every_batch_its_index_names_reads_as_unfinished(store):
    """The marker says one batch, the index two: what a resume with another batch size used to leave."""
    root, filesystem = store
    slug, plan = _begun(root, filesystem)
    canonical.write_complete_marker(features.config_dir(root, slug), "parquet", n_shards=1, filesystem=filesystem)
    assert features.is_feature_store_complete(root, slug, filesystem=filesystem) is False
    # The batches it was started with finish it.
    _write_shards(root, slug, plan, features.pending_feature_shards(root, slug, plan, filesystem=filesystem),
                  filesystem)
    assert features.finalize_feature_store(root, slug, plan, filesystem=filesystem) is True
    assert features.is_feature_store_complete(root, slug, filesystem=filesystem) is True


# --- the guards --------------------------------------------------------------


def test_a_different_threshold_is_refused_rather_than_blended(tmp_path):
    # The hole the slug cannot close: two runs differing only in a QC threshold
    # share a slug, and every row would record its own rule while the store
    # said nothing.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)

    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    with pytest.raises(ValueError, match="min_valid_hours_per_day: started with 16, now 12"):
        features.write_feature_shard(
            _tables(["sub-002"]), root, slug=slug, shard_idx=1, shard_index=plan,
            config=_config(min_valid_hours_per_day=12),
        )


def test_the_stored_config_is_readable(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    stored = features.read_config(root, slug)
    assert stored["min_valid_days_per_window"] == 7
    assert stored["signal_column"] == "steps"


def test_a_moved_shard_plan_is_refused(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )

    moved = canonical.plan_shards(["sub-001", "sub-002", "sub-003"], persons_per_shard=2)
    with pytest.raises(ValueError, match="started with other batches"):
        features.write_feature_shard(
            _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=moved,
            config=_config(),
        )


def test_overwrite_may_replace_the_plan_and_the_config(tmp_path):
    # The one situation where both are MEANT to change: a rebuild is a run
    # under new rules. Refusing here sent the operator in a circle -- the
    # refusal message says "rebuild with overwrite", which is what they asked
    # for. The same fix canonical._sync_shard_index already records making.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )

    wider = canonical.plan_shards(["sub-001", "sub-002", "sub-003"], persons_per_shard=3)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=wider,
        config=_config(max_gap_days=7), overwrite=True,
    )
    assert features.read_config(root, slug)["max_gap_days"] == 7


def test_a_participant_in_the_wrong_shard_is_refused(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    with pytest.raises(ValueError, match="different shard"):
        features.write_feature_shard(
            _tables(["sub-002"]), root, slug=slug, shard_idx=0, shard_index=plan,
            config=_config(),
        )


def test_an_error_message_never_echoes_a_participant_id(tmp_path):
    # Identifiers are individual-level data and these messages land in logs.
    # The count is the diagnosis; the caller has the frame.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    with pytest.raises(ValueError) as excinfo:
        features.write_feature_shard(
            _tables(["sub-002"]), root, slug=slug, shard_idx=0, shard_index=plan,
            config=_config(),
        )
    assert "sub-002" not in str(excinfo.value)


def test_an_unknown_table_name_is_refused(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    with pytest.raises(ValueError, match="unknown feature table"):
        features.write_feature_shard(
            {"epochs": _feature_rows(["sub-001"])}, root, slug=slug, shard_idx=0,
            shard_index=plan, config=_config(),
        )


def test_a_shard_outside_the_plan_is_refused(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    with pytest.raises(ValueError, match="not in the plan"):
        features.write_feature_shard(
            _tables(["sub-001"]), root, slug=slug, shard_idx=9, shard_index=plan,
            config=_config(),
        )


def test_store_config_refuses_to_omit_a_threshold():
    # Keyword-only and exhaustive: a forgotten threshold must be a TypeError
    # here, not a sidecar that quietly omits the parameter that changed.
    with pytest.raises(TypeError):
        features.store_config(length=7, step_size=1, signal_column="steps")


def test_a_different_max_gap_days_is_refused(tmp_path):
    # Bounding decides which windows EXIST, so two stores built under different
    # budgets are different stores -- and the slug cannot tell them apart.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    with pytest.raises(ValueError, match="max_gap_days: started with 1, now 7"):
        features.write_feature_shard(
            _tables(["sub-002"]), root, slug=slug, shard_idx=1, shard_index=plan,
            config=_config(max_gap_days=7),
        )


def test_a_different_epoch_length_is_refused_even_under_a_forced_slug(tmp_path):
    """Belt and braces on the resolution in the slug.

    The slug normally keeps two resolutions apart, so this reaches
    ``_sync_config`` by writing both into a slug built for one of them --
    which is exactly the shape a hand-built path, or a sidecar written before
    ``epoch_length_s`` was a CONFIG_KEY, presents. Unchecked, this second
    write would be **accepted** and the sidecar would go on reporting 3600.
    """
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    with pytest.raises(ValueError, match="epoch_length_s: started with 3600, now 60"):
        features.write_feature_shard(
            _tables(["sub-002"]), root, slug=slug, shard_idx=1, shard_index=plan,
            config=_config(epoch_length_s=60),
        )
    assert features.read_config(root, slug)["epoch_length_s"] == 3600


def test_a_sidecar_predating_the_epoch_length_key_is_refused(tmp_path):
    """A store written before ``epoch_length_s`` was a key has none at all.

    ``_sync_config`` compares with ``stored.get(k)``, so the absent key reads
    back as ``None`` -- which equals no resolution any run could pass. The
    store is refused by name rather than blended into, which is what makes the
    four local stores a rebuild rather than a silent mix.
    """
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    legacy = features.read_config(root, slug)
    del legacy["epoch_length_s"]
    features.config_path(root, slug).write_text(json.dumps(legacy, indent=2), encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match="epoch_length_s: started with none, now 3600"):
        features.write_feature_shard(
            _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan,
            config=_config(),
        )


def test_store_config_records_the_circadian_definitions_from_the_code():
    from riseup.preprocessing.windowing.features.circadian import CIRCADIAN_DEFINITIONS

    config = _config()
    assert config["circadian_definitions"] == CIRCADIAN_DEFINITIONS
    assert "circadian_definitions" in features.CONFIG_KEYS
    # Not a parameter: nothing passed alongside can claim another version.
    assert _config(circadian_definitions="older")["circadian_definitions"] == CIRCADIAN_DEFINITIONS


def test_store_config_records_the_version_that_computed_the_set_and_no_resume_compares_it(tmp_path):
    import riseup

    config = _config()
    assert config["riseup_version"] == riseup.__version__
    assert _config(riseup_version="another")["riseup_version"] == riseup.__version__
    assert "riseup_version" not in (*features.CONFIG_KEYS, *features.RESUME_KEYS)
    # A set begun by another version, or before the key existed, resumes; the file keeps who started it.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    for shard_idx, (person, version) in enumerate([("sub-001", "0.0.1"), ("sub-002", riseup.__version__)]):
        features.write_feature_shard(_tables([person]), root, slug=slug, shard_idx=shard_idx, shard_index=plan,
                                     config={**config, "riseup_version": version})
    assert features.read_config(root, slug)["riseup_version"] == "0.0.1"


@pytest.mark.parametrize("legacy_value", [None, "2026-01-01"])
def test_a_store_computed_under_other_circadian_definitions_is_refused(tmp_path, legacy_value):
    """A sidecar from before the key existed, or from other formulas, is refused
    on resume: a column under the old formulas means something else."""
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan, config=_config()
    )
    legacy = features.read_config(root, slug)
    if legacy_value is None:
        del legacy["circadian_definitions"]
    else:
        legacy["circadian_definitions"] = legacy_value
    features.config_path(root, slug).write_text(json.dumps(legacy, indent=2), encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match="computes the circadian features: started with"):
        features.write_feature_shard(
            _tables(["sub-001"]), root, slug=slug, shard_idx=0, shard_index=plan,
            config=_config(),
        )


def test_reading_a_store_that_does_not_exist_raises(tmp_path):
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    with pytest.raises(FileNotFoundError):
        features.read_feature_tables(root, slug)


# --- orphaned shards ---------------------------------------------------------
#
# A rebuild over a SMALLER cohort replaces the plan and config.json but leaves
# the wider run's shard files on disk. Were `read_feature_tables` to glob the
# directory and fold them back in, and `finalize_feature_store` to bless the
# store on top, a read would return a cohort nobody asked for, mixing rows
# computed under two configurations. `io/canonical.py` records the same rule.


def _shrink_to_one_shard(tmp_path):
    """Write a three-shard store, then rebuild it over one shard's cohort.

    Returns ``(root, slug, small_plan)`` with shards 1 and 2 orphaned on disk.
    """
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    people = ["sub-001", "sub-002", "sub-003"]

    big = canonical.plan_shards(people, persons_per_shard=1)
    for shard_idx, participant_id in enumerate(people):
        features.write_feature_shard(
            _tables([participant_id]), root, slug=slug, shard_idx=shard_idx,
            shard_index=big, config=_config(),
        )

    small = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0,
        shard_index=small, config=_config(), overwrite=True,
    )
    return root, slug, small


def test_a_shrinking_rebuild_leaves_orphans_that_are_reported(tmp_path):
    root, slug, small = _shrink_to_one_shard(tmp_path)
    assert features.unplanned_feature_shards(root, slug, small) == {1, 2}
    # The files really are still there -- this is detection, not deletion.
    directory = features.feature_table_dir(root, slug, "windowed_features")
    assert len(list(directory.glob("shard_*.parquet"))) == 3


def test_reading_ignores_shards_the_plan_does_not_name(tmp_path):
    root, slug, _ = _shrink_to_one_shard(tmp_path)
    back = features.read_feature_tables(root, slug)
    for table in features.FEATURE_TABLES:
        assert set(back[table]["participant_id"]) == {"sub-001"}


def test_finalize_refuses_over_an_orphan_and_says_which(tmp_path):
    root, slug, small = _shrink_to_one_shard(tmp_path)
    with pytest.warns(UserWarning, match=r"does not name: \[1, 2\]"):
        assert features.finalize_feature_store(root, slug, small) is False
    assert features.is_feature_store_complete(root, slug) is False


def test_a_clean_store_still_finalizes_without_warning(tmp_path):
    # The guard must not fire on the ordinary path.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    for shard_idx, participant_id in enumerate(["sub-001", "sub-002"]):
        features.write_feature_shard(
            _tables([participant_id]), root, slug=slug, shard_idx=shard_idx,
            shard_index=plan, config=_config(),
        )
    assert features.unplanned_feature_shards(root, slug, plan) == set()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        assert features.finalize_feature_store(root, slug, plan) is True


def test_a_store_with_no_index_is_still_readable(tmp_path):
    # The backstop: this module always writes an index, so a store without one
    # was assembled by hand. Listing is the only thing left to go on, and it is
    # what canonical._read_sharded falls back to for a pre-index store.
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    plan = canonical.plan_shards(["sub-001"], persons_per_shard=1)
    features.write_feature_shard(
        _tables(["sub-001"]), root, slug=slug, shard_idx=0,
        shard_index=plan, config=_config(),
    )
    features._index_path(root, slug, "parquet").unlink()

    back = features.read_feature_tables(root, slug)
    assert set(back["windowed_features"]["participant_id"]) == {"sub-001"}


def test_an_index_naming_no_present_shard_reads_as_empty_not_missing(tmp_path):
    # Distinguishable states: "nothing was ever written here" is a
    # FileNotFoundError, "the plan names none of what is here" is a store to
    # inspect -- so an empty, correctly typed frame.
    root, slug, _ = _shrink_to_one_shard(tmp_path)
    for table in features.FEATURE_TABLES:
        features.shard_path(
            root, slug, table, 0, tabular_format="parquet"
        ).unlink()

    back = features.read_feature_tables(root, slug)
    for table in features.FEATURE_TABLES:
        assert back[table].empty
        assert list(back[table].columns) == list(features._COLUMNS[table])


def test_a_stale_complete_marker_does_not_survive_a_shrinking_rebuild(tmp_path):
    # The hole the first version of this guard left. Run 1 finishes cleanly and
    # writes _COMPLETE. Run 2 rebuilds over a smaller cohort, so finalize
    # declines to write a NEW marker -- but the old one is still on disk, and
    # `run_windowing.py` uses is_feature_store_complete as its overwrite guard.
    # Completeness is derived from the store's own index, not cached in a file.
    root, slug, small = _shrink_to_one_shard(tmp_path)
    marker = features.config_dir(root, slug) / canonical.COMPLETE_MARKER

    # Simulate the earlier clean run having blessed the store.
    marker.write_text("", encoding="utf-8", newline="\n")
    assert marker.exists()

    assert features.is_feature_store_complete(root, slug) is False
    # Nothing was deleted to achieve that -- the stale marker is disbelieved,
    # not removed.
    assert marker.exists()


def test_completeness_is_restored_once_the_orphans_are_cleared(tmp_path):
    root, slug, small = _shrink_to_one_shard(tmp_path)
    for table in features.FEATURE_TABLES:
        for shard_idx in (1, 2):
            features.shard_path(
                root, slug, table, shard_idx, tabular_format="parquet"
            ).unlink()

    assert features.unplanned_feature_shards(root, slug, small) == set()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert features.finalize_feature_store(root, slug, small) is True
    assert features.is_feature_store_complete(root, slug) is True


def test_the_completion_marker_says_what_it_completed(tmp_path):
    """Not a zero-byte ``""``: both stores stamp themselves with the same
    writer, so a marker can be read rather than merely found."""
    root = _root(tmp_path)
    slug = features.config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    people = ["sub-001", "sub-002"]
    plan = canonical.plan_shards(people, persons_per_shard=1)
    for shard_idx, participant_id in enumerate(people):
        features.write_feature_shard(
            _tables([participant_id]), root, slug=slug, shard_idx=shard_idx,
            shard_index=plan, config=_config(),
        )
    assert features.finalize_feature_store(root, slug, plan) is True

    payload = json.loads(
        (features.config_dir(root, slug) / canonical.COMPLETE_MARKER).read_text(encoding="utf-8")
    )
    assert payload["layout_version"] == canonical.SHARD_LAYOUT_VERSION
    assert payload["n_shards"] == 2
    assert payload["tabular_format"] == "parquet"
    assert payload["written_utc"]
    # Shard counts are not disclosive; a participant identifier would be.
    assert not any(p in json.dumps(payload) for p in people)


# --- config and index compared once per run --------------------------------


def test_a_sync_cache_stops_the_sidecars_being_re_read_every_batch(tmp_path, monkeypatch):
    root = _root(tmp_path)
    plan = canonical.plan_shards(["p1", "p2", "p3"], persons_per_shard=1)
    reads = {"config": 0, "index": 0}
    real_config, real_index = features.read_config, canonical._read_index_frame

    def _count_config(*a, **k):
        reads["config"] += 1
        return real_config(*a, **k)

    def _count_index(*a, **k):
        reads["index"] += 1
        return real_index(*a, **k)

    monkeypatch.setattr(features, "read_config", _count_config)
    monkeypatch.setattr(canonical, "_read_index_frame", _count_index)

    cache: set[str] = set()
    for shard_idx, pid in enumerate(["p1", "p2", "p3"]):
        features.write_feature_shard(
            _tables([pid]), root, slug="E60_L7_S1_enmo", shard_idx=shard_idx,
            shard_index=plan, config=_config(), sync_cache=cache,
        )
    assert reads == {"config": 1, "index": 0}   # written once, never re-read
    assert len(cache) == 2

    reads.update(config=0, index=0)
    for shard_idx, pid in enumerate(["p1", "p2", "p3"]):
        features.write_feature_shard(
            _tables([pid]), root, slug="E60_L7_S1_enmo", shard_idx=shard_idx,
            shard_index=plan, config=_config(),
        )
    assert reads == {"config": 3, "index": 3}   # the pre-F8 behaviour, per batch


# --- list_feature_sets -------------------------------------------------------


def _written(root, *slugs):
    """Feature sets under ``features/``, each a folder with its ``config.json``."""
    for slug in slugs:
        folder = root / "features" / slug
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8", newline="\n")


def test_the_feature_sets_of_a_folder_are_listed_by_name_and_a_stray_file_is_not(tmp_path):
    root = _root(tmp_path)
    _written(root, "E3600_L7_S1_steps", "E3600_L7_S1_hr_avg")
    (root / "features" / "notes.txt").write_text("mine", encoding="utf-8", newline="\n")
    assert features.list_feature_sets(root) == ["E3600_L7_S1_hr_avg", "E3600_L7_S1_steps"]
    assert features.list_feature_sets(str(root)) == ["E3600_L7_S1_hr_avg", "E3600_L7_S1_steps"]


def test_a_folder_with_no_feature_set_or_no_folder_at_all_gives_an_empty_list(tmp_path):
    root = _root(tmp_path)
    assert features.list_feature_sets(root) == []
    (root / "features").mkdir()
    assert features.list_feature_sets(root) == []
    assert features.list_feature_sets(tmp_path / "nowhere") == []


def test_a_listed_name_reads_its_feature_set_an_unfinished_one_with_a_warning(tmp_path):
    root = _root(tmp_path)
    plan = canonical.plan_shards(["sub-001", "sub-002"], persons_per_shard=1)
    features.write_feature_shard(_tables(["sub-001"]), root, slug="E60_L7_S1_enmo", shard_idx=0, shard_index=plan,
                                 config=_config())
    [name] = features.list_feature_sets(root)
    with pytest.warns(RuntimeWarning, match="is not finished"):
        assert len(features.read_feature_tables(root, name)["windowed_features"]) == 2


def test_a_file_called_features_and_a_cloud_location_without_its_filesystem_are_refused(tmp_path):
    root = _root(tmp_path)
    (root / "features").write_text("not a folder", encoding="utf-8", newline="\n")
    with pytest.raises(NotADirectoryError):
        features.list_feature_sets(root)
    with pytest.raises(ValueError, match="filesystem"):
        features.list_feature_sets("gs://bucket/study")


def test_the_feature_sets_of_a_cloud_location_are_listed_with_its_filesystem(tmp_path):
    from pyarrow import fs

    _written(tmp_path / "bucket" / "study", "E3600_L7_S1_steps")
    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    assert features.list_feature_sets("gs://bucket/study", filesystem=bucket) == ["E3600_L7_S1_steps"]
