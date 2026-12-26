"""Normalisation: exact streaming moments, a file that refuses to be reused wrongly."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riseup.models.data import normalise  # noqa: E402
from riseup.models.data import reader  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from riseup.preprocessing.outcomes import splits  # noqa: E402
from riseup.preprocessing.windowing.features.circadian import cosinor  # noqa: E402
from tests.models.data.test_reader import HOURLY  # noqa: E402
from tests.models.data.test_reader import _store  # noqa: E402

CHANNELS = ("steps", "hr_avg")
TRANSFORMS = ("log1p", "raw")


def _setup(tmp_path, n_participants=8):
    root = _store(tmp_path, n_participants=n_participants, persons_per_shard=2, n_days=6)
    index = reader.cohort_shards(root, epoch_length_s=HOURLY)
    parts = splits.assign(
        index["participant_id"], pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25, seed=7, strategy="permutation"
    )
    described = splits.describe(
        parts, pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25, seed=7, strategy="permutation"
    )
    return root, index, parts, described


def _load_or_fit(root, index, parts, described, **kwargs):
    defaults = dict(
        epoch_length_s=HOURLY,
        channels=CHANNELS,
        transforms=TRANSFORMS,
        train_ids=parts["pretrain_fit"],
        split=described,
        shard_index=index,
        shards=normalise.plan_shards(index, parts["pretrain_fit"], 0),
        progress=False,
    )
    defaults.update(kwargs)
    return normalise.load_or_fit(root, **defaults)


def test_streaming_moments_equal_the_all_in_memory_answer():
    rng = np.random.default_rng(0)
    chunks = [rng.normal(3.0, 2.0, size=n) for n in (10, 1, 500, 37)]
    chunks[2][::7] = np.nan

    moments = normalise.RunningMoments(1)
    for chunk in chunks[:2]:
        moments.update(0, chunk)
    other = normalise.RunningMoments(1)
    for chunk in chunks[2:]:
        other.update(0, chunk)
    moments.merge(other)

    everything = np.concatenate(chunks)
    everything = everything[np.isfinite(everything)]
    mean, std = moments.finalise()
    assert mean[0] == pytest.approx(everything.mean(), rel=1e-12)
    assert std[0] == pytest.approx(everything.std(), rel=1e-10)


def test_a_channel_with_no_spread_is_refused_rather_than_divided_by():
    moments = normalise.RunningMoments(1)
    moments.update(0, np.full(10, 4.0))
    with pytest.raises(ValueError, match="no spread"):
        moments.finalise()


def test_the_fit_sees_the_training_participants_and_nobody_else(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    transform, record, fitted = _load_or_fit(root, index, parts, described)

    epochs = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=HOURLY, participant_ids=parts["pretrain_fit"]
    )["epochs"]
    for position, (channel, name) in enumerate(zip(CHANNELS, TRANSFORMS)):
        values = cosinor.apply_transform(
            epochs[channel].to_numpy(dtype="float64", na_value=np.nan), name
        )
        values = values[np.isfinite(values)]
        assert transform.mean[position] == pytest.approx(values.mean(), rel=1e-9)
        assert transform.std[position] == pytest.approx(values.std(), rel=1e-9)
        assert record["n_values"][channel] == values.size
    assert fitted
    assert record["n_participants"] == len(parts["pretrain_fit"])


def test_a_present_file_is_reused_and_a_disagreeing_one_is_refused(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    first, _, fitted = _load_or_fit(root, index, parts, described)
    again, _, refitted = _load_or_fit(root, index, parts, described)
    assert fitted and not refitted
    assert again == first

    other = {**described, "seed": 99}
    with pytest.raises(ValueError, match="different settings"):
        _load_or_fit(root, index, parts, other)
    with pytest.raises(ValueError, match="different settings"):
        _load_or_fit(root, index, parts, described, transforms=("raw", "raw"))

    replaced, record, fitted = _load_or_fit(
        root, index, parts, described, transforms=("raw", "raw"), overwrite=True
    )
    assert fitted and record["transforms"] == ["raw", "raw"]
    assert replaced.mean[0] != first.mean[0]


def _finish_a_build(root):
    """Record a finished build of the canonical tables, as a store rebuild does; its id."""
    build_id = canonical.start_build(root, command="test", overwrite=True)
    canonical.finish_build(root, build_id)
    return build_id


def test_statistics_fitted_on_another_build_are_refused_and_overwrite_refits(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    first = _finish_a_build(root)
    _, record, _ = _load_or_fit(root, index, parts, described)
    assert record["canonical_build_id"] == first
    assert not _load_or_fit(root, index, parts, described)[2]   # the same build: reused

    second = _finish_a_build(root)
    with pytest.raises(ValueError, match="rebuilt"):
        _load_or_fit(root, index, parts, described)
    _, record, fitted = _load_or_fit(root, index, parts, described, overwrite=True)
    assert fitted and record["canonical_build_id"] == second


def test_statistics_of_an_unknown_build_are_reused_after_a_build(tmp_path):
    root, index, parts, described = _setup(tmp_path)   # a store with no build record
    _, record, _ = _load_or_fit(root, index, parts, described)
    assert record["canonical_build_id"] is None
    _finish_a_build(root)
    assert not _load_or_fit(root, index, parts, described)[2]


def test_another_build_needs_both_builds_known_and_different():
    fitted_on_another = normalise.fitted_on_another_build
    assert fitted_on_another({"canonical_build_id": "a"}, "b")
    assert not fitted_on_another({"canonical_build_id": "a"}, "a")
    assert not fitted_on_another({"canonical_build_id": None}, "b")   # fitted on an unknown build
    assert not fitted_on_another({"canonical_build_id": "a"}, None)   # the store's build is unknown
    assert not fitted_on_another(None, "b")
    # Fitted on a build that never recorded itself as finished: that build, under its own key.
    assert fitted_on_another({"canonical_build_id": None, "unfinished_build_id": "a"}, "b")
    assert not fitted_on_another({"canonical_build_id": None, "unfinished_build_id": "a"}, "a")


#: What a record fitted on a finished build holds: the same keys as before a build that never recorded itself as
#: finished had a key of its own.
FINISHED_RECORD_KEYS = {"epoch_length_s", "channels", "transforms", "split", "shards", "statistics", "n_participants",
                        "n_values", "canonical_build_id", "fitted_utc"}


def _start_a_build(root):
    """Open a build of the canonical tables that never records itself as finished (its tables stay whole); its id."""
    return canonical.start_build(root, command="a build that never recorded itself as finished", overwrite=True)


def test_statistics_fitted_on_a_finished_build_record_what_they_did_before(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    first = _finish_a_build(root)
    _, record, _ = _load_or_fit(root, index, parts, described)
    assert set(record) == FINISHED_RECORD_KEYS and record["canonical_build_id"] == first
    slug = normalise.slug_for(epoch_length_s=HOURLY, channels=CHANNELS)
    assert set(normalise.read_record(root, slug)) == FINISHED_RECORD_KEYS


def test_statistics_fitted_on_an_unfinished_build_name_it_and_are_refused_after_a_rebuild(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    unfinished = _start_a_build(root)
    _, record, fitted = _load_or_fit(root, index, parts, described)
    assert fitted and record["canonical_build_id"] is None and record["unfinished_build_id"] == unfinished
    assert not _load_or_fit(root, index, parts, described)[2]   # the same build: reused
    canonical.finish_build(root, unfinished)                     # the same build, now finished: still reused
    assert not _load_or_fit(root, index, parts, described)[2]

    rebuilt = _finish_a_build(root)
    with pytest.raises(ValueError, match=f"fitted on build {unfinished}.*rebuilt \\(build {rebuilt}\\)"):
        _load_or_fit(root, index, parts, described)
    _, record, fitted = _load_or_fit(root, index, parts, described, overwrite=True)
    assert fitted and set(record) == FINISHED_RECORD_KEYS and record["canonical_build_id"] == rebuilt


def test_statistics_of_a_finished_build_are_refused_once_another_build_starts(tmp_path):
    """The root's last recorded build counts, finished or not: a build begun since (killed before it recorded itself
    as finished, its tables whole) is another build."""
    root, index, parts, described = _setup(tmp_path)
    first = _finish_a_build(root)
    _load_or_fit(root, index, parts, described)
    started = _start_a_build(root)
    with pytest.raises(ValueError, match=f"fitted on build {first}.*has been started since \\(build {started}\\)"):
        _load_or_fit(root, index, parts, described)
    _, record, fitted = _load_or_fit(root, index, parts, described, overwrite=True)
    assert fitted and record["canonical_build_id"] is None and record["unfinished_build_id"] == started


def test_a_record_without_the_unfinished_key_reads_as_before_an_unknown_build(tmp_path):
    """A record fitted while the build was unfinished, before the key existed: its build is unknown, never out of
    date, whatever the root holds since."""
    root, index, parts, described = _setup(tmp_path)
    _load_or_fit(root, index, parts, described)   # no build record: canonical_build_id null, no other key
    slug = normalise.slug_for(epoch_length_s=HOURLY, channels=CHANNELS)
    assert set(normalise.read_record(root, slug)) == FINISHED_RECORD_KEYS
    _start_a_build(root)
    assert not _load_or_fit(root, index, parts, described)[2]
    _finish_a_build(root)
    assert not _load_or_fit(root, index, parts, described)[2]


def test_a_fit_over_a_handful_of_participants_is_made_whatever_the_root_declares(tmp_path):
    """No cohort is refused for its size (the floor-removal job): a declared floor changes nothing here."""
    root, index, parts, described = _setup(tmp_path)
    _transform, record, fitted = _load_or_fit(root, index, parts, described)
    assert fitted and 0 < record["n_participants"] < 20
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"TabularFileFormat": "parquet"}
    path.write_text(json.dumps({**description, "DisclosureFloor": 30}), encoding="utf-8", newline="\n")
    _transform, again, fitted = _load_or_fit(root, index, parts, described, overwrite=True)
    assert fitted and again["statistics"] == record["statistics"]


def test_the_record_holds_no_participant_id(tmp_path):
    root, index, parts, described = _setup(tmp_path)
    _load_or_fit(root, index, parts, described)
    slug = normalise.slug_for(epoch_length_s=HOURLY, channels=CHANNELS)
    text = json.dumps(normalise.read_record(root, slug))
    assert not any(pid in text for pid in index["participant_id"].astype(str))


def test_the_torch_transform_is_the_numpy_one_and_inverts():
    transform = normalise.ChannelTransform(
        channels=("steps", "enmo", "hr_avg"),
        transforms=("log1p", "log_mg_plus_1", "raw"),
        mean=(1.0, 2.0, 60.0),
        std=(2.0, 0.5, 10.0),
    )
    native = np.array([[0.0, 0.0, 50.0], [1200.0, 0.04, 71.0], [np.nan, 0.2, np.nan]])
    expected = np.stack(
        [
            (cosinor.apply_transform(native[:, i], name) - transform.mean[i]) / transform.std[i]
            for i, name in enumerate(transform.transforms)
        ],
        axis=-1,
    )
    applied = transform.apply(torch.tensor(native, dtype=torch.float64))
    np.testing.assert_allclose(applied.numpy(), expected, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        transform.invert(applied).numpy(), native, rtol=1e-9, atol=1e-9, equal_nan=True
    )
    assert normalise.ChannelTransform.from_state_dict(transform.state_dict()) == transform


def test_a_transform_is_checked_against_its_column():
    assert normalise.resolve_transforms(("steps", "hr_avg")) == ("log1p", "raw")
    assert normalise.resolve_transforms(("steps",), {"steps": "raw"}) == ("raw",)
    with pytest.raises(ValueError):
        normalise.resolve_transforms(("hr_avg",), {"hr_avg": "log1p"})
    with pytest.raises(ValueError, match="not carried"):
        normalise.resolve_transforms(("steps",), {"enmo": "raw"})


def test_the_shard_plan_spreads_and_zero_means_all(tmp_path):
    root, index, parts, _ = _setup(tmp_path)
    everything = normalise.plan_shards(index, parts["pretrain_fit"], 0)
    assert everything == sorted(
        set(index.loc[index["participant_id"].isin(parts["pretrain_fit"]), "shard_idx"])
    )
    assert len(normalise.plan_shards(index, parts["pretrain_fit"], 2)) == 2
