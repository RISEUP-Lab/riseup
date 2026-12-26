"""The robust statistic: median and IQR over the pretrain_fit participants' worn hours.

What this file holds: a histogram quantile is within half a bin of ``numpy.quantile`` and does not depend on
the order the shards arrive in; the fit reads pretrain_fit participants only and keeps their worn hours only,
``<NA>`` wear as not worn; the record names its settings, holds no participant id and is refused when they
disagree; the torch transform equals the numpy one, and an artifact from before the robust statistic still
loads.
"""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from riseup.models.data import normalise, reader  # noqa: E402
from riseup.preprocessing import schema  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from tests.models.data.test_reader import _epochs  # noqa: E402

GRID = (0.0, 10.0, 1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_histogram_quantile_is_within_half_a_bin_of_numpys(seed):
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.gamma(2.0, 1.2, 5_000).clip(0, 9.99), np.full(700, 3.0), rng.uniform(0, 9.9, 300)])
    histogram = normalise.RunningHistogram(*GRID)
    histogram.update(values)
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert abs(histogram.quantile(q) - np.quantile(values, q)) <= GRID[2] / 2 + 1e-12


def test_shards_merge_to_one_pass_in_any_order():
    rng = np.random.default_rng(3)
    parts = [rng.normal(5, 1, n).clip(0, 9.99) for n in (10, 400, 2_000)]
    whole = normalise.RunningHistogram(*GRID)
    whole.update(np.concatenate(parts))
    merged = normalise.RunningHistogram(*GRID)
    for part in reversed(parts):
        piece = normalise.RunningHistogram(*GRID)
        piece.update(part)
        merged.merge(piece)
    assert np.array_equal(whole.counts, merged.counts)
    with pytest.raises(ValueError, match="different grids"):
        merged.merge(normalise.RunningHistogram(0.0, 10.0, 1e-2))


def test_a_quantile_off_the_grid_or_over_too_few_values_is_refused():
    histogram = normalise.RunningHistogram(*GRID)
    histogram.update(np.array([5.0]))
    with pytest.raises(ValueError, match="at least 2 values"):
        histogram.quantile(0.5)
    histogram.update(np.array([50.0, 60.0, 70.0]))
    with pytest.raises(ValueError, match="outside the grid"):
        histogram.quantile(0.5)


# --- the fit over a store ------------------------------------------------------------------------------------


def _store(tmp_path):
    """Four participants. Steps are low on worn hours and huge where wear is False or <NA>, so a fit that kept
    an unworn hour, or read a participant outside pretrain_fit (``sub-004``, all huge), would move far off."""
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Acronym": "test", "TabularFileFormat": "parquet"}),
                                                        encoding="utf-8", newline="\n")
    frames = []
    for pid in (1, 2, 3, 4):
        frame = _epochs(pid, n_days=6, steps_of=lambda h: (h * 7) % 50)
        hours = frame["timestamp"].dt.hour
        frame["wear_flag"] = pd.array(np.where(hours.isin([2, 3]), False, True), dtype="boolean")
        frame.loc[hours == 4, "wear_flag"] = pd.NA
        unworn = ~frame["wear_flag"].fillna(False).to_numpy(dtype=bool)
        frame.loc[unworn | (pid == 4), "steps"] = 30_000.0
        frame.loc[unworn | (pid == 4), "hr_avg"] = 250.0
        frames.append(frame)
    epochs = pd.concat(frames, ignore_index=True).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path, persons_per_shard=2)
    return tmp_path, epochs


def _fit(root, **kwargs):
    index = reader.cohort_shards(root, epoch_length_s=3600)
    settings = dict(epoch_length_s=3600, channels=("steps", "hr_avg"), transforms=("log1p", "raw"),
                    worn_column="wear_flag", train_ids=["sub-001", "sub-002", "sub-003"],
                    split={"strategy": "test"}, shard_index=index,
                    shards=sorted(index["shard_idx"].unique().tolist()), progress=False)
    settings.update(kwargs)
    return normalise.load_or_fit_robust(root, **settings)


def test_the_fit_is_the_median_and_iqr_of_the_training_participants_worn_hours(tmp_path):
    root, epochs = _store(tmp_path)
    transform, record, fitted = _fit(root)
    assert fitted
    train = epochs["participant_id"].isin(["sub-001", "sub-002", "sub-003"])
    worn = epochs["wear_flag"].fillna(False).to_numpy(dtype=bool)
    hours = epochs.loc[train & worn]
    steps, hr = hours["steps"].to_numpy(float), hours["hr_avg"].to_numpy(float)

    def median_iqr(x):
        q25, q50, q75 = np.quantile(x, [0.25, 0.5, 0.75])
        return q50, q75 - q25

    width = normalise.ROBUST_GRID[("steps", "log1p")][2]
    for (centre, scale), expected in [
        ((transform.centre[0], transform.scale[0]), median_iqr(np.log1p(steps))),
        ((transform.target_centre[0], transform.target_scale[0]), median_iqr(np.log(steps[steps > 0]))),
    ]:
        assert abs(centre - expected[0]) <= width and abs(scale - expected[1]) <= 2 * width
    hr_width = normalise.ROBUST_GRID[("hr_avg", "raw")][2]
    assert abs(transform.centre[1] - median_iqr(hr)[0]) <= hr_width
    assert transform.target_transforms == ("log_positive", "raw")
    assert record["n_participants"] == 3 and record["n_values"]["input"]["steps"] == len(steps)
    assert record["n_values"]["target"]["steps"] == int((steps > 0).sum())


def test_the_record_names_its_settings_holds_no_id_and_is_reused_or_refused(tmp_path):
    root, _ = _store(tmp_path)
    _fit(root)
    path = normalise.normalisation_path(root, "E3600_steps-hr_avg_robust")
    text = open(path, encoding="utf-8").read()
    assert "sub-00" not in text and "counts" not in text
    record = json.loads(text)
    assert set(normalise.ROBUST_NORM_KEYS) <= set(record) and record["statistic"] == "robust"
    assert record["statistics"]["kind"] == "robust"

    again, _, fitted = _fit(root)
    assert not fitted and again == normalise.RobustTransform.from_state_dict(record["statistics"])
    with pytest.raises(ValueError, match="different settings"):
        _fit(root, split={"strategy": "another"})
    # The moments file of the same channels is another file: the two statistics coexist.
    assert normalise.read_record(root, "E3600_steps-hr_avg") is None


def test_robust_statistics_fitted_on_an_unfinished_build_name_it_and_are_refused_after_a_rebuild(tmp_path):
    """As the moments' (``test_normalise.py``): the build read is recorded finished or not, and compared with the
    root's last recorded build."""
    root, _ = _store(tmp_path)
    finished = canonical.start_build(root, command="a finished build", overwrite=True)
    canonical.finish_build(root, finished)
    _, record, _ = _fit(root)
    assert record["canonical_build_id"] == finished and "unfinished_build_id" not in record
    unfinished = canonical.start_build(root, command="a build that never recorded itself as finished", overwrite=True)
    started = f"fitted on build {finished}.*has been started since \\(build {unfinished}\\)"
    with pytest.raises(ValueError, match=started):
        _fit(root)
    _, record, fitted = _fit(root, overwrite=True)
    assert fitted and record["canonical_build_id"] is None and record["unfinished_build_id"] == unfinished
    assert not _fit(root)[2]
    rebuilt = canonical.start_build(root, command="a rebuild", overwrite=True)
    canonical.finish_build(root, rebuilt)
    with pytest.raises(ValueError, match=f"fitted on build {unfinished}.*rebuilt \\(build {rebuilt}\\)"):
        _fit(root)


def test_a_channel_with_no_declared_grid_is_refused(tmp_path):
    root, _ = _store(tmp_path)
    with pytest.raises(ValueError, match="no histogram grid"):
        _fit(root, channels=("steps", "hr_avg"), transforms=("raw", "raw"))


# --- the transform -------------------------------------------------------------------------------------------


def _transform():
    return normalise.RobustTransform(
        channels=("steps", "hr_avg"), transforms=("log1p", "raw"), centre=(3.0, 70.0), scale=(2.0, 12.0),
        target_transforms=("log_positive", "raw"), target_centre=(4.0, 70.0), target_scale=(1.5, 12.0),
    )


def test_the_torch_transform_is_the_numpy_one_and_inverts():
    transform = _transform()
    native = np.array([[0.0, 61.0], [12.0, np.nan], [np.nan, 90.0], [3_000.0, 55.0]])
    applied = transform.apply(torch.tensor(native)).numpy()
    expected = (np.stack([np.log1p(native[:, 0]), native[:, 1]], axis=1) - [3.0, 70.0]) / [2.0, 12.0]
    np.testing.assert_allclose(applied, expected, equal_nan=True)
    np.testing.assert_allclose(transform.invert(torch.tensor(applied)).numpy(), native, equal_nan=True)

    target = transform.apply_target(torch.tensor(native)).numpy()
    assert np.isnan(target[0, 0]) and np.isnan(target[2, 0])  # zero steps, and no value: no log S
    np.testing.assert_allclose(target[[1, 3], 0], (np.log([12.0, 3_000.0]) - 4.0) / 1.5)
    np.testing.assert_allclose(target[[0, 2, 3], 1], (native[[0, 2, 3], 1] - 70.0) / 12.0)


def test_either_transform_comes_back_from_its_state_and_an_old_one_still_loads():
    robust = _transform()
    assert normalise.transform_from_state_dict(robust.state_dict()) == robust
    old = normalise.ChannelTransform(("steps",), ("log1p",), (3.0,), (2.0,))
    state = old.state_dict()
    assert "kind" not in state and normalise.transform_from_state_dict(state) == old
    with pytest.raises(ValueError, match="unknown transform kind"):
        normalise.transform_from_state_dict({**state, "kind": "other"})


# --- the plumbing: the objective declares its statistic and its flags, and pre-training holds it to them ------


def _planned(root, **reader_kwargs):
    from riseup.models import pretrain
    from tests.models.data.test_reader import _config

    reader_config = _config(root, **reader_kwargs)
    return reader_config, pretrain.plan(reader_config, norm_shards=0, val_shards=0)


def _pretrain(root, reader_config, planned):
    from riseup.models import pretrain
    from riseup.models.train.config import TrainConfig

    config = TrainConfig(model="dummy", objective="next_token", device="cpu", max_steps=1, log_every=1,
                         val_every=1, checkpoint_every=1, val_shards=0)
    return pretrain.pretrain(reader_config, config, planned, batch_size=4, output_dir=root / "out",
                             tensorboard=False, progress=False)


def test_an_objective_reading_other_statistics_than_were_planned_is_refused_before_any_read(tmp_path):
    import dataclasses

    root, _ = _store(tmp_path)
    reader_config, planned = _planned(root)
    assert planned.statistic == "moments"
    with pytest.raises(ValueError, match="reads the 'moments' statistics, and the plan looked for 'robust'"):
        _pretrain(root, reader_config, dataclasses.replace(planned, statistic="robust"))
    assert not (root / "normalisation").exists() and not (root / "out").exists()


def test_flags_no_objective_reads_are_refused(tmp_path):
    root, _ = _store(tmp_path)
    reader_config, planned = _planned(root, flag_channels=("wear_flag",))
    with pytest.raises(ValueError, match="flag columns"):
        _pretrain(root, reader_config, planned)


def test_the_plan_looks_for_the_robust_file_by_its_own_name(tmp_path):
    from riseup.models import pretrain
    from tests.models.data.test_reader import _config

    root, _ = _store(tmp_path)
    _fit(root)
    reader_config = _config(root)
    assert not pretrain.plan(reader_config, norm_shards=0).norm_present
    assert pretrain.plan(reader_config, norm_shards=0, statistic="robust").norm_present
