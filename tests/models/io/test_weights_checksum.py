"""The weights' checksum: written with the weights, checked when loaded.

``artifacts.save_model`` writes ``model/written.json`` last, each file's SHA-256 (as ``shasum -a 256`` prints it)
and the versions that wrote it; ``artifacts.load_model``, given the checksum, compares it on the bytes it reads
before building anything. The refusal is the same on every format, so it is pinned on each format's files as
``artifacts.FORMAT_FILES`` names them; two real models (a table model's ``skops`` file, a weightless detector)
pin the round trip.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from riseup.models import registry
from riseup.models.io import artifacts, runs

#: Files of each format, each a few bytes: what a refusal reads before building anything.
FAKE = {
    "safetensors": {artifacts.SPEC_NAME: b'{"format": "safetensors"}', artifacts.WEIGHTS_NAME: b"\x00\x01\x02"},
    "xgboost_json": {artifacts.XGBOOST_NAME: b'{"learner": {}}', artifacts.WRAPPER_NAME: b'{"key": "xgboost"}'},
    "skops": {artifacts.SKOPS_NAME: b"PK\x03\x04 a skops file"},
    artifacts.WEIGHTLESS: {artifacts.SPEC_NAME: b'{"format": "none", "model": "median_forecaster", "setting": {}}'},
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _weightless():
    return registry.MODELS.build("median_forecaster", window="expanding", gate="none")


def _skops_model():
    from tests.models.test_kept_trust import _fitted

    return _fitted("logreg", {}, 2)[0]


def test_the_formats_files_are_the_ones_has_model_reads():
    assert set(artifacts.FORMAT_FILES) == set(artifacts.MODEL_FORMATS) == set(FAKE)
    assert all(set(FAKE[fmt]) == set(artifacts.FORMAT_FILES[fmt]) for fmt in FAKE)


@pytest.mark.parametrize("fmt", sorted(FAKE))
def test_a_changed_byte_is_refused_before_anything_is_built_on_every_format(tmp_path, fmt):
    for name, data in FAKE[fmt].items():
        (tmp_path / name).write_bytes(data)
    assert artifacts.has_model(tmp_path) == fmt
    kept = {name: _sha(data) for name, data in FAKE[fmt].items()}
    changed = sorted(FAKE[fmt])[-1]
    (tmp_path / changed).write_bytes(FAKE[fmt][changed] + b" ")
    with pytest.raises(artifacts.WeightsMismatch, match=f"{changed}.*not the file it was kept with.*{kept[changed]}"):
        artifacts.load_model(tmp_path, expected_sha256=kept)
    with pytest.raises(artifacts.WeightsMismatch, match="was written again after it was kept"):
        artifacts.load_model(tmp_path, expected_sha256={"another.file": "0" * 64})


def test_a_model_records_each_files_checksum_and_its_writer_last(tmp_path):
    model = _skops_model()
    assert artifacts.save_model(tmp_path, model, key="logreg") == "skops"
    written = artifacts.read_written(tmp_path)
    assert written["format"] == "skops" and written["files"] == {
        artifacts.SKOPS_NAME: _sha((tmp_path / artifacts.SKOPS_NAME).read_bytes())}
    assert written["code_version"] == runs.code_version() and written["packages"] == runs.package_versions()
    assert artifacts.weights_checksum(tmp_path) == written["files"]
    loaded = artifacts.load_model(tmp_path, expected_sha256=written["files"])
    assert loaded.key == "logreg"


def test_a_skops_model_written_again_is_other_bytes_so_other_weights(tmp_path):
    """skops names an object's members by their ids, so the same fitted model written twice is two checksums;
    a rewritten ``model/`` is therefore other weights, whatever the learner."""
    model = _skops_model()
    artifacts.save_model(tmp_path / "a", model, key="logreg")
    artifacts.save_model(tmp_path / "b", model, key="logreg")
    assert artifacts.weights_checksum(tmp_path / "a") != artifacts.weights_checksum(tmp_path / "b")


def test_a_weightless_model_written_again_with_its_setting_is_the_same_bytes(tmp_path):
    model = _weightless()
    artifacts.save_model(tmp_path, model, key="median_forecaster")
    first = artifacts.weights_checksum(tmp_path)
    artifacts.save_model(tmp_path, _weightless(), key="median_forecaster")
    assert artifacts.weights_checksum(tmp_path) == first
    assert artifacts.load_model(tmp_path, expected_sha256=first).key == "median_forecaster"


def test_a_model_written_before_the_checksum_existed_has_none_and_loads(tmp_path):
    artifacts.save_model(tmp_path, _weightless(), key="median_forecaster")
    (tmp_path / artifacts.WRITTEN_NAME).unlink()
    assert artifacts.weights_checksum(tmp_path) is None
    assert artifacts.load_model(tmp_path, expected_sha256=None).key == "median_forecaster"


def test_a_write_that_dies_leaves_no_checksum_describing_the_files_it_replaced(tmp_path, monkeypatch):
    artifacts.save_model(tmp_path, _weightless(), key="median_forecaster")
    assert artifacts.read_written(tmp_path) is not None

    def die(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(artifacts, "_write_written", die)
    with pytest.raises(OSError):
        artifacts.save_model(tmp_path, _weightless(), key="median_forecaster")
    assert artifacts.read_written(tmp_path) is None
    assert json.loads((tmp_path / artifacts.SPEC_NAME).read_text(encoding="utf-8"))["model"] == "median_forecaster"
