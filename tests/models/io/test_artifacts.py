"""The model store: weights plus the spec that made them."""

import pytest

torch = pytest.importorskip("torch")

from riseup.models.io import artifacts  # noqa: E402
from riseup.preprocessing.io import paths  # noqa: E402

SPEC = {
    "channels": ["steps", "hr_avg"],
    "epoch_length_s": 3600,
    "window_len": 7,
    "normalisation": {
        "channels": ["steps", "hr_avg"],
        "transforms": ["log1p", "raw"],
        "mean": [3.0, 70.0],
        "std": [2.0, 12.0],
    },
}


def test_an_artifact_round_trips(tmp_path):
    directory = tmp_path / "run"
    artifacts.save_artifact(directory, spec=SPEC, state_dict={"channel_mean": torch.zeros(2)})
    assert artifacts.read_spec(directory) == SPEC
    assert torch.equal(artifacts.load_weights(directory)["channel_mean"], torch.zeros(2))


def test_the_spec_is_readable_without_importing_torch(tmp_path):
    """🛑 What the capability matrix and the dashboard's Models tab depend on.

    ``viz`` may not import ``models``, let alone a 2-3 GB torch stack, so *what
    a model expects* -- its normalisation included -- has to be plain data.
    """
    import json
    import subprocess
    import sys

    directory = tmp_path / "run"
    artifacts.save_artifact(directory, spec=SPEC, state_dict={"w": torch.zeros(1)})
    code = (
        "import sys, json;"
        "from riseup.models.io import artifacts;"
        f"spec = artifacts.read_spec({str(directory)!r});"
        "print(json.dumps({'torch': 'torch' in sys.modules, 'mean': spec['normalisation']['mean']}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, encoding="utf-8")
    result = json.loads(out.stdout)
    assert result["torch"] is False
    assert result["mean"] == [3.0, 70.0]


def test_the_spec_is_written_before_the_weights(tmp_path, monkeypatch):
    """A directory holding weights with no spec looks complete and is unusable;
    the reverse is visibly incomplete."""
    directory = tmp_path / "run"
    calls = []
    original = paths.write_bytes

    def flaky(path, data, filesystem):
        calls.append(str(path))
        if len(calls) == 2:
            raise OSError("the bucket went away")
        original(path, data, filesystem)

    monkeypatch.setattr(paths, "write_bytes", flaky)
    with pytest.raises(OSError):
        artifacts.save_artifact(directory, spec=SPEC, state_dict={"w": torch.zeros(1)})
    assert (directory / artifacts.SPEC_NAME).exists()
    assert not (directory / artifacts.WEIGHTS_NAME).exists()


def test_the_weights_carry_no_pickle(tmp_path):
    """safetensors: loading from a shared bucket executes nothing."""
    directory = tmp_path / "run"
    artifacts.save_artifact(directory, spec=SPEC, state_dict={"w": torch.ones(3)})
    raw = (directory / artifacts.WEIGHTS_NAME).read_bytes()
    assert b"pickle" not in raw and raw[:8] != b"PK\x03\x04\x00\x00\x00\x00"


def test_the_model_store_address_refuses_a_path_unsafe_id(tmp_path):
    with pytest.raises(ValueError, match="must match"):
        artifacts.model_dir(tmp_path, "../escape")
    assert artifacts.model_dir(tmp_path, "dummy-1") == tmp_path / artifacts.MODELS_DIRNAME / "dummy-1"


def test_reading_an_artifact_that_is_not_there_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no spec"):
        artifacts.read_spec(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="no weights"):
        artifacts.load_weights(tmp_path / "absent")


def test_listing_the_model_store(tmp_path):
    assert artifacts.list_models(tmp_path) == []
    artifacts.save_artifact(
        artifacts.model_dir(tmp_path, "dummy-1"), spec=SPEC, state_dict={"w": torch.zeros(1)}
    )
    (tmp_path / artifacts.MODELS_DIRNAME / "notes.txt").write_text("stray", encoding="utf-8", newline="\n")
    assert artifacts.list_models(tmp_path) == ["dummy-1"]
