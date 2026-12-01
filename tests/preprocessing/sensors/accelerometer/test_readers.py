"""Unit tests for the raw-accelerometer format registry.

The registry-shape tests run anywhere. The two that open device files are
skip-guarded: data/ICL/ and data/GT3X_MOCK/ are gitignored. The ``.cwa``
reader's own tests are in ``test_cwa_reader.py``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import readers

GT3X_MOCK_ROOT = Path(__file__).resolve().parents[4] / "data" / "GT3X_MOCK"


def _smallest(paths):
    """Pick the smallest matching file.

    These tests are about format handling, not file size, and the files differ
    greatly in size. Taking the alphabetically-first file made this module a
    needlessly slow test run for exactly the same coverage.
    """
    return min(paths, key=lambda p: p.stat().st_size) if paths else None


# --- registry shape ---------------------------------------------------------


def test_cwa_is_the_one_format_read():
    assert readers.supported_formats() == (".cwa",)


def test_known_formats_include_the_declared_but_unwired_ones():
    known = readers.known_formats()
    assert set(readers.supported_formats()) <= set(known)
    assert {".avro", ".h5", ".gt3x", ".bin"} <= set(known)


def test_every_entry_declares_its_backend_and_channels():
    for ext, (spec, reader) in readers.READERS.items():
        assert ext.startswith(".") and ext.islower(), ext
        assert spec.backend in ("riseup", "skdh", None), spec
        assert set(readers.ACCEL_CHANNELS) <= set(spec.channels), spec
        assert callable(reader)


def test_cwa_declares_temperature_and_gt3x_does_not():
    # Load-bearing: only the temperature-based non-wear backends need it, and
    # a caller must be able to find out before choosing a method.
    assert readers.TEMPERATURE_CHANNEL in readers.channels_for(".cwa")
    assert readers.TEMPERATURE_CHANNEL not in readers.channels_for(".gt3x")


def test_format_lookup_is_case_insensitive():
    assert readers.reader_spec(".CWA").name == "Axivity CWA"
    assert readers.channels_for(".GT3X") == readers.channels_for(".gt3x")


def test_unknown_format_names_what_is_known():
    with pytest.raises(ValueError, match="unknown accelerometer format"):
        readers.reader_spec(".xyz")


def test_unknown_format_rejected_before_touching_the_filesystem(tmp_path):
    # The extension check comes first, so a bad format on a non-existent path
    # reports the real problem rather than a misleading FileNotFoundError.
    with pytest.raises(ValueError, match="unknown accelerometer format"):
        readers.read_raw_signal(tmp_path / "nope.xyz")


def test_missing_file_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="no such raw accelerometer file"):
        readers.read_raw_signal(tmp_path / "absent.cwa")


def test_declared_but_unwired_format_fails_loudly(tmp_path):
    # A declared gap, never a silent failure: the error names the backend
    # class that would implement it.
    target = tmp_path / "sample.avro"
    target.write_bytes(b"")
    with pytest.raises(NotImplementedError, match="ReadEmpaticaAvro"):
        readers.read_raw_signal(target)


def test_unwired_formats_are_excluded_from_supported(tmp_path):
    for ext in (".avro", ".h5", ".gt3x", ".bin"):
        assert ext not in readers.supported_formats()


@pytest.mark.parametrize("ext", [".gt3x", ".bin"])
def test_gt3x_and_bin_are_known_but_not_read_in_this_version(tmp_path, ext):
    target = tmp_path / f"sample{ext}"
    target.write_bytes(b"")
    with pytest.raises(NotImplementedError, match="no reader for it is wired in this version"):
        readers.read_raw_signal(target)


# --- Axivity's temperature conversion -----------------------------------------


def test_axivity_temperature_is_the_specifications_conversion():
    # cwa.h: degC = raw * 75 / 256 - 50, a 10-bit reading.
    assert readers.axivity_temperature_c([0, 256, 1023]).tolist() == [-50.0, 25.0, 249.70703125]


# --- the post-read sanity checks -------------------------------------------


def test_reader_returning_a_non_datetime_index_is_rejected(monkeypatch, tmp_path):
    target = tmp_path / "fake.cwa"
    target.write_bytes(b"")
    bad = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [0.0]})  # RangeIndex
    monkeypatch.setitem(
        readers.READERS, ".cwa", (readers.reader_spec(".cwa"), lambda p: {"data": bad, "info": {}})
    )
    with pytest.raises(ValueError, match="must be indexed by timestamp"):
        readers.read_raw_signal(target)


def test_reader_returning_no_accel_columns_is_rejected(monkeypatch, tmp_path):
    target = tmp_path / "fake.cwa"
    target.write_bytes(b"")
    bad = pd.DataFrame(
        {"x": [0.0], "y": [0.0]}, index=pd.date_range("2026-01-01", periods=1, freq="s")
    )
    monkeypatch.setitem(
        readers.READERS, ".cwa", (readers.reader_spec(".cwa"), lambda p: {"data": bad, "info": {}})
    )
    with pytest.raises(ValueError, match=r"no \['z'\] column"):
        readers.read_raw_signal(target)


# --- against real device files ---------------------------------------------


def test_reads_real_icl_cwa(icl_data_root):
    # `sourcedata/**/*.cwa`, not `sourcedata/*/wearable/**/*.cwa`: the session
    # level sits ABOVE the modality folder (`sub-XX/[ses-YY/]<modality>/`),
    # and the narrower glob only matched the FLAT layout. ICL
    # is nested, so this test skipped itself on every run since the session
    # level was introduced -- reporting "no ICL .cwa files present" with the
    # files on disk. A skip that looks like coverage is worse than a failure.
    sample = _smallest(list(icl_data_root.glob("sourcedata/**/*.cwa")))
    if sample is None:
        pytest.skip("needs a local Axivity study's .cwa recordings, which the public tree leaves out")
    result = readers.read_raw_signal(sample)
    data = result["data"]
    assert result["format"] == ".cwa"
    assert isinstance(data.index, pd.DatetimeIndex)
    assert set(readers.ACCEL_CHANNELS) <= set(data.columns)
    # The .cwa spec declares temperature; the real files must actually carry it.
    assert readers.TEMPERATURE_CHANNEL in data.columns
    assert result["info"]["SampleRate"] > 0
    # By Axivity's conversion: every value is a whole 10-bit reading's.
    raw = (data[readers.TEMPERATURE_CHANNEL].to_numpy(dtype=float) + 50) * 256 / 75
    assert np.array_equal(raw, np.rint(raw)) and 0 <= raw.min() and raw.max() <= 1023
    assert result["info"]["TemperatureConversion"] == readers.CWA_TEMPERATURE_CONVERSION


def test_a_real_gt3x_is_refused_as_not_read_in_this_version():
    sample = _smallest(list(GT3X_MOCK_ROOT.glob("*.gt3x"))) if GT3X_MOCK_ROOT.exists() else None
    if sample is None:
        pytest.skip("needs a local folder of ActiGraph .gt3x files, which the public tree leaves out")
    with pytest.raises(NotImplementedError, match="no reader for it is wired in this version"):
        readers.read_raw_signal(sample)
