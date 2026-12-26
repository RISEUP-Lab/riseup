"""The E4 pathway's fixture generator: the device's CSV bytes, read back by the pathway's own reader.

``synthetic.py`` is the writer beside ``fetch.py``'s reader, so the tests that
matter here are round trips: what it writes, ``fetch.read_stream`` reads back
exactly, and a root laid out from it passes ``compliance.check_root``.
"""

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.datasets import compliance as compliance_base
from riseup.preprocessing.datasets.e4 import adapt
from riseup.preprocessing.datasets.e4 import compliance
from riseup.preprocessing.datasets.e4 import fetch
from riseup.preprocessing.datasets.e4 import synthetic

T0 = 1738612800  # 2025-02-03 20:00 UTC


def _streams(seconds: int, seed: int = 0) -> dict[str, np.ndarray]:
    """``seconds`` of every stream, plausible values at each stream's own rate."""
    rng = np.random.default_rng(seed)
    n = {name: int(seconds * rate) for name, rate in synthetic.RATES_HZ.items()}
    gravity = np.column_stack([rng.normal(0, 0.2, n["ACC"]), rng.normal(0, 0.2, n["ACC"]),
                               1.0 + rng.normal(0, 0.05, n["ACC"])])
    return {
        "ACC": synthetic.acc_counts(gravity),
        "BVP": np.round(rng.normal(0.0, 40.0, n["BVP"]), 2),
        "EDA": np.round(rng.uniform(0.05, 5.0, n["EDA"]), 6),
        "TEMP": np.round(rng.normal(33.0, 0.3, n["TEMP"]), 2),
    }


def _write(root: pathlib.Path, files) -> None:
    for path, data in files:
        target = root.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


# --- the rates and the format ---------------------------------------------------


def test_the_rates_name_the_streams_the_pathway_reads():
    assert set(synthetic.RATES_HZ) == set(fetch.DEFAULT_STREAMS)
    # Each rate divides a second into whole nanoseconds, as the adapter's
    # reconstructed time axis requires (adapt.build_time_axis).
    for rate in synthetic.RATES_HZ.values():
        assert float(rate).is_integer() and 1_000_000_000 % int(rate) == 0


@pytest.mark.parametrize(
    ("stream", "values", "expected"),
    [
        (
            "ACC",
            np.array([[-12, 45, 60], [0, 0, 64]]),
            b"1738612800.000000, 1738612800.000000, 1738612800.000000\n"
            b"32.000000, 32.000000, 32.000000\n-12,45,60\n0,0,64\n",
        ),
        ("TEMP", np.array([33.21, 33.2]), b"1738612800.000000\n4.000000\n33.21\n33.20\n"),
        ("EDA", np.array([1.234567, 0.0]), b"1738612800.000000\n4.000000\n1.234567\n0.000000\n"),
        ("BVP", np.array([-12.34, 0.5]), b"1738612800.00\n64.000000\n-12.34\n0.50\n"),
    ],
)
def test_each_stream_is_written_as_the_device_writes_it(stream, values, expected):
    assert synthetic.stream_csv(stream, T0, values) == expected


def test_a_value_is_rounded_half_to_even_onto_its_stream_grid():
    # 0.125 and 0.375 are exact in binary, so the tie is a true tie.
    assert synthetic.stream_csv("TEMP", T0, np.array([0.125, 0.375, -0.125])).splitlines()[2:] == [
        b"0.12", b"0.38", b"-0.12",
    ]


@pytest.mark.parametrize("stream", ["BVP", "EDA", "TEMP"])
def test_the_text_is_pythons_own_formatting_of_the_rounded_value(stream):
    # The writer prints from integers, never through a platform's printf, and
    # must give the text Python's formatting gives the same rounded number:
    # signs, zeros, a fraction's leading zeros, numbers of every width.
    rng = np.random.default_rng(7)
    decimals = synthetic.DECIMALS[stream]
    values = np.concatenate([
        rng.normal(0.0, 50.0, 2000), rng.uniform(-1.0, 1.0, 2000) * 10.0 ** -rng.integers(0, 4, 2000),
        [0.0, -0.0, 1.0, -1.0, 999.99, -0.001, 0.004, 1234.5678],
    ])
    rounded = np.round(values, decimals)
    expected = [f"{v:.{decimals}f}".encode() for v in rounded]
    # Python writes a negative zero with its sign; the device's grid has no such number.
    expected = [line[1:] if line.lstrip(b"-0.") == b"" and line.startswith(b"-") else line for line in expected]
    assert synthetic.stream_csv(stream, T0, rounded).splitlines()[2:] == expected


def test_acc_rows_are_the_counts_as_python_writes_them():
    counts = np.random.default_rng(3).integers(adapt.ACC_COUNT_MIN, adapt.ACC_COUNT_MAX + 1, (5000, 3))
    expected = [f"{x},{y},{z}".encode() for x, y, z in counts.tolist()]
    assert synthetic.stream_csv("ACC", T0, counts).splitlines()[2:] == expected


def test_a_stream_with_no_sample_holds_its_two_rows():
    assert synthetic.stream_csv("EDA", T0, np.zeros(0)) == b"1738612800.000000\n4.000000\n"


def test_acc_counts_round_and_clip_to_the_rails():
    g = np.array([
        [0.0, 0.5 / 64, 1.5 / 64],        # half to even: 0, 2
        [2.0, -2.0, -2.5],                # past either rail
        [127 / 64, -128 / 64, 1.0],       # on the rails
    ])
    counts = synthetic.acc_counts(g)
    assert counts.dtype == np.int64
    assert counts.tolist() == [[0, 0, 2], [127, -128, -128], [127, -128, 64]]
    assert counts.min() >= adapt.ACC_COUNT_MIN and counts.max() <= adapt.ACC_COUNT_MAX


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: synthetic.stream_csv("HR", T0, np.zeros(3)), "unknown E4 stream"),
        (lambda: synthetic.stream_csv("ACC", T0, np.zeros(3, dtype=int)), r"\(n, 3\)"),
        (lambda: synthetic.stream_csv("ACC", T0, np.zeros((3, 3))), "integer counts"),
        (lambda: synthetic.stream_csv("ACC", T0, np.array([[0, 0, 128]])), "rails"),
        (lambda: synthetic.stream_csv("ACC", T0, np.array([[0, -129, 0]])), "rails"),
        (lambda: synthetic.stream_csv("TEMP", T0, np.zeros((3, 1))), r"\(n,\)"),
        (lambda: synthetic.stream_csv("EDA", T0, np.array([1.0, np.nan])), "not finite"),
        (lambda: synthetic.acc_counts(np.zeros((3, 2))), r"\(n, 3\)"),
        (lambda: synthetic.acc_counts(np.array([[0.0, np.inf, 0.0]])), "not finite"),
        (lambda: synthetic.session_files("sub-1", "ses-1", T0, {}), "at least one stream"),
        (lambda: synthetic.session_files("sub-1", "ses-1", T0, {"IBI": np.zeros(2)}), "unknown"),
        (
            lambda: synthetic.session_files(
                "sub-1", "ses-1", T0, {"EDA": np.zeros(4), "TEMP": np.zeros(8)}
            ),
            "start and end together",
        ),
        (lambda: synthetic.stream_path("001", "ses-1", "ACC"), "'sub-'"),
        (lambda: synthetic.stream_path("sub-1", "01", "ACC"), "'ses-'"),
        (lambda: synthetic.stream_path("sub-1", "ses-1/x", "ACC"), "match"),
    ],
)
def test_it_refuses(call, match):
    with pytest.raises(ValueError, match=match):
        call()


# --- the layout, and the reader --------------------------------------------------


def test_session_files_lays_a_recording_out_in_the_generic_layout():
    files = synthetic.session_files("sub-demo-001", "ses-01", T0, _streams(2))
    assert [path for path, _ in files] == [
        "sourcedata/sub-demo-001/ses-01/wearable/acc.csv",
        "sourcedata/sub-demo-001/ses-01/wearable/bvp.csv",
        "sourcedata/sub-demo-001/ses-01/wearable/eda.csv",
        "sourcedata/sub-demo-001/ses-01/wearable/temp.csv",
    ]


def test_every_stream_reads_back_through_the_pathways_reader(tmp_path):
    streams = _streams(30)
    _write(tmp_path, synthetic.session_files("sub-demo-001", "ses-01", T0, streams))
    session_dir = fetch.recording_dir(
        tmp_path, "sub-demo-001", "ses-01", layout_name=fetch.LAYOUT_GENERIC
    )
    for name, values in streams.items():
        read = fetch.read_stream(session_dir, name)
        assert read["t0_unix"] == T0
        assert read["fs"] == synthetic.RATES_HZ[name]
        assert read["n_samples"] == len(values)
        np.testing.assert_array_equal(read["values"], values)
    # And a window of it, which the reader takes by counting rows.
    window = fetch.read_stream(session_dir, "ACC", start=T0 + 10, duration=5)
    np.testing.assert_array_equal(window["values"], streams["ACC"][320:480])


def test_a_root_laid_out_from_it_passes_the_input_gate(tmp_path):
    for i in (1, 2):
        _write(tmp_path, synthetic.session_files(f"sub-demo-00{i}", "ses-01", T0, _streams(5, seed=i)))
    pd.DataFrame({
        "participant_id": ["sub-demo-001", "sub-demo-002"],
        "session_id": ["ses-01", "ses-01"],
        "timezone": ["Europe/London", "Europe/London"],
    }).to_csv(tmp_path / "participants.tsv", sep="\t", index=False, lineterminator="\n")
    (tmp_path / "dataset_description.json").write_text(
        '{"Acronym": "demo", "TabularFileFormat": "parquet"}', encoding="utf-8", newline="\n")
    report = compliance.check_root(tmp_path)
    assert report.ok, report.format()
    assert {check.status for check in report.checks} == {compliance_base.PASS}, report.format()
    assert fetch.detect_layout(tmp_path) == fetch.LAYOUT_GENERIC


def test_the_bytes_are_ascii_with_lf_line_ends():
    for _, data in synthetic.session_files("sub-demo-001", "ses-01", T0, _streams(2)):
        data.decode("ascii")
        assert b"\r" not in data and data.endswith(b"\n")


# --- purity --------------------------------------------------------------------------


def _imports(module) -> set[str]:
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names |= {f"{node.module}.{a.name}" for a in node.names}
            else:
                names |= {a.name for a in node.names}
    return names


def test_the_module_imports_nothing_that_does_io_but_the_readers_constants():
    # The writer returns bytes and writes nothing. It imports the pathway's
    # pure half (adapt), the layout's names, the identifier pattern, and
    # fetch -- the reader, which does I/O -- for one constant only (the stream
    # files' extension), so the format has one definition. The second
    # assertion holds that.
    assert _imports(synthetic) == {
        "typing", "numpy", "adapt", "fetch",
        "riseup.preprocessing.schema", "riseup.preprocessing.datasets.layout",
    }
    tree = ast.parse(pathlib.Path(synthetic.__file__).read_text(encoding="utf-8"))
    used = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "fetch"
    }
    assert used == {"STREAM_SUFFIX"}
    calls = {
        node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    assert not calls & {"open", "write_bytes", "write_text", "mkdir", "to_csv", "savetxt"}


def test_the_identifier_rule_is_the_schemas():
    assert synthetic.schema.ID_PATTERN is schema.ID_PATTERN
