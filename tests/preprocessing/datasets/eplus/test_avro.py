"""The Avro header fields the segment index and the decode both read, defined once."""

import ast
from pathlib import Path

import riseup.preprocessing.datasets.eplus as eplus_package
from riseup.preprocessing.datasets.eplus.materialize import _avro

EPLUS_ROOT = Path(eplus_package.__file__).resolve().parent


def test_a_version_record_reads_major_minor_patch_and_absence_stays_absent():
    assert _avro.version_string({"major": 2, "minor": 1, "patch": 7}) == "2.1.7"
    assert _avro.version_string(None) is None and _avro.version_string({}) is None


def test_the_imu_scale_is_physical_over_digital_and_absent_without_a_digital_max():
    assert _avro.imu_scale({"physicalMax": 16, "digitalMax": 32768}) == 16 / 32768
    assert _avro.imu_scale({"physicalMax": 16, "digitalMax": 0}) is None
    assert _avro.imu_scale({"physicalMax": 16}) is None and _avro.imu_scale(None) is None


def test_the_count_range_is_the_declared_digital_bounds_and_absent_without_one():
    assert _avro.imu_count_range({"digitalMin": -32768, "digitalMax": 32768}) == [-32768, 32768]
    assert _avro.imu_count_range({"digitalMax": 32768}) is None and _avro.imu_count_range(None) is None


def test_the_index_and_the_decode_read_the_header_fields_through_one_definition():
    # fetch.read_file (the sidecar) and _scan.read_file_segments (the index)
    # would otherwise compute one file's firmware version and scale twice.
    trees = {
        path.relative_to(EPLUS_ROOT).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(EPLUS_ROOT.rglob("*.py"))
    }
    reading_digital_max = sorted(
        name
        for name, tree in trees.items()
        if any(isinstance(node, ast.Constant) and node.value == "digitalMax" for node in ast.walk(tree))
    )
    reading_patch = sorted(
        name
        for name, tree in trees.items()
        if any(isinstance(node, ast.Constant) and node.value == "patch" for node in ast.walk(tree))
    )
    assert reading_digital_max == reading_patch == ["materialize/_avro.py"]
