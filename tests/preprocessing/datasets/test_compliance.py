"""The input gate's shared report type and participants check."""

import pandas as pd
import pytest

from riseup.preprocessing.datasets import DATASET_ADAPTERS
from riseup.preprocessing.datasets import compliance
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport


def test_a_report_is_ok_unless_something_failed():
    warned = ComplianceReport("x", "r", (Check("a", PASS, ""), Check("b", WARN, "")))
    assert warned.ok and len(warned.warnings) == 1
    failed = ComplianceReport("x", "r", (Check("a", FAIL, ""), Check("b", FAIL, "")))
    assert not failed.ok and len(failed.failures) == 2


def test_an_unknown_status_is_refused():
    with pytest.raises(ValueError, match="status"):
        Check("a", "maybe", "")


def test_format_names_items_and_summarises_a_long_list():
    items = tuple(f"s{i}" for i in range(compliance.MAX_ITEMS_SHOWN + 3))
    text = ComplianceReport("e4", "root", (Check("folders", FAIL, "bad:", items),)).format()
    assert "FAILS" in text and "- s0" in text and "... and 3 more" in text


def test_every_raw_sensor_pathway_has_a_check_and_aou_does_not():
    for name in DATASET_ADAPTERS:
        assert callable(get_root_check(name))
    with pytest.raises(ValueError, match="aou"):
        get_root_check("aou")


def _participants(root, frame):
    frame.to_parquet(root / "participants.parquet", index=False)


def test_a_missing_file_fails_only_where_the_pathway_needs_one(tmp_path):
    checks, frame = compliance.check_participants_file(tmp_path, required_columns=("a",), file_required=True)
    assert [c.status for c in checks] == [FAIL] and frame is None
    checks, _ = compliance.check_participants_file(tmp_path, required_columns=(), file_required=False)
    assert [c.status for c in checks] == [PASS]


def test_missing_required_columns_are_named(tmp_path):
    _participants(tmp_path, pd.DataFrame({"participant_id": pd.array(["P1"], dtype="string")}))
    checks, frame = compliance.check_participants_file(
        tmp_path, required_columns=("participant_id", "timezone"), file_required=True
    )
    failed = [c for c in checks if c.status == FAIL]
    assert failed and failed[0].items == ("timezone",) and frame is None
