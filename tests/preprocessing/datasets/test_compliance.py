"""The input gate's shared report type, its description check and its participants check."""

import json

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
from riseup.preprocessing.io import canonical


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


_UNREAD_DATE = ("participants: 'timestamp' holds a value that is not a calendar date in ISO 8601 without a time zone "
                "on 1 row(s): row 1 ('23/01/2024 11:00'), counting the first row of values as row 1. Write each date "
                "in full")


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_date_a_text_file_holds_in_another_form_is_named_by_its_row(tmp_path, fmt):
    """Excel's UK default, read by every device's folder check as the file's own check reads it."""
    sep = {"csv": ",", "tsv": "\t"}[fmt]
    (tmp_path / f"participants.{fmt}").write_text(
        f"participant_id{sep}timestamp\nP1{sep}23/01/2024 11:00\nP1{sep}2024-01-25 09:30\n", encoding="utf-8",
        newline="\n")
    checks, frame = compliance.check_participants_file(tmp_path, required_columns=("participant_id",),
                                                        file_required=True)
    [failed] = [c for c in checks if c.status == FAIL]
    [item] = failed.items
    assert item.startswith(_UNREAD_DATE) and frame is None


def test_a_parquet_file_keeps_its_type_check(tmp_path):
    """A parquet file stores its dates as dates, so a column of text is a column of the wrong type."""
    _participants(tmp_path, pd.DataFrame({"participant_id": pd.array(["P1"], dtype="string"),
                                          "timestamp": ["23/01/2024 11:00"]}))
    checks, frame = compliance.check_participants_file(tmp_path, required_columns=(), file_required=True)
    [failed] = [c for c in checks if c.status == FAIL]
    assert failed.items == ("participants: wrong dtype(s) -- timestamp: expected 'datetime64[ns]', got 'object'",)
    assert frame is None


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_a_conformant_file_gets_the_same_report_whatever_its_dictionary_says(tmp_path, fmt):
    """Exactly the report the folder check has always given: the dictionary's problems are not the folder check's
    (``check_tables`` warns of them), so a value its ``Levels`` do not list fails nothing here."""
    frame = pd.DataFrame({"participant_id": pd.array(["P1", "P2"], dtype="string"),
                          "timestamp": pd.to_datetime(["2024-01-23 11:00", "2024-01-25 09:30"]),
                          "group": ["case", "neither"]})
    if fmt == "parquet":
        _participants(tmp_path, frame)
    else:
        frame.to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    (tmp_path / "participants.json").write_text(json.dumps({"group": {"Levels": {"case": "", "control": ""}}}),
                                                encoding="utf-8", newline="\n")
    checks, read = compliance.check_participants_file(tmp_path, required_columns=("participant_id", "timestamp"),
                                                       file_required=True)
    assert checks == [Check("participants file", PASS, "2 row(s), conformant."),
                      Check("participants columns", PASS, "has participant_id, timestamp.")]
    assert read["timestamp"].tolist() == frame["timestamp"].tolist()


def test_a_folder_check_names_columns_and_files_in_plain_words_not_python_lists(tmp_path):
    """Every device's folder check and ``check_tables`` print these: column and file names separated by commas."""
    need = ("participant_id", "session_id", "timezone")
    pd.DataFrame({"session_id": ["s1"]}).to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    checks, _ = compliance.check_participants_file(tmp_path, required_columns=need, file_required=True)
    assert checks[0].items == ("participants: missing required column(s) participant_id. RISE UP needs "
                               "participant_id to know which recordings belong to which person.",)
    pd.DataFrame({"participant_id": ["P1"], "session_id": ["s1"]}).to_csv(tmp_path / "participants.csv",
                                                                         index=False, lineterminator="\n")
    checks, _ = compliance.check_participants_file(tmp_path, required_columns=need, file_required=True)
    assert checks[1] == Check("participants columns", FAIL,
                              "this adapter needs participant_id, session_id, timezone; missing:", ("timezone",))
    (tmp_path / "participants.tsv").write_text("participant_id\nP1\n", encoding="utf-8", newline="\n")
    checks, _ = compliance.check_participants_file(tmp_path, required_columns=need, file_required=True)
    assert "declares several participants files: participants.csv, participants.tsv. Exactly one" in checks[0].detail
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    (elsewhere / "participants.xlsx").write_bytes(b"")
    checks, _ = compliance.check_participants_file(elsewhere, required_columns=need, file_required=True)
    assert "(found participants.xlsx, in none of the formats read: parquet, csv, tsv)" in checks[0].detail
    assert checks[0].detail.endswith("This adapter needs it, with the column(s) participant_id, session_id, timezone.")
    assert not any("[" in c.detail or any("[" in i for i in c.items) for c in checks)


def test_the_embraceplus_folder_check_names_the_row_of_a_date_it_cannot_read(tmp_path):
    """The device whose command first needs ``timestamp``: the folder check names the row and the way to write it."""
    pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")
    from riseup.preprocessing.datasets.eplus import compliance as eplus_compliance

    from .eplus import _fixtures as fx

    root = fx.write_root(tmp_path / "EP")
    (root / "participants.parquet").unlink()
    (root / "participants.csv").write_text(
        "participant_id,session_id,device_sn,timestamp\n"
        "0000-ZZZ_001,ZZZ_101,001,23/01/2024 11:00\n0000-ZZZ_001,ZZZ_101,001,2024-01-25 09:30\n",
        encoding="utf-8", newline="\n")
    report = eplus_compliance.check_root(root)
    [failed] = report.failures
    assert failed.name == "participants file" and failed.items[0].startswith(_UNREAD_DATE)
    assert "wrong dtype" not in report.format()


# --- dataset_description.json: the check every adapter runs first -------------


def _describe(root, description):
    path = root / "dataset_description.json"
    if isinstance(description, bytes):
        path.write_bytes(description)
        return
    text = description if isinstance(description, str) else json.dumps(description)
    path.write_text(text, encoding="utf-8", newline="\n")


def _details(checks):
    return [c.detail for c in checks if c.status == FAIL]


GOOD = {"Acronym": "mystudy", "TabularFileFormat": "parquet"}


def test_a_good_description_passes_naming_what_it_declares(tmp_path):
    _describe(tmp_path, {**GOOD, "DeploymentRegime": "episodic"})
    [check] = compliance.check_dataset_description(tmp_path)
    assert check.status == PASS and check.name == "dataset_description.json"
    assert check.detail == (
        'declares Acronym "mystudy", TabularFileFormat "parquet" and DeploymentRegime "episodic".'
    )


def test_a_missing_file_fails_saying_what_to_write(tmp_path):
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith("not found in the dataset folder")
    assert '{"Acronym": "mystudy", "TabularFileFormat": "parquet"}' in detail
    # Given a source, only the format is asked for.
    [detail] = _details(compliance.check_dataset_description(tmp_path, source="mystudy_E4"))
    assert '{"TabularFileFormat": "parquet"}' in detail and "Acronym" not in detail


@pytest.mark.parametrize("name", sorted(DATASET_ADAPTERS))
def test_a_folder_that_does_not_exist_is_said_not_to_exist_not_to_lack_a_description(tmp_path, name):
    report = get_root_check(name)(tmp_path / "no-such-folder")
    [first, *_] = report.checks
    assert (first.name, first.status) == ("dataset folder", FAIL) and first.detail.startswith("does not exist")
    assert "dataset_description.json:" not in report.format()


def test_a_file_given_as_the_folder_is_said_to_be_a_file(tmp_path):
    (tmp_path / "participants.csv").write_text("participant_id\nP1\n", encoding="utf-8", newline="\n")
    [check] = compliance.check_dataset_description(tmp_path / "participants.csv")
    assert (check.name, check.status) == ("dataset folder", FAIL) and check.detail.startswith("is a file")


# A trailing comma, and a byte that is not UTF-8.
@pytest.mark.parametrize("text", ['{"Acronym": "mystudy",}', b'{"Acronym": "\xff"}'])
def test_a_file_that_is_not_json_fails_once(tmp_path, text):
    _describe(tmp_path, text)
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith("is not valid JSON")


def test_a_file_that_is_not_one_object_fails_once(tmp_path):
    _describe(tmp_path, [GOOD])
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith("does not hold one object of named fields")


def test_a_missing_or_unknown_tabular_format_fails_naming_the_formats(tmp_path):
    _describe(tmp_path, {"Acronym": "mystudy"})
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith("declares no TabularFileFormat")
    assert all(f'"{fmt}"' in detail for fmt in canonical.SUPPORTED_FORMATS)
    _describe(tmp_path, {**GOOD, "TabularFileFormat": "Parquet"})
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith('TabularFileFormat is "Parquet", not a format')


@pytest.mark.parametrize("acronym", [None, "", "   "])
def test_a_missing_or_empty_acronym_fails_unless_a_source_is_given(tmp_path, acronym):
    description = {"TabularFileFormat": "parquet"}
    if acronym is not None:
        description["Acronym"] = acronym
    _describe(tmp_path, description)
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith("declares no Acronym" if acronym is None else "has an empty Acronym")
    assert "--source" in detail
    # A blank source is no source: the build refuses it as it refuses none.
    assert _details(compliance.check_dataset_description(tmp_path, source=" ")) == [detail]
    [check] = compliance.check_dataset_description(tmp_path, source="mystudy_E4")
    assert check.status == PASS and '"mystudy_E4"' in check.detail


def test_an_unknown_deployment_regime_fails_and_an_absent_one_passes(tmp_path):
    _describe(tmp_path, {**GOOD, "DeploymentRegime": "episodal"})
    [detail] = _details(compliance.check_dataset_description(tmp_path))
    assert detail.startswith('DeploymentRegime is "episodal"')
    assert all(f'"{regime}"' in detail for regime in canonical.DEPLOYMENT_REGIMES)
    _describe(tmp_path, GOOD)
    assert [c.status for c in compliance.check_dataset_description(tmp_path)] == [PASS]


def test_every_problem_in_the_description_is_reported_at_once(tmp_path):
    _describe(tmp_path, {"TabularFileFormat": "excel", "DeploymentRegime": "episodal"})
    details = _details(compliance.check_dataset_description(tmp_path))
    assert [d.split()[0] for d in details] == ["TabularFileFormat", "declares", "DeploymentRegime"]


def test_the_check_agrees_with_the_readers_a_build_calls(tmp_path):
    # Passing the check means the build's own readers accept the file.
    _describe(tmp_path, {**GOOD, "DeploymentRegime": "continuous"})
    assert compliance.check_dataset_description(tmp_path)[0].status == PASS
    assert canonical.dataset_tabular_format(tmp_path) == "parquet"
    assert canonical.dataset_deployment_regime(tmp_path) == "continuous"


@pytest.mark.parametrize("name", DATASET_ADAPTERS)
def test_every_adapters_check_runs_the_description_check_first(tmp_path, name):
    # No description and no sourcedata/: both are reported, the description first.
    report = get_root_check(name)(tmp_path)
    failed = [c.name for c in report.checks if c.status == FAIL]
    assert failed[:2] == ["dataset_description.json", "sourcedata/"], report.format()
    _describe(tmp_path, {"TabularFileFormat": "parquet"})
    report = get_root_check(name)(tmp_path)
    assert [c.name for c in report.failures] == ["dataset_description.json", "sourcedata/"]
    with_source = get_root_check(name)(tmp_path, source="mystudy_X")
    assert [c.name for c in with_source.failures] == ["sourcedata/"], with_source.format()


def test_the_first_line_names_an_adapter_or_the_canonical_tables():
    checks = (Check("a", PASS, ""),)
    assert ComplianceReport("Axivity", "r", checks).format().splitlines()[0] == (
        "Checking r against the Axivity adapter: passes"
    )
    assert ComplianceReport("canonical tables", "r", checks, adapter=False).format().splitlines()[0] == (
        "Checking the canonical tables of r: passes"
    )


def test_a_command_that_writes_no_rows_is_only_warned_of_a_missing_acronym(tmp_path):
    _describe(tmp_path, {"TabularFileFormat": "parquet"})
    [check] = compliance.check_dataset_description(tmp_path, source_needed=False)
    assert check.status == WARN and check.detail.startswith("declares no Acronym")
    # The other fields still fail, and the warning is kept beside them.
    _describe(tmp_path, {"TabularFileFormat": "excel"})
    checks = compliance.check_dataset_description(tmp_path, source_needed=False)
    assert [c.status for c in checks] == [FAIL, WARN]
    # The adapter's check passes the flag on, as the EmbracePlus index's command calls it.
    report = get_root_check("eplus")(tmp_path, source_needed=False)
    assert [c.status for c in report.checks if c.name == "dataset_description.json"] == [FAIL, WARN]
