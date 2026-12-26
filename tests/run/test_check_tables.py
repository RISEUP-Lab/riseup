"""``riseup.run.check_tables``: the bring-your-own-tables check."""

from __future__ import annotations

import json
import pathlib
import socket
import sys

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import run_marker
from riseup.run import check_tables

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402


def test_a_conformant_store_passes(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "passes" in out and "epochs at 60 s: Meets the standard" in out


def test_a_stale_store_fails_without_reading(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk", stale=True)
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "stale" in capsys.readouterr().out


# --- the build record --------------------------------------------------------------------------------------------

#: The command a build record names, as a runner records it.
_BUILD_COMMAND = "python -m riseup.run.axivity --data-root <root> --overwrite"


def _unfinished_build(root):
    """The state a rebuild that crashed before marking any table left, before the runners removed the
    previous build's single files first: every table complete, and a build record that never finished."""
    canonical.start_build(root, command=_BUILD_COMMAND, overwrite=True)
    return root


def test_a_store_without_a_build_record_gets_no_build_line(tmp_path, capsys):
    """Unknown, never out of date: a store brought or built before records existed is reported as before."""
    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "last build" not in capsys.readouterr().out


def test_a_finished_build_passes_and_says_when(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    build_id = canonical.start_build(root, command=_BUILD_COMMAND, overwrite=True)
    canonical.finish_build(root, build_id)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] last build: Finished 20" in capsys.readouterr().out


def test_a_build_that_did_not_finish_fails_although_every_table_reads_complete(tmp_path, capsys):
    root = _unfinished_build(fx.write_root(tmp_path / "nk"))
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert ("[FAIL] last build: The last build of this dataset folder did not finish; its tables may be from an earlier "
            "build. Rerun the build") in out
    assert _BUILD_COMMAND in out
    assert "epochs at 60 s: Meets the standard" in out  # the tables themselves read as complete: only the record tells


def test_a_build_that_did_not_finish_under_a_dead_runs_marker_fails_the_same(tmp_path, capsys):
    root = _unfinished_build(fx.write_root(tmp_path / "nk"))
    run_marker.marker_path(root).write_text(json.dumps({
        "host": socket.gethostname(), "pid": 999_999_9, "command": _BUILD_COMMAND}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "did not finish" in capsys.readouterr().out


def test_a_build_still_running_is_reported_as_running(tmp_path, capsys):
    root = _unfinished_build(fx.write_root(tmp_path / "nk"))
    with run_marker.hold(root, command=_BUILD_COMMAND):
        assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "a run is writing this dataset now: check again when it ends" in out
    assert "did not finish" not in out and "Another run is writing this dataset" in out


def test_a_marker_another_machine_left_is_named_and_can_be_cleared(tmp_path, capsys):
    """It cannot be checked from here, so waiting alone may never end."""
    root = _unfinished_build(fx.write_root(tmp_path / "nk"))
    run_marker.marker_path(root).write_text(json.dumps({"host": "another-machine", "pid": 7, "command": "x"}),
                                            encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "or clear its marker if it has stopped" in out and "a run is writing this dataset now" not in out
    assert "'another-machine'" in out and str(run_marker.marker_path(root)) in out


def test_a_store_with_no_tables_fails(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk", with_store=False)
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "no epochs table" in capsys.readouterr().out


def test_a_non_conformant_table_fails_and_says_why(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    path = root / "wearables" / "daily.parquet"
    frame = pd.read_parquet(path)
    frame.drop(columns=["is_valid_day"]).to_parquet(path, index=False)
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "daily: Does not conform" in out and "is_valid_day" in out
    # A table in one file has no shards: its line names none (it once began "shard 0:").
    assert "shard 0" not in out


def test_a_read_over_budget_is_refused(tmp_path, monkeypatch, capsys):
    root = fx.write_root(tmp_path / "nk")
    monkeypatch.setattr(budget, "estimate_read_bytes", lambda *a, **k: 100 * 1024**3)
    assert check_tables.main(["--data-root", str(root)]) == 2
    assert "--force-full-read" in capsys.readouterr().err


def test_a_missing_participants_file_only_warns(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk", with_participants=False)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[WARN] participants file" in capsys.readouterr().out


def test_a_store_without_its_coverage_table_only_warns_and_names_the_coverage_runner(tmp_path, capsys):
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] coverage at 60 s" in out and "riseup.run.coverage" in out


def test_the_coverage_command_is_named_as_the_documentation_names_it(tmp_path, capsys, monkeypatch):
    """``python``, never this machine's interpreter path: a report pasted elsewhere carries no local path."""
    from riseup.preprocessing.io import processes

    root = fx.write_root(tmp_path / "nk")
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    monkeypatch.setattr(processes, "python_word", lambda: "/opt/study-env/bin/python")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert f"python -m riseup.run.coverage --data-root {root} --apply" in out.replace("'", "")
    assert "/opt/study-env" not in out


def _edit_text_table(root, table, edit, **where):
    path = canonical.canonical_path(root, table, tabular_format="csv", **where)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(frame)
    frame.to_csv(path, index=False, lineterminator="\n")


def test_a_text_table_that_cannot_be_read_is_a_fail_line_with_the_reason(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk", tabular_format="csv")

    def blank(frame):
        frame.loc[0, "is_valid_day"] = ""

    def text(frame):
        frame.loc[0, "steps"] = "lots"

    _edit_text_table(root, "daily", blank)
    _edit_text_table(root, "epochs", text, epoch_length_s=60)
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] daily: Does not conform" in out and "'is_valid_day' is missing on 1 row(s)" in out
    assert "[FAIL] epochs at 60 s: Does not conform" in out and "'steps' holds 1 value(s) that are not numbers" in out
    assert "Traceback" not in out and "lots" not in out


def test_a_table_named_for_another_epoch_length_fails(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    path = canonical.canonical_path(root, "epochs", epoch_length_s=60)
    frame = pd.read_parquet(path)
    frame["epoch_length_s"] = frame["epoch_length_s"] * 0 + 3600
    frame["timestamp"] = frame["timestamp"].dt.floor("h")
    frame.drop_duplicates(["participant_id", "timestamp"]).to_parquet(path, index=False)
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "the file is named for epochs of 60 s (epoch_60s), but its rows hold epochs of 3600 s" in out


def test_a_coverage_table_is_checked_like_the_others(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "coverage at 60 s: Meets the standard" in capsys.readouterr().out


def _write_covariates(root, *, value=1.0):
    import json

    from riseup.preprocessing import schema

    frame = pd.DataFrame({"participant_id": ["sub-001"], "date": pd.to_datetime(["2024-01-01"]),
                          "name": ["visit_day"], "value": [value]}).astype(schema.COVARIATES_DTYPES)
    frame.to_parquet(root / "covariates.parquet", index=False)
    (root / "covariates.json").write_text(json.dumps({"visit_day": {
        "kind": "count", "unit": "days", "derived_from": [], "description": "a visit day"}}), encoding="utf-8", newline="\n")


def test_a_root_without_covariates_says_nothing_about_them(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "covariates file" not in capsys.readouterr().out


def test_a_supplied_covariates_table_is_checked(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    _write_covariates(root)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] covariates file: Present and meets the standard" in capsys.readouterr().out


def test_a_covariates_row_count_is_exact_whatever_the_root_declares(tmp_path, capsys):
    """One row covers one person: counted exactly on a root declaring no floor and on one declaring 20."""
    import json

    root = fx.write_root(tmp_path / "nk")
    _write_covariates(root)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "covariates file: Present and meets the standard (1 rows, 1 covariate)" in capsys.readouterr().out
    description = root / "dataset_description.json"
    original = json.loads(description.read_text(encoding="utf-8")) if description.exists() else {}
    description.write_text(json.dumps({**original, "DisclosureFloor": 20}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "covariates file: Present and meets the standard (1 rows, 1 covariate)" in capsys.readouterr().out


def test_a_non_conformant_covariates_table_warns_and_says_why(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    _write_covariates(root, value=2.0)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] covariates file" in out and "value 1.0" in out


def test_a_covariates_table_without_its_dictionary_warns(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    _write_covariates(root)
    (root / "covariates.json").unlink()
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[WARN] covariates file" in capsys.readouterr().out


# --- labels/ and splits/ --------------------------------------------------------


def _write_labels(root, *, catalogued=True, tamper=False):
    import json

    from riseup.preprocessing import labeling

    directory = root / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "participant_id": pd.array(["sub-001", "sub-002"], dtype="string"),
        "label_start": pd.to_datetime(["2026-01-01", "2026-01-01"]),
        "label_end": pd.to_datetime(["2026-01-03", "2026-01-03"]),
        "label_state": pd.array(["case", "control"], dtype="string"),
    })[list(labeling.LABEL_FILE_COLUMNS)]
    frame.to_parquet(directory / "toy.parquet", index=False)
    if catalogued:
        version = "0" * 16 if tamper else labeling.label_source_version(frame)
        (directory / "_CATALOGUE.json").write_text(json.dumps({"files": {
            "toy.parquet": {"label_source_version": version},
            **({"gone.parquet": {"label_source_version": "x"}} if tamper else {}),
        }}), encoding="utf-8", newline="\n")
    return root


def test_label_files_are_checked_as_a_task_reads_them(tmp_path, capsys):
    root = _write_labels(fx.write_root(tmp_path / "nk"))
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] labels/toy.parquet: Present and meets the standard (2 rows, 2 categories)" in capsys.readouterr().out


def test_a_label_file_row_count_is_exact_on_a_root_declaring_a_floor(tmp_path, capsys):
    """Two rows of two people, on a root declaring a floor of 20: counted exactly (no floor in riseup/)."""
    import json

    root = _write_labels(fx.write_root(tmp_path / "nk"))
    description = root / "dataset_description.json"
    original = json.loads(description.read_text(encoding="utf-8")) if description.exists() else {}
    description.write_text(json.dumps({**original, "DisclosureFloor": 20}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] labels/toy.parquet: Present and meets the standard (2 rows, 2 categories)" in capsys.readouterr().out


def test_a_label_file_that_changed_after_cataloguing_warns(tmp_path, capsys):
    root = _write_labels(fx.write_root(tmp_path / "nk"), tamper=True)
    assert check_tables.main(["--data-root", str(root)]) == 0  # a warning, as for the participants file
    out = capsys.readouterr().out
    assert "[WARN] labels/toy.parquet" in out and "changed after it was catalogued" in out
    assert "[WARN] labels/gone.parquet: Listed in _CATALOGUE.json but not present." in out


def _labelled_from_a_column(tmp_path):
    """The stranger root with a coded column, and a label file the label command wrote from it."""
    import json

    from riseup.run import labels as labels_runner

    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people["zustand"] = pd.array(["1", "2"] * (len(people) // 2), dtype="string")
    people.assign(session_id="ses-01").to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"zustand": {"Levels": {"1": "Euthym", "2": "Episode"}}}), encoding="utf-8", newline="\n")
    assert labels_runner.main(["--data-root", str(root), "--labelling", "z", "--column", "zustand",
                               "--mode", "session"]) == 0
    return root


def test_a_label_file_built_from_participants_columns_is_held_to_them(tmp_path, capsys):
    """Its catalogue entry fingerprints the columns it was built from; a changed column is warned about."""
    import json

    root = _labelled_from_a_column(tmp_path)
    capsys.readouterr()
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] labels/z.parquet: Present and meets the standard (6 rows, 2 categories; built from the participants " \
        "file as it stands)" in capsys.readouterr().out
    # A Levels key of the column, which decides how a value is written, is part of what it was built from.
    dictionary = (root / "participants.json").read_text(encoding="utf-8")
    (root / "participants.json").write_text(json.dumps({"zustand": {"Levels": {"1": "Euthym", "2": "Episode",
                                                                               "3": "Andere"}}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[WARN] labels/z.parquet" in capsys.readouterr().out
    (root / "participants.json").write_text(dictionary, encoding="utf-8", newline="\n")
    people = pd.read_parquet(root / "participants.parquet")
    people.loc[0, "zustand"] = "2"
    people.to_parquet(root / "participants.parquet", index=False)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] labels/z.parquet: Present and meets the standard (6 rows, 2 categories), and the participants file has " \
        "changed in the columns it was built from" in out
    assert "zustand" in out.split("[WARN] labels/z.parquet", 1)[1] and "--overwrite" in out
    # An entry written before the fingerprint was recorded is not checked, never reported as changed.
    catalogue = json.loads((root / "labels" / "_CATALOGUE.json").read_text(encoding="utf-8"))
    del catalogue["files"]["z.parquet"]["built_from"]["participants_fingerprint"]
    (root / "labels" / "_CATALOGUE.json").write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] labels/z.parquet: Present and meets the standard (6 rows, 2 categories; not checked against the " \
        "participants file" in capsys.readouterr().out


def test_a_root_without_labels_or_splits_reports_neither(tmp_path, capsys):
    root = fx.write_root(tmp_path / "nk")
    report, _ = check_tables.check_store(root)
    assert not [c for c in report.checks if c.name.startswith(("labels/", "splits/"))]


def test_a_frozen_split_is_checked_against_its_record(tmp_path, capsys):
    import json

    from tests.preprocessing.outcomes.test_split_files import ROWS, _frame, write_split

    root = write_split(fx.write_root(tmp_path / "nk"), _frame(ROWS), name="my_split_v1")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] splits/my_split_v1: Present and frozen (assignment, folds" in capsys.readouterr().out

    record = root / "splits" / "_FROZEN.json"
    record.write_text(json.dumps({**json.loads(record.read_text(encoding="utf-8")), "assignment_hash": "0" * 16}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[WARN] splits/my_split_v1" in capsys.readouterr().out


def test_a_splits_table_of_its_controls_care_is_checked_with_it(tmp_path, capsys):
    """Read through its own gate, against the split beside it; one of another split is a warning, as only the
    experiments that split the controls by their care need it."""
    from riseup.preprocessing.outcomes import control_care, split_files
    from tests.preprocessing.outcomes import test_control_care as care

    root = fx.write_root(tmp_path / "nk")
    control_care.write_control_care(root, care._freeze(root), care.CARE, characteristics=care.DECLARED)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[ok  ] splits/invented_v1: Present and frozen (assignment, folds, matched sets agree" in out
    assert "[ok  ] splits/invented_v1_control_care.parquet: Present, and of this split's matched sets (treated, " in out

    care._freeze(root, "invented_v2")
    folder = root / "splits"
    (folder / split_files.care_file("invented_v2")).write_bytes((folder / split_files.care_file("invented_v1")).read_bytes())
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] splits/invented_v2_control_care.parquet: Not usable" in out and "another split" in out
    assert "[ok  ] splits/invented_v2: Present and frozen" in out


def test_a_splits_table_of_its_controls_windows_is_checked_with_it(tmp_path, capsys):
    """As the table of their care, beside it: each has its own line, and one refused leaves the other's alone."""
    from riseup.preprocessing.outcomes import control_care, control_windows, split_files
    from tests.preprocessing.outcomes import test_control_care as care
    from tests.preprocessing.outcomes import test_control_windows as windows

    root = fx.write_root(tmp_path / "nk")
    frozen = care._freeze(root)
    control_windows.write_control_windows(root, frozen, windows.WINDOWS, windows=windows.DECLARED)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert ("[ok  ] splits/invented_v1_control_windows.parquet: Present, and of this split's matched sets "
            "(before_exam, near_exam, new_job).") in out and "_control_care" not in out

    care._freeze(root, "invented_v2")
    control_care.write_control_care(root, frozen, care.CARE, characteristics=care.DECLARED)
    folder = root / "splits"
    (folder / split_files.windows_file("invented_v2")).write_bytes(
        (folder / split_files.windows_file("invented_v1")).read_bytes())
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] splits/invented_v2_control_windows.parquet: Not usable" in out and "another split" in out
    assert "[ok  ] splits/invented_v1_control_care.parquet" in out
    assert "[ok  ] splits/invented_v1_control_windows.parquet" in out


def test_force_full_read_lifts_the_budget_on_a_split_too(tmp_path, capsys):
    from tests.preprocessing.outcomes.test_split_files import ROWS, _frame, write_split

    root = write_split(fx.write_root(tmp_path / "nk"), _frame(ROWS), name="my_split_v1")
    [refused] = check_tables.check_split_files(root, byte_budget=10)
    assert refused.status == check_tables.WARN and "byte budget" in " ".join(refused.items)
    assert check_tables.main(["--data-root", str(root), "--byte-budget-gib", "0.000001", "--force-full-read"]) == 0
    assert "[ok  ] splits/my_split_v1: Present and frozen" in capsys.readouterr().out


def test_frozen_test_subsets_are_listed_and_unfrozen_ones_warned(tmp_path, capsys):
    import json

    from riseup.preprocessing.outcomes import split_files
    from tests.preprocessing.outcomes.test_split_files import PROVENANCE, _drawn, _with_subsets

    root = fx.write_root(tmp_path / "nk")
    split_files.freeze_split(root, "mine_v1", _with_subsets(_drawn()), provenance=PROVENANCE)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "Present and frozen (assignment, folds, task sets agree" in capsys.readouterr().out

    record = root / "splits" / split_files.frozen_record_file("mine_v1")
    held = json.loads(record.read_text(encoding="utf-8"))
    held.pop(split_files.SUBSET_RECORD_KEY)
    record.write_text(json.dumps(held), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] splits/mine_v1: Its task sets are not in its freeze record" in out


def test_unit_lengths_are_reported_from_the_coverage_table(tmp_path, capsys):
    """--unit-lengths says how many units each L holds; it needs a gap budget."""
    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root), "--unit-lengths", "1,400"]) == 2
    assert "--max-gap-days" in capsys.readouterr().err
    assert check_tables.main(["--data-root", str(root), "--unit-lengths", "1,400", "--max-gap-days", "0"]) == 0
    out = capsys.readouterr().out
    assert "units per length" in out and "L=400: 0 units" in out


def test_the_participants_dictionary_is_checked_when_supplied(tmp_path, capsys):
    import json

    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "participants.json" not in capsys.readouterr().out  # optional: absence says nothing
    people = pd.read_parquet(root / "participants.parquet")
    column = next(c for c in people.columns if c != "participant_id")
    (root / "participants.json").write_text(json.dumps({column: {"Description": "a column"}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] participants.json: Present and meets the standard (1 column described, 0 with Levels)" in (
        capsys.readouterr().out)
    (root / "participants.json").write_text(json.dumps({"no_such_column": {"Description": "gone"}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants.json" in out and "does not have: no_such_column" in out


def test_a_value_outside_its_levels_reaches_the_report(tmp_path, capsys):
    import json

    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people["arm"] = pd.array(["a"] * (len(people) - 1) + ["z"], dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"arm": {"Levels": {"a": "Arm A", "b": "Arm B"}}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants.json" in out and "'z' that its Levels do not list" in out


def test_a_sessions_table_is_checked_against_the_store_and_the_participants_file(tmp_path, capsys):
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "] sessions:" not in capsys.readouterr().out  # optional: absence says nothing
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    # This participants file has neither session_id nor timestamp: one row per person, named by an empty pair.
    mapped = coverage[["participant_id", "session_id"]].drop_duplicates().assign(
        participants_session_id=pd.NA, participants_timestamp=pd.NaT).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped.reset_index(drop=True)}, root)
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] sessions: Present and meets the standard (6 sessions" in capsys.readouterr().out
    canonical.write_canonical_tables({"sessions": mapped.iloc[1:].reset_index(drop=True)}, root, overwrite=True)
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] sessions: Does not describe the sessions of the canonical tables" in out and "does not list 1 session(s)" in out
    canonical.write_canonical_tables({"sessions": mapped.assign(participants_session_id="V1").astype(schema.SESSIONS_DTYPES)
                                      .reset_index(drop=True)},
                                     root, overwrite=True)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] sessions: Agrees with the canonical tables, not with the participants file" in out


def test_an_unfinished_sessions_table_fails(tmp_path, capsys):
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    mapped = coverage[["participant_id", "session_id"]].drop_duplicates().assign(
        participants_session_id=pd.NA, participants_timestamp=pd.NaT).astype(schema.SESSIONS_DTYPES)
    plan = canonical.plan_shards(mapped["participant_id"], persons_per_shard=3)
    first = mapped[mapped["participant_id"].isin(plan.loc[plan["shard_idx"] == 0, "participant_id"])]
    canonical.write_canonical_shard({"sessions": first.reset_index(drop=True)}, root, shard_idx=0, shard_index=plan)
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "[FAIL] sessions: The table is partial" in capsys.readouterr().out


def test_a_sessions_table_beside_an_unfinished_coverage_table_is_not_checked_and_the_report_goes_on(tmp_path, capsys):
    """The store's sessions are read only from a store whose every coverage table is complete; the sessions
    check says it was not checked, naming the table, its state and the command, and the checks after it run."""
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import canonical

    root = _write_labels(fx.write_root(tmp_path / "nk"))
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    mapped = coverage[["participant_id", "session_id"]].drop_duplicates().assign(
        participants_session_id=pd.NA, participants_timestamp=pd.NaT).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped.reset_index(drop=True)}, root)
    canonical.write_canonical_tables({"epochs": fx.make_epochs(fx.participant_ids(6), epoch_length_s=3600)}, root)
    canonical.canonical_path(root, "coverage", epoch_length_s=3600).unlink()
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] sessions: Not checked" in out and "coverage table at 3600 s is absent" in out
    assert "-m riseup.run.coverage" in out.split("[WARN] sessions:", 1)[1]
    assert "labels/toy.parquet: Present and meets the standard" in out.split("[WARN] sessions:", 1)[1]


def test_a_root_without_its_description_is_reported_not_raised(tmp_path, capsys):
    """The sessions check, which locates its table through the
    declared format, reports a FAIL with the reason, as the dataset folder's own check does, and the checks
    after it run."""
    root = _write_labels(fx.write_root(tmp_path / "nk"))
    (root / "dataset_description.json").unlink()
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    words = "dataset_description.json: not found in the dataset folder. Write one there declaring at least"
    assert f"[FAIL] dataset folder: {words}" in out
    assert "[FAIL] sessions: Not checked: the dataset folder's tables cannot be located." in out
    assert words in out.split("[FAIL] sessions:", 1)[1]
    assert "tabular_format=" not in out
    assert "labels/toy.parquet: Present and meets the standard" in out.split("[FAIL] sessions:", 1)[1]


def test_a_description_that_declares_no_format_is_said_as_the_folder_check_says_it(tmp_path, capsys):
    """The field and what to write, not the store's Python words (a tuple of formats, ``None``)."""
    root = _write_labels(fx.write_root(tmp_path / "nk"))
    path = root / "dataset_description.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                                if k != "TabularFileFormat"}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert ("[FAIL] dataset folder: dataset_description.json: declares no TabularFileFormat, the format the tables "
            'are written in. Add "TabularFileFormat": "parquet" (or "csv", "tsv").') in out
    assert "None" not in out and "('parquet'" not in out


def test_an_empty_directory_is_reported_not_raised(tmp_path, capsys):
    """The Workbench case: a root that is no dataset at all gives a report, never a traceback."""
    assert check_tables.main(["--data-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] dataset folder" in out and "[FAIL] sessions: Not checked" in out


# --- a participants file failing its own gate never crashes the report ----------------------------------


def test_a_participants_file_with_no_participant_id_and_a_dictionary_is_reported_not_raised(tmp_path, capsys):
    import json

    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet").rename(columns={"participant_id": "pid"})
    people["arm"] = pd.array(["z"] * len(people), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"arm": {"Levels": {"a": "Arm A"}}, "gone": "not an entry"}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants file" in out and "missing required column" in out
    # The dictionary's own shape is still checked; its columns are not, against a file that does not conform.
    assert "[WARN] participants.json: Not checked against the participants file" in out
    assert "participants.json['gone'] must be an object" in out


def test_a_participants_file_refused_by_its_gate_names_its_key_and_formats_in_words(tmp_path, capsys):
    """The gate's messages, as the report prints them: a key in brackets, formats separated by commas."""
    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people = pd.concat([people, people.iloc[[0]]], ignore_index=True)
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"participant_id": {"Format": "year"}}), encoding="utf-8",
                                           newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert schema.participants_key(people) == ["participant_id"]
    assert "participants: key participant_id must be unique, found 1 duplicate row(s)." in out
    assert "participants.json['participant_id'].Format 'year' is not a BIDS format; known: bids_uri, boolean, " in out
    assert "known: [" not in out and "key [" not in out


def test_a_sessions_table_beside_a_participants_file_failing_its_gate_is_not_checked_against_it(tmp_path, capsys):
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    mapped = coverage[["participant_id", "session_id"]].drop_duplicates().assign(
        participants_session_id=pd.NA, participants_timestamp=pd.NaT).astype(schema.SESSIONS_DTYPES)
    canonical.write_canonical_tables({"sessions": mapped.reset_index(drop=True)}, root)
    people = pd.read_parquet(root / "participants.parquet")
    people["timestamp"] = pd.array(["not a time"] * len(people), dtype="string")
    people.to_parquet(root / "participants.parquet", index=False)
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants file" in out
    assert "[WARN] sessions: Agrees with the canonical tables; not checked against the participants file" in out


def test_a_number_that_is_not_finite_in_a_levels_column_reaches_the_report(tmp_path, capsys):
    import json

    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people["code"] = [1.0] * (len(people) - 1) + [float("inf")]
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({"code": {"Levels": {"1": "one"}}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants.json" in out and "not finite" in out


def test_a_token_in_an_undescribed_numbers_column_of_a_csv_is_warned(tmp_path, capsys):
    """A column with no entry and one NA among numbers is read as text, and said so."""
    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people["alter"] = ["NA"] + [str(30 + i) for i in range(len(people) - 1)]
    (root / "participants.parquet").unlink()
    people.to_csv(root / "participants.csv", index=False, lineterminator="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] participants file, undescribed columns" in out and "'alter'" in out and "holds 'NA' on" in out
    people["alter"] = people["alter"].replace("NA", "n/a")
    people.to_csv(root / "participants.csv", index=False, lineterminator="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "undescribed columns" not in capsys.readouterr().out


# --- value label files ---------------------------------------------------------------------------------------


def _value_labelled(tmp_path, *, units=None):
    """The stranger root with a rating total, and a value label file the label command wrote from it."""
    import json

    from riseup.run import labels as labels_runner

    root = fx.write_root(tmp_path / "nk")
    people = pd.read_parquet(root / "participants.parquet")
    people["total"] = pd.array([12, 30] * (len(people) // 2), dtype="Int64")
    people.assign(session_id="ses-01").to_parquet(root / "participants.parquet", index=False)
    entry = {"Format": "integer", **({"Units": units} if units else {})}
    (root / "participants.json").write_text(json.dumps({"total": entry}), encoding="utf-8", newline="\n")
    assert labels_runner.main(["--data-root", str(root), "--labelling", "total", "--column", "total",
                               "--mode", "session", "--kind", "value"]) == 0
    return root


def test_a_value_label_file_is_checked_as_a_task_reads_it_and_held_to_its_column(tmp_path, capsys):
    import json

    root = _value_labelled(tmp_path)
    capsys.readouterr()
    assert check_tables.main(["--data-root", str(root)]) == 0
    assert "[ok  ] labels/total.parquet: Present and meets the standard (6 rows, a value file, one number per session; " \
        "built from the participants file as it stands)" in capsys.readouterr().out
    # Units, which the entry records, are part of what it was built from.
    (root / "participants.json").write_text(json.dumps({"total": {"Format": "integer", "Units": "points"}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] labels/total.parquet: Present and meets the standard (6 rows, a value file, one number per session), " \
        "and the participants file has changed" in out
    assert "--mode session --kind value --dry-run" in out


def test_a_value_label_file_whose_entry_names_states_warns(tmp_path, capsys):
    import json

    root = _value_labelled(tmp_path)
    path = root / "labels" / "_CATALOGUE.json"
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    catalogue["files"]["total.parquet"]["states"] = ["12", "30"]
    path.write_text(json.dumps(catalogue), encoding="utf-8", newline="\n")
    capsys.readouterr()
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[WARN] labels/total.parquet" in out and "a value file holds none" in out


def test_a_sharded_tables_lines_name_the_shard_they_come_from(tmp_path, capsys):
    """Only a table written in shards has shards to name."""
    from riseup.preprocessing.io import canonical

    root = fx.write_root(tmp_path / "nk")
    daily = pd.read_parquet(root / "wearables" / "daily.parquet")
    (root / "wearables" / "daily.parquet").unlink()
    canonical.write_canonical_tables({"daily": daily.drop(columns=["is_valid_day"])}, root, persons_per_shard=1,
                                     validate=False)
    assert check_tables.main(["--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] daily: Does not conform" in out and "- shard 0: " in out


def test_one_label_files_bad_catalogue_entry_is_reported_and_the_others_are_still_checked(tmp_path, capsys):
    import json

    root = _write_labels(fx.write_root(tmp_path / "nk"))
    path = root / "labels" / "_CATALOGUE.json"
    catalogue = json.loads(path.read_text(encoding="utf-8"))
    bad = catalogue["files"]["toy.parquet"] | {"selections": {"main": {}}}
    (root / "labels" / "bad.parquet").write_bytes((root / "labels" / "toy.parquet").read_bytes())
    path.write_text(json.dumps({"files": {**catalogue["files"], "bad.parquet": bad}}), encoding="utf-8", newline="\n")
    assert check_tables.main(["--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[ok  ] labels/toy.parquet: Present and meets the standard" in out
    assert "[WARN] labels/bad.parquet" in out and "selection 'main' has no 'states'" in out
