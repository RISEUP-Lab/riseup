"""``riseup.run.axivity``: a crashed ``--overwrite`` never leaves the previous build looking current, and a rerun
closes the record of a build that wrote every table.

The sequence the Windows check found, through the runner itself: a store built for one
participant (``--participants``), then the whole cohort rebuilt under ``--overwrite`` with the
others crashing, so the only batch is not written. No signal is read: the input gate opens no
``.cwa`` (empty files pass it), and ``process_subject`` is replaced by a stand-in that returns
small conformant tables or raises a crash (``RuntimeError``).

The second part is a build killed at its last step: every table whole, its build record still open. Run again, the
runner computes nothing, closes the record and says so (exit 3, as for any complete store). It leaves the store as it
is when the record is not that build's to close: no record, other settings, or an earlier build's tables.

The third part is ``--participants`` and its old name ``--subjects``: hidden, accepted with a warning, and never known
to the rest of the run, so neither the build's record nor its fingerprint depends on the name typed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os

import pandas as pd
import pytest

from riseup.preprocessing import build_cost
from riseup.preprocessing import build_settings
from riseup.preprocessing.datasets.axivity import adapt as axivity_adapt
from riseup.preprocessing.datasets.axivity import compliance as axivity_compliance
from riseup.preprocessing.datasets.axivity import fetch
from riseup.preprocessing.datasets.axivity import synthetic
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import run_marker
from riseup.preprocessing.sensors.accelerometer import calibration
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.run import _entry
from riseup.run import axivity
from riseup.run import check_tables
from riseup.viz.views import preprocess as pp
from tests.preprocessing.io.test_batch_run import _Process

SUBJECTS = ["sub-001", "sub-002", "sub-003"]


def _root(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "synthetic", "Acronym": "synthetic", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    for subject in SUBJECTS:
        modality = tmp_path / "sourcedata" / subject / fetch.MODALITY_DIR
        modality.mkdir(parents=True)
        (modality / f"{subject}.cwa").write_bytes(b"")
        (modality / fetch.SIDECAR_NAME).write_text(
            json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")
    return tmp_path


def _stand_in(monkeypatch, *, crash=()):
    """``process_subject`` answering from :class:`_Process`; ``crash`` raise ``RuntimeError``, a crash (running out
    of memory would end the run instead: exit 6)."""
    tables = _Process()

    def process_subject(data_root, participant, **kwargs):
        if participant in crash:
            raise RuntimeError(f"stand-in: {participant} crashed")
        return tables(participant)

    monkeypatch.setattr(axivity, "process_subject", process_subject)


def _states(root):
    return {
        (table, length): canonical.canonical_table_state(root, table, epoch_length_s=length)
        for table, length in canonical.table_resolutions([60], canonical.CANONICAL_TABLES)
    }


def test_a_crashed_overwrite_leaves_the_store_unfinished_not_the_previous_build(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    flags = ["--data-root", str(root), "--aggregate-to", NO_AGGREGATE]
    _stand_in(monkeypatch)
    assert axivity.main([*flags, "--participants", "sub-001"]) == 0
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    assert canonical.complete_build_id(root) is not None

    _stand_in(monkeypatch, crash={"sub-002", "sub-003"})
    assert axivity.main([*flags, "--overwrite"]) == 1
    out = capsys.readouterr()
    assert "The build is left unfinished" in out.err and "--overwrite: removed the previous build" in out.out
    # Before the fix the previous build's six single files stayed, each reading as complete.
    assert set(_states(root).values()) == {canonical.STATE_ABSENT}
    assert canonical.complete_build_id(root) is None
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "did not finish" in capsys.readouterr().out

    # The cause fixed, a plain re-run finishes the rebuild with everyone.
    _stand_in(monkeypatch)
    assert axivity.main(flags) == 0
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    stored = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    assert set(stored["participant_id"]) == set(SUBJECTS)
    assert check_tables.main(["--data-root", str(root)]) == 0


def _argv(root, *extra) -> list[str]:
    return ["--data-root", str(root), "--aggregate-to", NO_AGGREGATE, *extra]


def _files(root) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def killed_at_its_last_step(tmp_path, monkeypatch):
    """A store whose build was killed after its last table, before it recorded itself as finished."""
    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    root = _root(tmp_path)
    _stand_in(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(canonical, "finish_build", killed)
        assert axivity.main(_argv(root)) == _entry.EXIT_INTERRUPTED  # Ctrl-C: one line, then exit 130
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    _stand_in(monkeypatch, crash=SUBJECTS)  # from here, nothing is computed again
    return root


def test_a_rerun_closes_the_record_of_a_build_that_wrote_every_table(killed_at_its_last_step, capsys):
    root = killed_at_its_last_step
    before, build_id = _files(root), canonical.read_build_record(root)["build_id"]
    assert check_tables.main(["--data-root", str(root)]) == 1
    capsys.readouterr()
    assert axivity.main(_argv(root)) == _entry.EXIT_ALREADY_COMPLETE
    assert _entry.BUILD_CLOSED_WORDS in capsys.readouterr().out
    assert canonical.complete_build_id(root) == build_id
    after = _files(root)
    record = canonical.build_record_path(root).relative_to(root).as_posix()
    assert {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)} == {record}
    assert check_tables.main(["--data-root", str(root)]) == 0
    capsys.readouterr()
    assert axivity.main(_argv(root)) == _entry.EXIT_ALREADY_COMPLETE  # closed once, and said once
    assert _entry.BUILD_CLOSED_WORDS not in capsys.readouterr().out and _files(root) == after


def _no_record(root, monkeypatch) -> list[str]:
    canonical.build_record_path(root).unlink()
    return []


def _other_settings(root, monkeypatch) -> list[str]:
    return ["--min-valid-hours-per-day", "10"]


def _record(root, **changes) -> list[str]:
    record = canonical.read_build_record(root) | changes
    canonical.build_record_path(root).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return []


def _other_version(root, monkeypatch) -> list[str]:
    software = canonical.read_build_record(root)["software"]
    return _record(root, fingerprint="sha256:" + "0" * 16, software=software | {"riseup": "0.0.1"})


def _a_start_that_is_no_time(root, monkeypatch) -> list[str]:
    return _record(root, started_utc="yesterday")


def _no_start(root, monkeypatch) -> list[str]:
    return _record(root, started_utc=None)


def _no_build_id(root, monkeypatch) -> list[str]:
    return _record(root, build_id=None)


def _another_machines_marker(root, monkeypatch) -> list[str]:
    run_marker.marker_path(root).write_text(json.dumps({"host": "another-machine", "pid": 7, "command": "a build"}),
                                            encoding="utf-8", newline="\n")
    return []


def _a_table_missing(root, monkeypatch) -> list[str]:
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    return []


def _an_earlier_builds_tables(root, monkeypatch) -> list[str]:
    """An ``--overwrite`` stopped before it removed the previous build's tables."""
    for path in (root / "wearables").rglob("*.parquet"):
        os.utime(path, (path.stat().st_mtime - 3600,) * 2)
    return []


@pytest.mark.parametrize("change, why", [
    (_no_record, None),  # unknown, and no one is told of a record
    (_other_settings, ["--min-valid-hours-per-day: started with 16, now 10"]),
    (_other_version, ["riseup: started with 0.0.1"]),
    (_a_table_missing, ["The coverage table at 60 s is absent", "riseup.run.coverage"]),
    (_an_earlier_builds_tables, ["was written before it started", "--overwrite"]),
    (_a_start_that_is_no_time, ["does not say", "--overwrite"]),
    (_no_start, ["does not say", "--overwrite"]),
    (_no_build_id, ["does not say", "--overwrite"]),
    (_another_machines_marker, ["'another-machine'", "clear", run_marker.MARKER]),
])
def test_a_rerun_leaves_a_record_that_is_not_its_to_close_and_says_why(
        killed_at_its_last_step, monkeypatch, capsys, change, why):
    root = killed_at_its_last_step
    extra = change(root, monkeypatch)
    before = _files(root)
    assert axivity.main(_argv(root, *extra)) == _entry.EXIT_ALREADY_COMPLETE
    out = capsys.readouterr().out
    assert _entry.BUILD_CLOSED_WORDS not in out
    said = [line for line in out.splitlines() if line.startswith(_entry.BUILD_STILL_OPEN.strip())]
    assert len(said) == (0 if why is None else 1)
    assert all(words in said[0] for words in why or ())
    assert _files(root) == before
    assert canonical.complete_build_id(root) is None


def test_a_record_another_run_changes_meanwhile_is_left_alone(killed_at_its_last_step, monkeypatch, capsys):
    """What the record says under the run marker decides: another run may have begun a build since it was read."""
    root, real = killed_at_its_last_step, canonical.run_marker.hold

    def hold(*args, **kwargs):
        canonical.start_build(root, command="another run", overwrite=True)
        return real(*args, **kwargs)

    monkeypatch.setattr(canonical.run_marker, "hold", hold)
    assert axivity.main(_argv(root)) == _entry.EXIT_ALREADY_COMPLETE
    assert "Another run changed the build record" in capsys.readouterr().out
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED


# --- the calibration's minimum --------------------------------------------------------------------------------------


def test_the_calibration_minimum_defaults_to_the_methods_own_and_reaches_the_calibration(tmp_path, monkeypatch):
    import inspect

    from riseup.preprocessing.sensors.accelerometer import calibration

    method_default = inspect.signature(calibration.calibrate).parameters["min_hours"].default
    assert axivity.get_args(["--data-root", str(tmp_path)]).calibration_min_hours == method_default == 72
    assert axivity.get_args(["--data-root", str(tmp_path), "--calibration-min-hours", "36"]).calibration_min_hours == 36

    seen = []
    monkeypatch.setattr(axivity, "extract_canonical_tables", lambda *args, **kwargs: seen.append(kwargs))
    settings = dict(source=None, epoch_length_s=60, metrics=("enmo",), wear_method="accel_threshold",
                    day_window=(12, 24), resample_hz="nominal", aggregate_to=None,
                    min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16)
    axivity.process_subject(tmp_path, "sub-001", calibration_min_hours=calibration.DEFAULT_MIN_HOURS,
                            **settings)
    axivity.process_subject(tmp_path, "sub-001", calibration_min_hours=36.0, **settings)
    assert [kwargs["calibration_kwargs"] for kwargs in seen] == [{"min_hours": 72.0}, {"min_hours": 36.0}]
    # --signal-column is the feature sweep's: the tables are not given the deprecated parameter.
    assert not [kwargs for kwargs in seen if "signal_column" in kwargs]


def _calibration_recording(root) -> None:
    """A folder holding one 80-hour recording at 12.5 Hz that the calibration can fit.

    A new orientation every 20 minutes, still for ten of them and moving for the other ten, read through a known
    gain and offset error. The file is written block by block from the CWA specification (``test_cwa_reader``).
    """
    import numpy as np
    import pandas as pd

    from tests.preprocessing.sensors.accelerometer import test_cwa_reader as cwa

    rate, per_block, hours = 12.5, 50, 80
    start = pd.Timestamp("2026-03-02 09:00:00")
    rng = np.random.default_rng(7)
    n_blocks = int(hours * 3600 / (per_block / rate))
    n, segment = n_blocks * per_block, int(20 * 60 * rate)
    signal = np.empty((n, 3))
    for lo in range(0, n, segment):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        hi = min(lo + segment, n)
        still = min(lo + segment // 2, hi)
        signal[lo:still] = v + rng.normal(0, 0.002, size=(still - lo, 3))
        signal[still:hi] = v + rng.normal(0, 0.15, size=(hi - still, 3))
    measured = signal * [1.02, 0.98, 1.01] + [0.02, -0.03, 0.01]
    values = np.round(measured * 4096).astype("<i2").reshape(n_blocks, per_block, 3)
    wearable = root / "sourcedata" / "sub-001" / fetch.MODALITY_DIR
    wearable.mkdir(parents=True)
    (wearable / "sub-001.cwa").write_bytes(cwa.header(rate_code=cwa.HZ_12_5) + b"".join(
        cwa.block(clock=start + pd.Timedelta(i * per_block / rate, unit="s"), rate_code=cwa.HZ_12_5,
                  fmt=cwa.UNPACKED_3, count=per_block, samples=values[i].tobytes(), scale=4)
        for i in range(n_blocks)))
    (wearable / fetch.SIDECAR_NAME).write_text(json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "synthetic", "TabularFileFormat": "parquet", "Acronym": "SYN"}), encoding="utf-8",
        newline="\n")


@pytest.fixture(scope="module")
def calibration_folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibration") / "root"
    _calibration_recording(root)
    return root


def _applied_fit(root, *extra: str) -> dict:
    assert axivity.main(["--data-root", str(root), "--aggregate-to", NO_AGGREGATE, "--overwrite", *extra]) == 0
    record = json.loads(canonical.qc_path(root, "sub-001").read_text(encoding="utf-8"))
    return record["sessions"][0]["calibration_applied_fit"]


def test_at_its_default_the_calibration_fits_as_before_the_option_and_the_option_moves_it(calibration_folder):
    """The fit measured on this recording before the option existed (72 hours, fixed), to six decimals."""
    import numpy as np

    fit = _applied_fit(calibration_folder)
    assert np.round(fit["offset"], 6).tolist() == [-0.019891, 0.029651, -0.009579]
    assert np.round(fit["scale"], 6).tolist() == [0.980304, 1.02015, 0.990394]
    assert canonical.read_build_record(calibration_folder)["settings"]["calibration_min_hours"] == 72.0

    assert _applied_fit(calibration_folder, "--calibration-min-hours", "24")["offset"] != fit["offset"]


# --- sessions shorter than the wear method's window, and sessions that overlap ---------------------------------------


T = "2026-03-02 09:00:00"


def _recorded_root(root, sessions: dict[str, list[tuple[str, float]]], *, sidecar=None):
    """A folder whose participants' sessions hold real ``.cwa`` files: ``{subject: [(start, minutes), ...]}``."""
    import pandas as pd

    from tests.preprocessing.sensors.accelerometer.test_cwa_reader import recording

    for subject, spans in sessions.items():
        for i, (start, minutes) in enumerate(spans, start=1):
            d = root / "sourcedata" / subject / f"ses-{i:03d}" / fetch.MODALITY_DIR
            d.mkdir(parents=True)
            recording(d / f"{subject}_ses-{i:03d}.cwa", start=pd.Timestamp(start), minutes=minutes, seed=i)
            (d / fetch.SIDECAR_NAME).write_text(json.dumps(sidecar or synthetic.DEFAULT_SIDECAR), encoding="utf-8",
                                                newline="\n")
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "synthetic", "TabularFileFormat": "parquet", "Acronym": "SYN"}), encoding="utf-8",
        newline="\n")
    return root


def _build(root, *extra) -> tuple[int, str, list[str]]:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = axivity.main(["--data-root", str(root), "--aggregate-to", NO_AGGREGATE, *extra])
    return code, [str(w.message) for w in caught]


def _set_aside(root, participant) -> list[dict]:
    record = json.loads(canonical.qc_path(root, participant).read_text(encoding="utf-8"))
    return record["raw_signal_qc"]["sessions_set_aside"]


def test_a_session_shorter_than_the_wear_window_is_set_aside_and_a_participant_with_none_left_refused(
        tmp_path, capsys):
    from riseup.preprocessing import sensors_extraction

    root = _recorded_root(tmp_path, {
        "sub-001": [(T, 180), ("2026-03-09 09:00:00", 59)],  # three hours, then 59 minutes
        "sub-002": [(T, 59)],
        "sub-003": [(T, 60)],  # exactly the window: processed, as it was before
    })
    code, said = _build(root)
    assert code == 0
    assert any(m.startswith("sub-001/ses-002: set aside: " + sensors_extraction.SHORTER_THAN_WEAR_WINDOW)
               and "(44,250 samples at 12.5 Hz where a window of 60 minutes is 45,000)" in m for m in said)
    assert _set_aside(root, "sub-001") == [
        {"session_id": "ses-002", "reason": sensors_extraction.SHORTER_THAN_WEAR_WINDOW}]
    assert _set_aside(root, "sub-003") == []
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    assert set(epochs["participant_id"]) == {"sub-001", "sub-003"}
    assert set(epochs.loc[epochs["participant_id"] == "sub-001", "session_id"]) == {"ses-001"}
    # The participant is named once, by the run, and its one session is not first warned of as if others were left.
    out = capsys.readouterr().out
    assert ("sub-002: REFUSED -- every session is set aside, each shorter than the window "
            "--wear-method accel_threshold judges wear over (ses-001)") in out
    # The way out it offers is true: detach judges wear in five-minute windows, so it needs that much of a session.
    assert "--wear-method detach needs a session of five minutes or more." in out
    assert not any(m.startswith("sub-002/") for m in said)


def test_under_detach_a_short_session_is_processed(tmp_path):
    root = _recorded_root(tmp_path, {"sub-001": [(T, 59)]})
    code, _ = _build(root, "--wear-method", "detach")
    assert code == 0
    assert _set_aside(root, "sub-001") == []


def test_under_detach_a_session_under_five_minutes_is_set_aside_and_a_participant_with_none_left_refused(
        tmp_path, capsys):
    from riseup.preprocessing import sensors_extraction

    root = _recorded_root(tmp_path, {
        "sub-001": [(T, 60), ("2026-03-09 09:00:00", 4)],  # an hour, then four minutes
        "sub-002": [(T, 4)],
        "sub-003": [(T, 5)],  # exactly DETACH's window: processed, as it was before
    })
    code, said = _build(root, "--wear-method", "detach")
    assert code == 0
    assert any(m.startswith("sub-001/ses-002: set aside: " + sensors_extraction.DETACH_SHORTER_THAN_WEAR_WINDOW)
               and "(3,000 samples at 12.5 Hz where a window of 5 minutes is 3,750)" in m for m in said)
    assert _set_aside(root, "sub-001") == [
        {"session_id": "ses-002", "reason": sensors_extraction.DETACH_SHORTER_THAN_WEAR_WINDOW}]
    assert _set_aside(root, "sub-003") == []
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    assert set(epochs["participant_id"]) == {"sub-001", "sub-003"}
    assert set(epochs.loc[epochs["participant_id"] == "sub-001", "session_id"]) == {"ses-001"}
    out = capsys.readouterr().out
    assert ("sub-002: REFUSED -- every session is set aside, each shorter than the window of 5 minutes "
            "--wear-method detach judges wear over (ses-001), so none is left to process.") in out
    assert not any(m.startswith("sub-002/") for m in said)


OVERLAPPING = {"sub-001": [(T, 120), ("2026-03-02 10:30:00", 60)], "sub-002": [(T, 60)]}

#: What the build says of sub-001 in :data:`OVERLAPPING`.
SUB_001_REFUSED = (
    "sub-001: REFUSED -- sessions ses-001 (2026-03-02 09:00:00 to 2026-03-02 11:00:00) and ses-002 "
    "(2026-03-02 10:30:00 to 2026-03-02 11:30:00) overlap, and two such sessions would both give a row for the same "
    "minute. " + fetch.KEEP_ONE + " Then build the tables again with --overwrite.")


@pytest.fixture
def signal_read(monkeypatch) -> list[str]:
    """The ``.cwa`` files whose signal is read, by name (the build runs in this process: one worker)."""
    read, real = [], fetch.fetch_session

    def fetch_session(raw_path, *args, **kwargs):
        read.append(os.path.basename(raw_path))
        return real(raw_path, *args, **kwargs)

    monkeypatch.setattr(fetch, "fetch_session", fetch_session)
    return read


def _participants_in_epochs(root) -> set[str]:
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    return set(epochs["participant_id"])


def test_a_participant_whose_sessions_overlap_is_refused_before_its_signal_is_read_and_the_others_built(
        tmp_path, signal_read, capsys):
    root = _recorded_root(tmp_path, OVERLAPPING)
    result = _entry.call("axivity", axivity.run, axivity.get_args, axivity.build_parser,
                         {"data_root": root, "aggregate_to": NO_AGGREGATE})
    out = capsys.readouterr().out
    assert result["exit_code"] == 0
    assert "[WARN] sessions in time" in out and "- sub-001: ses-001 (2026-03-02 09:00:00" in out
    assert SUB_001_REFUSED in out
    assert "1 participant(s) REFUSED by the adapter and absent from the tables" in out
    assert result["refused"] == [{"participant_id": "sub-001", "reason": SUB_001_REFUSED.split(" -- ", 1)[1]}]
    assert signal_read == ["sub-002_ses-001.cwa"]
    assert _participants_in_epochs(root) == {"sub-002"}
    assert not canonical.qc_path(root, "sub-001").exists()  # a refused participant holds no row and no record


def test_participants_refuses_only_the_participants_it_builds(tmp_path, signal_read, capsys):
    root = _recorded_root(tmp_path, OVERLAPPING)
    code, _ = _build(root, "--participants", "sub-002")
    out = capsys.readouterr().out
    assert code == 0 and "REFUSED" not in out
    assert _participants_in_epochs(root) == {"sub-002"}

    code, _ = _build(root, "--participants", "sub-001", "sub-002", "--overwrite")
    out = capsys.readouterr().out
    assert code == 0 and SUB_001_REFUSED in out
    assert _participants_in_epochs(root) == {"sub-002"}
    assert not any(name.startswith("sub-001") for name in signal_read)


def test_participants_naming_no_participant_folder_is_refused_before_anything_is_read(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    _stand_in(monkeypatch, crash=SUBJECTS)  # never reached
    code, _ = _build(root, "--participants", "sub-002", "sub-9", "sub-10")
    assert code == 1
    assert ("REFUSED: --participants names 2 participant(s) with no folder under "
            f"{root / 'sourcedata'}, so there is nothing to process for them:\n  - sub-10\n  - sub-9\n") in (
                capsys.readouterr().err)
    assert not (root / "wearables").exists()


def test_a_range_meta_json_contradicts_refuses_the_participant(tmp_path, capsys):
    root = _recorded_root(tmp_path, {"sub-001": [(T, 60)]}, sidecar={**synthetic.DEFAULT_SIDECAR, "accelRange": 2})
    code, _ = _build(root)
    assert code == 1  # its only participant left out
    out = capsys.readouterr().out
    assert "meta.json declares accelRange 2, and the file records a range of +/-8 g" in out


# --- the participants file ------------------------------------------------------------------------------------------


def test_no_participants_file_is_said_once_by_the_folder_check_and_one_supplied_is_checked(
        tmp_path, monkeypatch, capsys):
    (tmp_path / "none").mkdir()
    (tmp_path / "supplied").mkdir()
    root = _root(tmp_path / "none")
    _stand_in(monkeypatch)
    code, said = _build(root)
    out = capsys.readouterr().out
    assert code == 0
    assert "none supplied. Processing does not need one" in out
    assert not any("participants file" in message for message in said)

    root = _root(tmp_path / "supplied")
    (root / "participants.csv").write_text("participant_id\n" + "\n".join(SUBJECTS) + "\n", encoding="utf-8",
                                           newline="\n")
    assert _build(root)[0] == 0
    assert f"participants     -> {root / 'participants.csv'}" in capsys.readouterr().out


# --- --participants, and its old name --subjects ------------------------------------------------------------

CHOSEN = ["sub-001", "sub-002"]

#: The fingerprints 0.1.0a2's options gave (``--subjects`` its name for the participants), over versions of the
#: packages fixed here so that an upgrade moves nothing. They change with a default or a constant, never with a name.
SOFTWARE = {"riseup": "0.1.0", "scikit-digital-health": "0.17.15"}
FINGERPRINTS = {(): "sha256:ec05220a1a7ee80c",
                ("--epoch-length-s", "30", "--wear-method", "detach"): "sha256:c6e79634474fa8d5"}


def _args(*argv: str) -> argparse.Namespace:
    return axivity.get_args(["--data-root", "my-study", *argv])


def _settings(args: argparse.Namespace) -> build_settings.BuildSettings:
    settings = _entry.build_settings("axivity", args, constants={
        **calibration.BUILD_SETTINGS,
        **_entry.device_settings(axivity_compliance.PATHWAY, axivity_adapt.TEMPERATURE_KIND)})
    return dataclasses.replace(settings, software=SOFTWARE)


def test_the_old_name_is_merged_into_participants_with_a_warning():
    with pytest.warns(FutureWarning, match="--subjects is now called --participants"):
        args = _args("--subjects", *CHOSEN)
    assert args == _args("--participants", *CHOSEN)
    assert args.participants == CHOSEN and not hasattr(args, "subjects")


def test_both_names_together_are_refused_as_bad_arguments(capsys):
    with pytest.raises(SystemExit) as refused:
        _args("--participants", "sub-001", "--subjects", "sub-002")
    assert refused.value.code == 2
    assert "--subjects: is the old name of --participants" in capsys.readouterr().err


@pytest.mark.parametrize("options, fingerprint", FINGERPRINTS.items())
def test_the_name_never_enters_the_builds_fingerprint(options, fingerprint):
    with pytest.warns(FutureWarning):
        old = _settings(_args("--subjects", *CHOSEN, *options))
    for settings in (old, _settings(_args("--participants", *CHOSEN, *options)), _settings(_args(*options))):
        assert settings.fingerprint == fingerprint
        assert "subjects" not in settings.settings and "participants" in settings.unhashed


def test_the_old_name_is_not_an_option_the_help_or_the_page_shows():
    parser = axivity.build_parser()
    assert "--subjects" not in parser.format_help()
    dests = {setting.dest for setting in pp.settings_for("axivity", parser)}
    assert "participants" in dests and "subjects" not in dests
    assert _entry.options_argv("axivity", parser, {"participants": CHOSEN}) == ["--participants", *CHOSEN]


def test_build_takes_the_old_keyword_with_a_warning_and_refuses_both(monkeypatch):
    calls = []
    monkeypatch.setattr(_entry, "call", lambda *args: calls.append(args[-1]) or {"exit_code": 0})
    with pytest.warns(FutureWarning, match="subjects= is now called participants="):
        axivity.build("my-study", subjects=CHOSEN)
    with pytest.warns(FutureWarning):
        axivity.build("my-study", subjects=None)
    assert calls == [{"data_root": "my-study", "participants": CHOSEN}, {"data_root": "my-study"}]
    with pytest.raises(TypeError, match="subjects is the old name of participants"):
        axivity.build("my-study", subjects=CHOSEN, participants=CHOSEN)
    assert len(calls) == 2


def test_a_record_of_an_earlier_version_is_read_under_todays_name():
    """An Axivity record written before the option was renamed holds ``subjects``."""
    old, new = ({"runner": "axivity", "settings": {name: CHOSEN}} for name in ("subjects", "participants"))
    assert pp.settings_used(old) == pp.settings_used(new) == [("Only these participants", "sub-001, sub-002")]
    sizes = pd.DataFrame({"participant_id": ["sub-001", "sub-003"], "duration_h": [1.0, 1.0]})
    for record in (old, new):
        assert build_cost.chosen_sizes(sizes, record["settings"])["participant_id"].tolist() == ["sub-001"]
