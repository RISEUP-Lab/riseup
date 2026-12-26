"""A session's temperature is that session's own: a session without one changes nothing in the others.

A session whose temperature file is missing or holds no samples (a header alone, or no bytes at all) is processed
without temperature: its ``temp_avg`` is empty and
its quality record's temperature entries are ``None``, read as "not available", while the participant's other
sessions keep theirs; the participant's entries are those of the sessions that have a temperature, beside a count of
the sessions without. Under ``wear_method="detach"``, which reads the temperature, such a session is set aside, named
with its cause in a warning and in the quality record, and a participant with no session left is refused. A run reads
only the files of the sensors it was asked for, so a session missing the file of a sensor left out is still
processed; the folder check says what will happen in each case. A participant none of whose sessions holds a sample
of skin conductance or of the pulse wave is built the same way, without that signal.

The end-to-end tests run on copies of the sessions demo in which one participant has two sessions, the second
without its temperature.
"""

from __future__ import annotations

import importlib
import json
import warnings

import pandas as pd
import pytest

from riseup.preprocessing import extract_canonical_tables, sensors_extraction
from riseup.preprocessing.datasets.e4 import adapt as e4_adapt
from riseup.preprocessing.datasets.e4 import compliance as e4_compliance
from riseup.preprocessing.datasets.e4 import fetch as e4_fetch
from riseup.preprocessing.datasets.eplus import fetch as eplus_fetch
from riseup.preprocessing.io import canonical
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.viz.views import qc_record
from tests.preprocessing import _demo_sessions as demo

run_e4 = importlib.import_module("riseup.run.e4")

PID = "sub-demo-001"
OTHER = "sub-demo-002"
SECOND = "ses-02"

#: The quality record's temperature entries, each ``None`` for a session without temperature.
TEMPERATURE_ENTRIES = (
    "temperature_range_c", "frac_temperature_out_of_range", "temp_avg_range_c", "skin_temperature_range_c",
    "n_epochs_temperature_checked", "n_epochs_nonwear", "n_epochs_nonwear_warm", "n_epochs_worn",
    "n_epochs_worn_cold",
)


@pytest.fixture(scope="module")
def two_sessions(tmp_path_factory):
    """A sessions demo in which ``PID`` has two sessions: their own, and the second person's as ``ses-02``."""
    root = demo.write_demo(tmp_path_factory.mktemp("two-sessions") / "riseup-demo-sessions", people=2)
    demo.second_session(root, into=PID, source=OTHER, session_id=SECOND)
    return root


def _without_temperature(two_sessions, tmp_path_factory, how: str):
    root = demo.copy_root(two_sessions, tmp_path_factory.mktemp(f"temperature-{how}") / "root")
    temp = demo.stream_file(root, PID, "temp", session_id=SECOND)
    _without_samples(temp, how)
    return root


def _without_samples(path, how: str) -> None:
    """The stream file at ``path`` removed (``missing``), kept with its header alone (``empty``) or emptied to no bytes
    (``zero-bytes``)."""
    {"missing": demo.remove_stream, "empty": demo.empty_stream, "zero-bytes": demo.zero_stream}[how](path)


def _run(root, *extra: str) -> tuple[int, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = run_e4.run(run_e4.get_args(["--data-root", str(root), "--sensors", "accelerometer", *extra]))
    return code, [str(w.message) for w in caught]


def _record(root) -> dict:
    return json.loads(canonical.qc_path(root, PID).read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=["missing", "empty", "zero-bytes"])
def built(request, two_sessions, tmp_path_factory):
    """The second session's temperature file missing, holding its two header rows only, or of no bytes at all; built
    with the default wear method."""
    root = _without_temperature(two_sessions, tmp_path_factory, request.param)
    code, messages = _run(root)
    assert code == 0
    return request.param, root, messages


# --- reading the files --------------------------------------------------------------------------------------------


def test_a_missing_temperature_skin_conductance_or_pulse_file_reads_as_none_and_the_accelerometers_fails(
        two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    folder = demo.stream_file(root, PID, "temp", session_id=SECOND).parent
    for stream in ("temp", "eda", "bvp", "acc"):
        demo.remove_stream(folder / f"{stream}.csv")
    for stream in ("TEMP", "EDA", "BVP"):
        assert e4_fetch.read_stream(folder, stream) is None, stream
    with pytest.raises(FileNotFoundError, match="ACC"):
        e4_fetch.read_stream(folder, "ACC")


@pytest.mark.parametrize("how, words", [("missing", "no TEMP.csv"), ("empty", "TEMP.csv holds no samples"),
                                        ("zero-bytes", "TEMP.csv holds no samples")])
def test_the_adapter_names_the_session_and_why_it_has_no_temperature(two_sessions, tmp_path, how, words):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    temp = demo.stream_file(root, PID, "temp", session_id=SECOND)
    _without_samples(temp, how)
    index = e4_fetch.read_session_index(root, layout_name=e4_fetch.LAYOUT_GENERIC)
    meta = index.loc[f"{PID}/{SECOND}"].to_dict()
    with pytest.warns(UserWarning, match=f"^{PID}/{SECOND}: {words}"):
        adapted = e4_adapt.adapt_session(e4_fetch.fetch_session(temp.parent, meta, streams=("ACC", "TEMP")))
    assert "temperature" not in adapted["signal"].columns
    assert adapted["sidecar"]["MissingStreams" if how == "missing" else "EmptyStreams"] == ["TEMP"]


def test_a_session_whose_temperature_holds_no_value_has_none():
    chunk = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=4, freq="s"), "x": 0.0, "y": 0.0, "z": 1.0,
                          "temperature": float("nan")})
    assert sensors_extraction._session_signal(chunk)["temperature"] is None
    chunk.loc[2, "temperature"] = 33.0
    assert sensors_extraction._session_signal(chunk)["temperature"] is not None


def test_a_run_reads_the_streams_of_its_sensors_only():
    streams = sensors_extraction._with_sensor_streams
    assert streams(None, dataset="e4", sensors=("accelerometer",)) == {"streams": ("ACC", "TEMP")}
    assert streams({"progress": False}, dataset="e4", sensors=("accelerometer", "bvp")) == {
        "progress": False, "streams": ("ACC", "TEMP", "BVP")}
    assert streams(None, dataset="e4", sensors=("accelerometer", "eda", "bvp"))["streams"] == e4_fetch.DEFAULT_STREAMS
    assert streams(None, dataset="eplus", sensors=("accelerometer", "eda"))["streams"] == (
        "accelerometer", "temperature", "eda")
    assert set(eplus_fetch.STREAMS_BY_SENSOR) == set(e4_fetch.STREAMS_BY_SENSOR) == {"accelerometer", "eda", "bvp"}
    # A caller's own streams win, and an adapter with one file for every channel is passed nothing new.
    assert streams({"streams": ("ACC",)}, dataset="e4", sensors=("accelerometer",)) == {"streams": ("ACC",)}
    assert streams(None, dataset="axivity", sensors=("accelerometer",)) is None


def test_a_session_missing_a_file_of_a_sensor_left_out_is_processed(two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    demo.remove_stream(demo.stream_file(root, PID, "eda", session_id=SECOND))
    code, _ = _run(root)
    assert code == 0
    assert set(demo.epochs(root, PID)["session_id"]) == {"ses-01", SECOND}


# --- the folder check -------------------------------------------------------------------------------------------


def test_the_folder_check_says_what_happens_to_each_missing_file(two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    demo.remove_stream(demo.stream_file(root, PID, "temp", session_id=SECOND))
    demo.remove_stream(demo.stream_file(root, PID, "bvp", session_id="ses-01"))
    checks = {check.name: check for check in e4_compliance.check_root(root).checks}
    temperature = checks["temperature"]
    assert temperature.status == "warn" and temperature.items == (f"{PID}/{SECOND}",)
    assert "processed without temperature" in temperature.detail and "--wear-method detach" in temperature.detail
    pulse = checks["optional streams"]
    assert pulse.status == "warn"
    assert pulse.items == (f"{PID}: no BVP.csv in some session folders (1 of 2: ses-01)",)
    assert "processed without that signal" in pulse.detail and "--sensors" in pulse.detail
    assert "the build record lists the participant" in pulse.detail and "fail" not in pulse.detail
    assert "stream files without samples" not in checks


def test_the_folder_check_tells_a_file_missing_in_every_session_from_one_missing_in_some(two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    for session_id in ("ses-01", SECOND):
        demo.remove_stream(demo.stream_file(root, PID, "eda", session_id=session_id))
    demo.remove_stream(demo.stream_file(root, PID, "bvp", session_id=SECOND))
    checks = {check.name: check for check in e4_compliance.check_root(root).checks}
    assert checks["optional streams"].items == (f"{PID}: no EDA.csv in every session folder (2 of 2)",
                                                f"{PID}: no BVP.csv in some session folders (1 of 2: {SECOND})")
    assert "temperature" not in checks  # every temperature file is there


def test_the_folder_check_groups_a_vendor_exports_folders_by_the_participants_file_and_skips_unlisted_ones(
        tmp_path):
    """An E4 export's folders are export codes: the participants file names each one's participant, and a folder
    it does not list, which is not processed, is not counted."""
    from tests.preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_root(tmp_path / "vendor", hours=0.05, sessions=[
        {"session_id": "1000001", "participant_id": "ZZZ_001"},
        {"session_id": "1000002", "participant_id": "ZZZ_001"},
        {"session_id": "1000003", "participant_id": "ZZZ_002"},
    ])
    e4fx.write_recording(root, "ZZZ_009", "1000009", hours=0.05)  # a folder no participants row names
    folders = e4_fetch.list_recordings(root)
    for code, stream in (("1000002", "EDA"), ("1000003", "EDA"), ("1000009", "EDA"),
                         ("1000001", "BVP"), ("1000002", "BVP")):
        e4_fetch.find_stream_file(folders[code], stream).unlink()
    checks = {check.name: check for check in e4_compliance.check_root(root).checks}
    assert checks["optional streams"].items == (
        "ZZZ_001: no EDA.csv in some session folders (1 of 2: 1000002)",
        "ZZZ_001: no BVP.csv in every session folder (2 of 2)",
        "ZZZ_002: no EDA.csv in every session folder (1 of 1)",
    )
    assert checks["not listed"].items == ("1000009",)


def test_the_folder_check_lists_the_stream_files_that_hold_no_samples(two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    demo.zero_stream(demo.stream_file(root, PID, "temp", session_id=SECOND))
    demo.empty_stream(demo.stream_file(root, PID, "eda", session_id="ses-01"))
    check = {check.name: check for check in e4_compliance.check_root(root).checks}["stream files without samples"]
    assert check.status == "warn"
    assert check.items == (f"{PID}/ses-01: eda.csv (a header and no samples)", f"{PID}/{SECOND}: temp.csv (empty)")
    for words in ("ACC.csv", "--min-session-hours", "without temperature", "--wear-method detach", "without that signal"):
        assert words in check.detail, words


#: Each other signal: the epoch columns it fills, and the words of the warning for a participant with no sample of it.
SIGNALS = {
    "eda": (("eda_scl_mean", "eda_valid_fraction", "eda_scr_count", "eda_scr_amplitude_sum"),
            "skin conductance", "eda_* columns are"),
    "bvp": (("hr_avg", "bvp_quality_mean"), "the pulse wave", "hr_avg, bvp_quality_mean and prv_* are"),
}


@pytest.mark.parametrize("sensor, how, wear_method", [
    ("eda", "zero-bytes", "accel_threshold"), ("bvp", "empty", "accel_threshold"), ("eda", "empty", "detach")])
def test_a_participant_none_of_whose_sessions_holds_a_signal_asked_for_is_built_without_it(
        tmp_path, capsys, sensor, how, wear_method):
    """An empty skin conductance or pulse file in a participant's only session: the participant is built from what
    they have, as the folder check says first. The signal's columns are empty on every row of theirs, one warning
    names them and the signal, and the session's quality record says the signal was skipped; every other column is
    what a run without that sensor gives, and the other participant keeps the signal. ``--wear-method detach``
    changes nothing here."""
    columns, words, said = SIGNALS[sensor]
    root = demo.write_demo(tmp_path / "root", people=2)
    _without_samples(demo.stream_file(root, PID, sensor), how)
    check = {check.name: check for check in e4_compliance.check_root(root).checks}["stream files without samples"]
    assert "one whose EDA.csv or BVP.csv holds none is processed without that signal" in check.detail
    alone = demo.copy_root(root, tmp_path / "accelerometer-only")

    code, messages = _run(root, sensor, "--wear-method", wear_method)
    assert code == 0
    assert canonical.last_build(root).state == canonical.BUILD_FINISHED
    assert "REFUSED" not in capsys.readouterr().out
    assert messages.count(f"{PID}: no session holds a sample of {words}, so the participant is built without it: "
                          f"its {said} empty.") == 1
    minutes = demo.epochs(root, PID)  # read through the table's gate
    assert len(minutes) and minutes[list(columns)].isna().all().all()
    assert demo.finite_share(demo.epochs(root, OTHER)[columns[0]]) > 0.5
    assert [s["modalities"][sensor]["skipped"] for s in _record(root)["sessions"]] == ["no samples in this session"]
    if sensor == "bvp":  # the nocturnal pulse-rate variability: empty, where the other participant has it
        nights = canonical.read_canonical_tables(root, tables=["intervals"], progress=False)["intervals"]
        prv = nights.set_index("participant_id").filter(like="prv_")
        assert prv.loc[[PID]].isna().all().all() and prv.loc[[OTHER], "prv_rmssd_mean"].notna().all()

    assert _run(alone, "--wear-method", wear_method)[0] == 0
    pd.testing.assert_frame_equal(minutes, demo.epochs(alone, PID))


@pytest.mark.parametrize("refused_for", ["detach without temperature", "every session too short"])
def test_a_participant_refused_for_their_sessions_is_not_first_told_they_are_built_without_the_signal(
        tmp_path, capsys, refused_for):
    """The warning that a participant is built without a signal comes only once their sessions are known not to
    refuse them: under ``--wear-method detach`` with no temperature, or with every session shorter than the wear
    window, the refusal alone is said."""
    root = demo.write_demo(tmp_path / "root", people=2)
    demo.empty_stream(demo.stream_file(root, PID, "eda"))
    if refused_for == "detach without temperature":
        demo.remove_stream(demo.stream_file(root, PID, "temp"))
        extra, reason = ["--wear-method", "detach"], "--wear-method detach needs a temperature"
    else:  # thirty minutes of movement, half the window the default wear method judges over
        acc = demo.stream_file(root, PID, "acc")
        lines = acc.read_text(encoding="ascii").splitlines()
        acc.write_text("\n".join(lines[:2 + 30 * 60 * int(float(lines[1].split(",")[0]))]) + "\n", encoding="ascii",
                       newline="\n")
        extra, reason = ["--min-session-hours", "0"], "every session is set aside, each shorter than the window"

    code, messages = _run(root, "eda", *extra)
    assert code == 0
    assert f"{PID}: REFUSED -- {reason}" in capsys.readouterr().out
    assert not any("no session holds a sample" in message for message in messages)


def test_a_signal_the_caller_asks_no_stream_of_still_refuses_the_participant(tmp_path):
    """A ``streams`` given to the adapter that leaves out skin conductance's own file is a setting's error, as on
    the base: the participant is refused, never told that no session holds a sample of a file never read."""
    root = demo.write_demo(tmp_path / "root", people=1)
    fetch_kwargs = {"min_session_hours": 0, "progress": False}
    with pytest.raises(ParticipantRefused, match=r"^the streams asked of the e4 adapter \(ACC, TEMP\) leave out eda's "
                                                 r"own \(EDA\): add them, or leave eda out of sensors"):
        sensors_extraction.extract_epochs(root, PID, participant_id=PID, source="demo", dataset="e4",
                                          sensors=("accelerometer", "eda"),
                                          fetch_kwargs={**fetch_kwargs, "streams": ("ACC", "TEMP")})


def test_a_signal_the_device_has_no_stream_for_still_refuses_the_participant(monkeypatch):
    """Skin conductance asked of an Axivity is a setting's error, not missing data: the participant is refused, before
    any session is processed, as before."""
    from riseup.preprocessing.datasets.axivity import adapt as axivity_adapt
    from riseup.preprocessing.datasets.axivity import synthetic as axivity_synthetic

    sessions = axivity_synthetic.make_subject(n_sessions=1, n_samples=1_000, sample_rate_hz=25.0)
    monkeypatch.setattr(sensors_extraction, "_read_subject", lambda *a, **k: axivity_adapt.adapt_subject(sessions))
    with pytest.raises(ParticipantRefused, match=r"^the axivity adapter reads no eda \(it gives accelerometer only\)"):
        sensors_extraction.extract_epochs("/nonexistent", "sub-001", participant_id="sub-001", source="synthetic",
                                          dataset="axivity", sensors=("accelerometer", "eda"))


# --- the default wear method: processed without temperature ---------------------------------------------------------


def test_the_session_without_temperature_has_no_temp_avg_and_the_other_keeps_its_own(built):
    how, root, messages = built
    minutes = demo.epochs(root, PID)
    by_session = {name: rows["temp_avg"] for name, rows in minutes.groupby("session_id")}
    assert by_session[SECOND].isna().all()
    assert demo.finite_share(by_session["ses-01"]) > 0.5
    assert any(message.startswith(f"{PID}/{SECOND}: ") and message.endswith("has no temperature.")
               for message in messages)
    assert not any("detach" in message for message in messages if "has no temperature" in message)


def test_the_quality_record_says_not_available_for_that_session_only(built):
    _, root, _ = built
    record = _record(root)
    sessions = {s["session_id"]: s["qc"] for s in record["sessions"]}
    assert sessions[SECOND]["has_temperature"] is False
    assert all(sessions[SECOND][entry] is None for entry in TEMPERATURE_ENTRIES)
    assert all(sessions["ses-01"][entry] is not None for entry in TEMPERATURE_ENTRIES)
    # The participant's entries are those of the session that has a temperature, beside the count of those without.
    participant = record["raw_signal_qc"]
    assert participant["has_temperature"] is True
    assert participant["n_sessions_without_temperature"] == 1
    for entry in TEMPERATURE_ENTRIES:
        assert participant[entry] == pytest.approx(sessions["ses-01"][entry]), entry
    assert participant["sessions_set_aside"] == []


# --- DETACH: set aside ------------------------------------------------------------------------------------------------


def test_detach_sets_the_session_without_temperature_aside_and_processes_the_other(two_sessions, tmp_path_factory):
    root = _without_temperature(two_sessions, tmp_path_factory, "missing")
    code, messages = _run(root, "--wear-method", "detach")
    assert code == 0
    assert set(demo.epochs(root, PID)["session_id"]) == {"ses-01"}
    assert any(f"{PID}/{SECOND}: set aside" in message for message in messages)
    # The adapter's line is true under either wear method: it says the session has no temperature, not that it is
    # processed without one.
    assert f"{PID}/{SECOND}: no TEMP.csv, so the session has no temperature." in messages
    assert not any("processed without temperature" in message for message in messages)
    record = _record(root)
    assert record["n_sessions"] == 1
    assert record["raw_signal_qc"]["sessions_set_aside"] == [
        {"session_id": SECOND, "reason": sensors_extraction.DETACH_NO_TEMPERATURE}]
    assert record["raw_signal_qc"]["n_sessions_without_temperature"] == 0
    # The dashboard's quality record shows them as a table of their own.
    section = next(s for s in qc_record.qc_report(record, None).sections if s.title == qc_record.SET_ASIDE_TITLE)
    assert section.table.to_dict("records") == [
        {"Session": SECOND, "Why": sensors_extraction.DETACH_NO_TEMPERATURE}]


def test_detach_refuses_a_participant_none_of_whose_sessions_has_a_temperature(two_sessions, tmp_path):
    root = demo.copy_root(two_sessions, tmp_path / "root")
    for session_id in ("ses-01", SECOND):
        demo.remove_stream(demo.stream_file(root, PID, "temp", session_id=session_id))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ParticipantRefused, match="--wear-method detach needs a temperature.*ses-01, ses-02"):
            extract_canonical_tables(
                root, PID, participant_id=PID, dataset="e4",
                min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16, aggregate_to=None,
                fetch_kwargs={"min_session_hours": 6, "progress": False}, wear_method="detach",
            )
