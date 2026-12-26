"""A session without its skin conductance or pulse file is processed without that signal, and the build says so.

The E4 command builds a participant whatever sensor files their sessions lack, ``ACC.csv`` apart: a session without
``EDA.csv`` or ``BVP.csv`` is processed as one whose file holds no sample, its signal's columns empty for that session
only. Where the user learns of it, each tested here: the adapter's warning, naming the participant and the session;
the session's entry in the participant's quality record (``modalities.<sensor>.skipped``, with why) and the
participant's summary of it (which sessions, why, and whether that was every one); the build record's
``participants_without_sensors``, per sensor, the participants without it in every session and in some; and the
end-of-build summary, which prints that record. A missing file moves no other value: the tables are those of a build
of the same folder with every file, but for the missing signal's columns in its own sessions. A participant listed in
the record and then refused, by a resume that meets their batch again, leaves the list.

These run the E4 command in this process on a two-person copy of the sessions demo
(``tests/preprocessing/_demo_sessions.py``) in which the first person has two sessions; they sit outside
``tests/preprocessing/datasets/e4/`` so the fast loop runs them.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import warnings

import pandas as pd
import pytest

from riseup.preprocessing.io import batch_run
from riseup.preprocessing.io import canonical
from tests.preprocessing import _demo_sessions as demo

run_e4 = importlib.import_module("riseup.run.e4")

PID = "sub-demo-001"
OTHER = "sub-demo-002"
SECOND = "ses-02"

#: Each signal's epoch columns, empty where a session has no sample of it.
COLUMNS = {
    "eda": ["eda_scl_mean", "eda_valid_fraction", "eda_scr_count", "eda_scr_amplitude_sum"],
    "bvp": ["hr_avg", "bvp_quality_mean"],
}


def _run(root) -> tuple[int, list[str], str]:
    """The E4 command with every sensor on ``root``: its exit code, the warnings it gave and what it printed."""
    printed = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(printed):
        warnings.simplefilter("always")
        code = run_e4.run(run_e4.get_args(["--data-root", str(root), "--sensors", "accelerometer", "eda", "bvp"]))
    return code, [str(w.message) for w in caught], printed.getvalue()


@pytest.fixture(scope="module")
def two_sessions(tmp_path_factory):
    """A sessions demo in which ``PID`` has two sessions, and ``OTHER`` one."""
    root = demo.write_demo(tmp_path_factory.mktemp("two-sessions") / "riseup-demo-sessions", people=3)
    demo.second_session(root, into=PID, source="sub-demo-003", session_id=SECOND)
    return root


@pytest.fixture(scope="module")
def runs(two_sessions, tmp_path_factory):
    """The untouched folder built, and a copy in which ``PID``'s second session has no ``EDA.csv`` and ``OTHER``'s
    only session no ``BVP.csv``, built with every sensor: ``{name: (root, code, warnings, printed)}``."""
    whole = demo.copy_root(two_sessions, tmp_path_factory.mktemp("whole") / "root")
    lacking = demo.copy_root(two_sessions, tmp_path_factory.mktemp("lacking") / "root")
    demo.remove_stream(demo.stream_file(lacking, PID, "eda", session_id=SECOND))
    demo.remove_stream(demo.stream_file(lacking, OTHER, "bvp"))
    return {"whole": (whole, *_run(whole)), "lacking": (lacking, *_run(lacking))}


def _record(root, participant_id) -> dict:
    return json.loads(canonical.qc_path(root, participant_id).read_text(encoding="utf-8"))


def test_every_participant_is_built_whatever_skin_conductance_or_pulse_file_their_sessions_lack(runs):
    root, code, _, out = runs["lacking"]
    assert code == 0 and canonical.last_build(root).state == canonical.BUILD_FINISHED
    assert "REFUSED" not in out and "failed" not in out.lower()
    assert set(demo.epochs(root, PID)["session_id"]) == {"ses-01", SECOND}
    assert set(demo.epochs(root, OTHER)["session_id"]) == {"ses-01"}


def test_the_signals_columns_are_empty_for_the_sessions_without_its_file_only(runs):
    root = runs["lacking"][0]
    mine = demo.epochs(root, PID)
    first, second = mine[mine["session_id"] == "ses-01"], mine[mine["session_id"] == SECOND]
    assert second[COLUMNS["eda"]].isna().all().all()
    assert demo.finite_share(first["eda_scl_mean"]) > 0.5
    assert demo.finite_share(mine["hr_avg"]) > 0.5
    assert demo.epochs(root, OTHER)[COLUMNS["bvp"]].isna().all().all()
    assert demo.finite_share(demo.epochs(root, OTHER)["eda_scl_mean"]) > 0.5


def test_a_missing_file_moves_no_other_value(runs):
    """A missing file costs only its own signal, in its own sessions: every other value is the one a build of the
    same folder with every file gives. In the epochs, every column but the signal's, and the signal's in the
    participant's other sessions; the coverage; and the nights, whole for the participant who keeps the pulse
    (their pulse-rate variability included) and but for the pulse-rate variability for the one who lacks it. The
    demo's sessions are seven hours long, so neither build has a complete day in ``daily`` to compare."""
    whole, lacking = runs["whole"][0], runs["lacking"][0]
    for participant, signal, without in ((PID, "eda", SECOND), (OTHER, "bvp", "ses-01")):
        before, after = demo.epochs(whole, participant), demo.epochs(lacking, participant)
        assert len(before)
        kept = before.columns.difference(COLUMNS[signal])
        pd.testing.assert_frame_equal(before[kept], after[kept])
        others = (before["session_id"] != without).to_numpy()
        pd.testing.assert_frame_equal(before.loc[others, COLUMNS[signal]], after.loc[others, COLUMNS[signal]])
    tables = ["coverage", "intervals"]
    built = [canonical.read_canonical_tables(root, tables=tables, epoch_length_s=60, progress=False)
             for root in (whole, lacking)]
    assert len(built[0]["coverage"]) and len(built[0]["intervals"])
    pd.testing.assert_frame_equal(built[0]["coverage"], built[1]["coverage"])
    nights = [b["intervals"].set_index("participant_id") for b in built]
    pd.testing.assert_frame_equal(nights[0].loc[[PID]], nights[1].loc[[PID]])
    assert nights[0].loc[[PID], "prv_rmssd_mean"].notna().any()  # the pulse-rate variability is compared
    variability = [c for c in nights[0].columns if c.startswith("prv_")]
    pd.testing.assert_frame_equal(nights[0].loc[[OTHER]].drop(columns=variability),
                                  nights[1].loc[[OTHER]].drop(columns=variability))
    # Were the demo to give a complete day, it would be compared here.
    assert all(canonical.read_canonical_tables(root, tables=["daily"], progress=False)["daily"].empty
               for root in (whole, lacking))


def test_the_adapter_names_the_participant_and_the_session(runs):
    messages = runs["lacking"][2]
    assert (f"{PID}/{SECOND}: no EDA.csv, so the session is processed without skin conductance: its eda_* columns "
            "are empty.") in messages
    assert any(m.startswith(f"{PID}: 1 of 2 session(s) carry no 'eda' samples") for m in messages), messages
    assert (f"{OTHER}/ses-01: no BVP.csv, so the session is processed without its pulse wave: its hr_avg, "
            "bvp_quality_mean and prv_* are empty.") in messages


def test_the_quality_record_says_which_sessions_lacked_the_signal_and_why(runs):
    root = runs["lacking"][0]
    mine = _record(root, PID)
    by_session = {s["session_id"]: s["modalities"]["eda"] for s in mine["sessions"]}
    assert by_session[SECOND]["skipped"] == "no file in this session"
    assert by_session[SECOND]["skipped_reason"] == "no file"
    assert "skipped" not in by_session["ses-01"]
    assert mine["modalities"]["eda"]["n_sessions_skipped"] == 1
    assert mine["modalities"]["eda"]["sessions_skipped"] == {SECOND: "no file"}
    assert mine["modalities"]["eda"]["every_session_skipped"] is False
    assert mine["modalities"]["bvp"]["sessions_skipped"] == {}
    theirs = _record(root, OTHER)["modalities"]["bvp"]
    assert theirs["sessions_skipped"] == {"ses-01": "no file"} and theirs["every_session_skipped"] is True


def test_the_build_record_lists_them_per_sensor(runs):
    assert canonical.read_build_record(runs["lacking"][0])[canonical.PARTICIPANTS_WITHOUT_SENSORS] == {
        "bvp": {"every_session": [OTHER], "some_sessions": []},
        "eda": {"every_session": [], "some_sessions": [PID]},
    }
    assert canonical.read_build_record(runs["whole"][0])[canonical.PARTICIPANTS_WITHOUT_SENSORS] == {}


def test_the_end_of_build_summary_names_them(runs):
    out = runs["lacking"][3]
    assert "2 participant(s) built without a sensor in some or all of their sessions" in out
    assert f"  bvp in every session: 1 ({OTHER})" in out
    assert f"  eda in some sessions: 1 ({PID})" in out
    assert "built without a sensor" not in runs["whole"][3]
    assert batch_run.without_sensors_lines(runs["whole"][0]) == []


# --- a participant listed, then refused --------------------------------------------------------------------------------


class _Killed(BaseException):
    """A kill between the build record and the batch's shards (a ``BaseException``, as an interrupt is)."""


def test_a_participant_listed_without_a_sensor_then_refused_on_the_resume_leaves_the_list(tmp_path, monkeypatch):
    """The E4 command lists ``PID``, whose only session has no ``EDA.csv``, in the build record before writing their
    batch; a kill before the shards leaves the batch pending. The resume refuses ``PID``: the record then lists them
    among the refused and no longer among those built without a sensor, since they have no tables."""
    from riseup.preprocessing.provenance import ParticipantRefused

    root = demo.write_demo(tmp_path / "root", people=2)
    demo.remove_stream(demo.stream_file(root, PID, "eda"))
    argv = ["--data-root", str(root), "--sensors", "accelerometer", "eda", "--aggregate-to", "off",
            "--batch-size", "1"]
    real_shard, real_process = canonical.write_canonical_shard, run_e4.process_subject

    def killed(*args, **kwargs):
        raise _Killed

    monkeypatch.setattr(canonical, "write_canonical_shard", killed)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Killed):
        warnings.simplefilter("ignore")
        run_e4.run(run_e4.get_args(argv))
    assert canonical.recorded_without_sensors(root) == {"eda": {"every_session": [PID], "some_sessions": []}}

    def refusing(data_root, subject_id, **settings):
        if subject_id == PID:
            raise ParticipantRefused("refused on the resume")
        return real_process(data_root, subject_id, **settings)

    monkeypatch.setattr(canonical, "write_canonical_shard", real_shard)
    monkeypatch.setattr(run_e4, "process_subject", refusing)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        assert run_e4.run(run_e4.get_args(argv)) == 0
    record = canonical.read_build_record(root)
    assert record["complete"] is True
    assert record[canonical.PARTICIPANTS_WITHOUT_SENSORS] == {}
    assert record[canonical.PARTICIPANTS_REFUSED] == [{"participant_id": PID, "reason": "refused on the resume"}]


# --- the reason, from the adapter to the session's quality record ------------------------------------------------------


def test_the_e4_adapter_says_why_a_session_has_no_sample_of_a_sensor():
    from riseup.preprocessing.datasets.e4 import adapt

    sidecars = [{"SessionCode": "ses-01", "MissingStreams": ["EDA"], "EmptyStreams": ["BVP", "TEMP"]},
                {"SessionCode": "ses-02", "MissingStreams": ["TEMP"], "EmptyStreams": []}]
    assert adapt.no_sample_reasons(sidecars) == {"ses-01": {"eda": "no file", "bvp": "no samples"}}


def test_the_pipeline_writes_the_adapters_reason_and_no_samples_where_it_gives_none():
    from riseup.preprocessing import rawsignal
    from riseup.preprocessing import sensors_extraction

    metadata = {rawsignal.NO_SAMPLE_REASONS_KEY: {"D2": {"eda": rawsignal.NO_LONG_BLOCK, "bvp": "gone"}}}
    assert sensors_extraction._no_sample_reason(metadata, "D2", "eda") == "no block long enough"
    assert sensors_extraction._no_sample_reason(metadata, "D2", "bvp") == rawsignal.NO_SAMPLES  # not a reason
    assert sensors_extraction._no_sample_reason(metadata, "D1", "eda") == rawsignal.NO_SAMPLES
    assert sensors_extraction._no_sample_reason({}, None, "eda") == rawsignal.NO_SAMPLES
