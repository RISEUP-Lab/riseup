"""The canonical store's build record, and a feature store's link to it."""

from __future__ import annotations

import json
import pathlib

import pytest

from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from tests._requires import needs_aou

from .test_batch_run import _Process, _run, _stored_config, _sweep_kwargs
from .test_canonical import _store


def test_an_old_store_has_an_unknown_build(tmp_path):
    assert canonical.read_build_record(_store(tmp_path)) is None


def test_a_fresh_build_opens_and_a_resume_keeps_its_id(tmp_path):
    root = _store(tmp_path)
    first = canonical.start_build(root, command="x", overwrite=False)
    assert canonical.read_build_record(root)["complete"] is False
    assert canonical.start_build(root, command="x", overwrite=False) == first  # resume
    assert canonical.start_build(root, command="x", overwrite=True) != first  # rebuild


def test_a_finished_build_is_not_resumed(tmp_path):
    root = _store(tmp_path)
    first = canonical.start_build(root, command="x", overwrite=False)
    canonical.finish_build(root, first)
    record = canonical.read_build_record(root)
    assert record["complete"] is True and record["finished_utc"]
    assert canonical.start_build(root, command="x", overwrite=False) != first


def test_a_clean_run_finishes_its_build(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process())
    record = canonical.read_build_record(root)
    assert record["complete"] is True and len(record["build_id"]) == 32


def test_a_crashed_run_leaves_the_build_open_and_its_retry_resumes_it(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-003"}))
    open_record = canonical.read_build_record(root)
    assert open_record["complete"] is False
    _run(root, _Process())
    closed = canonical.read_build_record(root)
    assert closed["complete"] is True and closed["build_id"] == open_record["build_id"]
    # The retry is recorded, and kept by the batch writers and the build's end (no settings: the commit unknown).
    assert canonical.RESUMED not in open_record and [e["commit"] for e in closed[canonical.RESUMED]] == [None]


class _Rates(_Process):
    """A ``process`` whose participants' sessions ran at the rates given: ``{participant: [(fs, {sensor: fs})]}``.

    Skin conductance's and the pulse's rate is the nominal rate in the quality record's ``adapter_sessions``,
    as the E4 and EmbracePlus runners write it (their ``qc_extra``); each session's ``modalities.<sensor>.fs`` holds a
    rate measured from the samples' times, a little off, which the build record never reads."""

    def __init__(self, rates, **kwargs):
        super().__init__(**kwargs)
        self.rates = rates

    def __call__(self, participant):
        subject = super().__call__(participant)
        named = list(enumerate(self.rates.get(participant, [])))
        sessions = [{"session_id": f"ses-{i}", "fs": fs, "modalities": {m: {"fs": r - 0.001} for m, r in other.items()}}
                    for i, (fs, other) in named]
        declared = [{"SessionCode": f"ses-{i}", **{f"{m.capitalize()}SamplingFrequency": r for m, r in other.items()}}
                    for i, (_, other) in named]
        subject["provenance"] = {**subject["provenance"], "sessions": sessions, "adapter_sessions": declared}
        return subject


def _qc_extra(subject):
    return {"adapter_sessions": subject["provenance"]["adapter_sessions"]}


RATES = {"sub-001": [(100.0, {})], "sub-002": [(12.5, {}), (100.0, {})], "sub-003": [(32.0, {"eda": 4.0, "bvp": 64.0})]}


def test_a_finished_build_records_its_sessions_sampling_rates_per_sensor(tmp_path):
    root = _store(tmp_path)
    _run(root, _Rates(RATES), qc_extra=_qc_extra)
    assert canonical.read_build_record(root)["sampling_rates_hz"] == {
        "accelerometer": [12.5, 32.0, 100.0], "eda": [4.0], "bvp": [64.0]}


def test_a_resumed_build_records_the_rates_of_the_sessions_written_before_it_stopped(tmp_path):
    root = _store(tmp_path)
    _run(root, _Rates(RATES, crash={"sub-003"}))
    assert "sampling_rates_hz" not in canonical.read_build_record(root), "known only once the build finishes"
    _run(root, _Rates({"sub-003": [(32.0, {})]}))  # sub-001 and sub-002 are not computed again
    assert canonical.read_build_record(root)["sampling_rates_hz"] == {"accelerometer": [12.5, 32.0, 100.0]}


def test_a_build_that_gives_no_rates_writes_its_record_as_before(tmp_path):
    """``riseup.run.aou``, the demo and the closing of a build that wrote every table give none."""
    root = _store(tmp_path)
    build_id = canonical.start_build(root, command="x", overwrite=False)
    canonical.finish_build(root, build_id)
    assert set(canonical.read_build_record(root)) == {"build_id", "started_utc", "finished_utc", "complete", "command"}


def test_a_quality_record_names_its_sampling_rates_whatever_else_it_holds():
    from riseup.preprocessing.io import qc_summary

    assert qc_summary.sampling_rates([]) == {}
    assert qc_summary.sampling_rates([{"sessions": None}, {"dataset": "aou"}]) == {}
    # Skin conductance's rate is the nominal rate, matched to the session; the pulse's stream held no sample.
    declared = [{"DeploymentId": "d1", "EdaSamplingFrequency": 4, "BvpSamplingFrequency": 64}]
    session = {"session_id": "d1", "fs": None, "modalities": {"eda": {"fs": 3.999}, "bvp": {"skipped": "no sample"}}}
    record = {"adapter_sessions": declared, "sessions": [session, {"fs": True}]}
    assert qc_summary.sampling_rates([record]) == {"eda": [4.0]}
    assert qc_summary.device_sampling_rates([{**record, "sessions": [session, {"device_fs": "32"}]}]) == {"eda": [4.0]}
    # No nominal rate for the session: no rate, never the measured one.
    assert qc_summary.sampling_rates([{"sessions": [session]}]) == {}


@pytest.mark.parametrize("fs, processed", [(32.0, [32.0]), (None, [32.0]), (50.0, [50.0])])
def test_a_session_without_a_grid_was_processed_at_its_devices_rate(fs, processed):
    """``resample_hz`` ``"nominal"``, ``None`` (no grid: ``fs`` is ``None``) and a number: the rate processed at is
    the grid's where there is one, else the device's; the device's is recorded beside it whatever the grid."""
    from riseup.preprocessing.io import qc_summary

    records = [{"sessions": [{"fs": fs, "device_fs": 32.0, "modalities": {}}]}]
    assert qc_summary.sampling_rates(records) == {"accelerometer": processed}
    assert qc_summary.device_sampling_rates(records) == {"accelerometer": [32.0]}


def test_a_sweep_in_the_same_run_records_the_build_it_came_from(tmp_path):
    root = _store(tmp_path)
    kwargs = _sweep_kwargs()
    _run(root, _Process(), **kwargs)
    config = _stored_config(root, kwargs["feature_slug"])
    assert config["canonical_build_id"] == canonical.read_build_record(root)["build_id"]
    # Recorded, never compared: it is not one of the analysis's thresholds.
    assert "canonical_build_id" not in features_io.CONFIG_KEYS


def test_only_a_complete_build_has_an_id_to_record(tmp_path):
    """``canonical.complete_build_id``: what a feature set, statistics or a run records as the build it read."""
    root = _store(tmp_path)
    assert canonical.complete_build_id(root) is None  # no record: unknown
    build_id = canonical.start_build(root, command="x", overwrite=False)
    assert canonical.complete_build_id(root) is None  # unfinished: unknown
    canonical.finish_build(root, build_id)
    assert canonical.complete_build_id(root) == build_id


@pytest.mark.parametrize("recorded, current, other", [
    ("a" * 32, "a" * 32, False),  # the same build
    ("a" * 32, "b" * 32, True),  # another build: the one refusal
    (None, "b" * 32, False),  # recorded before build records existed: unknown, never out of date
    ("a" * 32, None, False),  # a store without a record: unknown
    ("", "b" * 32, False),
])
def test_another_build_is_known_on_both_sides_and_different(recorded, current, other):
    assert canonical.is_other_build(recorded, current) is other


def test_the_build_record_is_not_mistaken_for_a_table(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process())
    tables = canonical.read_canonical_tables(root, epoch_length_s=60, progress=False)
    assert set(tables) == set(canonical.CANONICAL_TABLES)
    assert json.loads((root / "wearables" / canonical.BUILD_RECORD).read_text(encoding="utf-8"))["complete"]


def _opened_again(root):
    canonical.start_build(root, command="a rebuild", overwrite=True)


def _finished(root):
    canonical.finish_build(root, canonical.read_build_record(root)["build_id"])


def _resumed(root):
    canonical.start_build(root, command="a resume", overwrite=False)


@pytest.mark.parametrize("write", [_opened_again, _finished, _resumed])
def test_a_build_record_write_that_dies_part_way_leaves_the_previous_record_whole(tmp_path, monkeypatch, write):
    """Renamed into place: a kill or a full disk while the record is written leaves the record before it, never a torn
    one (which reads as no record, so the next run would start a new build over the old shards)."""
    root = _store(tmp_path)
    canonical.start_build(root, command="a build", overwrite=True)
    path = canonical.build_record_path(root)
    before = path.read_bytes()

    def half_then_full_disk(self, data, *args, **kwargs):
        """The disk fills half-way through the write, wherever the bytes go."""
        with open(self, "wb") as handle:
            handle.write(data[: len(data) // 2] if isinstance(data, bytes) else data[: len(data) // 2].encode())
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "write_bytes", half_then_full_disk)
        patch.setattr(pathlib.Path, "write_text", half_then_full_disk)
        with pytest.raises(OSError, match="No space left"):
            write(root)
    assert path.read_bytes() == before
    assert canonical.read_build_record(root) == json.loads(before)
    assert [p.name for p in path.parent.iterdir() if p.name.startswith(".")] == []  # no temporary file left


#: The record's bytes once opened and once finished, at a fixed id and time: the keys in the order they are written.
OPENED_BYTES: bytes = (
    b'{\n'
    b'  "build_id": "0123456789abcdef0123456789abcdef",\n'
    b'  "started_utc": "2026-12-13T10:00:00+00:00",\n'
    b'  "finished_utc": null,\n'
    b'  "complete": false,\n'
    b'  "command": "a build"\n'
    b'}\n'
)
FINISHED_BYTES: bytes = (
    b'{\n'
    b'  "build_id": "0123456789abcdef0123456789abcdef",\n'
    b'  "started_utc": "2026-12-13T10:00:00+00:00",\n'
    b'  "finished_utc": "2026-12-13T10:00:00+00:00",\n'
    b'  "complete": true,\n'
    b'  "command": "a build",\n'
    b'  "sampling_rates_hz": {\n'
    b'    "accelerometer": [\n'
    b'      32.0\n'
    b'    ]\n'
    b'  }\n'
    b'}\n'
)


def test_the_build_record_is_written_as_indented_json_with_one_newline(tmp_path, monkeypatch):
    """The record's bytes, which a reader on any platform may compare: two-space JSON, LF, one final newline, and
    its keys in the order written."""
    import datetime as dt
    import types

    class _Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime(2026, 12, 13, 10, 0, 0, 123456, tzinfo=dt.timezone.utc)

    monkeypatch.setattr(canonical, "dt", types.SimpleNamespace(datetime=_Clock, timezone=dt.timezone))
    monkeypatch.setattr(canonical, "uuid", types.SimpleNamespace(
        uuid4=lambda: types.SimpleNamespace(hex="0123456789abcdef0123456789abcdef")))
    root = _store(tmp_path)
    build_id = canonical.start_build(root, command="a build", overwrite=True)
    path = canonical.build_record_path(root)
    assert path.read_bytes() == OPENED_BYTES
    canonical.finish_build(root, build_id, sampling_rates_hz={"accelerometer": [32.0]})
    assert path.read_bytes() == FINISHED_BYTES


def _written_after_it_started(tmp_path):
    """A store whose open build record began before each of its tables (60 s) was written."""
    from .test_canonical import _all_tables

    root = _store(tmp_path)
    canonical.write_canonical_tables(_all_tables(), root)
    canonical.start_build(root, command="x", overwrite=False)
    path = canonical.build_record_path(root)
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8"))
                               | {"started_utc": "2000-01-01T00:00:00+00:00"}), encoding="utf-8", newline="\n")
    return root


def test_why_a_build_stays_open_is_typed_by_what_is_left_to_do_and_reads_only(tmp_path):
    """``canonical.why_build_stays_open``: the checks ``close_written_build`` makes before it writes, read by the
    dashboard to say what the build's command would do; its words are what the command prints."""
    from riseup.preprocessing.io import run_marker

    root = _written_after_it_started(tmp_path)
    path = canonical.build_record_path(root)
    before = path.read_bytes()

    def why(**kwargs):
        return canonical.why_build_stays_open(root, canonical.last_build(root), [60], **kwargs)

    assert why() is None
    coverage = pathlib.Path(canonical.canonical_path(root, "coverage", epoch_length_s=60))
    kept = coverage.read_bytes()
    coverage.unlink()
    derive = why()
    assert (derive.kind, derive.found) == (canonical.OPEN_DERIVE, "The coverage table at 60 s is absent.")
    assert (derive.reason, derive.table, derive.epoch_length_s, derive.state) == (
        canonical.WHY_TABLE_UNFINISHED, "coverage", 60, canonical.STATE_ABSENT)
    assert derive.words == (f"The coverage table at 60 s is absent. Derive it with "
                            f"`{canonical.derive_coverage_command(root)}`, then run this command again.")
    coverage.write_bytes(kept)
    with run_marker.hold(root, command="another run"):
        retry = why()
    assert retry.kind == canonical.OPEN_RETRY and retry.todo == "" and retry.words == retry.found
    assert retry.reason == canonical.WHY_RUNNING
    assert why(settings=_settings()) is None  # a record with no fingerprint: unknown is never other settings
    stopped = canonical.last_build(root)
    other = canonical.LastBuild(canonical.BUILD_STOPPED, {**stopped.record, "fingerprint": "sha256:0"})
    rebuild = canonical.why_build_stays_open(root, other, [60], settings=_settings())
    assert (rebuild.kind, rebuild.reason) == (canonical.OPEN_REBUILD, canonical.WHY_OTHER_SETTINGS)
    assert rebuild.todo == "Run it again with those, or rebuild with --overwrite."
    assert rebuild.differences == canonical.why_resume_refused(other.record, _settings()).differences
    unnamed = canonical.LastBuild(canonical.BUILD_STOPPED, {**stopped.record, "build_id": None})
    undated = canonical.why_build_stays_open(root, unnamed, [60])
    assert (undated.kind, undated.reason) == (canonical.OPEN_REBUILD, canonical.WHY_UNDATED)
    assert canonical.why_build_stays_open(root, stopped, [60, 3600]).words == (
        "The epochs table at 3600 s is absent. Rebuild with --overwrite.")
    assert path.read_bytes() == before  # nothing written, whatever it found

    path.write_text(before.decode("utf-8").replace("2000-01-01T00:00:00+00:00", "2099-01-01T00:00:00+00:00"),
                    encoding="utf-8", newline="\n")
    earlier = why()
    assert (earlier.kind, earlier.words) == (canonical.OPEN_REBUILD, "The epochs table at 60 s was written before it "
                                             "started, by an earlier build. Rebuild with --overwrite.")
    assert (earlier.reason, earlier.table, earlier.epoch_length_s) == (canonical.WHY_TABLE_EARLIER, "epochs", 60)
    # close_written_build prints the same words, and leaves the record as it is.
    record = path.read_bytes()
    assert canonical.close_written_build(root, canonical.last_build(root), [60], command="x",
                                         settings=_settings()) == earlier.words
    assert path.read_bytes() == record
    canonical.finish_build(root, canonical.last_build(root).build_id)
    with pytest.raises(ValueError, match="no unfinished build"):
        why()


# --- what a build was made with ----------------------------------------------------------------

from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch  # noqa: E402

SOFTWARE = {"riseup": "0.1", "scikit-digital-health": "0.17.15", "neurokit2": "0.2.13",
            "numpy": "2", "python": "3.14"}


def _settings(**changes) -> BuildSettings:
    settings = {"epoch_length_s": 60, "calibration_min_hours": 24.0, "batch_size": 5, "workers": 1,
                "participants": None}
    software = {**SOFTWARE, **changes.pop("software", {})}
    settings.update(changes)
    return BuildSettings(runner="e4", settings=settings, unhashed=("batch_size", "participants", "workers"),
                         software=software, commit="abc123")


def test_a_build_records_its_settings_software_and_fingerprint(tmp_path):
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())
    record = canonical.read_build_record(tmp_path)
    assert record["settings"]["calibration_min_hours"] == 24.0
    assert record["software"]["scikit-digital-health"] == "0.17.15"
    assert record["commit"] == "abc123" and record["runner"] == "e4"
    assert record["fingerprint"] == _settings().fingerprint and record["fingerprint"].startswith("sha256:")
    canonical.finish_build(tmp_path, record["build_id"])
    assert canonical.read_build_record(tmp_path)["fingerprint"] == record["fingerprint"]  # kept on finishing


def test_who_was_processed_how_many_at_a_time_and_the_commit_leave_the_fingerprint_alone():
    base = _settings().fingerprint
    assert _settings(batch_size=50, participants=["sub-001"]).fingerprint == base
    assert _settings(workers=4).fingerprint == base
    assert dataclasses_replace_commit(_settings(), "def456").fingerprint == base
    assert _settings(calibration_min_hours=36.0).fingerprint != base
    assert _settings(software={"scikit-digital-health": "0.18.0"}).fingerprint != base
    assert _settings(software={"numpy": "3"}).fingerprint == base  # recorded, not fingerprinted


def test_a_pathway_package_enters_that_pathways_fingerprint_alone(monkeypatch):
    # Installing a package only one pathway uses, or not, moves no other pathway's fingerprint.
    import dataclasses

    from riseup.preprocessing import build_settings

    monkeypatch.setitem(build_settings.PATHWAY_PACKAGES, "axivity", ("a-reader",))
    without, with_it = {"software": {"a-reader": None}}, {"software": {"a-reader": "1.0"}}
    assert _settings(**without).fingerprint == _settings(**with_it).fingerprint  # the E4 pathway
    on_axivity = dataclasses.replace(_settings(**with_it), runner="axivity")
    assert dataclasses.replace(_settings(**without), runner="axivity").fingerprint != on_axivity.fingerprint


def test_neurokit2_enters_the_empatica_pathways_fingerprints_alone():
    """NeuroKit2 processes skin conductance and the pulse, which only the Empatica pathways have: its version enters
    their fingerprints, which stay what they were, and no other pathway's, so installing or removing it refuses no
    other pathway's resume. Every build still records its version."""
    import dataclasses

    from riseup.preprocessing import build_settings

    def on(runner: str, **changes) -> str:
        return dataclasses.replace(_settings(**changes), runner=runner).fingerprint

    # the fingerprints these settings had when NeuroKit2 entered every pathway's: the Empatica ones' do not move
    assert on("e4") == "sha256:dfd9e941a7fdf8f7" and on("eplus") == "sha256:8c07be2050235cc3"
    assert on("axivity") != "sha256:ccc56c6c37f6a8f4" and on("aou") != "sha256:8032a99f5abdbb0e"
    other_neurokit = {"software": {"neurokit2": "0.2.14"}}
    without_neurokit = {"software": {"neurokit2": None}}
    for runner in ("e4", "eplus"):
        assert on(runner, **other_neurokit) != on(runner)
    for runner in ("axivity", "aou"):
        assert on(runner, **other_neurokit) == on(runner) == on(runner, **without_neurokit)
    assert "neurokit2" in build_settings.RECORDED_PACKAGES and "neurokit2" not in build_settings.FINGERPRINTED_PACKAGES


def test_a_resume_whose_fingerprint_differs_with_no_setting_or_version_differing_is_refused_saying_so(tmp_path):
    """An unfinished build started by code that computed its fingerprint otherwise (an Axivity build started while
    NeuroKit2 was in every pathway's fingerprint, resumed on the same version after) differs in no setting, command
    or version: the refusal says the fingerprint's computation changed, and offers the rebuild alone."""
    import dataclasses

    build = canonical.start_build(tmp_path, command="test", overwrite=True,
                                  settings=dataclasses.replace(_settings(), runner="axivity"))
    record = canonical.read_build_record(tmp_path)
    record["fingerprint"] = "sha256:ccc56c6c37f6a8f4"  # what these settings gave on axivity before
    canonical._write_build_record(tmp_path, record, None)
    refused = canonical.why_resume_refused(record, dataclasses.replace(_settings(), runner="axivity"))
    assert refused is not None and refused.differences == ()
    assert refused.found.endswith("\n  - " + canonical.UNEXPLAINED_FINGERPRINT)
    assert refused.todo == "Rebuild with --overwrite."
    with pytest.raises(BuildSettingsMismatch, match="no option can make the two agree"):
        canonical.start_build(tmp_path, command="test", overwrite=False,
                              settings=dataclasses.replace(_settings(), runner="axivity"))
    assert canonical.read_build_record(tmp_path)["build_id"] == build


def test_a_build_left_open_whose_fingerprint_alone_differs_says_so_and_offers_the_rebuild(tmp_path):
    """``why_build_stays_open`` for a stopped build recorded with the same settings, command and versions but another
    fingerprint (the code computing it changed in between): nothing to run it again with, so the rebuild alone."""
    root = _written_after_it_started(tmp_path)
    stopped = canonical.last_build(root)
    other = canonical.LastBuild(canonical.BUILD_STOPPED, {**stopped.record, **_settings().record(),
                                                          "fingerprint": "sha256:0"})
    rebuild = canonical.why_build_stays_open(root, other, [60], settings=_settings())
    assert (rebuild.kind, rebuild.reason, rebuild.differences) == (canonical.OPEN_REBUILD,
                                                                   canonical.WHY_OTHER_SETTINGS, ())
    assert rebuild.found.startswith("No setting, command or package version differs, but the build's fingerprint")
    assert rebuild.todo == "Rebuild with --overwrite."


def test_no_build_records_or_fingerprints_actipy():
    # RISE UP reads Axivity files without actipy, so no build depends on it.
    from riseup.preprocessing import build_settings

    assert "actipy" not in build_settings.RECORDED_PACKAGES
    assert all("actipy" not in build_settings.fingerprinted_packages(r) for r in ("axivity", "e4", "eplus"))


def test_every_pathway_with_its_own_packages_is_a_runner():
    import importlib

    from riseup.preprocessing import build_settings

    for runner in build_settings.PATHWAY_PACKAGES:
        assert hasattr(importlib.import_module(f"riseup.run.{runner}"), "run"), runner


def dataclasses_replace_commit(settings: BuildSettings, commit: str) -> BuildSettings:
    import dataclasses

    return dataclasses.replace(settings, commit=commit)


def test_a_resume_with_other_settings_is_refused_naming_each_difference(tmp_path):
    build = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(batch_size=5)) == build
    # A build started on several cores may be finished on one: the count changes only the speed.
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(workers=8)) == build
    with pytest.raises(BuildSettingsMismatch, match="calibration_min_hours: started with 24, now 36") as refused:
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_settings(calibration_min_hours=36.0))
    assert "Resume with the settings it was started with, or rebuild with --overwrite" in str(refused.value)
    with pytest.raises(BuildSettingsMismatch, match="scikit-digital-health: started with 0.17.15, now 0.18.0"):
        canonical.start_build(tmp_path, command="test", overwrite=False,
                              settings=_settings(software={"scikit-digital-health": "0.18.0"}))
    # --overwrite starts a new build with the new settings.
    assert canonical.start_build(tmp_path, command="test", overwrite=True,
                                 settings=_settings(calibration_min_hours=36.0)) != build


@pytest.mark.parametrize(("started", "now", "warned"), [
    ("abc123", "def456", True), ("abc123", "abc123-dirty", True),  # another commit, or uncommitted changes since
    ("abc123", "abc123", False), (None, "def456", False), ("abc123", None, False),  # the same, or unknown
])
def test_a_resume_on_another_commit_goes_on_and_is_warned_of_naming_both(tmp_path, started, now, warned):
    """The fingerprint holds the versions, not the commit: a resume by the code of another commit is not refused,
    and keeps the build's id and fingerprint, but says so, naming both commits; unknown on either side says
    nothing."""
    import dataclasses
    import warnings

    build = canonical.start_build(tmp_path, command="test", overwrite=True,
                                  settings=dataclasses.replace(_settings(), commit=started))
    fingerprint = canonical.read_build_record(tmp_path)["fingerprint"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                     settings=dataclasses.replace(_settings(), commit=now)) == build
    said = [str(w.message) for w in caught if issubclass(w.category, canonical.ResumedOnAnotherCommit)]
    if warned:
        assert said == [f"the build in {tmp_path} was started by the code at commit {started} and is resumed by the "
                        f"code at commit {now}. A resume is checked against the build's settings and the versions of "
                        "RISE UP and the packages it wraps, not against the commit, so a change of method between the "
                        "two commits is not refused: if one changed what a table holds, rebuild the tables "
                        "(--overwrite)."]
    else:
        assert said == []
    record = canonical.read_build_record(tmp_path)
    assert record["fingerprint"] == fingerprint and record["commit"] == started  # the record is the build's own


def test_two_folders_resumed_on_another_commit_in_one_process_are_each_warned_of(tmp_path):
    """Python shows a warning of the same text from the same place once; the folder in the text tells two apart."""
    import dataclasses
    import warnings

    roots = [tmp_path / "a", tmp_path / "b"]
    for root in roots:
        canonical.start_build(root, command="test", overwrite=True,
                              settings=dataclasses.replace(_settings(), commit="abc123"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for root in roots:
            canonical.start_build(root, command="test", overwrite=False,
                                  settings=dataclasses.replace(_settings(), commit="def456"))
    said = [str(w.message) for w in caught if issubclass(w.category, canonical.ResumedOnAnotherCommit)]
    assert [m.split(" was started")[0] for m in said] == [f"the build in {root}" for root in roots]


def test_a_new_build_or_a_rebuild_on_another_commit_is_not_warned_of(tmp_path):
    import dataclasses
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", canonical.ResumedOnAnotherCommit)
        build = canonical.start_build(tmp_path, command="test", overwrite=True,
                                      settings=dataclasses.replace(_settings(), commit="abc123"))
        canonical.finish_build(tmp_path, build)
        canonical.start_build(tmp_path, command="test", overwrite=False,  # a finished build starts a new one
                              settings=dataclasses.replace(_settings(), commit="def456"))
        canonical.start_build(tmp_path, command="test", overwrite=True,
                              settings=dataclasses.replace(_settings(), commit="0ff1ce"))


def test_a_runner_prints_a_resume_on_another_commit_as_one_warning_line_and_goes_on(tmp_path, capsys):
    """As a runner's process prints it, outside pytest's capture of warnings (the printing itself is
    ``_entry.plain_warning``'s, tested with the runners)."""
    import dataclasses
    import sys
    import warnings

    from riseup.run import _entry

    canonical.start_build(tmp_path, command="test", overwrite=True,
                          settings=dataclasses.replace(_settings(), commit="abc123"))

    def run(args):
        canonical.start_build(tmp_path, command="test", overwrite=False,
                              settings=dataclasses.replace(_settings(), commit="def456"))
        return 0

    def shown(message, category, filename, lineno, file=None, line=None):
        sys.stderr.write(warnings.formatwarning(message, category, filename, lineno, line))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = shown
        assert _entry.run_main("e4", run, lambda argv: None, []) == 0
    err = capsys.readouterr().err
    assert " was started by the code at commit abc123 and is resumed by the code at commit def456." in err
    assert "Warning: the build in " in err
    record = canonical.read_build_record(tmp_path)
    assert record["commit"] == "abc123" and [entry["commit"] for entry in record[canonical.RESUMED]] == ["def456"]


# --- every resume, in the record (canonical.RESUMED) --------------------------------------------------------------


def _ticking_clock(monkeypatch):
    """``canonical``'s clock: a fixed instant at its first reading, and a minute later at each one after."""
    import datetime as dt
    import itertools
    import types

    minutes = itertools.count()

    class _Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime(2026, 12, 15, 10, 0, 0, 123456, tzinfo=dt.timezone.utc) + dt.timedelta(
                minutes=next(minutes))

    monkeypatch.setattr(canonical, "dt", types.SimpleNamespace(datetime=_Clock, timezone=dt.timezone,
                                                               timedelta=dt.timedelta))


def _on(commit):
    import dataclasses

    return dataclasses.replace(_settings(), commit=commit)


@pytest.mark.parametrize(("started", "now"), [
    ("abc123", "abc123"), ("abc123", "def456"), ("abc123", "abc123-dirty"),  # the same commit, or another
    ("abc123", None), (None, "def456"),  # unknown on either side
])
def test_a_resume_appends_one_entry_whatever_its_commit_and_leaves_the_build_its_own(tmp_path, monkeypatch, started,
                                                                                    now):
    """Every resume is recorded, on the same commit or another: the resuming code's commit (``None`` where unknown)
    and the time, in the record's format. The build's id, fingerprint and ``commit`` stay those it started with, and
    the warning is given as before, on another commit alone."""
    import warnings

    _ticking_clock(monkeypatch)
    build = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_on(started))
    opened = canonical.read_build_record(tmp_path)
    assert canonical.RESUMED not in opened
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on(now)) == build
    record = canonical.read_build_record(tmp_path)
    assert record[canonical.RESUMED] == [{"commit": now, "utc": "2026-12-15T10:01:00+00:00"}]
    assert opened["started_utc"] == "2026-12-15T10:00:00+00:00"  # the format the entry's time follows
    assert {key: value for key, value in record.items() if key != canonical.RESUMED} == opened
    warned = [w for w in caught if issubclass(w.category, canonical.ResumedOnAnotherCommit)]
    assert len(warned) == int(bool(started and now and started != now))


def test_two_resumes_are_two_entries_in_the_order_made_and_every_writer_keeps_them(tmp_path, monkeypatch):
    """A second resume adds to the list; the batch writers' keys and the build's end rewrite the record and keep it.
    A resume without settings records an unknown commit."""
    import warnings

    _ticking_clock(monkeypatch)
    build = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_on("abc123"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", canonical.ResumedOnAnotherCommit)
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("def456"))
    canonical.start_build(tmp_path, command="test", overwrite=False)
    resumes = [{"commit": "def456", "utc": "2026-12-15T10:01:00+00:00"},
               {"commit": None, "utc": "2026-12-15T10:02:00+00:00"}]
    assert canonical.read_build_record(tmp_path)[canonical.RESUMED] == resumes
    canonical.record_refusals(tmp_path, [("sub-001", "declined")], members=["sub-001"])
    canonical.record_without_sensors(tmp_path, [("sub-002", {"eda": canonical.IN_EVERY_SESSION})],
                                     members=["sub-002"])
    canonical.finish_build(tmp_path, build, sampling_rates_hz={"accelerometer": [32.0]})
    record = canonical.read_build_record(tmp_path)
    assert record["complete"] is True and record[canonical.PARTICIPANTS_REFUSED] and record["sampling_rates_hz"]
    assert record[canonical.RESUMED] == resumes
    assert (record["build_id"], record["commit"], record["fingerprint"]) == (build, "abc123", _settings().fingerprint)


def test_a_build_left_open_and_closed_by_a_rerun_keeps_its_resumes(tmp_path):
    """``close_written_build`` finishes the record through ``finish_build``, and the list stays."""
    root = _written_after_it_started(tmp_path)
    canonical.start_build(root, command="x", overwrite=False)
    assert canonical.close_written_build(root, canonical.last_build(root), [60], command="x",
                                         settings=_settings()) is None
    record = canonical.read_build_record(root)
    assert record["complete"] is True and [entry["commit"] for entry in record[canonical.RESUMED]] == [None]


@pytest.mark.parametrize("held", [None, {"commit": "abc123"}, "def456", 3])
def test_a_resume_whose_record_holds_no_list_of_resumes_is_refused_and_the_record_left_as_it_is(tmp_path, capsys,
                                                                                                held):
    """RISE UP writes ``resumed`` as a list; anything else under the key was written otherwise, and the resume is
    refused naming the file, never repaired. A runner refuses it as any resume: one line, exit 1."""
    from riseup.run import _entry

    build = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_on("abc123"))
    path = canonical.build_record_path(tmp_path)
    canonical._write_build_record(tmp_path, canonical.read_build_record(tmp_path) | {canonical.RESUMED: held}, None)
    before = path.read_bytes()
    with pytest.raises(canonical.ResumesUnreadable) as refused:
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
    assert str(refused.value).startswith(f"the build record {path} holds {json.dumps(held)} under \"resumed\", not "
                                         "the list of resumes RISE UP writes there")
    assert str(refused.value).endswith("Put the list back, or rebuild with --overwrite.")
    assert path.read_bytes() == before

    def run(args):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
        return 0

    assert _entry.run_main("e4", run, lambda argv: None, []) == 1
    assert f"REFUSED: the build record {path} holds" in capsys.readouterr().err
    assert path.read_bytes() == before
    # A rebuild starts a new record, without the key.
    assert canonical.start_build(tmp_path, command="test", overwrite=True, settings=_on("abc123")) != build
    assert canonical.RESUMED not in canonical.read_build_record(tmp_path)


def test_a_new_build_and_a_rebuild_start_with_no_resumes(tmp_path):
    """The list belongs to one build: a rebuild (``overwrite``), and the build after a finished one, start without
    it, and their records are what they were before resumes were recorded."""
    build = canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
    assert canonical.RESUMED not in canonical.read_build_record(tmp_path)
    canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
    assert len(canonical.read_build_record(tmp_path)[canonical.RESUMED]) == 1
    rebuilt = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_on("abc123"))
    assert rebuilt != build and canonical.RESUMED not in canonical.read_build_record(tmp_path)
    canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
    canonical.finish_build(tmp_path, rebuilt)
    assert len(canonical.read_build_record(tmp_path)[canonical.RESUMED]) == 1
    after = canonical.start_build(tmp_path, command="test", overwrite=False, settings=_on("abc123"))
    assert after != rebuilt and canonical.RESUMED not in canonical.read_build_record(tmp_path)


def test_a_resumes_refusal_can_be_asked_before_the_resume_and_is_the_one_it_raises(tmp_path):
    """``canonical.why_resume_refused`` reads only: what a page asks before it offers a resume, in the words
    ``start_build`` raises, with each difference for the page to say in its own."""
    from riseup.preprocessing import build_settings

    canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())
    record = canonical.read_build_record(tmp_path)
    before = canonical.build_record_path(tmp_path).read_bytes()
    assert canonical.why_resume_refused(record, _settings(workers=8)) is None
    assert canonical.why_resume_refused(record, None) is None
    assert canonical.why_resume_refused({**record, "fingerprint": None}, _settings(calibration_min_hours=36.0)) is None
    newer = _settings(software={"scikit-digital-health": "0.18.0"})
    refused = canonical.why_resume_refused(record, newer)
    assert (refused.kind, refused.reason) == (canonical.OPEN_REBUILD, canonical.WHY_OTHER_SETTINGS)
    assert refused.differences == ((build_settings.DIFFERENT_SOFTWARE, "scikit-digital-health", "0.17.15", "0.18.0"),)
    assert canonical.build_record_path(tmp_path).read_bytes() == before
    with pytest.raises(BuildSettingsMismatch) as raised:
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=newer)
    assert canonical.build_record_path(tmp_path).read_bytes() == before  # a refused resume records nothing
    assert str(raised.value) == f"{refused.found}\n{refused.todo}"
    assert str(raised.value).endswith("Resume with the settings it was started with, or rebuild with --overwrite.")


def test_a_resume_by_another_command_names_both_commands():
    """The difference is said as the commands are typed, never as the record's word for them."""
    import dataclasses

    started = _settings().record()
    assert dataclasses.replace(_settings(), runner="axivity").differences(started)[0] == (
        "the command: started with riseup.run.e4, now riseup.run.axivity")


@pytest.mark.parametrize("name", ["axivity", "e4", "eplus", pytest.param("aou", marks=needs_aou)])
def test_a_resume_refused_names_each_setting_as_the_user_types_it_or_in_plain_words(tmp_path, name):
    """A setting an option sets is named by the option, as typed; one no option sets is named in words. Every
    setting a building command records has a name, so no Python name reaches its user. The names are not recorded,
    and the record and the fingerprint are what they were without them."""
    import dataclasses
    import importlib

    from riseup.preprocessing.sensors.accelerometer import calibration
    from riseup.run import _entry

    runner = importlib.import_module(f"riseup.run.{name}")
    required = {"eplus": ["--min-block-s", "60"], "aou": ["--wear-rule", "hr_coverage"]}
    args = runner.get_args(["--data-root", str(tmp_path), *required.get(name, [])])
    extra = {"eplus": {"index_gap_hours": 6.0, "index_join_tolerance_days": 7.0, "index_built_at": "x"}}.get(name, {})
    constants = {} if name == "aou" else {**calibration.BUILD_SETTINGS, **_entry.device_settings("a device", None)}
    settings = _entry.build_settings(name, args, constants=constants, **extra)
    options = _entry.option_names(runner.build_parser())
    for key, said in settings.names.items():
        assert said == options.get(key, _entry.SETTING_WORDS.get(key)), key
    assert set(settings.names) == set(settings.settings)
    unnamed = dataclasses.replace(settings, names={})
    assert settings.record() == unnamed.record() and settings.fingerprint == unnamed.fingerprint
    assert "names" not in settings.record()

    other = dataclasses.replace(settings, settings={**settings.settings, "batch_size": 3,
                                                    **({"min_valid_fraction": 0.25} if name == "aou" else
                                                       {"min_valid_hours_per_day": 10, "calibration_min_fit_hours": 24})})
    lines = other.differences(settings.record())
    assert not any(line.startswith("--batch-size") for line in lines), "left out of the fingerprint, left out here"
    if name == "aou":
        assert lines == ["--min-valid-fraction: started with none, now 0.25"]  # not given: the default
    else:
        assert lines == ["the fewest hours of signal the calibration fits: started with 12, now 24",
                         "--min-valid-hours-per-day: started with 16, now 10"]


def test_a_recorded_value_is_said_in_plain_words():
    started = _settings(sensors=["accelerometer"], no_prv=False, source=None).record()
    lines = _settings(sensors=["accelerometer", "eda"], no_prv=True, source="X_E4").differences(started)
    assert lines == ["no_prv: started with off, now on", "sensors: started with accelerometer, now accelerometer eda",
                     "source: started with none, now X_E4"]


def test_a_build_that_recorded_no_settings_resumes_whatever_is_asked(tmp_path):
    build = canonical.start_build(tmp_path, command="test", overwrite=True)
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(calibration_min_hours=36.0)) == build


def test_a_runner_records_every_build_setting_and_nothing_else():
    from riseup.run import _entry, e4

    settings = _entry.build_settings("e4", e4.get_args(["--data-root", "/tmp/x", "--sensors", "accelerometer", "--batch-size", "7"]))
    assert {"calibration_min_hours", "sensors", "eda_range_us", "min_session_hours"} <= set(settings.settings)
    assert not set(settings.settings) & {"data_root", "overwrite", "dry_run", "with_features", "signal_column"}
    assert set(settings.unhashed) == {"batch_size", "participants", "workers"}


@pytest.mark.parametrize(("name", "device", "temp_avg_range_c"), [
    ("axivity", "Axivity", [10.0, 45.0]), ("e4", "Empatica E4", [25.0, 40.0]),
    ("eplus", "Empatica EmbracePlus", [25.0, 40.0])])
def test_every_raw_sensor_runner_records_its_device_and_the_methods_own_rules(tmp_path, name, device,
                                                                               temp_avg_range_c):
    """The calibration's band and gain bound, the device and the temperature settings decide stored values or say
    what made them, and no flag sets them: a build holds them all, so two stores made with and without them have
    two fingerprints and a resume across a change is refused."""
    import ast
    import importlib
    import inspect

    from riseup.preprocessing.sensors.accelerometer import calibration
    from riseup.run import _entry

    runner = importlib.import_module(f"riseup.run.{name}")
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(runner)))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "build_settings"]
    (call,) = calls
    given = {k.arg: k.value for k in call.keywords}["constants"]
    constants = eval(compile(ast.Expression(given), name, "eval"), vars(runner))  # what the runner gives, as it runs
    assert constants == {
        **calibration.BUILD_SETTINGS, "device": device, "temp_avg_range_c": temp_avg_range_c,
        "min_temperature_coverage": 0.5, "raw_signal_temperature_range_c": [10.0, 45.0]}
    adapt = importlib.import_module(f"riseup.preprocessing.datasets.{name}.adapt")
    assert f"{name}_adapt.TEMPERATURE_KIND" in ast.unparse(given)
    assert f'"temperature_kind": TEMPERATURE_KIND' in inspect.getsource(adapt), "the declaration the pipeline reads"

    required = {"eplus": ["--min-block-s", "60"]}
    args = runner.build_parser().parse_args(["--data-root", "/tmp/x", *required.get(name, [])])
    now = _entry.build_settings(name, args, constants=constants)
    before = _entry.build_settings(name, args, constants=calibration.BUILD_SETTINGS)
    assert not {"device", "temp_avg_range_c"} & set(_entry.build_settings(name, args).settings), \
        "a runner that passes nothing new records nothing new"
    assert now.settings["calibration_gravity_band_g"] == calibration.GRAVITY_BAND_G
    assert now.settings["calibration_max_gain_difference"] == calibration.MAX_GAIN_DIFFERENCE
    assert now.fingerprint != before.fingerprint
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=before)
    with pytest.raises(BuildSettingsMismatch, match=f"the device: started with none, now {device}") as refused:
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=now)
    # No option sets any of them, so resuming with the settings it was started with is not on offer.
    assert "Rebuild with --overwrite" in str(refused.value) and "esume with the settings" not in str(refused.value)
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=now)
    record = canonical.read_build_record(tmp_path)
    assert record["settings"]["device"] == device and record["settings"]["temp_avg_range_c"] == temp_avg_range_c


def test_a_runner_refuses_a_resume_with_other_settings_with_exit_code_one(tmp_path, capsys, monkeypatch):
    from riseup.run import _entry

    canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())

    def run(args):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_settings(epoch_length_s=30))
        return 0

    assert _entry.run_main("e4", run, lambda argv: None, []) == 1
    assert "REFUSED: this dataset folder's unfinished build was started with different settings" in capsys.readouterr().err


# --- did the last recorded build finish? (canonical.last_build) ------------------------------------------------------


def _marker(root, pid: int, host: str | None = None) -> None:
    import socket

    from riseup.preprocessing.io import run_marker

    run_marker.marker_path(root).write_text(json.dumps({
        "host": host or socket.gethostname(), "pid": pid, "command": "x"}), encoding="utf-8", newline="\n")


def test_last_build_is_unrecorded_finished_stopped_or_running(tmp_path):
    """One reading of the record beside the run marker, which the runner's check and the dashboard share."""
    import os

    root = _store(tmp_path)
    assert canonical.last_build(root).state == canonical.BUILD_UNRECORDED
    assert not canonical.last_build(root).unfinished  # unknown, never unfinished

    build = canonical.start_build(root, command="x", overwrite=False)
    stopped = canonical.last_build(root)
    assert stopped.state == canonical.BUILD_STOPPED and stopped.unfinished
    assert stopped.started_utc == canonical.read_build_record(root)["started_utc"]

    _marker(root, 999_999_9)  # a dead process's marker: the build still stopped
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    _marker(root, os.getpid())  # a live one: a run is writing the dataset now
    running = canonical.last_build(root)
    assert running.state == canonical.BUILD_RUNNING and running.marker["pid"] == os.getpid()
    _marker(root, 1, host="another-machine")  # cannot be checked from here: running, as the runners treat it
    assert canonical.last_build(root).state == canonical.BUILD_RUNNING

    canonical.finish_build(root, build)
    finished = canonical.last_build(root)
    assert finished.state == canonical.BUILD_FINISHED and not finished.unfinished
    assert canonical.complete_build_id(root) == finished.record["build_id"] == build
