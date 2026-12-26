"""A resumed build brings the batch size and the participants its build started with, through a command.

``tests/preprocessing/io/test_batch_run.py`` holds the batch loop to the rule with stand-ins. Here ``riseup.run.e4``
runs from Python on the package's own demo recordings (``riseup.demo.sessions``, movement only): a build at one
participant per batch in which one participant fails, then a resume at the default batch size, which would read
the one batch it plans as written already and finish without that participant. It is refused before anyone is
processed, naming the difference and the way out, and the same command with the first batch size finishes it. A
build in which every participant failed left nothing to mix with, so a retry with another setting starts afresh
rather than being refused for its settings.
"""

from __future__ import annotations

import shutil

import pytest

from riseup.preprocessing.io import canonical
from riseup.run import CommandError
from riseup.run import demo
from riseup.run import e4

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

#: The demo participant made to fail in the first build.
FAILS: str = "sub-demo-003"


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-sessions"
    assert demo.main(["--data-root", str(root), "--kind", "sessions", "--participants", "4"]) == 0
    return root


@pytest.fixture
def stopped(demo_root, tmp_path, monkeypatch):
    """The demo built at one participant per batch, with :data:`FAILS` failing: three batches written, one pending.

    Returns the folder and the participants each later build processed.
    """
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    real = e4.process_subject
    processed: list[str] = []

    def fails(data_root, participant, **settings):
        if participant == FAILS:
            raise RuntimeError("made to fail")
        return real(data_root, participant, **settings)

    monkeypatch.setattr(e4, "process_subject", fails)
    with pytest.raises(CommandError) as raised:
        e4.build(root, sensors=["accelerometer"], batch_size=1)
    assert raised.value.exit_code == 1 and raised.value.outcome["failed"][0]["participant_id"] == FAILS

    def counted(data_root, participant, **settings):
        processed.append(participant)
        return real(data_root, participant, **settings)

    monkeypatch.setattr(e4, "process_subject", counted)
    return root, processed


def test_a_resume_with_the_default_batch_size_is_refused_before_anyone_is_processed(stopped):
    root, processed = stopped
    with pytest.raises(CommandError) as raised:
        e4.build(root, sensors=["accelerometer"])
    said = str(raised.value)
    assert raised.value.exit_code == 1
    assert "--batch-size: started with 1, now 5" in said
    assert ("Resume with the --batch-size and the participants it was started with (the same --participants and "
            "--limit), or rebuild with --overwrite.") in said
    assert processed == []
    assert canonical.read_build_record(root)["complete"] is False
    # The same command with the batch size it started with finishes it, processing only the one who failed.
    assert e4.build(root, sensors=["accelerometer"], batch_size=1)["exit_code"] == 0
    assert processed == [FAILS]
    tables = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)
    assert tables["epochs"]["participant_id"].nunique() == 4


def test_a_resume_naming_other_participants_is_refused_naming_them(stopped):
    root, processed = stopped
    with pytest.raises(CommandError) as raised:
        e4.build(root, sensors=["accelerometer"], batch_size=1, participants=["sub-demo-001", "sub-demo-002"])
    assert raised.value.exit_code == 1
    assert "participants: 2 removed (sub-demo-003, sub-demo-004)" in str(raised.value)
    assert "- batch size:" not in str(raised.value)
    assert processed == []


def test_a_retry_with_another_setting_after_every_participant_failed_starts_afresh(demo_root, tmp_path, monkeypatch):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    real = e4.process_subject

    def fails(data_root, participant, **settings):
        raise RuntimeError("made to fail")

    monkeypatch.setattr(e4, "process_subject", fails)
    with pytest.raises(CommandError) as raised:
        e4.build(root, sensors=["accelerometer"])
    assert raised.value.exit_code == 1 and len(raised.value.outcome["failed"]) == 4
    first = canonical.read_build_record(root)
    assert first["complete"] is False
    monkeypatch.setattr(e4, "process_subject", real)
    assert e4.build(root, sensors=["accelerometer"], source="demo_E4")["exit_code"] == 0
    record = canonical.read_build_record(root)
    assert record["complete"] is True and record["build_id"] != first["build_id"]
    tables = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)
    assert set(tables["epochs"]["source"]) == {"demo_E4"} and tables["epochs"]["participant_id"].nunique() == 4


def test_a_rerun_after_every_participant_was_refused_starts_afresh_with_other_options(demo_root, tmp_path):
    """The case the detach refusal's own advice led into: ``--wear-method detach`` on a participant whose recording
    has no temperature refuses them, and that batch is written empty. The advice (the default wear method) and other
    participants then start a new build, since the folder holds nobody, rather than being refused for the settings
    or the participants the first run was given."""
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    session = root / "sourcedata" / "sub-demo-004" / "ses-01" / "wearable"
    (next(path for path in session.iterdir() if path.stem.upper() == "TEMP")).unlink()
    with pytest.raises(CommandError) as raised:
        e4.build(root, sensors=["accelerometer"], wear_method="detach", participants=["sub-demo-004"])
    assert raised.value.exit_code == 1 and raised.value.outcome["refused"][0]["participant_id"] == "sub-demo-004"
    assert "the next run starts a new build" in str(raised.value)
    first = canonical.read_build_record(root)
    assert e4.build(root, sensors=["accelerometer"], participants=["sub-demo-004"])["exit_code"] == 0
    record = canonical.read_build_record(root)
    assert record["complete"] is True and record["build_id"] != first["build_id"]
    assert record["settings"]["wear_method"] == "accel_threshold"
    tables = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)
    assert set(tables["epochs"]["participant_id"]) == {"sub-demo-004"}


def test_the_axivity_resume_refusal_names_its_own_option_for_participants(tmp_path, monkeypatch, capsys):
    """The Axivity command chooses participants with ``--participants`` and has no ``--limit``: its refused resume names
    the option it has."""
    from riseup.preprocessing.tables.epochs import NO_AGGREGATE
    from riseup.run import axivity
    from tests.preprocessing.datasets.axivity.test_run_axivity import SUBJECTS, _root, _stand_in

    root = _root(tmp_path)
    argv = ["--data-root", str(root), "--aggregate-to", NO_AGGREGATE]
    _stand_in(monkeypatch, crash={SUBJECTS[2]})
    assert axivity.main([*argv, "--batch-size", "1"]) == 1
    capsys.readouterr()
    assert axivity.main([*argv, "--batch-size", "1", "--participants", *SUBJECTS[:2]]) == 1
    err = capsys.readouterr().err
    assert "participants: 1 removed (sub-003)" in err
    assert ("Resume with the --batch-size and the participants it was started with (the same --participants), or "
            "rebuild with --overwrite.") in err
    assert "--limit" not in err
