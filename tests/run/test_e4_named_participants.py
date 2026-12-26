"""The E4 command refuses a participant named with nothing to process, and a ``--limit`` below 1, before it writes.

An unknown name used to fail as a participant, leaving the build pending; ``--limit 0`` wrote a build record and
ended with exit code 1, and ``--limit -1`` dropped the last participant without a word. Both are now refused as
``riseup.run.eplus`` refuses them: the limit when the options are read (exit code 2), a name once the session index
is read (exit code 1), each before anything is written. Runs on the package's own demo recordings
(``riseup.run.demo``, four participants).
"""

from __future__ import annotations

import importlib
import shutil

import pytest

from riseup.run import demo, e4

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-sessions"
    assert demo.main(["--data-root", str(root), "--kind", "sessions", "--participants", "4"]) == 0
    return root


@pytest.mark.parametrize("runner, extra", [("e4", []), ("eplus", ["--min-block-s", "60"])])
@pytest.mark.parametrize("limit", ["0", "-1"])
def test_a_limit_below_one_is_refused_when_the_options_are_read(runner, extra, limit, capsys):
    module = importlib.import_module(f"riseup.run.{runner}")
    with pytest.raises(SystemExit) as refused:
        module.get_args(["--data-root", "/tmp/nowhere", "--sensors", "accelerometer", "--limit", limit, *extra])
    assert refused.value.code == 2
    assert f"--limit: must be a whole number of participants, 1 or more, not {limit}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, change, why",
    [
        ("nobody", None, "not in the participants file"),
        ("sub-demo-002", "remove the folder", "no session folder of theirs is under sourcedata/"),
        ("sub-demo-002", "raise the gate", "every session of theirs is shorter than --min-session-hours (1000 h)"),
    ],
)
def test_a_participant_named_with_no_usable_session_is_refused_by_name_before_anything_is_written(
        demo_root, tmp_path, name, change, why, capsys):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    # sub-demo-001 has a usable session, and is not named in the refusal (no session is usable under the raised gate).
    named = [name] if change == "raise the gate" else ["sub-demo-001", name]
    argv = ["--data-root", str(root), "--sensors", "accelerometer", "--participants", *named]
    if change == "remove the folder":
        shutil.rmtree(root / "sourcedata" / "sub-demo-002")
    if change == "raise the gate":
        argv += ["--min-session-hours", "1000"]
    assert e4.run(e4.get_args(argv)) == 1
    err = capsys.readouterr().err
    assert ("REFUSED: --participants names 1 participant(s) with no usable session, so there is nothing to process "
            f"for them:\n  - {name}: {why}\n") in err
    assert "sub-demo-001" not in err
    assert not (root / "wearables").exists()
