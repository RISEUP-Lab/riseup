"""What keeps a file, a fingerprint and an id the same on Windows as on macOS and Linux.

Python on Windows reads and writes text in the locale's code page and with CRLF unless told
otherwise, and pandas ends CSV lines with ``os.linesep``. Several content fingerprints hash
text, so either default would give the same data a different id there, and a file written on
one OS would be refused on another.

1. every text read or write under ``riseup/`` and ``tests/`` names its encoding, and every text
   write names LF line endings;
2. every ``DataFrame.to_csv`` under ``riseup/`` and ``tests/`` names ``lineterminator="\\n"``;
3. with ``os.linesep`` set to Windows' ``"\\r\\n"``, the content fingerprints do not move;
4. no module under ``riseup/`` imports a Unix-only module at load, and in a subprocess with
   ``resource`` hidden the dashboard's tabs and the runners still import;
5. a test that needs a symbolic link skips on a Windows machine that may not make one.

The sweeps read call sites, so they cannot follow a mode or an encoding held in a variable; a
``.open`` with no literal mode is not judged, since a pyarrow or fsspec filesystem's
``open`` defaults to bytes.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import sys

import pandas as pd

import riseup
from riseup.preprocessing import labeling
from riseup.preprocessing import schema
from riseup.preprocessing.tables import participants
from riseup.preprocessing.tables import sessions

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent

#: Modules the Python standard library provides on Unix only.
UNIX_ONLY = frozenset({"resource", "fcntl", "pwd", "grp", "termios", "tty", "pty", "posix", "crypt"})

_MODE = re.compile(r"^[rwaxbt+]+$")
_SUBPROCESS_CALLS = frozenset({"run", "Popen", "check_output", "check_call", "call"})


TESTS_ROOT = pathlib.Path(__file__).parent


def _modules(root: pathlib.Path = RISEUP_ROOT) -> list[tuple[pathlib.Path, ast.Module]]:
    return [(path, ast.parse(path.read_text(encoding="utf-8"))) for path in sorted(root.rglob("*.py"))]


def _keywords(call: ast.Call) -> set[str]:
    return {k.arg for k in call.keywords if k.arg}


def _literal_mode(call: ast.Call, position: int) -> str | None:
    for k in call.keywords:
        if k.arg == "mode" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str):
            return k.value.value
    if len(call.args) > position:
        arg = call.args[position]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _MODE.match(arg.value):
            return arg.value
    return None


def _text_io_problem(call: ast.Call) -> str | None:
    """What a call is missing to read or write text the same way on every OS, if anything."""
    func, keywords = call.func, _keywords(call)
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    on_os = isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "os"
    mode = None
    # pathlib's read_text takes nothing positionally but the encoding, and its write_text only the
    # text; more positional arguments is `io.paths`' helper, which names both itself.
    if name == "read_text":
        return None if "encoding" in keywords or call.args else "read_text() without encoding="
    if name == "write_text" and len(call.args) <= 1:
        missing = [k for k in ("encoding", "newline") if k not in keywords]
        return f"write_text() without {'= and '.join(missing)}=" if missing else None
    if isinstance(func, ast.Name) and name == "open":
        mode = _literal_mode(call, 1) or "r"
    elif on_os and name == "fdopen":
        mode = _literal_mode(call, 1) or "r"
    elif isinstance(func, ast.Attribute) and name == "open" and not on_os:
        mode = _literal_mode(call, 0) or _literal_mode(call, 1)
    elif name in _SUBPROCESS_CALLS and ({"text", "universal_newlines"} & keywords) and "encoding" not in keywords:
        return f"{name}(text=True) without encoding="
    if mode is None or "b" in mode:
        return None
    missing = ["encoding"] if "encoding" not in keywords else []
    if set(mode) & set("wax+") and "newline" not in keywords:
        missing.append("newline")
    return f"{name}({mode!r}) without {'= and '.join(missing)}=" if missing else None


def test_every_text_read_and_write_names_its_encoding_and_line_ending() -> None:
    found = [
        f"{path.relative_to(RISEUP_ROOT.parent)}:{node.lineno}: {problem}"
        for path, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (problem := _text_io_problem(node))
    ]
    assert not found, "text I/O that would differ on Windows:\n" + "\n".join(found)


def test_the_tests_name_their_encoding_and_line_ending_too() -> None:
    """A test that reads text in the code page fails on Windows alone, and CI runs on Linux; so the
    same rule holds the tests (their children write UTF-8: ``tests/conftest.py``)."""
    found = [
        f"{path.relative_to(TESTS_ROOT.parent)}:{node.lineno}: {problem}"
        for path, tree in _modules(TESTS_ROOT)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (problem := _text_io_problem(node))
    ]
    assert not found, "text I/O in the tests that would differ on Windows:\n" + "\n".join(found)


def test_every_to_csv_names_its_line_ending() -> None:
    """In the tests too: a test hashing or comparing the CSV it wrote fails on Windows alone."""
    found = [
        f"{path.relative_to(RISEUP_ROOT.parent)}:{node.lineno}"
        for path, tree in _modules() + _modules(TESTS_ROOT)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to_csv"
        and "lineterminator" not in _keywords(node)
    ]
    assert not found, 'to_csv without lineterminator="\\n" (os.linesep is "\\r\\n" on Windows):\n' + "\n".join(found)


def test_the_content_fingerprints_do_not_depend_on_the_line_ending(monkeypatch) -> None:
    """pandas reads ``os.linesep`` when it is called, so setting it here is Windows to it."""
    people = pd.DataFrame({
        "participant_id": ["sub-01", "sub-02"],
        "label_start": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "label_end": pd.to_datetime(["2024-01-10", "2024-02-10"]),
        "label_state": ["hot", "cold"],
    })
    table = pd.DataFrame({column: ["a", "b"] for column in schema.SESSIONS_COLUMNS})

    def fingerprints() -> tuple[str, ...]:
        return (labeling.label_source_version(people),
                participants.columns_fingerprint(people, ["label_state"], {"k": 1}),
                sessions.fingerprint(table))

    here = fingerprints()
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert fingerprints() == here


def test_no_module_imports_a_unix_only_module_at_load() -> None:
    found = []
    for path, tree in _modules():
        for node in tree.body:  # module level only: an import inside a function can be guarded
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            found += [f"{path.relative_to(RISEUP_ROOT.parent)}:{node.lineno}: {n}"
                      for n in names if n.split(".")[0] in UNIX_ONLY]
    assert not found, "module-level imports Windows does not have:\n" + "\n".join(found)


def test_the_dashboard_and_the_runners_import_without_resource() -> None:
    """The dashboard imports every tab at startup, so one tab that cannot load stops the app."""
    modules = sorted(
        [f"riseup.dashboard.tabs.{p.stem}" for p in (RISEUP_ROOT / "dashboard" / "tabs").glob("*.py")]
        + [f"riseup.run.{p.stem}" for p in (RISEUP_ROOT / "run").glob("*.py") if p.stem != "__init__"]
    )
    script = (
        "import importlib, sys\n"
        "sys.modules['resource'] = None\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        "from riseup.models.io import runs\n"
        "peak = runs.peak_rss_bytes()\n"
        "assert peak > 0 if sys.platform == 'win32' else peak is None, peak  # Windows: the peak working set\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                          timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]


def test_a_symbolic_link_windows_may_not_make_skips_the_test_and_fails_it_elsewhere(tmp_path, monkeypatch) -> None:
    """Windows lets only an administrator, or a user with developer mode on, make a symbolic link. A test that needs
    one makes it through ``tests._requires.symlink_or_skip``, which skips there on the refusal and raises it
    anywhere else, where it is a real failure."""
    import pytest

    from tests import _requires

    def refuse(self, target, target_is_directory=False):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(pathlib.Path, "symlink_to", refuse)
    monkeypatch.setattr(_requires.sys, "platform", "win32")
    with pytest.raises(pytest.skip.Exception, match="symbolic link"):
        _requires.symlink_or_skip(tmp_path / "link", tmp_path / "nowhere")
    monkeypatch.setattr(_requires.sys, "platform", "linux")
    with pytest.raises(OSError, match="privilege"):
        _requires.symlink_or_skip(tmp_path / "link", tmp_path / "nowhere")
