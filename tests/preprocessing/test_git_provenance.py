"""Git provenance: a commit is recorded only from RISE UP's own repository.

``build_settings.git_provenance`` is the one definition every build record, run
and manifest reads. An installed copy of RISE UP usually sits inside someone
else's git project (uv's default ``.venv/`` lives in the project), and git
answers for whichever repository encloses a directory, so these tests build
toy repositories in ``tmp_path`` and load a copy of the module from inside them.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from riseup.preprocessing import build_settings
from riseup.preprocessing.datasets.eplus.materialize import _manifest as eplus_manifest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

#: Git run with no global or system configuration, so a developer's hooks, signing or identity play no part.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=repo, env=GIT_ENV, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def _repository(path: Path, *, name: str, files: dict[str, str]) -> Path:
    """A git repository at ``path`` whose ``pyproject.toml`` names ``name``, with ``files`` committed."""
    path.mkdir(parents=True)
    _git(path, "init", "-q", ".")
    files = {"pyproject.toml": f'[project]\nname = "{name}"\nversion = "1.0"\n', **files}
    for relative, text in files.items():
        (path / relative).parent.mkdir(parents=True, exist_ok=True)
        (path / relative).write_text(text, encoding="utf-8", newline="\n")
    _git(path, "add", "--", *files)
    _git(path, "-c", "user.name=riseup-test", "-c", "user.email=", "commit", "-q", "-m", "toy")
    return path


def _copy_of_the_module(directory: Path, monkeypatch: pytest.MonkeyPatch):
    """``build_settings`` copied into ``directory`` (as an installed package would hold it) and loaded from there."""
    target = directory / "riseup" / "preprocessing" / "build_settings.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(build_settings.__file__, target)
    name = f"_build_settings_copy_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)  # its dataclasses look their module up while it loads
    spec.loader.exec_module(module)
    return module, target


def test_a_copy_installed_in_someone_else_s_project_records_no_commit(tmp_path, monkeypatch):
    """A copy in ``.venv/`` inside the user's own project, which git ignores, records no commit: git would
    answer with the user's commit, which is not RISE UP's code."""
    project = _repository(tmp_path / "their-project", name="their-analysis", files={".gitignore": ".venv/\n"})
    module, _ = _copy_of_the_module(project / ".venv" / "lib" / "python3.14" / "site-packages", monkeypatch)

    assert _git(project, "rev-parse", "HEAD")  # git itself would answer from there
    assert module.git_provenance() == (None, None)
    assert module.code_version() is None


def test_a_project_named_riseup_that_does_not_track_the_module_records_no_commit(tmp_path, monkeypatch):
    """The name alone is not enough: a project called ``riseup`` with RISE UP installed in its ``.venv/``."""
    project = _repository(tmp_path / "riseup", name="riseup", files={".gitignore": ".venv/\n"})
    module, _ = _copy_of_the_module(project / ".venv" / "lib" / "python3.14" / "site-packages", monkeypatch)

    assert module.git_provenance() == (None, None)


def test_a_copy_outside_any_repository_records_no_commit(tmp_path, monkeypatch):
    module, _ = _copy_of_the_module(tmp_path / "site-packages", monkeypatch)
    assert module.git_provenance() == (None, None)


def test_rise_up_s_own_repository_records_its_commit_and_whether_it_is_dirty(tmp_path, monkeypatch):
    source = Path(build_settings.__file__).read_text(encoding="utf-8")
    repository = _repository(tmp_path / "checkout", name="riseup",
                             files={"riseup/preprocessing/build_settings.py": source})
    module, target = _copy_of_the_module(repository, monkeypatch)  # the tracked file, overwritten with the same bytes
    head = _git(repository, "rev-parse", "HEAD")

    assert module.git_provenance() == (head, False)
    assert module.code_version() == head

    (repository / "untracked.txt").write_text("not code that ran\n", encoding="utf-8", newline="\n")
    assert module.git_provenance() == (head, False)

    target.write_text(source + "\n# an uncommitted change\n", encoding="utf-8", newline="\n")
    assert module.git_provenance() == (head, True)
    assert module.code_version() == f"{head}-dirty"


def test_the_manifests_read_the_one_definition():
    """The EmbracePlus index's manifest records what ``build_settings.git_provenance`` says, nothing of its own."""
    assert eplus_manifest._git_provenance is build_settings.git_provenance
