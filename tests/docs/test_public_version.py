"""Every shipped sentence that names the release names the one ``pyproject.toml`` declares.

These places say which release they describe: the home page ("This is RISE UP <version>, …"), the
dashboard guide, which the site includes ("This guide to RISE UP <version>, …"), the README
("This is **<version>, …**"), the citation file (``version: <version>``) and the two double-click
launchers, each of which installs the release it names. A release that bumps the version in
``pyproject.toml`` must change them all with it, or a page would describe one release under the name
of another, and a launcher would install the one before. A sentence that goes missing fails too, so
it cannot be dropped silently.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

#: A version as ``pyproject.toml`` spells it (``1.0.0``, ``1.0.0rc1``), without the punctuation
#: that follows it in a sentence.
VERSION = r"(\d[\w.+!-]*\w)"


def _words(sentence: str) -> str:
    """``sentence`` as a pattern in which a line break may fall between any two words."""
    return r"\s+".join(re.escape(word) for word in sentence.split())


#: Where the repository RISE UP is developed in keeps the README it publishes: there, the README at the
#: root is another one. In the public repository it is the root's.
DEVELOPMENT_README = "release/public/README.md"
README = DEVELOPMENT_README if (REPO / DEVELOPMENT_README).is_file() else "README.md"

#: The line of a launcher that sets the release it installs, as the shell and the batch file write it.
LAUNCHER = r"(?m)^(?:set \")?RISEUP_VERSION=\"?" + VERSION

#: Each file that names the release: what names it, for the failure message, and the pattern that
#: finds the version in it.
PLACES: dict[str, tuple[str, str]] = {
    "docs/index.md": ("the home page's sentence 'This is RISE UP <version>'",
                      _words("This is RISE UP") + r"\s+" + VERSION),
    "GUIDE.md": ("the dashboard guide's opening 'This guide to RISE UP <version>'",
                 _words("This guide to RISE UP") + r"\s+" + VERSION),
    README: ("the README's status line 'This is **<version>, …**'",
             _words("This is") + r"\s+\*\*" + VERSION),
    "CITATION.cff": ("the citation's field 'version: <version>'",
                     r"(?m)^version:[ \t]*[\"']?" + VERSION),
    "launchers/RISE-UP.command": ("the Mac launcher's line 'RISEUP_VERSION=\"<version>\"'", LAUNCHER),
    "launchers/RISE-UP.bat": ("the Windows launcher's line 'set \"RISEUP_VERSION=<version>\"'", LAUNCHER),
}


def declared_version() -> str:
    """The version ``pyproject.toml`` declares."""
    with open(REPO / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def named_versions(text: str, pattern: str) -> list[str]:
    """Every version ``pattern`` finds in ``text``, in order."""
    return re.findall(pattern, text)


@pytest.mark.parametrize("path", sorted(PLACES))
def test_the_file_names_the_declared_version(path: str) -> None:
    what, pattern = PLACES[path]
    named = named_versions((REPO / path).read_text(encoding="utf-8"), pattern)
    version = declared_version()
    assert named, f"{path} no longer names the release: {what} is missing"
    assert set(named) == {version}, (
        f"{path}: {what} names {', '.join(sorted(set(named)))}, but pyproject.toml declares {version}"
    )
