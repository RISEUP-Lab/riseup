"""Skips for tests that need what the public package leaves out.

The public release ships ``riseup/`` without All of Us's code (its pathway package and its two
runners), and ``tests/`` without material that is not published (the docs, until they are, and
some scripts). A test that needs one of those skips with the reason where it is absent, so one
test file serves every tree, and where the material is present the test runs.

- :data:`needs_aou` (a mark) and :func:`require_aou` (inside a test, a fixture or a helper that
  builds a root): the All of Us pathway, read from ``datasets.pathway_available``. Its package,
  its runners and the test helpers that build a synthetic All of Us root through them leave
  together, so the package answers for all of them.
- :func:`needs_path` (a mark) and :func:`require_path`: a repository path a test reads, given as the
  test already names it (a path relative to the repository, or the test's own constant), with
  ``what`` saying in general words what it is: the reason names no private path.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from riseup.preprocessing import datasets

#: The repository (or the public tree) this ``tests/`` folder sits in.
REPO = pathlib.Path(__file__).resolve().parents[1]

#: Whether the All of Us pathway is installed here.
AOU: bool = datasets.pathway_available("aou")

#: Why a test needing it skips.
AOU_REASON = "needs the All of Us pathway, which the public package leaves out"

#: A test, or one parameter (``pytest.param("aou", marks=needs_aou)``), that needs the All of Us pathway.
needs_aou = pytest.mark.skipif(not AOU, reason=AOU_REASON)


def require_aou() -> None:
    """Skip the calling test, fixture or root builder where the All of Us pathway is not installed."""
    if not AOU:
        pytest.skip(AOU_REASON)


def _missing(paths: tuple[str | os.PathLike, ...]) -> list[pathlib.Path]:
    """The paths that do not exist (a relative one is the repository's; an absolute one stays itself)."""
    return [REPO / path for path in paths if not (REPO / path).exists()]


def _path_reason(what: str) -> str:
    return f"needs {what}, which the public tree leaves out"


def needs_path(*paths: str | os.PathLike, what: str) -> pytest.MarkDecorator:
    """A mark skipping a test where a repository path it reads is absent; ``what`` says what it is."""
    return pytest.mark.skipif(bool(_missing(paths)), reason=_path_reason(what))


def require_path(*paths: str | os.PathLike, what: str) -> None:
    """Skip the calling test or fixture where a repository path it reads is absent; ``what`` says what it is."""
    if _missing(paths):
        pytest.skip(_path_reason(what))
