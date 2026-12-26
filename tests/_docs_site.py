"""The documentation site's pages and headings, for the tests that hold the app's links to them.

The app links to a page of the site by its path under ``docs/``, with a heading's anchor after ``#``
(``riseup.viz.docs``). :func:`check_link` fails a link whose page the site does not serve, or whose
heading is not on that page, so a page renamed or a heading reworded cannot leave the app sending its
reader nowhere.
"""

from __future__ import annotations

import pathlib
import re

from riseup.viz import docs

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"

#: What the site serves of ``docs/`` (``properdocs.yml``'s ``exclude_docs``): two pages and two folders.
SERVED = ("index.md", "getting-started.md", "user-guide/", "reference/")


def _slug(heading: str) -> str:
    """A heading's anchor as the site's build makes it (Python-Markdown's toc slugify)."""
    text = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def anchors(page: str) -> set[str]:
    """Every heading's anchor on ``page``: a second heading with the same words is ``<anchor>_1``."""
    found: set[str] = set()
    fenced = False
    for line in (DOCS / page).read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        heading = None if fenced else re.match(r"#{1,6} +(.+)", line)
        if heading is None:
            continue
        slug = _slug(heading.group(1))
        n = 0
        while (name := f"{slug}_{n}" if n else slug) in found:
            n += 1
        found.add(name)
    return found


def check_link(link: str) -> None:
    """Fail unless ``link`` (``page.md`` or ``page.md#anchor``) is a page the site serves and a heading on it."""
    page, anchor = docs.split_anchor(link)
    assert page in SERVED or page.startswith(tuple(s for s in SERVED if s.endswith("/"))), (
        f"{link}: the documentation site does not serve this page")
    assert (DOCS / page).is_file(), f"{link}: there is no such page"
    assert anchor is None or anchor in anchors(page), f"{link}: {page} has no such heading"
