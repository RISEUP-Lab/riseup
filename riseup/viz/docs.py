"""Where the app's pages send a reader for more: the documentation site.

One definition of a docs link, for every page that offers one (Home's getting
started, the Preprocess settings). The site is not published yet, so
:data:`DOCS_BASE_URL` is ``None`` and no link is offered at all: an installed
package has no ``docs/`` folder to open, and naming a page the reader cannot
reach helps no one, so every caller drops its "more" sentence while there is no
site. The environment variable named by :data:`DOCS_URL_VARIABLE`
(``RISEUP_DOCS_URL``) points every link at a site: a local ``properdocs serve``
for a demonstration, or the published site before this constant names it. Once
the site is published, :data:`DOCS_BASE_URL` holds its address and the variable
is only an override.

A link is something the reader clicks, not something the app fetches: nothing
here reaches the network.
"""

from __future__ import annotations

import os

#: The published documentation site's address; ``None`` until it is published.
DOCS_BASE_URL: str | None = None

#: The environment variable that points the app's docs links at a site,
#: overriding :data:`DOCS_BASE_URL`. Read on every call, so it applies from the
#: next page drawn.
DOCS_URL_VARIABLE: str = "RISEUP_DOCS_URL"


def docs_base_url() -> str | None:
    """The site docs links point at: the variable when set and not blank, else :data:`DOCS_BASE_URL`."""
    return os.environ.get(DOCS_URL_VARIABLE, "").strip() or DOCS_BASE_URL


def docs_url(page: str) -> str | None:
    """A docs page's address on the site, or ``None`` while there is no site.

    Parameters
    ----------
    page
        The page's path under ``docs/``, as the site's navigation names it, for
        example ``"preprocessing/user-guide/workflows/windowing.md"``, optionally
        followed by a section's anchor, ``"...methods/eda.md#3-epoching"``.

    Returns
    -------
    str or None
        ``<site>/<page without .md>/``, the site's directory URLs, an
        ``index.md`` giving its folder's address, and the anchor after it.
    """
    base = docs_base_url()
    if not base:
        return None
    page, anchor = split_anchor(page)
    path = page.removesuffix(".md")
    if path == "index" or path.endswith("/index"):
        path = path.removesuffix("index")
    path = path.strip("/")
    return base.rstrip("/") + "/" + (path + "/" if path else "") + (f"#{anchor}" if anchor else "")


def markdown_link(page: str, text: str) -> str | None:
    """``[text](address)`` once there is a site; ``None`` while there is none.

    ``None`` rather than the page's name in words: a page the reader cannot open is not
    named, so a caller leaves out the whole sentence that would have carried the link.
    """
    url = docs_url(page)
    return f"[{text}]({url})" if url else None


def split_anchor(page: str) -> tuple[str, str | None]:
    """``"methods/eda.md#3-epoching"`` as ``("methods/eda.md", "3-epoching")``; no anchor gives ``None``."""
    path, _, anchor = page.partition("#")
    return path, anchor or None


def docs_link(page: str | None) -> str | None:
    """A docs page as its address when there is a site; ``None`` while there is none.

    ``None`` gives ``None`` too: a setting with no docs page names none, and while
    there is no site no page has an address to give.
    """
    if page is None:
        return None
    return docs_url(page)


__all__ = [
    "DOCS_BASE_URL",
    "DOCS_URL_VARIABLE",
    "docs_base_url",
    "docs_link",
    "docs_url",
    "markdown_link",
    "split_anchor",
]
