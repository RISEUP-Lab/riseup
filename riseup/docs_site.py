"""The address of the documentation site, and of a page on it.

The one definition of where the documentation is: the dashboard links to it (``riseup.viz.docs``) and every
command's ``--help`` ends with its own page's address (``riseup.run._entry.help_description``). It stands
below both, and imports nothing of RISE UP's, because a command does not import ``riseup.viz``.

:data:`DOCS_BASE_URL` is the published site's address, and the environment variable named by
:data:`DOCS_URL_VARIABLE` (``RISEUP_DOCS_URL``) points every address at another copy of the site, such as a
local ``properdocs serve``: its value is the address that command prints, path included
(``http://127.0.0.1:8000/riseup/``). A blank value counts as not set. With no site (:data:`DOCS_BASE_URL` ``None`` and no variable) no address is given
at all: an installed package has no ``docs/`` folder to open.

Nothing here reaches the network.
"""

from __future__ import annotations

import os

#: The published documentation site's address (``properdocs.yml``'s ``site_url``); ``None`` offers no link.
DOCS_BASE_URL: str | None = "https://riseup-lab.github.io/riseup/"

#: The environment variable that points every documentation link at another copy of the site, overriding
#: :data:`DOCS_BASE_URL`. Read on every call, so it applies from the next page drawn.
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
        example ``"user-guide/features.md"``, optionally followed by a section's
        anchor, ``"user-guide/sensors/pulse.md#finding-the-beats"``.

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


def split_anchor(page: str) -> tuple[str, str | None]:
    """``"sensors/pulse.md#finding-the-beats"`` as ``("sensors/pulse.md", "finding-the-beats")``; no anchor
    gives ``None``."""
    path, _, anchor = page.partition("#")
    return path, anchor or None


__all__ = ["DOCS_BASE_URL", "DOCS_URL_VARIABLE", "docs_base_url", "docs_url", "split_anchor"]
