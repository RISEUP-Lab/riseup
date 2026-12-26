"""Where the app's pages send a reader for more: the documentation site.

One definition of a docs link, for every page that offers one (Home's getting
started, Contact's links, the Preprocess settings). The site's address, and the
variable that points every link at another copy of it, are
``riseup.docs_site``'s, which the commands' ``--help`` reads too. A link names a
page of the site and, after ``#``, a heading on it; the tests hold every link to
a page and a heading that exist. With no site no link is offered at all: an
installed package has no ``docs/`` folder to open, and naming a page the reader
cannot reach helps no one, so every caller drops its "more" sentence.

A link is something the reader clicks, not something the app fetches: nothing
here reaches the network.
"""

from __future__ import annotations

from riseup.docs_site import docs_url, split_anchor

#: The site's guide to the dashboard, tab by tab: where Home and Contact send a reader.
GUIDE_PAGE: str = "user-guide/dashboard.md"


def markdown_link(page: str, text: str) -> str | None:
    """``[text](address)`` once there is a site; ``None`` while there is none.

    ``None`` rather than the page's name in words: a page the reader cannot open is not
    named, so a caller leaves out the whole sentence that would have carried the link.
    """
    url = docs_url(page)
    return f"[{text}]({url})" if url else None


def docs_link(page: str | None) -> str | None:
    """A docs page as its address when there is a site; ``None`` while there is none.

    ``None`` gives ``None`` too: a setting with no docs page names none, and while
    there is no site no page has an address to give.
    """
    if page is None:
        return None
    return docs_url(page)


__all__ = ["GUIDE_PAGE", "docs_link", "docs_url", "markdown_link", "split_anchor"]
