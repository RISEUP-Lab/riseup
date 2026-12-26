"""Who to write to, and how to tell us what you think.

Prose: the call for feedback closed by one address (the team's shared mailbox) and the questionnaire's link once it
exists, then the project's public links under "Useful links". They are constants rather than text inside the layout, so
that there is one place to change them and a reader reviewing who is named does not have to read the markup to find out.
The documentation's links are ``viz.docs``' own, since its address may be set for a session.
"""

from __future__ import annotations

import streamlit as st

from riseup.viz import docs

#: The team's shared mailbox, the address ``pyproject.toml``'s ``maintainers``
#: and the code of conduct give too. It reaches everyone on the team, so no person is named beside it.
ADDRESS: str = "riseup-lab@googlegroups.com"

#: The feedback questionnaire's link. ``None`` until the questionnaire is published: the page then invites
#: feedback by email alone, so it never shows a link that leads nowhere.
QUESTIONNAIRE_URL: str | None = None

#: The first thing on the page: we are asking for feedback, and what it is for.
FEEDBACK: str = (
    "**Tell us what you think.** RISE UP is in its first, alpha release, and what its users tell us decides what "
    "comes next: what works, what does not, and what you would need to use it in your own research."
)

#: The heading of the project's public pages, below the call for feedback. The funders are not repeated here:
#: the foot of every page credits them (``style.FUNDERS``).
LINKS_HEADING: str = "**Useful links**"


#: The project repository, ``pyproject.toml``'s ``Homepage``; the other links are pages of it.
REPOSITORY_URL: str = "https://github.com/RISEUP-Lab/riseup"

#: Where a problem is reported or a feature asked for, ``pyproject.toml``'s ``Bug Tracker``.
ISSUES_URL: str = f"{REPOSITORY_URL}/issues"

#: How to cite RISE UP.
CITATION_URL: str = f"{REPOSITORY_URL}/blob/main/CITATION.cff"

#: The package on PyPI, where it is installed and updated from.
PYPI_URL: str = "https://pypi.org/project/riseup/"

#: The page's links but the documentation's (:func:`links`), one line each, in the reader's words.
LINKS: tuple[str, ...] = (
    f"**The code**: [the repository]({REPOSITORY_URL}).",
    f"**Report a problem or ask for a feature**: [the issues page]({ISSUES_URL}). Say which "
    "RISE UP version you run (it is in the footer), and never include data about participants.",
    f"**Install or update**: [riseup on PyPI]({PYPI_URL}).",
    f"**How to cite RISE UP**: [CITATION.cff]({CITATION_URL}), in the repository.",
)


def links() -> tuple[str, ...]:
    """The page's links: the documentation first, with the guide to every tab, then :data:`LINKS`."""
    site = docs.markdown_link("index.md", "the RISE UP documentation")
    guide = docs.markdown_link(docs.GUIDE_PAGE, "guide to every tab")
    first = (f"**Read more**: {site} and its {guide}.",) if site and guide else ()
    return first + LINKS


def how_to_reply(questionnaire_url: str | None = QUESTIONNAIRE_URL) -> str:
    """The sentence that closes the call for feedback: the questionnaire, when it has a link, and the mailbox."""
    mailbox = f"[{ADDRESS}](mailto:{ADDRESS})"
    if questionnaire_url:
        return f"Answer [a short questionnaire]({questionnaire_url}), or write to the team at {mailbox}."
    return f"Write to the team at {mailbox}."


def render() -> None:
    """Draw the page."""
    st.markdown(f"{FEEDBACK} {how_to_reply()}")
    st.markdown(LINKS_HEADING)
    st.markdown("\n".join(f"- {line}" for line in links()))
