"""``viz.docs``: a docs page is named in words until there is a site, then a link into it."""

from __future__ import annotations

import pytest

from riseup.viz import docs

PAGE = "preprocessing/user-guide/workflows/windowing.md"


@pytest.fixture(autouse=True)
def _no_site(monkeypatch):
    """Each test starts with no site: neither the constant nor the variable."""
    monkeypatch.setattr(docs, "DOCS_BASE_URL", None)
    monkeypatch.delenv(docs.DOCS_URL_VARIABLE, raising=False)


def test_a_page_has_no_address_until_there_is_a_site():
    """No ``docs/`` path: an installed package has no such folder."""
    assert docs.docs_link(PAGE) is None
    assert docs.docs_link(None) is None


def test_the_published_site_makes_a_page_a_link(monkeypatch):
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org/riseup")
    assert docs.docs_link(PAGE) == "https://example.org/riseup/preprocessing/user-guide/workflows/windowing/"


def test_the_variable_points_links_at_another_site(monkeypatch):
    """A local ``properdocs serve`` for a demonstration: the variable beats the constant."""
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org/riseup")
    monkeypatch.setenv(docs.DOCS_URL_VARIABLE, "http://127.0.0.1:8000/")
    assert docs.docs_link(PAGE) == "http://127.0.0.1:8000/preprocessing/user-guide/workflows/windowing/"


def test_an_address_is_given_only_when_there_is_a_site(monkeypatch):
    """``docs_url`` is what a page asks when it draws a link, never a path."""
    assert docs.docs_url(PAGE) is None
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org/riseup")
    assert docs.docs_url(PAGE) == "https://example.org/riseup/preprocessing/user-guide/workflows/windowing/"


def test_a_blank_variable_is_no_site(monkeypatch):
    monkeypatch.setenv(docs.DOCS_URL_VARIABLE, "  ")
    assert docs.docs_link(PAGE) is None


@pytest.mark.parametrize(
    ("page", "url"),
    [
        ("index.md", "https://example.org/"),
        ("preprocessing/user-guide/index.md", "https://example.org/preprocessing/user-guide/"),
        # Only a page named ``index`` is a folder's page: a name ending in the
        # same letters is a page of its own.
        ("models/reindex.md", "https://example.org/models/reindex/"),
    ],
)
def test_a_folder_page_links_to_its_folder(monkeypatch, page, url):
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org")
    assert docs.docs_link(page) == url


def test_a_section_anchor_follows_the_page_address(monkeypatch):
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org")
    assert docs.docs_link("preprocessing/user-guide/methods/eda.md#3-epoching") == (
        "https://example.org/preprocessing/user-guide/methods/eda/#3-epoching")
    assert docs.split_anchor("preprocessing/user-guide/methods/index.md") == (
        "preprocessing/user-guide/methods/index.md", None)


def test_a_markdown_link_is_a_link_on_a_site_and_nothing_without_one(monkeypatch):
    """Without a site no page is named: a reader cannot open it, so the caller leaves its sentence out."""
    monkeypatch.setattr(docs, "DOCS_BASE_URL", None)
    monkeypatch.delenv(docs.DOCS_URL_VARIABLE, raising=False)
    assert docs.markdown_link(PAGE, "Windowed features") is None
    monkeypatch.setattr(docs, "DOCS_BASE_URL", "https://example.org")
    assert docs.markdown_link(PAGE, "Windowed features") == (
        "[Windowed features](https://example.org/preprocessing/user-guide/workflows/windowing/)")
