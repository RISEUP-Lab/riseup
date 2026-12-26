"""``viz.docs``: a docs page is a link into the documentation site, and nothing where there is no site."""

from __future__ import annotations

import pathlib
import re
import tomllib

import pytest

from riseup import docs_site
from riseup.viz import docs

PAGE = "reference/commands/windowing.md"

#: The address as the module holds it, read before any test's fixture sets it aside.
PUBLISHED = docs_site.DOCS_BASE_URL
REPO = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_site(monkeypatch):
    """Each test starts with no site: neither the constant nor the variable."""
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", None)
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)


def test_the_published_address_is_the_sites_own_and_the_package_metadatas():
    """One address in three places: the constant, the site's configuration and ``pyproject.toml``."""
    config = (REPO / "properdocs.yml").read_text(encoding="utf-8")
    assert re.findall(r"^site_url: (\S+)$", config, flags=re.MULTILINE) == [PUBLISHED]
    with open(REPO / "pyproject.toml", "rb") as handle:
        assert tomllib.load(handle)["project"]["urls"]["Documentation"] == PUBLISHED


def test_no_page_of_the_app_names_a_page_the_site_does_not_serve():
    """The developer pages are not on the site, so nothing the app shows may link to one."""
    for folder in ("viz", "dashboard", "models/tasks"):
        for path in sorted((REPO / "riseup" / folder).rglob("*.py")):
            named = re.findall(r"[\"'](developer/[\w./-]+\.md[^\"']*)[\"']", path.read_text(encoding="utf-8"))
            assert not named, f"{path.relative_to(REPO)}: {named}"


def test_a_page_has_no_address_until_there_is_a_site():
    """No ``docs/`` path: an installed package has no such folder."""
    assert docs.docs_link(PAGE) is None
    assert docs.docs_link(None) is None


def test_the_published_site_makes_a_page_a_link(monkeypatch):
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org/riseup")
    assert docs.docs_link(PAGE) == "https://example.org/riseup/reference/commands/windowing/"


def test_the_variable_points_links_at_another_site(monkeypatch):
    """A local ``properdocs serve`` for a demonstration: the variable beats the constant."""
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org/riseup")
    monkeypatch.setenv(docs_site.DOCS_URL_VARIABLE, "http://127.0.0.1:8000/riseup/")  # as ``serve`` prints it
    assert docs.docs_link(PAGE) == "http://127.0.0.1:8000/riseup/reference/commands/windowing/"


def test_an_address_is_given_only_when_there_is_a_site(monkeypatch):
    """``docs_url`` is what a page asks when it draws a link, never a path."""
    assert docs.docs_url(PAGE) is None
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org/riseup")
    assert docs.docs_url(PAGE) == "https://example.org/riseup/reference/commands/windowing/"


def test_a_blank_variable_is_as_if_it_were_not_set(monkeypatch):
    monkeypatch.setenv(docs_site.DOCS_URL_VARIABLE, "  ")
    assert docs.docs_link(PAGE) is None  # no site here (the module's fixture)
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org/riseup")
    assert docs.docs_link(PAGE) == "https://example.org/riseup/reference/commands/windowing/"


@pytest.mark.parametrize(
    ("page", "url"),
    [
        ("index.md", "https://example.org/"),
        ("user-guide/index.md", "https://example.org/user-guide/"),
        # Only a page named ``index`` is a folder's page: a name ending in the
        # same letters is a page of its own.
        ("models/reindex.md", "https://example.org/models/reindex/"),
    ],
)
def test_a_folder_page_links_to_its_folder(monkeypatch, page, url):
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org")
    assert docs.docs_link(page) == url


def test_a_section_anchor_follows_the_page_address(monkeypatch):
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org")
    assert docs.docs_link("user-guide/sensors/pulse.md#finding-the-beats") == (
        "https://example.org/user-guide/sensors/pulse/#finding-the-beats")
    assert docs.split_anchor("user-guide/features.md") == ("user-guide/features.md", None)


def test_a_markdown_link_is_a_link_on_a_site_and_nothing_without_one(monkeypatch):
    """Without a site no page is named: a reader cannot open it, so the caller leaves its sentence out."""
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", None)
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)
    assert docs.markdown_link(PAGE, "Windowed features") is None
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", "https://example.org")
    assert docs.markdown_link(PAGE, "Windowed features") == (
        "[Windowed features](https://example.org/reference/commands/windowing/)")
