"""The two pages that are prose, Home's with one figure: Home and Contact.

There is no computation to test here, so these tests pin the three things that
would actually be wrong rather than merely differently worded:

1. **The regulatory notice is on the page**, and says what it has to say. It is
   the only place that notice lives now -- it used to sit under the wordmark on
   every screen, and moving it to one page is exactly the kind of change after
   which a later edit quietly drops it.
2. **The tabs render at all**, through the framework's own harness rather than
   by calling the render functions directly, because a page that raises in a
   tab body is a page that shows a traceback to a researcher.
3. **The copy is in constants**, so a reviewer edits prose in one place.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import sys
import tomllib

import pytest
from streamlit.testing.v1 import AppTest

import riseup
from riseup import docs_site
from riseup.dashboard import cli
from riseup.dashboard import style
from riseup.dashboard.tabs import contact as contact_tab
from riseup.dashboard.tabs import home as home_tab
from riseup.viz import docs
from riseup.viz.views import model as model_view
from tests._requires import REPO

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

APP = str(pathlib.Path(cli.app_script_path()))


def _run(tab: str = "Home") -> AppTest:
    """Render the app with ``tab`` open. The tabs are lazy: only the open one runs."""
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["riseup.tab"] = tab
    app.run()
    return app


def _flat(text: str) -> str:
    """One line, single-spaced.

    The copy constants are wrapped to the source's line length, so a claim can
    straddle a newline -- "not a medical\ndevice" -- and a naive substring check
    misses it. Markdown renders those newlines as spaces, so this is what a
    reader sees.
    """
    return " ".join(text.split())


def _text(app: AppTest) -> str:
    parts: list[str] = []
    for collection in (
        app.markdown,
        app.info,
        app.warning,
        app.error,
        app.success,
        app.caption,
        app.subheader,
        app.header,
    ):
        parts.extend(element.value for element in collection)
    return "\n".join(parts)


# --- home -------------------------------------------------------------------


def test_the_home_page_renders_without_a_dataset():
    """It is the first screen, and it reads nothing."""
    app = _run()
    assert not app.exception
    assert style.BANNER in _text(app)
    assert style.BANNER == "An open-source platform for research with wearable data"


@pytest.mark.parametrize(
    "section", ["Motivation", "Mission", "Getting started", "Progress", "Regulatory notice"]
)
def test_every_section_of_the_home_page_is_present(section):
    assert section in _text(_run())


def test_the_regulatory_notice_says_what_it_has_to_say():
    """The one notice, on the one page that carries it.

    Checked by claim rather than by wording so the prose can be edited: that it
    is for research, that it is neither a clinical decision support tool nor a
    medical device (software can be one in law), and that it must not be used
    for decisions about a person's care.
    """
    notice = _flat(home_tab.REGULATORY_NOTICE).lower()

    assert "scientific research" in notice
    assert "not a clinical decision support tool" in notice
    assert "not a medical device" in notice
    assert "diagnosis" in notice and "treatment" in notice


#: The language-model clients whose import would make the notice's promise false.
_LLM_CLIENTS = ("openai", "anthropic", "ollama", "llama_cpp", "vllm", "litellm")


def _package_modules(*folders: str) -> list[pathlib.Path]:
    """Every module under ``riseup/``, or under the named folders of it."""
    package = pathlib.Path(riseup.__file__).parent
    roots = [package / folder for folder in folders] or [package]
    return sorted(path for root in roots for path in root.rglob("*.py"))


def _calls_a_language_model(path: pathlib.Path) -> bool:
    """Whether ``path`` is a language-model module or imports a client."""
    if "llm" in path.parts or path.stem == "llm":
        return True
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        if any(name.split(".")[0] in _LLM_CLIENTS for name in names):
            return True
    return False


def _passes_wandb(path: pathlib.Path) -> bool:
    """Whether ``path`` holds ``--wandb`` as a command's argument (a string, not prose)."""
    return any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("--wandb")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    )


def test_the_notice_promises_none_of_the_data_leaves_the_machine_with_no_exception():
    """The app stays on the machine, and the notice says it sends none of the reader's data anywhere, with no
    exception.

    The promise holds only while nothing the app does or launches can send
    data off the machine: no module under ``riseup/`` calls a language
    model, and no command the app composes passes ``--wandb``. Should anything
    ever call a language model, this test fails until the notice names it.
    """
    notice = _flat(home_tab.REGULATORY_NOTICE).lower()

    assert "runs on your own machine" in notice
    assert "listens on that machine only" in notice
    assert "sends none of your data anywhere" in notice
    assert "exception" not in notice
    assert "language model" not in notice

    assert not [str(p) for p in _package_modules() if _calls_a_language_model(p)]
    assert not [str(p) for p in _package_modules("dashboard", "viz") if _passes_wandb(p)]


def test_the_notice_is_rendered_as_a_warning_rather_than_as_body_text():
    """Prose in a column of prose is prose. This one has to be seen."""
    app = _run()
    assert any("medical device" in _flat(w.value) for w in app.warning)


@pytest.mark.parametrize("switch", [None, "1"])
def test_the_progress_section_stays_short(monkeypatch, switch):
    """A long progress note is a stale progress note.

    It is the only part of this page that dates, so it is kept to a few
    sentences at the level of a workstream -- not a changelog, and not counts
    that are wrong a week later.
    """
    if switch is not None:
        monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, switch)
    sentences = [s for s in home_tab.progress().split(".") if s.strip()]
    assert len(sentences) <= 5


def test_home_names_the_explain_tab_only_where_the_app_shows_it(monkeypatch):
    assert "explain" not in _text(_run()).lower()
    assert "checks the results against chance. Online novelty detection" in _flat(home_tab.progress())
    monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, "1")
    assert "on the Explain tab (new, and marked experimental) or from a terminal. Online" in _flat(_text(_run()))


def test_home_shows_the_overview_figure_under_the_mission_with_its_words():
    """One figure of what RISE UP does, between the mission and how to begin, described for a reader who cannot see
    it. It shows nothing the page may not claim: what is not in the release says so, and explanations are named only
    where the app shows them."""
    html = [element.value for element in _run().markdown]
    (figure,) = [k for k, text in enumerate(html) if 'class="riseup-figure"' in text]
    assert style.image_data_uri(style.OVERVIEW) in html[figure]
    assert home_tab.OVERVIEW_ALT in html[figure]
    assert _flat(home_tab.MISSION) in html[figure - 1]
    drawn = (REPO / "riseup" / "dashboard" / "static" / style.OVERVIEW).read_text(encoding="utf-8")
    for words in ("(in a later release)", "(under development)", "symptom severity"):
        assert words in drawn
    for words in ("ranking", "normative", "explain"):
        assert words not in drawn.lower() and words not in home_tab.OVERVIEW_ALT.lower()


def test_the_overview_figure_is_one_drawing_wherever_it_is_shown():
    """The app's copy and the documentation's are what ``docs/scripts/overview_figure.py`` draws, and the
    documentation's keeps its place: PyPI's page of each release shows it from that address on GitHub."""
    script = REPO / "docs" / "scripts" / "overview_figure.py"
    spec = importlib.util.spec_from_file_location("overview_figure", script)
    figure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figure)
    assert [path.relative_to(REPO).as_posix() for path in figure.OUTPUTS] == [
        "docs/user-guide/img/overview.svg", "riseup/dashboard/static/overview.svg"]
    for path in figure.OUTPUTS:
        assert path.read_text(encoding="utf-8") == figure.draw(), f"run {script.name} again: {path.name} is not its drawing"


def test_the_images_the_app_reads_are_the_ones_the_wheel_carries():
    """The stylesheet, the two wordmarks and the overview figure, and the wheel's package data names exactly those."""
    shipped = sorted(path.name for path in style.assets())
    assert shipped == sorted(["app.css", style.LIGHT.logo, style.DARK.logo, style.OVERVIEW])
    with open(REPO / "pyproject.toml", "rb") as handle:
        package_data = tomllib.load(handle)["tool"]["setuptools"]["package-data"]["riseup.dashboard"]
    assert sorted(package_data) == [f"static/{name}" for name in shipped]


def test_getting_started_points_to_the_dataset_tab_and_the_guide(monkeypatch):
    """The guide to every tab is a link to the documentation site."""
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)
    text = _text(_run())
    assert "**Dataset** tab" in text
    assert f"[the dashboard guide]({docs.docs_url(docs.GUIDE_PAGE)})" in text
    assert "GUIDE.md" not in text


def test_with_no_documentation_site_the_guide_is_named_in_words(monkeypatch):
    """No page the reader cannot open: the guide is then the file in the repository."""
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", None)
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)
    text = _text(_run())
    assert "`GUIDE.md`" in text
    assert "in the RISE UP documentation" not in text and "Read more" not in text
    assert "docs/" not in text
    assert "](http" not in text


def test_home_names_online_detection_only_as_under_development():
    """Online novelty detection is not run from the dashboard, so Home does not offer it: the page's prose names it
    once, in the progress note, as under development."""
    offered = _flat(" ".join([home_tab.MOTIVATION, home_tab.MISSION, home_tab.GETTING_STARTED])).lower()
    assert "online" not in offered
    progress = _flat(home_tab.progress())
    assert progress.count("nline") == 1
    assert "Online novelty detection is included and under development." in progress


# --- contact ----------------------------------------------------------------


def test_the_contact_page_opens_with_the_call_for_feedback_and_the_mailbox():
    """The call for feedback comes first, closed by the mailbox in the same paragraph; the links follow their heading."""
    markdown = [element.value for element in _run("Contact").markdown]
    first = next(i for i, text in enumerate(markdown) if text.startswith(contact_tab.FEEDBACK))
    assert markdown[first].endswith(f"[{contact_tab.ADDRESS}](mailto:{contact_tab.ADDRESS}).")
    assert markdown[first + 1] == contact_tab.LINKS_HEADING
    assert markdown[first + 2].startswith("- **Read more**: ")
    assert [line.removeprefix("- ") for line in markdown[first + 2].splitlines()] == list(contact_tab.links())


def test_the_questionnaire_shows_only_once_it_has_a_link():
    """No link that leads nowhere: without a questionnaire the page offers the mailbox alone."""
    assert "questionnaire" not in contact_tab.how_to_reply(None)
    sentence = contact_tab.how_to_reply("https://example.org/survey")
    assert "(https://example.org/survey)" in sentence and contact_tab.ADDRESS in sentence


def test_the_contact_page_leaves_the_funders_to_the_footer():
    """The acknowledgement is on the foot of every page (``style.FUNDERS``), so Contact does not repeat it."""
    markdown = [element.value for element in _run("Contact").markdown]
    body = markdown[next(i for i, text in enumerate(markdown) if text.startswith(contact_tab.FEEDBACK)):]
    assert style.acknowledgement(links=False) not in "\n".join(body)


def test_the_contact_page_writes_to_the_one_shared_mailbox_and_no_other():
    """Every address on the page, and every ``mailto:``, is the team's shared mailbox: a personal
    address would reach one person, and leave with them."""
    text = "\n".join(element.value for element in _run("Contact").markdown)
    addresses = set(re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text))
    assert addresses == {contact_tab.ADDRESS}
    assert re.findall(r"mailto:([^)\s]+)", text) == [contact_tab.ADDRESS]


def test_the_contact_links_are_the_package_metadata_s(monkeypatch):
    """One repository and one documentation site: the page's links are ``pyproject.toml``'s, and each is on the page."""
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)
    with open(REPO / "pyproject.toml", "rb") as handle:
        urls = tomllib.load(handle)["project"]["urls"]
    assert contact_tab.REPOSITORY_URL == urls["Homepage"]
    assert contact_tab.ISSUES_URL == urls["Bug Tracker"]
    assert docs.docs_url("index.md") == urls["Documentation"]
    text = "\n".join(element.value for element in _run("Contact").markdown)
    for url in (urls["Documentation"], docs.docs_url(docs.GUIDE_PAGE), contact_tab.REPOSITORY_URL,
                contact_tab.ISSUES_URL, contact_tab.PYPI_URL, contact_tab.CITATION_URL):
        assert f"]({url})" in text
    assert "never include data about participants" in text


def test_the_contact_address_is_the_maintainers_and_the_code_of_conduct_s():
    """One shared mailbox in three places: the package metadata, the code of conduct and this page.

    A change of address that reaches one of them and not the others would send a
    reader to a mailbox nobody reads.
    """
    with open(REPO / "pyproject.toml", "rb") as handle:
        maintainers = tomllib.load(handle)["project"]["maintainers"]
    assert [entry["email"] for entry in maintainers] == [contact_tab.ADDRESS]
    conduct = (REPO / "CODE_OF_CONDUCT.md").read_text(encoding="utf-8")
    assert f"responsible for enforcement at {contact_tab.ADDRESS}." in conduct


def test_the_contact_page_names_an_address():
    assert "@" in contact_tab.ADDRESS
