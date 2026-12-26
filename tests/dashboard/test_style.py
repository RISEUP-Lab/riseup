"""The app's presentation layer: the palettes, the stylesheet, the brand, the footer.

Styling is cosmetic and most of it is not worth a test -- nothing here asserts
that a colour is attractive. What these tests pin is the part that can be
*wrong* rather than merely ugly, and that a person reading the page would not
notice:

1. **Contrast.** The app follows the reader's theme, so every ink is drawn on
   two different grounds over the course of a day. Each palette's colours are
   measured against the background that palette actually paints, at the WCAG
   ratios -- 4.5:1 for text, 3:1 for a graphic. This is what makes "readable at
   night" a check rather than a claim, and it is the whole reason the wordmark
   ships twice.
2. **Both palettes reach Streamlit**, under its own ``theme.light``/
   ``theme.dark`` keys and without pinning ``theme.base``, which would stop the
   app following the reader at all; **the reader can pick one** in Streamlit's
   own menu, shown in viewer mode by a flag no config file can widen; and **the
   page's tokens follow the theme Streamlit reports**, falling back to the
   computer's setting where it reports none.
3. **The packaged assets are found** through ``importlib.resources``, so an
   installed copy is styled rather than only the repository checkout.
4. **The funders' acknowledgement is on the page**, with its links. That one
   matters beyond appearance: acknowledging the funders is a grant condition,
   and a footer is exactly the kind of thing a later layout change drops
   without anyone noticing.
"""

from __future__ import annotations

import base64
import importlib.resources as resources
import os
import pathlib
import re
import runpy
import shlex
import shutil
import sys

import pytest
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import guards
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.preprocessing.io import processes

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))

#: The script that builds the two wordmarks from the source drawing.
BUILD_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "dashboard"
    / "build_static_assets.py"
)

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")

#: The colour Streamlit writes a primary button's label in, whatever the theme.
BUTTON_LABEL = "#FFFFFF"

#: WCAG 2.1 minimum contrast ratios: body text, and a graphic or a large glyph.
TEXT_CONTRAST = 4.5
GRAPHIC_CONTRAST = 3.0


def _channels(colour: str) -> tuple[float, float, float]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _relative_luminance(colour: str) -> float:
    """WCAG relative luminance, the standard's own formula."""
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in _channels(colour)
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(foreground: str, background: str) -> float:
    a, b = _relative_luminance(foreground), _relative_luminance(background)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _run(root: pathlib.Path | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    return app


def _html(app: AppTest) -> str:
    return "\n".join(element.value for element in app.markdown)


# --- contrast, on the ground each palette actually paints --------------------


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_body_text_is_legible_on_its_own_background(palette):
    assert contrast(palette.text, palette.background) >= TEXT_CONTRAST


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_secondary_text_is_legible_on_its_own_background(palette):
    """The captions carry most of tab 0's explanation; they are not decoration."""
    assert contrast(palette.muted, palette.background) >= TEXT_CONTRAST


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
@pytest.mark.parametrize("ink", ["ink_deep", "ink_mid", "ink_accent"])
def test_every_wordmark_ink_reads_on_its_own_ground(palette, ink):
    """Why the wordmark ships twice.

    No single set of inks clears 3:1 against white *and* against a dark page
    without sitting in a narrow mid-tone band -- so each palette gets inks lifted
    or deepened for the ground it is drawn on, and this is the check that they
    were.
    """
    assert contrast(getattr(palette, ink), palette.background) >= GRAPHIC_CONTRAST


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
@pytest.mark.parametrize("ink", ["ink_deep", "ink_mid"])
def test_the_inks_the_sheet_sets_text_in_read_as_text(palette, ink):
    """Two wordmark inks also colour words on the page.

    The signal's (``--riseup-mid``) is inline code and a hovered expander's
    title; the lettering's (``--riseup-deep``) is a hovered footer or contact
    link. Words need 4.5:1, not the 3:1 a graphic gets -- which is why the
    sun's amber only ever underlines.
    """
    assert contrast(getattr(palette, ink), palette.background) >= TEXT_CONTRAST


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_the_accent_and_link_colours_read_on_their_own_ground(palette):
    for colour in (palette.primary, palette.link):
        assert contrast(colour, palette.background) >= GRAPHIC_CONTRAST


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_a_primary_buttons_label_reads_on_the_primary(palette):
    """Streamlit writes a primary button's label in white, in both themes.

    So the primary is a ground as well as an ink: "Open", "Build" and "Write the
    label file" are words on it. A primary pale enough to look lifted on a dark
    page would leave them unreadable.
    """
    assert contrast(BUTTON_LABEL, palette.primary) >= TEXT_CONTRAST


def test_the_two_palettes_are_genuinely_different_looks():
    """A dark palette that merely dims the light one is the failure this avoids."""
    light, dark = style.LIGHT, style.DARK
    assert _relative_luminance(light.background) > 0.8
    assert _relative_luminance(dark.background) < 0.1
    assert light.logo != dark.logo


# --- the theme --------------------------------------------------------------


def test_both_palettes_are_passed_to_streamlit(capsys):
    """Flags, because a stale `~/.streamlit/config.toml` must decide neither.

    Compared as the words before they are joined (``cli.command_words``), and the
    printed line as those words quoted for this machine's shell
    (``processes.join_for_shell``: sh on macOS and Linux, PowerShell on Windows),
    so the test reads the same on all three: the line is offered for a methods
    section and for launching the app somewhere else, so it has to survive being
    pasted. `theme.font` is the one value with a space in it, and unquoted it
    splits in two -- the second word then reading as the script to run. Where the
    shell is sh, the line is also parsed back the way sh would.
    """
    words = cli.command_words({**guards.flag_options(), **style.theme_options()})
    cli.main(["--print-command"])
    printed = capsys.readouterr().out.strip()
    assert printed == processes.join_for_shell(words)
    if os.name != "nt":
        assert shlex.split(printed) == words

    assert words[0] == processes.python_word()
    assert words[1:4] == ["-m", "streamlit", "run"]
    flags = dict(word.removeprefix("--").split("=", 1) for word in words[5:])
    assert flags["theme.light.primaryColor"] == style.LIGHT.primary
    assert flags["theme.dark.primaryColor"] == style.DARK.primary
    assert flags["theme.light.codeTextColor"] == style.LIGHT.ink_mid
    assert flags["theme.dark.codeTextColor"] == style.DARK.ink_mid
    assert flags["theme.font"] == style.FONT_FAMILY
    assert flags["server.address"] == guards.LOOPBACK_ADDRESS


def test_the_theme_is_not_pinned_to_one_mode():
    """`theme.base` would fix the app to a single look.

    The reader's own preference is the whole point: an app that ignores it is
    read at night on a page bright enough to be a lamp.
    """
    assert "theme.base" not in style.theme_options()


def test_every_theme_option_names_a_palette_or_belongs_to_neither():
    options = style.theme_options()
    assert options
    for key, value in options.items():
        assert key.startswith("theme.")
        if key.endswith("Color"):
            assert key.split(".")[1] in style.PALETTES, key
            assert HEX.match(value), f"{key} is not a hex colour: {value}"


def test_the_theme_does_not_displace_a_guard():
    """Styling is ours to choose; where the server listens is not."""
    options = guards.flag_options()
    options.update(style.theme_options())

    assert options["server.address"] == guards.LOOPBACK_ADDRESS
    assert options["browser.serverAddress"] == guards.LOOPBACK_ADDRESS
    assert options["browser.gatherUsageStats"] is False


def test_theme_options_cannot_be_mutated_through_the_accessor():
    style.theme_options()["theme.light.primaryColor"] = "#000000"
    assert style.LIGHT.primary != "#000000"


def test_the_menu_holds_a_reader_s_items_and_no_config_file_widens_it(tmp_path, monkeypatch, capsys):
    """Streamlit's own menu is how a reader picks the theme, so it is shown, in viewer mode: the theme, Print and
    Record screen, and none of the developer's items (Rerun, Clear cache, Deploy), which `auto` shows to anyone on
    loopback. A flag, like the bind rule: a stale `config.toml` asking for `developer` is read, and loses."""
    from streamlit import config
    from streamlit.web import bootstrap

    assert guards.flag_options()["client.toolbarMode"] == "viewer"
    assert cli.main(["--print-command"]) == 0
    assert "--client.toolbarMode=viewer" in capsys.readouterr().out.split()

    stale = tmp_path / "config.toml"
    stale.write_text('[client]\ntoolbarMode = "developer"\n', encoding="utf-8", newline="\n")
    monkeypatch.setattr(config, "get_config_files", lambda name: [str(stale)] if name == "config.toml" else [])
    started = {}
    monkeypatch.setattr(bootstrap, "run", lambda script, is_hello, args, flag_options: started.update(run=flag_options))
    try:
        config.get_config_options(force_reparse=True)
        assert config.get_option("client.toolbarMode") == "developer", "the stale file should be read"
        assert cli.main(["--headless"]) == 0
        assert config.get_option("client.toolbarMode") == "viewer"
        assert started["run"]["client.toolbarMode"] == "viewer"
    finally:
        monkeypatch.undo()
        config.get_config_options(force_reparse=True)


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_a_reported_theme_gets_its_own_palette_alone(palette):
    """The theme the reader picked in the menu wins over the computer's: no media query is left to overrule it."""
    other = next(p for p in style.PALETTES.values() if p is not palette)
    css = style.theme_css(palette.name)

    assert palette.css_variables() in css
    assert other.css_variables() not in css
    assert "prefers-color-scheme" not in css
    assert f"--riseup-font: {style.FONT_FAMILY}" in css


@pytest.mark.parametrize("theme", [None, "", "sepia"])
def test_an_unknown_theme_leaves_the_choice_to_the_computer(theme):
    """No theme reported (a first paint, an older Streamlit) or one with no palette: both palettes, the dark one
    behind the computer's own setting, so the page is legible whatever Streamlit is showing under System."""
    css = style.theme_css(theme)
    light, query = css.index(style.LIGHT.css_variables()), css.index("@media (prefers-color-scheme: dark)")

    assert light < query < css.index(style.DARK.css_variables())
    assert f"--riseup-font: {style.FONT_FAMILY}" in css
    assert css == style.theme_css()


def test_the_active_theme_is_read_from_streamlit_and_anything_else_is_unknown(monkeypatch):
    """`st.context.theme` names the theme; outside a script run it names none, a type that is no palette is
    unknown, and a Streamlit without `st.context.theme` costs the reader nothing."""
    import types

    import streamlit as st

    assert style.active_theme() is None  # outside a script run

    proxy = type(st.context)
    for reported, expected in (("light", "light"), ("dark", "dark"), ("sepia", None), (None, None)):
        monkeypatch.setattr(proxy, "theme", property(lambda self, t=reported: types.SimpleNamespace(type=t)))
        assert style.active_theme() == expected, reported

    monkeypatch.delattr(proxy, "theme")
    assert style.active_theme() is None


# --- the packaged assets ----------------------------------------------------


def test_the_assets_ship_inside_the_installed_package():
    """Not beside the repository checkout, which a wheel does not carry."""
    for asset in style.assets():
        assert asset.is_file(), f"{asset} is not packaged"


def test_the_stylesheet_holds_no_colour_of_its_own():
    """Colour arrives as tokens, so the two looks cannot drift apart.

    The fallback block at the top of the sheet is exempt: it is what a page
    would use if the token block were missing, and it names the daytime values.
    """
    sheet = style.stylesheet()
    # Everything after the fallback `:root` block, with comments removed --
    # those are prose and name colours freely.
    body = sheet[sheet.index("page frame") :]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    assert "#" not in body, "a literal colour escaped into the sheet"
    assert ".riseup-footer" in sheet and ".riseup-brand" in sheet


def test_each_palette_emits_every_token_the_sheet_consumes():
    """A token the sheet uses and the palette omits renders as nothing at all."""
    used = set(re.findall(r"var\((--riseup-[a-z-]+)\)", style.stylesheet()))
    structural = {"--riseup-radius", "--riseup-font", "--riseup-mono"}
    for palette in style.PALETTES.values():
        declared = set(re.findall(r"(--riseup-[a-z-]+):", palette.css_variables()))
        assert (used - structural) <= declared, palette.name


def test_the_stylesheet_fetches_nothing_over_the_network():
    """No webfont, no remote asset.

    The app runs on a governed VM as readily as on a laptop, and a stylesheet
    that reaches out would both render differently there and make a request
    from inside a perimeter built to prevent exactly that.
    """
    rules = re.sub(r"/\*.*?\*/", "", style.stylesheet(), flags=re.DOTALL)
    assert "@import" not in rules
    assert "url(" not in rules
    assert "http://" not in rules and "https://" not in rules


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_the_wordmark_is_embedded_rather_than_linked(palette):
    uri = style.image_data_uri(palette.logo)
    assert uri.startswith("data:image/svg+xml;base64,")
    assert b"<svg" in base64.b64decode(uri.split(",", 1)[1])[:200]


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_the_wordmark_is_vector_and_draws_in_this_palettes_inks(palette):
    """Vector because the mark is line work drawn at several sizes.

    The raster it replaced was a resampled photograph of a drawing, and it went
    soft wherever the page drew it larger than it was built. This also pins the
    inks to the palette: a wordmark that stops following `LIGHT`/`DARK` is one
    that has been recoloured somewhere other than in this module.
    """
    mark = (
        resources.files("riseup.dashboard")
        .joinpath("static")
        .joinpath(palette.logo)
        .read_text("utf-8")
    )
    assert mark.startswith("<svg")
    for ink in (palette.ink_deep, palette.ink_mid, palette.ink_accent):
        assert ink in mark


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_the_packaged_wordmark_is_what_the_build_makes_from_the_drawing(palette):
    """An ink edited in `style` without a re-run of the build fails here.

    The packaged file has to be exactly what the build script writes from the
    source drawing in this palette's inks -- so the drawing, the palette and the
    file a reader sees cannot drift apart.
    """
    build = runpy.run_path(str(BUILD_SCRIPT))
    static = pathlib.Path(style.__file__).parent / "static"
    view_box, groups = build["read_groups"](static / build["ARTWORK"])
    built = build["wordmark"](view_box, groups, palette)
    assert (static / palette.logo).read_text("utf-8") == built


def test_an_image_kind_with_no_media_type_is_refused():
    """A wrong media type is a picture that silently does not draw."""
    with pytest.raises(ValueError, match="no media type"):
        style.image_data_uri("logo.tiff")


def test_the_two_wordmarks_are_different_files():
    assert style.image_data_uri(style.LIGHT.logo) != style.image_data_uri(
        style.DARK.logo
    )


# --- what the page shows ----------------------------------------------------


def test_with_no_theme_reported_both_palettes_are_on_the_page_and_the_browser_chooses():
    """A run that reports no theme (an AppTest run reports none, as an older Streamlit would) gets both looks and
    a media query picks by the computer's setting, rather than one look guessed."""
    html = _html(_run())

    assert style.theme_css(None) in html
    assert f"--riseup-ink: {style.LIGHT.text}" in html
    assert f"--riseup-ink: {style.DARK.text}" in html


def test_with_no_theme_reported_both_wordmarks_are_on_the_page_and_the_stylesheet_hides_one():
    html = _html(_run())

    for palette in style.PALETTES.values():
        assert style.image_data_uri(palette.logo) in html
        assert f"riseup-brand__logo--{palette.name}" in html
    # Hidden by the sheet on the computer's setting, the same signal as the palette.
    assert ".riseup-brand__logo--dark" in style.stylesheet()


@pytest.mark.parametrize("palette", style.PALETTES.values(), ids=lambda p: p.name)
def test_a_reported_theme_paints_its_palette_and_draws_its_wordmark_alone(palette, monkeypatch):
    """The theme Streamlit reports (`st.context.theme`, here stood in for) decides both the tokens and the
    wordmark, and the wordmark carries no class the sheet hides: the computer's setting no longer has a say."""
    other = next(p for p in style.PALETTES.values() if p is not palette)
    monkeypatch.setattr(style, "active_theme", lambda: palette.name)
    app = _run()
    html = _html(app)

    assert not app.exception
    assert style.theme_css(palette.name) in html
    assert style.theme_css(None) not in html
    assert style.image_data_uri(palette.logo) in html
    assert style.image_data_uri(other.logo) not in html
    assert 'class="riseup-brand__logo"' in html
    assert 'class="riseup-brand__logo riseup-brand__logo--' not in html


# --- the theme watcher -------------------------------------------------------


def _watchers(app: AppTest) -> list:
    return list(app.get("bidi_component"))


@pytest.mark.parametrize("reported", [None, "light", "dark"])
def test_the_theme_watcher_is_mounted_once_per_page_and_told_the_theme_read(reported, monkeypatch):
    """One watcher per page, on every run, after the footer, told the theme this run painted with -- the value it
    compares the page's background against."""
    import json

    monkeypatch.setattr(style, "active_theme", lambda: reported)
    app = _run()
    for _ in range(2):  # the first run, then a rerun: still one
        watchers = _watchers(app)
        assert not app.exception
        assert len(watchers) == 1
        assert watchers[0].proto.component_name.endswith(style.WATCHER)
        assert json.loads(watchers[0].proto.json) == {"theme": reported}
        assert list(app.main)[-1].type == "bidi_component", "the watcher is the page's last element"
        app.run()


#: Runs the watcher's script in node against a stand-in for the page: each step is the theme the script last read
#: and the page's background, and it prints the events the watcher sent at each step.
_WATCHER_HARNESS = """
import { pathToFileURL } from "node:url";
const { default: watch } = await import(pathToFileURL(process.argv[2]));
globalThis.getComputedStyle = (element) => ({ getPropertyValue: () => element.background });
const steps = JSON.parse(process.argv[3]);
const sent = steps.map(([theme, background]) => {
  const events = [];
  watch({ data: { theme }, parentElement: { host: { background } },
          setTriggerValue: (name, value) => events.push([name, value]) });
  return events;
});
console.log(JSON.stringify(sent));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the watcher's script in node")
def test_a_theme_mismatch_asks_for_exactly_one_run_and_never_loops(tmp_path):
    """The watcher asks for a run only when the page's background disagrees with the theme the script read, once
    per mismatch however often it is called with it (the run that answers may still report the old theme), and
    again after the two have agreed. It asks nothing where the script read no theme or the background is
    unreadable, which leaves the page to follow at the next click."""
    import json
    import subprocess

    light, dark = style.LIGHT.background, style.DARK.background
    steps = [
        ("light", light),                 # agree
        ("light", dark),                  # the reader picks Dark: one run
        ("light", dark),                  # that run still reports light: no second
        ("dark", dark),                   # agree again
        ("dark", light),                  # Light: one run
        ("light", light),
        ("light", dark),                  # Dark once more: one run, the guard cleared by agreeing
        (None, dark),                     # no theme read: nothing to compare
        ("light", "unreadable"),          # no background read: nothing to compare
        ("dark", "rgb(255, 255, 255)"),   # a colour in its other notation
    ]
    expected = [[], [["theme", "dark"]], [], [], [["theme", "light"]], [], [["theme", "dark"]], [], [],
                [["theme", "light"]]]

    (tmp_path / "watcher.mjs").write_text(style.WATCHER_JS, encoding="utf-8", newline="\n")
    (tmp_path / "harness.mjs").write_text(_WATCHER_HARNESS, encoding="utf-8", newline="\n")
    out = subprocess.run(
        [shutil.which("node"), str(tmp_path / "harness.mjs"), str(tmp_path / "watcher.mjs"), json.dumps(steps)],
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=60,
    )
    assert json.loads(out.stdout) == expected


def test_without_the_watcher_the_page_still_draws_and_follows_the_theme_read(monkeypatch):
    """No `st.components.v2` (an older Streamlit): no watcher, and the page is otherwise the same, painted with
    the theme `st.context.theme` reported -- it follows a change at the next click. Nothing reads a value from the
    watcher, so a run in which none came back (every AppTest run) draws the same page."""
    import streamlit.components

    monkeypatch.setattr(style, "active_theme", lambda: "dark")
    monkeypatch.delattr(streamlit.components, "v2", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit.components.v2", None)
    app = _run()
    html = _html(app)

    assert not app.exception
    assert _watchers(app) == []
    assert style.theme_css("dark") in html
    assert "Funded by Wellcome" in re.sub(r"<[^>]+>", "", html)


def test_the_funders_are_acknowledged_with_their_links():
    app = _run()
    html = _html(app)

    assert not app.exception
    for funder in style.FUNDERS:
        assert funder.name in html
        assert f'href="{funder.url}"' in html


def test_the_footer_says_the_grant_s_words_exactly():
    """The grant asks for exactly "Funded by Wellcome" on what uses RISE UP's
    outputs: the words a reader sees, the link's markup aside, and first."""
    text = re.sub(r"<[^>]+>", "", _html(_run()))
    line = "Funded by Wellcome Mental Health Data Prize UK (2026), delivered by Social Finance."
    assert style.acknowledgement(links=False) == line
    assert style.acknowledgement(links=False).startswith("Funded by Wellcome ")
    assert line in text


def test_the_footer_is_drawn_once_rather_than_inside_every_tab():
    """Seven copies is what putting it in a tab body would produce."""
    assert _html(_run()).count('class="riseup-footer"') == 1


def test_the_footer_carries_the_imprint_with_the_installed_version():
    """The copyright holder and the licence, as ``LICENSE`` states them, around the version, read from the package
    rather than typed, so it cannot drift from `pyproject.toml`; the year is a constant, because a footer that changes
    on its own is worse than one bumped at a release."""
    html = _html(_run())

    note = re.search(r'<div class="riseup-footer__note">(.*?)</div>', html).group(1)
    assert re.sub(r"</?span>", "", note) == style.imprint()
    assert style.imprint() == (f"© {style.COPYRIGHT_YEAR} Imperial College London · RISE UP v{style.version()} "
                               "· CC BY 4.0")


def test_the_imprint_breaks_only_between_its_parts():
    """In a window too narrow for the footer's two halves side by side, the licence reads "CC BY 4.0" on one line, not
    "CC BY" above "4.0": the holder, the version and the licence are each kept whole."""
    note = re.search(r'<div class="riseup-footer__note">(.*?)</div>', _html(_run())).group(1)
    assert re.findall(r"<span>(.*?)</span>", note) == style.imprint().split(" · ")
    assert re.search(r"\.riseup-footer__note span\s*\{\s*white-space:\s*nowrap;", style.stylesheet())


def test_the_header_is_the_wordmark_and_nothing_else():
    """The tagline moved to the home page.

    A sentence repeated above every tab stops being read after the first one,
    and the claim it made belongs where a visitor looks for it once.
    """
    html = _html(_run())

    assert 'class="riseup-brand"' in html
    assert "riseup-brand__tagline" not in html
    assert "riseup-brand__title" not in html


def test_the_funders_are_acknowledged_with_a_dataset_open(tmp_path):
    """The footer is on every page, not only the empty one."""
    root = fx.write_root(tmp_path / "nordklinik")
    assert "Funded by" in _html(_run(root))
    assert style.acknowledgement(links=True) in _html(_run(root))


def test_an_external_link_cannot_reach_back_into_the_page():
    """`target="_blank"` without `rel="noopener"` hands the opened tab a handle
    on this one. The links are ours and the risk is small, but the app renders
    individual-level data and the correct form costs nothing."""
    html = _html(_run())
    for funder in style.FUNDERS:
        anchor = html[html.index(f'href="{funder.url}"') :][:200]
        assert 'rel="noopener noreferrer"' in anchor


def _reduced_motion_blocks(rules: str) -> tuple[str, str]:
    """Split a comment-free sheet into what sits inside its
    ``@media (prefers-reduced-motion: no-preference)`` blocks and the rest."""
    inside, outside, at = [], [], 0
    for opening in re.finditer(r"@media\s*\(\s*prefers-reduced-motion:\s*no-preference\s*\)\s*\{", rules):
        if opening.start() < at:
            continue
        outside.append(rules[at : opening.start()])
        depth, end = 1, opening.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(rules[end], 0)
            end += 1
        inside.append(rules[opening.end() : end - 1])
        at = end
    outside.append(rules[at:])
    return "".join(inside), "".join(outside)


def test_every_animation_waits_for_a_reader_who_has_not_asked_for_less_motion():
    """A reader whose system asks for reduced motion sees no page move.

    Every ``animation`` sits inside a ``prefers-reduced-motion: no-preference``
    block, so the media query, not the sheet, decides: a reader who has set
    "reduce motion" gets the still page with no further rule to override.
    """
    rules = re.sub(r"/\*.*?\*/", "", style.stylesheet(), flags=re.DOTALL)
    inside, outside = _reduced_motion_blocks(rules)
    assert re.search(r"\banimation\s*:", inside), "the page transition is gone"
    assert not re.search(r"\banimation(-name)?\s*:", outside), "an animation runs whatever the reader asked for"
    # No fill mode: a panel whose animation never runs must still show.
    assert "animation-fill-mode" not in rules
    assert not re.search(r"\banimation\s*:[^;]*\b(backwards|both)\b", rules)


#: What marks a tab panel that is not the open one. Streamlit draws only the open tab, so every other
#: panel is empty; the React Aria panels Streamlit uses carry ``inert`` and ``data-inert`` while not
#: selected, and ``hidden`` and ``aria-hidden`` are the other ways a page marks a panel it does not show.
CLOSED_PANEL_MARKS: tuple[str, ...] = (":not([inert])", ":not([data-inert])", ":not([hidden])",
                                       ':not([aria-hidden="true"])')


def test_the_colophon_is_hidden_only_while_the_open_page_holds_nothing():
    """The funders' acknowledgement is a grant condition. The sheet may hide it for the instant between a tab's
    click and its first line (so it does not flash under the tab strip), and on no page with anything on it.

    Only the open top-level panel may hide it: every other panel is empty (only the open tab is drawn), and a strip
    of tabs inside a page is part of a page that holds something. Should a release of Streamlit mark a closed panel
    in one of these ways and not drop its ``role``, the selector still matches the open panel alone."""
    rules = re.sub(r"/\*.*?\*/", "", style.stylesheet(), flags=re.DOTALL)
    hiding = [
        " ".join(selector.split())
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", rules)
        if ".riseup-footer" in selector and re.search(r"visibility\s*:\s*hidden|display\s*:\s*none|opacity\s*:\s*0\b", body)
    ]
    assert hiding, "the rule keeping the colophon out of an empty page is gone"
    for selector in hiding:
        assert ':has(' in selector, selector
        panel = re.search(r'\[data-testid="stTabPanel"\]\[role="tabpanel"\](.*?) > \[data-testid="stVerticalBlock"\]:empty',
                          selector)
        assert panel, f"the colophon may be hidden only by an empty tab panel: {selector}"
        scope = panel.group(1)
        for mark in CLOSED_PANEL_MARKS:
            assert mark in scope, f"a closed panel ({mark}) must not hide the colophon: {selector}"
        assert ':not(.stTabs .stTabs [data-testid="stTabPanel"])' in scope, \
            f"a panel of a strip inside a page must not hide the colophon: {selector}"


def test_the_wordmark_carries_a_text_alternative():
    html = _html(_run())
    assert 'alt="RISE UP"' in html
    # The visible wordmark is an image, so the page still needs a heading a
    # screen reader and the browser's own outline can find.
    assert "riseup-visually-hidden" in html


@pytest.mark.parametrize("attribute", ["stTabs", "stAlert"])
def test_the_stylesheet_reaches_streamlit_internals_knowingly(attribute):
    """A reminder in test form, not a guarantee.

    These selectors are not public API. When a Streamlit upgrade renames one,
    this test still passes and the page merely looks plainer -- which is the
    contract `style.py` states. What would be a defect is the sheet being
    relied on for something that matters.
    """
    assert attribute in style.stylesheet()


def test_the_stylesheet_does_not_set_a_font_on_every_streamlit_element():
    """🛑 The regression that garbled every icon in the app.

    Streamlit's emotion class names all begin `st-`, and its icons are
    ligatures in a symbol font it ships locally. A blanket
    `[class*="st-"] { font-family: ... }` in this sheet is injected last, wins
    on equal specificity, and leaves every icon rendering its own name as text
    over the label beside it: expander chevrons came out as `_arrow_right`.

    The typeface belongs to `theme.font`, which reaches Streamlit's text and
    not its icons. This pins the sheet out of that business.
    """
    # Comments first: this sheet explains the very selector it must not use,
    # and a naive scan would trip over the explanation.
    sheet = re.sub(r"/\*.*?\*/", "", style.stylesheet(), flags=re.S)
    declarations = [
        block
        for block in sheet.split("}")
        if "font-family" in block and "--riseup-font:" not in block
    ]
    assert declarations, "the sheet should still set a font somewhere"
    for block in declarations:
        selector = block.split("{")[0]
        assert '[class*="st-"]' not in selector, selector


def test_the_font_stack_has_one_definition():
    """The same string reaches Streamlit's theme and the stylesheet.

    `theme.font` and `--riseup-font` are two consumers of one constant; a
    second copy typed into the sheet is how the app comes to render in one
    typeface and its widgets in another.
    """
    assert "--riseup-font:" not in style.stylesheet()
    assert f"--riseup-font: {style.FONT_FAMILY}" in style.theme_css()


def test_a_running_jobs_bar_is_the_pages_own_and_says_its_value(monkeypatch):
    """``style.progress``: the stylesheet's bar, not Streamlit's; its words escaped, its value for a screen reader,
    and no value at all while nothing is counted (the waiting mark)."""
    drawn = []
    monkeypatch.setattr(style.st, "markdown", lambda body, **kwargs: drawn.append((body, kwargs)))
    style.progress(2 / 3, "Running since 14:02 · 12 of 18 <model> rounds")
    style.progress(None, "Running since 14:02 · getting started")
    (counted, kwargs), (waiting, _) = drawn
    assert kwargs == {"unsafe_allow_html": True}
    assert 'role="progressbar"' in counted and 'aria-valuenow="66.7"' in counted and "width: 66.7%" in counted
    assert "&lt;model&gt;" in counted and "<model>" not in counted
    assert "riseup-progress--waiting" in waiting and "aria-valuenow" not in waiting
    for name in ("riseup-progress__text", "riseup-progress__track", "riseup-progress__fill"):
        assert f".{name}" in style.stylesheet()
