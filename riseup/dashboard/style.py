"""How the app looks: the two palettes, the stylesheet, the brand and the footer.

**Presentation only, and deliberately one module.** Nothing here decides
anything about a dataset or about the data -- those belong in ``riseup/viz/``
and ``riseup/preprocessing/`` respectively. What this
module owns is the part of the app that has no other home: colour, type,
spacing, the wordmark and the funders' acknowledgement.

**The app follows the reader's theme, and the whole page follows with it.** The
reader picks it in Streamlit's own menu -- System, Light or Dark, the menu
:func:`riseup.dashboard.guards.flag_options` shows in viewer mode -- and System,
the default, is the computer's setting. One
palette is not dimmed into the other: :data:`LIGHT` and :data:`DARK` are two
complete looks, each with its own inks, its own page tokens and **its own
wordmark file**. The reason is measurable rather than aesthetic -- to clear a
3:1 contrast ratio against white *and* against the night page
(:data:`DARK`'s ``background``, ``#1E1C19``, relative luminance about 0.012),
an ink's relative luminance has to sit between about 0.14 and 0.30 (WCAG's
``(L1 + 0.05) / (L2 + 0.05)``: the upper bound against white, the lower
against that page), so anything rich enough to look deep by day is invisible
at night. Two files cost 22 KB each and avoid the
compromise entirely. ``tests/dashboard/test_style.py`` measures every ink
against the ground it is actually drawn on, so "readable at night" is a check
rather than a claim.

**Three mechanisms, which are worth different amounts.**

1. :func:`theme_options` returns Streamlit's *own* theme settings -- supported
   API, stable across releases -- as its ``theme.light.*`` / ``theme.dark.*``
   pair, so Streamlit's menu offers both and both are ours. ``theme.base`` is
   deliberately **not** set: pinning it is exactly what stops the app following
   the reader. :mod:`riseup.dashboard.cli` passes these as **flag** options for
   the same reason the bind address is one
   (:func:`riseup.dashboard.guards.flag_options`): a flag beats a user's
   ``~/.streamlit/config.toml``, so an installed copy looks the same on every
   machine rather than inheriting whatever that file happens to carry.
2. :func:`apply` injects ``static/app.css`` *and* the palette of the theme
   Streamlit is showing, read through ``st.context.theme``
   (:func:`active_theme`); where that is unknown, both palettes, as a light
   block with a ``prefers-color-scheme: dark`` override, so the computer's
   setting decides. The sheet itself holds no colour -- it consumes
   ``--riseup-*`` tokens: see :func:`theme_css`. Streamlit does not run the
   script when the theme changes, so :func:`follow_theme` mounts a watcher
   that asks for one run when it does.
3. The sheet reaches Streamlit's internals through ``data-testid`` and
   ``data-baseweb`` selectors, which are not public API and do get renamed.
   **So nothing in it may be load-bearing** -- the failure mode of a renamed
   selector has to be a plainer page, never a missing warning or a leaked
   control.

**Every image is embedded, not linked.** The two wordmarks, and any figure
drawn through :func:`figure`, are inlined as ``data:`` URIs, so the page makes
no request for any of them: the app runs on a laptop and
on a governed VM whose egress is controlled, and a brand asset is not a reason
for either to reach the network. It is also why the stylesheet declares no
webfont. Both wordmarks are **vector**, built from ``static/logo.svg`` (a
hand drawing, in four named groups) by
``scripts/dashboard/build_static_assets.py``, which reads the inks below -- so a
recolour is one edit here and one re-run of that script, and the mark stays
crisp at whatever size a page draws it.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import html
import importlib.metadata as metadata
import importlib.resources as resources
import pathlib
import typing as t

import streamlit as st

#: The app's typeface for body text, labels and controls, as one
#: comma-separated stack: a clean system sans.
#:
#: Unquoted on purpose: CSS accepts a family name as a sequence of identifiers
#: (`Segoe UI` needs no quotes), and Streamlit's `theme.font` takes the same
#: comma-separated form -- so one string serves both and neither can drift from
#: the other. Nothing here is fetched: every name is a font the operating system
#: may already have, and the page falls through the list to `sans-serif` when it
#: does not.
FONT_FAMILY: str = (
    "-apple-system, BlinkMacSystemFont, Segoe UI, Inter, Roboto, Helvetica Neue, "
    "Arial, sans-serif"
)

#: The heading face: a book serif the operating system already has (Charter and
#: Iowan Old Style on macOS, Sitka and Cambria on Windows, Georgia almost
#: everywhere). Headings in a serif over body text in a sans is the hierarchy of
#: a printed journal page: the two faces say "title" and "text" before their
#: sizes do. Passed to Streamlit's own `theme.headingFont`, which reaches every
#: heading it draws, and emitted as `--riseup-serif` for the page's own classes
#: (the home page's standfirst, the footer's acknowledgement).
SERIF_FAMILY: str = (
    "Charter, Bitstream Charter, Iowan Old Style, Sitka Text, Cambria, Georgia, "
    "Times New Roman, serif"
)

#: The code face, for inline code, code blocks and paths: the system's own
#: monospace first. Passed to Streamlit's `theme.codeFont` and emitted as
#: `--riseup-mono` for the page's own classes.
MONO_FAMILY: str = (
    "ui-monospace, SF Mono, SFMono-Regular, Menlo, Cascadia Mono, Consolas, "
    "Liberation Mono, monospace"
)

#: How round a corner is: barely. A printed page has square corners, and a
#: control that is a pill reads as an app rather than a document. Streamlit's
#: `theme.baseRadius` takes it, so its own widgets, cards and tables agree with
#: the sheet's `--riseup-radius`.
RADIUS: str = "3px"

#: Where the packaged assets live, relative to this package.
_STATIC = "static"
_STYLESHEET = "app.css"


class Tone(t.NamedTuple):
    """One of Streamlit's named colours, in the three forms it draws it in.

    Streamlit colours a message (``st.success``, ``st.info``, ``st.warning``,
    ``st.error``) with a ``<name>BackgroundColor`` and a ``<name>TextColor``,
    and coloured words in markdown (``:green[Done]``, ``:orange[To choose]``)
    with the text colour on the page itself. So the text colour has to read on
    both grounds: the tone's own and the page's.
    """

    #: The colour itself, for marks that are not words (an icon, a bar).
    main: str
    #: Words in this colour, on the page or on the tone's own ground.
    text: str
    #: The wash behind a message of this kind.
    background: str


class Tones(t.NamedTuple):
    """The seven named colours Streamlit lets a theme set, each a :class:`Tone`.

    The four message kinds read from four of them: success from ``green``,
    info from ``blue``, warning from ``yellow``, error from ``red``.
    """

    red: Tone
    orange: Tone
    yellow: Tone
    green: Tone
    blue: Tone
    violet: Tone
    gray: Tone


@dataclasses.dataclass(frozen=True)
class Palette:
    """One complete look: three wordmark inks, the page tokens, and a logo file.

    Every colour the app draws is on this dataclass. A colour that is not here
    is one typed into a layout, which is how two shades of the same intent end
    up a few hex digits apart.

    **The look is a printed page.** Ink on paper by day, paper-coloured type on
    a warm charcoal by night; rules rather than boxes between sections; and one
    colour beyond the ink -- the sun's orange, taken deep enough to carry words
    -- for what is active or what acts: the open tab, the step on screen, the
    primary button, a link.

    Attributes
    ----------
    name : str
        ``"light"`` or ``"dark"`` -- Streamlit's own names for the two themes,
        used to build its ``theme.<name>.*`` configuration keys.
    ink_deep, ink_mid, ink_accent : str
        The wordmark's three inks: the navy of the lettering, the steel blue of
        the signal (the trace, the waves and the rising arrow), and the amber of
        the sun and its rays. They belong to the mark and are not restyled with
        the page. The page reuses them under the same three names
        (``--riseup-deep``, ``--riseup-mid``, ``--riseup-accent``): inline code
        takes the steel blue, and a hovered link's underline the amber.
    background, surface, canvas : str
        The page (the paper), a field on it a shade lighter (a text box, a
        dropdown), and a recessed wash a shade darker (a table's header, a code
        block).
    text, muted : str
        Body text (the ink), and the quieter text beside it.
    line, rule : str
        A hairline, the decoration between sections, and a rule firm enough to
        outline a control: a text box or a secondary button has to be found by
        its edge, which asks 3:1 of the ground rather than a hairline's whisper.
    primary, link : str
        Streamlit's accent -- widgets, focus rings, the open tab's underline, a
        primary button -- and its link colour: both the sun's orange, taken deep
        enough to carry words. Streamlit writes a primary button's label in
        white, so the primary has to hold white text as well as clear its
        ground.
    code_tint : str
        The wash behind inline code, as ``rgba`` so it tints what is behind it
        rather than blocking it.
    tones : Tones
        Streamlit's seven named colours, which its messages and coloured words
        are drawn in: muted towards the paper's warmth, each text colour
        readable on its own wash and on the page.
    figure_ground : str
        The card :func:`figure` draws a supplied image on -- **white in both
        looks**. A figure in black line art over pastel fills, as the workflow
        diagram is, would lose every outline and label on a dark page if its
        background were transparent, while its fills floated. A figure that
        does not travel with its own ground gets one.
    logo : str
        The wordmark file for this palette, named for the ground it sits on
        rather than for the colour it is, because that is the question the
        caller is answering.
    """

    name: str
    ink_deep: str
    ink_mid: str
    ink_accent: str
    background: str
    surface: str
    canvas: str
    text: str
    muted: str
    line: str
    rule: str
    primary: str
    link: str
    code_tint: str
    tones: Tones
    figure_ground: str
    logo: str

    def css_variables(self) -> str:
        """This palette as custom-property declarations for the sheet to read.

        The heading face rides along (``--riseup-serif``, :data:`SERIF_FAMILY`):
        it is the same in both looks, and declaring it with the colours keeps
        every token the sheet reads in the one block it is handed.
        """
        pairs = {
            "deep": self.ink_deep,
            "mid": self.ink_mid,
            "accent": self.ink_accent,
            "paper": self.background,
            "surface": self.surface,
            "canvas": self.canvas,
            "ink": self.text,
            "muted": self.muted,
            "line": self.line,
            "rule": self.rule,
            "primary": self.primary,
            "link": self.link,
            "code-tint": self.code_tint,
            "figure": self.figure_ground,
            "serif": SERIF_FAMILY,
        }
        return " ".join(f"--riseup-{key}: {value};" for key, value in pairs.items())


#: The daytime look: ink on a warm off-white paper. The paper is as warm as the
#: wordmark allows -- the sun's amber is a graphic ink at 3:1 on its ground, and
#: a deeper cream would take it under. Body text is a warm near-black (16.5:1),
#: its quieter neighbour a warm grey (6.1:1). The accent is the sun's orange
#: taken deep, to a burnt amber that holds a white label at 5.3:1 and reads as
#: text on the paper at 5.1:1; links are a shade deeper still (6.5:1).
LIGHT = Palette(
    name="light",
    ink_deep="#0F2D4A",
    ink_mid="#2B5C8A",
    ink_accent="#CE7C00",
    background="#FCF9F3",
    surface="#FFFEFB",
    canvas="#F3EEE4",
    text="#1D1A16",
    muted="#665E54",
    line="#E4DCCD",
    rule="#958A7A",
    primary="#A35800",
    link="#8C4A00",
    code_tint="rgba(29, 26, 22, 0.055)",
    tones=Tones(
        red=Tone("#B3402F", "#8C2B1E", "#F6E2DC"),
        orange=Tone("#C4690F", "#8C4A00", "#F7E6D2"),
        yellow=Tone("#B8870D", "#6B4B00", "#F6ECCF"),
        green=Tone("#3F7A48", "#2D5E36", "#E7EEDF"),
        blue=Tone("#3D6D96", "#1F4A70", "#E4EBF1"),
        violet=Tone("#6E5A9C", "#56437F", "#ECE6F1"),
        gray=Tone("#8A8176", "#5F584E", "#EDE8DF"),
    ),
    figure_ground="#FFFFFF",
    logo="logo-on-light.svg",
)

#: The night look, a reading mode: paper-coloured type on a warm charcoal, not
#: the daytime page inverted. Body text is a warm off-white (13.8:1), its quieter
#: neighbour 6.8:1. The primary is the same burnt amber, a touch brighter:
#: Streamlit writes a primary button's label in white, which caps how light it
#: may go (4.7:1 for the label), and it still clears the charcoal at 3.6:1 as a
#: mark. Words in the accent take a soft amber instead (links, 9.2:1), and the
#: sheet keeps the open tab's label in the ink, with the orange under it.
DARK = Palette(
    name="dark",
    ink_deep="#E8EEF4",
    ink_mid="#8FB3CF",
    ink_accent="#F6B73C",
    background="#1E1C19",
    surface="#24221E",
    canvas="#2B2824",
    text="#EDE7DD",
    muted="#ABA396",
    line="#3A3530",
    rule="#7D7468",
    primary="#B05E00",
    link="#EDB462",
    code_tint="rgba(237, 231, 221, 0.08)",
    tones=Tones(
        red=Tone("#DD7B69", "#F1AFA2", "#38221E"),
        orange=Tone("#E28E3C", "#EFB173", "#35261A"),
        yellow=Tone("#D6A63E", "#EACB7E", "#312917"),
        green=Tone("#7EAF86", "#A9D0AF", "#232B22"),
        blue=Tone("#7FA6CA", "#AFCBE4", "#1F262E"),
        violet=Tone("#A693D3", "#C6B8E8", "#29252F"),
        gray=Tone("#999084", "#B5AD9F", "#2C2925"),
    ),
    figure_ground="#FFFFFF",
    logo="logo-on-dark.svg",
)

#: Both looks, by the name Streamlit gives each theme.
PALETTES: dict[str, Palette] = {palette.name: palette for palette in (LIGHT, DARK)}

class Funder(t.NamedTuple):
    """One sentence of the funders' acknowledgement: whom it names, where to read about them, and the sentence."""

    #: The name, as the sentence says it.
    name: str
    #: Their own site, which the footer links the name to.
    url: str
    #: The sentence, with ``{name}`` where the name goes.
    words: str


#: Who paid for this, where to read about them, and the sentence crediting
#: each, in order: the footer of every page and the Contact tab say them
#: (:func:`acknowledgement`).
#:
#: A funder acknowledgement is a grant condition and an honesty requirement,
#: not decoration, so it is a constant here rather than a string typed into a
#: layout -- one definition, and a link that cannot drift between pages. The
#: line opens with the grant's own words, exactly: what uses RISE UP's
#: outputs says "Funded by Wellcome". It goes on to name the prize and the
#: partner that delivers it, in the words that partner agreed to in writing
#: (it is named only with its consent): "Funded by Wellcome Mental Health Data
#: Prize UK (2026), delivered by Social Finance."
FUNDERS: tuple[Funder, ...] = (
    Funder("Wellcome", "https://wellcome.org/",
           "Funded by {name} Mental Health Data Prize UK (2026),"),
    Funder("Social Finance", "https://www.socialfinance.org.uk/", "delivered by {name}."),
)

#: The line under the wordmark on the home page. Not in the header: a sentence
#: repeated above every tab stops being read after the first one.
BANNER: str = "An open-source platform for research with wearable data"

#: The copyright line, on the right of every footer: the year, the holder, the
#: version and the licence, as ``LICENSE`` and the README state them. The year is a
#: constant rather than today's date -- a footer that changes on its own is worse
#: than one bumped at a release -- and the version comes from the installed
#: package, so it cannot drift from ``pyproject.toml``.
COPYRIGHT_YEAR: str = "2026"
COPYRIGHT_HOLDER: str = "Imperial College London"
LICENCE: str = "CC BY 4.0"


def version() -> str:
    """The installed package version, or ``"0.1"`` if it cannot be read.

    A dashboard run from a source checkout that was never installed still has a
    footer, and a missing version is not a reason to fail a page.
    """
    try:
        return metadata.version("riseup")
    except metadata.PackageNotFoundError:
        return "0.1"


def imprint() -> str:
    """The right-hand footer line."""
    return " · ".join(_imprint_parts())


def _imprint_parts() -> tuple[str, str, str]:
    """The holder, the version and the licence. The footer keeps each on one line, so a narrow window breaks the line
    between two of them and never inside one ("CC BY" above "4.0")."""
    return f"© {COPYRIGHT_YEAR} {COPYRIGHT_HOLDER}", f"RISE UP v{version()}", LICENCE


def theme_options() -> dict[str, str]:
    """Streamlit theme settings, for :func:`streamlit.web.bootstrap.run`.

    Both palettes, under Streamlit's ``theme.light.*`` and ``theme.dark.*``
    keys, plus the settings that belong to neither: the three faces and the
    corner radius. ``theme.base`` is absent on purpose: setting it pins the app
    to a single theme, and the point is to follow the reader.

    Inline code is given the signal's ink here as well as in the sheet:
    Streamlit draws it in its own green unless told otherwise, and its rule
    outranks the sheet's ``code`` rule, so without ``codeTextColor`` the
    sheet's colour never shows.

    The tones go through Streamlit's own named colours rather than the sheet,
    because that is where its messages and coloured words read them: a
    warning's wash and words are ``yellowBackgroundColor`` and
    ``yellowTextColor`` whatever the stylesheet says. A table drawn by
    ``st.dataframe`` is a canvas the sheet cannot reach either, so its header
    wash and rules are set here too.

    Returns
    -------
    dict
        A fresh dictionary, so a caller composing flag options cannot mutate
        anything this module holds.
    """
    options: dict[str, str] = {
        "theme.font": FONT_FAMILY,
        "theme.headingFont": SERIF_FAMILY,
        "theme.codeFont": MONO_FAMILY,
        "theme.baseRadius": RADIUS,
    }
    for palette in PALETTES.values():
        key = f"theme.{palette.name}."
        options.update(
            {
                f"{key}primaryColor": palette.primary,
                f"{key}backgroundColor": palette.background,
                f"{key}secondaryBackgroundColor": palette.canvas,
                f"{key}textColor": palette.text,
                f"{key}linkColor": palette.link,
                f"{key}codeTextColor": palette.ink_mid,
                f"{key}codeBackgroundColor": palette.canvas,
                f"{key}borderColor": palette.line,
                f"{key}dataframeBorderColor": palette.line,
                f"{key}dataframeHeaderBackgroundColor": palette.canvas,
            }
        )
        for colour, tone in palette.tones._asdict().items():
            options.update(
                {
                    f"{key}{colour}Color": tone.main,
                    f"{key}{colour}TextColor": tone.text,
                    f"{key}{colour}BackgroundColor": tone.background,
                }
            )
    return options


def active_theme() -> str | None:
    """The theme Streamlit is showing this reader, ``"light"`` or ``"dark"``,
    or ``None`` when it has not said.

    Read from ``st.context.theme``, which the browser reports with every script
    run: the theme the reader picked in Streamlit's own menu, or, under its
    default "System", the computer's setting. ``None`` outside a script run, on
    a Streamlit too old to have ``st.context.theme``, and for any type that
    names no palette here -- each of which :func:`theme_css` answers with both
    palettes and the computer's setting, so a theme that cannot be read costs
    the reader nothing.
    """
    try:
        kind = st.context.theme.type
    except AttributeError:
        return None
    return kind if kind in PALETTES else None


def theme_css(theme: str | None = None) -> str:
    """The page tokens: the palette of ``theme``, or both behind a media query.

    ``theme`` is :func:`active_theme`'s answer. When it names a palette, the page
    takes that palette alone, so the sheet follows the theme the reader picked
    in Streamlit's menu even where it differs from the computer's.

    When it does not (``None``: outside a script run, or a Streamlit that
    reports no theme), the page carries both: the light block and a
    ``prefers-color-scheme: dark`` override, so the browser picks by the
    computer's setting -- the signal Streamlit itself follows under "System",
    its default, since no theme is pinned (:func:`theme_options`).

    The browser reports the theme only when it asks for a script run, and
    picking one in the menu asks for none (Streamlit 1.63), nor does the
    computer switching under "System"; :func:`follow_theme`'s watcher asks for
    that run. Where it cannot, the page's own colours -- the wordmark,
    headings, prose and panels -- keep the previous theme's until the reader's
    next click, while Streamlit's own text and widgets switch at once.
    """
    font = f":root {{ --riseup-font: {FONT_FAMILY}; --riseup-mono: {MONO_FAMILY}; }}\n"
    palette = PALETTES.get(theme or "")
    if palette is not None:
        return font + f":root {{ {palette.css_variables()} }}"
    return (
        font
        + f":root {{ {LIGHT.css_variables()} }}\n"
        + "@media (prefers-color-scheme: dark) {\n"
        + f"  :root {{ {DARK.css_variables()} }}\n"
        + "}"
    )


#: The theme watcher's name, as Streamlit registers it, and its key on the page.
WATCHER: str = "riseup_theme_watcher"

#: The watcher's script, run in the reader's browser and fetching nothing.
#:
#: Streamlit calls it when the watcher is drawn and again whenever the theme
#: changes. It reads the page's background from ``--st-background-color``, the
#: theme variable Streamlit documents for its components, classifies it, and
#: when that disagrees with the theme the script last read (``data.theme``) it
#: sends one ``theme`` event, which runs the script. ``asked`` is the loop
#: guard: one mismatch, one run, however often the script is called with it,
#: cleared once the two agree again. It asks nothing when the script read no
#: theme, or when the background cannot be read.
WATCHER_JS: str = """
let asked = null;
const kind = (value) => {
  const hex = value.trim().match(/^#([0-9a-f]{6})$/i);
  const rgb = hex ? [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16))
                  : (value.match(/[0-9.]+/g) || []).slice(0, 3).map(Number);
  if (rgb.length !== 3 || rgb.some(Number.isNaN)) return null;
  return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 127.5 ? "light" : "dark";
};
export default function ({ data, parentElement, setTriggerValue }) {
  const told = data && data.theme;
  const host = parentElement.host || parentElement;
  const shown = kind(getComputedStyle(host).getPropertyValue("--st-background-color"));
  if (shown === told) asked = null;
  if (!told || !shown || shown === told || asked === `${told}>${shown}`) return;
  asked = `${told}>${shown}`;
  setTriggerValue("theme", shown);
}
"""


def _theme_changed() -> None:
    """The watcher's ``theme`` event: nothing to do but the script run it causes."""


def follow_theme() -> None:
    """Mount the watcher that runs the script when the reader's theme changes.

    Picking a theme in Streamlit's menu, or the computer switching under
    "System", repaints Streamlit's own page at once but runs no script, so
    ``st.context.theme`` -- and with it :func:`theme_css` and the wordmark --
    would wait for the reader's next click. The watcher, an
    ``st.components.v2`` component with no markup, is told the theme this run
    read and asks for one run when the page shows another (:data:`WATCHER_JS`).

    **Nothing hangs on it.** Where ``st.components.v2`` is missing, or Streamlit
    stops calling the watcher on a theme change, the page follows at the next
    click instead, as :func:`theme_css` says; no value the watcher sends is
    read. Registered on every run because registration belongs to the running
    server, and an identical definition registers silently.
    """
    try:
        from streamlit.components import v2 as components
    except ImportError:
        return
    watcher = components.component(WATCHER, js=WATCHER_JS)
    watcher(key=WATCHER, data={"theme": active_theme()}, on_theme_change=_theme_changed)


def stylesheet() -> str:
    """The packaged stylesheet, which holds structure and no colour.

    Read through :mod:`importlib.resources` rather than from a path relative to
    ``__file__``, so it is found in a wheel, a zip import and an editable
    install alike.

    Deliberately **not** cached, unlike the wordmark: 19 KB per script run is
    free, and caching it would mean an edit to the sheet did not show up until
    the server was restarted -- which is precisely the loop someone adjusting it
    is in.
    """
    return (
        resources.files(__package__)
        .joinpath(_STATIC)
        .joinpath(_STYLESHEET)
        .read_text("utf-8")
    )


#: The media type of each packaged image kind. An extension this does not name
#: is one nothing here knows how to embed, and the encoder says so rather than
#: labelling it as something it is not -- a wrong media type is a picture that
#: silently does not draw.
_MEDIA_TYPES: dict[str, str] = {".png": "image/png", ".svg": "image/svg+xml"}


@functools.lru_cache(maxsize=4)
def image_data_uri(filename: str) -> str:
    """One packaged image as a ``data:`` URI, encoded once per process.

    Base64 for both kinds, vector included: an SVG holds ``#`` and ``<``, which
    a plain ``data:`` URI would need percent-encoding for anyway, and base64
    cannot be broken by a character the artwork happens to contain.
    """
    suffix = pathlib.PurePosixPath(filename).suffix.lower()
    if suffix not in _MEDIA_TYPES:
        raise ValueError(
            f"{filename}: no media type known for {suffix!r}; add one to "
            "_MEDIA_TYPES before packaging an image of this kind."
        )
    payload = (
        resources.files(__package__).joinpath(_STATIC).joinpath(filename).read_bytes()
    )
    media = _MEDIA_TYPES[suffix]
    return f"data:{media};base64," + base64.b64encode(payload).decode("ascii")


def apply() -> None:
    """Inject the stylesheet and the palette of the theme in force. Call once, at the top."""
    # The palettes go *after* the sheet. Both are `:root` blocks of equal
    # specificity, so the later one wins -- put the sheet's fallbacks second and
    # they quietly override the palette, which is a light-coloured form panel on
    # a dark page and no error anywhere.
    st.markdown(
        f"<style>{stylesheet()}\n{theme_css(active_theme())}</style>",
        unsafe_allow_html=True,
    )


def header() -> None:
    """The brand block: the wordmark, centred, over the masthead rule.

    Deliberately wordless. What the platform is belongs on the home page, where
    a reader looks for it once, rather than above every tab where it becomes
    furniture. The wordmark is the one for the theme in force
    (:func:`active_theme`), drawn with no class that hides it; where the theme
    is unknown both are in the markup, each with its modifier class, and the
    stylesheet shows one by the computer's setting, as :func:`theme_css` does
    the palette. An inlined SVG costs ~30 KB of base64 on a page served from the
    reader's own machine, and does not go soft on a retina display.
    """
    theme = active_theme()
    if theme is not None:
        marks = (f'<img class="riseup-brand__logo" '
                 f'src="{image_data_uri(PALETTES[theme].logo)}" alt="RISE UP" />')
    else:
        marks = "\n".join(
            f'<img class="riseup-brand__logo riseup-brand__logo--{palette.name}" '
            f'src="{image_data_uri(palette.logo)}" alt="RISE UP" />'
            for palette in PALETTES.values()
        )
    st.markdown(
        f"""
        <div class="riseup-brand">
          <h1 class="riseup-visually-hidden">RISE UP</h1>
          {marks}
        </div>
        <div class="riseup-rule"></div>
        """,
        unsafe_allow_html=True,
    )


def figure(filename: str, alt: str) -> None:
    """Draw a packaged image on its own card, centred.

    The card is white in both themes (:class:`Palette`), because a supplied
    figure carries its own background, and line art would not survive having it
    removed.

    No page calls it for now: the workflow diagram it was written for is off
    Home, and not packaged, until it is redrawn without the parts not built.
    Bringing it back is three edits: the image in ``pyproject.toml``'s package
    data, its name in :func:`assets`, and one call to this from
    ``tabs/home.render``.
    """
    st.markdown(
        f"""
        <figure class="riseup-figure">
          <img src="{image_data_uri(filename)}" alt="{alt}" />
        </figure>
        """,
        unsafe_allow_html=True,
    )


def prose(markdown: str) -> None:
    """Markdown (lists, links, code) as wide as the page's other blocks.

    Prose runs the width of the page's warnings and tables, so the sections of a
    page line up.
    """
    st.markdown(markdown)


def acknowledgement(*, links: bool) -> str:
    """The funders' acknowledgement as one line: each of :data:`FUNDERS`'
    sentences in turn, its name a link opening in a new tab where ``links``,
    plain text otherwise (for a page that renders no HTML). **Pure.**
    """

    def named(funder: Funder) -> str:
        if not links:
            return funder.name
        return (f'<a href="{funder.url}" target="_blank" '
                f'rel="noopener noreferrer">{funder.name}</a>')

    return " ".join(funder.words.format(name=named(funder)) for funder in FUNDERS)


def footer() -> None:
    """The funders' acknowledgement, at the foot of every page.

    Drawn outside the tab container, so it sits below whichever tab is open
    rather than being repeated inside each of them. The theme watcher
    (:func:`follow_theme`) is mounted after it, the last element of every page:
    its element has no height, but Streamlit puts a gap before each element,
    which at the top of the page would push the wordmark down.
    """
    note = " · ".join(f"<span>{part}</span>" for part in _imprint_parts())
    st.markdown(
        f"""
        <div class="riseup-footer">
          <div class="riseup-footer__funders">{acknowledgement(links=True)}</div>
          <div class="riseup-footer__note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    follow_theme()


def progress(fraction: float | None, text: str) -> None:
    """A running job's bar, in the page's own type and palette: ``text`` over a thin track filled to ``fraction``
    (0 to 1), or, where nothing is counted yet (``None``), a short mark moving along the track.

    Drawn as markup the stylesheet sets (``.riseup-progress``), not as ``st.progress``, so the bar takes the
    page's ink, rule and accent rather than Streamlit's own look. It carries ``role="progressbar"`` and its value for
    a screen reader; the moving mark keeps still for a reader who asked for less motion. Every job's bar is this one:
    a build on Preprocess, an experiment, a reading, an explanation, a comparison, a demo."""
    words = html.escape(text)
    if fraction is None:
        value, width, kind = "", "", " riseup-progress--waiting"
    else:
        share = round(100 * min(1.0, max(0.0, fraction)), 1)
        value, width, kind = f' aria-valuenow="{share:g}"', f' style="width: {share:g}%"', ""
    st.markdown(
        f'<div class="riseup-progress{kind}" role="progressbar" aria-valuemin="0" aria-valuemax="100"{value} '
        f'aria-valuetext="{words}"><div class="riseup-progress__text">{words}</div>'
        f'<div class="riseup-progress__track"><div class="riseup-progress__fill"{width}></div></div></div>',
        unsafe_allow_html=True,
    )


#: How a results table marks its rows (:func:`marked_table`): the best model bold, its tick green, a trivial
#: baseline's row shaded. Colours that read on the light and the dark theme alike, since a table's cells take
#: inline styles and cannot follow the stylesheet's ``prefers-color-scheme``.
BEST_STYLE: str = "font-weight: 700"
BEST_MARK_STYLE: str = "color: #2E9E4A; font-weight: 700"
BASELINE_STYLE: str = "background-color: rgba(127, 127, 127, 0.14); font-style: italic"
#: The decimals a marked table shows its scores to, as the page's sentences say them; the same as a number column's
#: format, for a table not marked.
SCORE_DECIMALS: int = 3
SCORE_FORMAT: str = f"%.{SCORE_DECIMALS}f"


def marked_table(frame: t.Any, *, best: t.Any, baseline: t.Any, mark_column: str = "best") -> t.Any:
    """``frame`` as a pandas ``Styler``: the rows where ``best`` holds in :data:`BEST_STYLE`, their
    ``mark_column`` cell in :data:`BEST_MARK_STYLE`, the rows where ``baseline`` holds in :data:`BASELINE_STYLE`.

    ``best`` and ``baseline`` are boolean sequences aligned with ``frame``'s rows (``viz.views.results.best_rows``,
    ``baseline_rows``): which rows to mark is decided there, only how they look here.
    """
    best_flags, baseline_flags = list(best), list(baseline)
    columns = list(frame.columns)

    def row_style(row: t.Any) -> list[str]:
        i = frame.index.get_loc(row.name)
        if best_flags[i]:
            return [BEST_MARK_STYLE if c == mark_column else BEST_STYLE for c in columns]
        if baseline_flags[i]:
            return [BASELINE_STYLE] * len(columns)
        return [""] * len(columns)

    # A Styler shows six decimals by default; the page's sentences say three.
    return frame.style.apply(row_style, axis=1).format(precision=SCORE_DECIMALS, na_rep="")


#: The narrow columns of a results table (``viz.views.results.headline_table``): each one's header and width in
#: pixels, kept small so the text columns beside them (the model, what it is, the choice) have the page's width; the
#: table still stretches to the page. The score's header is *score*, since the heading above names the metric (its
#: name is the column's tooltip); the interval reads *interval* … *to*, and the interval across the held-out parts
#: beside it (``viz.views.results.ACROSS_PARTS_COLUMNS``) *across the parts* … *to*.
RESULTS_COLUMNS: dict[str, tuple[str | None, int]] = {
    "best": (None, 44), "interval from": ("interval", 72), "to": (None, 60),
    "across the parts from": ("across the parts", 110), "across the parts to": ("to", 60), "people": (None, 64),
}
RESULTS_SCORE_COLUMN: tuple[str, int] = ("score", 76)


def results_columns(score_column: str, *, columns: t.Iterable[str]) -> dict[str, t.Any]:
    """The ``column_config`` of a results table whose score is in ``score_column`` (:data:`RESULTS_COLUMNS`,
    :data:`RESULTS_SCORE_COLUMN`), for the ``columns`` it shows. Only how it looks: the frame keeps its columns'
    names."""
    label, width = RESULTS_SCORE_COLUMN
    present = set(columns)
    config = {name: st.column_config.Column(header, width=px) for name, (header, px) in RESULTS_COLUMNS.items()
              if name in present}
    config[score_column] = st.column_config.Column(label, width=width, help=score_column)
    return config


#: The width in pixels of a table's held-out part column, wide enough for its row of the reading over every part
#: (``viz.views.results.POOLED_PART``, *mean over the parts*): a table sizes a column to its cells but sets aside one
#: far wider than the rest, so beside the parts' numbers those words were cut short.
PART_COLUMN_WIDTH: int = 150


def numbers_right(columns: t.Iterable[str]) -> dict[str, t.Any]:
    """The ``column_config`` aligning right the text columns named, numbers a table holds as text
    (``viz.views.results.NUMBERS_AS_TEXT``), so they line up with the counts beside them as numbers do. Only how they
    look: an empty cell stays empty."""
    return {name: st.column_config.TextColumn(alignment="right") for name in columns}


def part_column(name: str) -> dict[str, t.Any]:
    """The ``column_config`` of a held-out part column ``name`` (:data:`PART_COLUMN_WIDTH`)."""
    return {name: st.column_config.Column(width=PART_COLUMN_WIDTH)}


def assets() -> t.Iterator[t.Any]:
    """Every packaged asset the app needs, for a test to check they ship."""
    root = resources.files(__package__)
    yield root.joinpath(_STATIC).joinpath(_STYLESHEET)
    for palette in PALETTES.values():
        yield root.joinpath(_STATIC).joinpath(palette.logo)
