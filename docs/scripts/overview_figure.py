"""Draw what RISE UP does at a glance: from a study's data, through the canonical tables, to the results.

Makes ``docs/user-guide/img/overview.svg``, shown on the documentation's home page and in the README, and
the same file at ``riseup/dashboard/static/overview.svg``, which the dashboard's Home tab shows. PyPI's
page of each release shows the README, with the figure from its address on GitHub, so the first file
keeps its place. It is a drawing of the software and not of data, so it needs no dataset and can be
rebuilt by anyone::

    python docs/scripts/overview_figure.py

The file carries its own light background, so it reads the same on a light page and on a dark one. Text
stays text, in whatever plain font the reader's computer has, so every line leaves room to be wider.
What is still to come, or under development, is drawn dashed and says so.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
OUTPUTS = (REPOSITORY / "docs" / "user-guide" / "img" / "overview.svg",
           REPOSITORY / "riseup" / "dashboard" / "static" / "overview.svg")

WIDTH, HEIGHT = 1124, 520
FONT = "Inter, 'Helvetica Neue', Helvetica, Arial, 'Segoe UI', sans-serif"

PAPER, EDGE = "#FFFEFB", "#E4DCCD"
INK, MUTED = "#1D1A16", "#5F584E"
RULE, HEAD, ASIDE = "#B8AE9F", "#958A7A", "#958A7A"
NAVY, BLUE, ORANGE, RUST = "#0F2D4A", "#2B5C8A", "#CE7C00", "#A35800"

TITLE = "What RISE UP does, from a study's data to its results"
DESCRIPTION = (
    "Raw recordings from an Axivity, an Empatica E4 or an Empatica EmbracePlus are processed; tables made from any "
    "other device are checked; a consumer device's own summaries, such as a Fitbit's, will be mapped in a later "
    "release. All become the canonical tables, one common format whatever the device, from which features are computed "
    "over windows of days. What is known about each person, such as diagnosis, age or symptom severity, goes into the "
    "study design. Together they lead to the analyses: classification, regression and clustering, by classical models, "
    "neural networks and foundation models, and online novelty detection, under development. In the results, every "
    "model is compared with the others and with chance, and the chosen one is kept, ready to apply to new data."
)


# --- the pieces -----------------------------------------------------------------------------------------------------


def text(x: float, y: float, lines: str | list[str], size: float = 14, colour: str = MUTED, weight: int = 400,
         anchor: str = "start") -> str:
    """Lines of text, the first one's baseline at ``y``."""
    lines = [lines] if isinstance(lines, str) else lines
    spans = "".join(f'<tspan x="{x:g}" dy="{0 if i == 0 else size * 1.3:.4g}">{escape(words)}</tspan>'
                    for i, words in enumerate(lines))
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" font-weight="{weight}" fill="{colour}" '
            f'text-anchor="{anchor}">{spans}</text>')


def stroke(d: str, colour: str = RULE, width: float = 1.6, dashed: bool = False, arrow: bool = False) -> str:
    """A drawn path, dashed for what is to come or under development, with an arrowhead where it leads somewhere."""
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    head = ' marker-end="url(#head)"' if arrow else ""
    return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" '
            f'stroke-linecap="round"{dash}{head}/>')


def circle(x: float, y: float, r: float, fill: str = "none", colour: str = "none", width: float = 1.7,
           dashed: bool = False) -> str:
    dash = ' stroke-dasharray="4 3"' if dashed else ""
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{fill}" stroke="{colour}" stroke-width="{width}"{dash}/>'


def rectangle(x: float, y: float, w: float, h: float, r: float, fill: str = "none", colour: str = "none",
              width: float = 1.7) -> str:
    return (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}" stroke="{colour}" '
            f'stroke-width="{width}"/>')


# --- the icons, each drawn in a square of 44 whose corner is at (x, y) ----------------------------------------------


def strap(x: float, y: float, colour: str) -> str:
    return stroke(f"M{x + 15:g} {y + 12:g} L{x + 17:g} {y + 2:g} H{x + 27:g} L{x + 29:g} {y + 12:g} "
                  f"M{x + 15:g} {y + 32:g} L{x + 17:g} {y + 42:g} H{x + 27:g} L{x + 29:g} {y + 32:g}", colour, 1.7)


def recorder(x: float, y: float) -> str:
    """A research device on its strap, a signal on its face."""
    return (rectangle(x + 12, y + 12, 20, 20, 5, colour=BLUE) + strap(x, y, BLUE)
            + stroke(f"M{x + 15.5:g} {y + 22:g} l3 0 l2 -5 l3 9 l2 -4 l3 0", BLUE, 1.4))


def watch(x: float, y: float) -> str:
    """A watch, in grey: no released version reads one yet."""
    return (circle(x + 22, y + 22, 11.5, colour=ASIDE) + strap(x, y, ASIDE)
            + stroke(f"M{x + 22:g} {y + 15.5:g} V{y + 22:g} L{x + 26.5:g} {y + 24.5:g}", ASIDE, 1.5))


def table(x: float, y: float, w: float, h: float, rows: int, columns: int, colour: str, width: float,
          headed: bool = False) -> str:
    """A table; ``headed``, its first row filled."""
    row = h / rows
    parts = [f'<path d="M{x:g} {y + 5:g} a5 5 0 0 1 5 -5 h{w - 10:g} a5 5 0 0 1 5 5 v{row - 5:g} h{-w:g} z" '
             f'fill="{colour}"/>' if headed else "", rectangle(x, y, w, h, 5, colour=colour, width=width)]
    parts += [stroke(f"M{x:g} {y + row * i:g} h{w:g}", colour, width * 0.75) for i in range(1, rows)]
    top = y + (row if headed else 0)
    parts += [stroke(f"M{x + w * j / columns:g} {top:g} V{y + h:g}", colour, width * 0.75) for j in range(1, columns)]
    return "".join(parts)


def person(x: float, y: float) -> str:
    return circle(x + 22, y + 13, 7.5, colour=BLUE) + stroke(f"M{x + 7:g} {y + 39:g} c0 -20 30 -20 30 0 z", BLUE, 1.7)


def two_groups(x: float, y: float) -> str:
    """Classification: two kinds of point, and the line between them."""
    parts = [stroke(f"M{x + 8:g} {y + 38:g} L{x + 36:g} {y + 6:g}", INK, 1.4, dashed=True)]
    parts += [circle(x + a, y + b, 3, BLUE) for a, b in ((8, 12), (15, 8), (13, 20), (6, 22))]
    parts += [circle(x + a, y + b, 3, colour=ORANGE, width=1.6) for a, b in ((30, 24), (37, 20), (34, 34), (26, 36))]
    return "".join(parts)


def fitted_line(x: float, y: float) -> str:
    """Regression: a line through points."""
    parts = [stroke(f"M{x + 4:g} {y + 4:g} V{y + 40:g} H{x + 41:g}", MUTED, 1.4),
             stroke(f"M{x + 8:g} {y + 34:g} L{x + 38:g} {y + 10:g}", ORANGE, 1.8)]
    parts += [circle(x + a, y + b, 2.7, BLUE) for a, b in ((12, 34), (17, 24), (23, 25), (28, 14), (35, 16))]
    return "".join(parts)


def clusters(x: float, y: float) -> str:
    """Clustering: three groups of points, each ringed."""
    parts = []
    for cx, cy, r, colour, points in ((12, 14, 11, BLUE, ((-4, -3), (3, -2), (0, 4))),
                                      (33, 12, 9, ORANGE, ((-3, -1), (3, -2), (1, 4))),
                                      (24, 34, 9.5, NAVY, ((-3, -2), (3, -1), (0, 3.5)))):
        parts.append(circle(x + cx, y + cy, r, colour=colour, width=1.2, dashed=True))
        parts += [circle(x + cx + a, y + cy + b, 2.3, colour) for a, b in points]
    return "".join(parts)


def change(x: float, y: float) -> str:
    """Novelty detection: a quiet trace, then a different one."""
    return (stroke(f"M{x + 2:g} {y + 28:g} l5 -4 l5 5 l5 -5 l5 4", BLUE, 1.8)
            + stroke(f"M{x + 22:g} {y + 28:g} l4 -20 l5 28 l4 -16 l6 4", ORANGE, 1.8)
            + stroke(f"M{x + 22:g} {y + 4:g} V{y + 40:g}", MUTED, 1.1, dashed=True))


def intervals(x: float, y: float) -> str:
    """Compared: three scores with their intervals, beside the line of chance."""
    parts = [stroke(f"M{x + 16:g} {y + 4:g} V{y + 42:g}", MUTED, 1.1, dashed=True)]
    for i, (middle, half, colour) in enumerate(((34, 7, ORANGE), (28, 8, BLUE), (18, 8, MUTED))):
        parts += [stroke(f"M{x + middle - half:g} {y + 10 + i * 13:g} h{2 * half}", colour, 1.8),
                  circle(x + middle, y + 10 + i * 13, 3.2, colour)]
    return "".join(parts)


def bookmark(x: float, y: float) -> str:
    return stroke(f"M{x + 11:g} {y + 5:g} h22 v34 l-11 -9 l-11 9 z", ORANGE, 1.8)


# --- the figure -----------------------------------------------------------------------------------------------------


def item(x: float, middle: float, icon: str, name: str, lines: list[str], gap: float = 58) -> str:
    """An icon with its name and what is said of it to its right, the words centred on ``middle``."""
    first = middle - len(lines) * 18.5 / 2 + 6
    return icon + text(x + gap, first, name, 17, INK, 650) + text(x + gap, first + 20, lines, 14.5)


def step(x: float, y: float, name: str, lines: str | list[str]) -> str:
    """What RISE UP does along a line: its name above the line, what it covers beneath."""
    return text(x, y - 9, name, 15.5, RUST, 650) + text(x, y + 19, lines)


def outcome(x: float, y: float, icon: str, name: str, lines: list[str]) -> str:
    return icon + text(x, y, name, 17, INK, 650, "middle") + text(x, y + 20, lines, anchor="middle")


def draw() -> str:
    """The figure, as SVG."""
    recordings, consumer, own, known = 66, 168, 270, 410
    left, line_from, tables = 26, 258, 486
    spine, analyses, results = 664, 690, 1046

    # What a study brings, and what is done with it on the way to the tables.
    parts = [
        item(left, recordings, recorder(left, recordings - 22), "Raw recordings",
             ["Axivity, Empatica E4,", "Empatica EmbracePlus"]),
        item(left, consumer, watch(left, consumer - 22), "Consumer devices", ["such as Fitbit", "(in a later release)"]),
        item(left, own, table(left + 4, own - 15, 36, 30, 4, 3, BLUE, 1.6), "Your own tables",
             ["from any other device"]),
        item(left, known, person(left, known - 22), "What is known",
             ["about each person,", "such as diagnosis, age", "or symptom severity"]),
        stroke(f"M{line_from} {recordings} H454 C474 {recordings} 460 {consumer - 14} {tables - 6} {consumer - 14}",
               arrow=True),
        stroke(f"M{line_from} {consumer} H{tables - 6}", dashed=True, arrow=True),
        stroke(f"M{line_from} {own} H454 C474 {own} 460 {consumer + 14} {tables - 6} {consumer + 14}", arrow=True),
        stroke(f"M{line_from} {known} H{spine}"),
        step(line_from + 4, recordings, "Processing", "wear, sleep and each sensor"),
        step(line_from + 4, consumer, "Mapping", "the maker's own summaries"),
        step(line_from + 4, own, "Checks", "every table against its format"),
        step(line_from + 4, known, "Study design",
             ["the research question, the people it is about,", "and who is kept aside to test the models"]),
    ]

    # The tables every device comes to, and the features computed from them.
    centre = tables + 66
    parts += [
        table(tables + 6, 112, 120, 104, 5, 4, NAVY, 2, headed=True),
        text(centre, 242, "Canonical tables", 17.5, INK, 650, "middle"),
        text(centre, 262, ["one common format,", "whatever the device:", "minutes, nights, days"], 14.5,
             anchor="middle"),
        stroke(f"M{centre} 306 V324", arrow=True),
        text(centre, 345, "Features", 15.5, RUST, 650, "middle"),
        text(centre, 364, "over windows of days", anchor="middle"),
        stroke(f"M{tables + 134} 164 H{spine}"),
        stroke(f"M{tables + 140} 340 H{spine}"),
        stroke(f"M{spine} {recordings} V{known}"),
    ]

    # The analyses. Online novelty detection is under development.
    for middle, icon, name, lines, developing in (
            (66, two_groups, "Classification", ["which group?"], False),
            (146, fitted_line, "Regression", ["what number?"], False),
            (226, clusters, "Clustering", ["what groups are there?"], False),
            (390, change, "Online novelty detection", ["when does a person change?", "(under development)"], True)):
        parts += [stroke(f"M{spine} {middle} h18", dashed=developing, arrow=True),
                  item(analyses, middle, icon(analyses, middle - 22), name, lines, gap=54)]
    parts.append(text(analyses + 54, 278, ["by classical models, neural", "networks, foundation models"], colour=RUST))

    # The results.
    parts += [
        stroke("M964 44 q8 0 8 8 V230 q0 8 8 8 q-8 0 -8 8 V424 q0 8 -8 8"),
        text(results, 58, "Results", 15.5, RUST, 650, "middle"),
        outcome(results, 144, intervals(results - 22, 76), "Compared", ["every model,", "with the others", "and with chance"]),
        outcome(results, 332, bookmark(results - 22, 264), "Kept",
                ["the chosen", "model, ready", "to apply to", "new data"]),
        stroke(f"M40 474 H{WIDTH - 40}", EDGE, 1.2),
        text(WIDTH / 2, 499, "In the dashboard, without writing code, or as a Python package", 15, anchor="middle"),
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        f'role="img" aria-labelledby="title description" font-family="{escape(FONT)}">\n'
        f'<title id="title">{escape(TITLE)}</title>\n<desc id="description">{escape(DESCRIPTION)}</desc>\n'
        f'<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" '
        f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{HEAD}"/></marker></defs>\n'
        + rectangle(0.7, 0.7, WIDTH - 1.4, HEIGHT - 1.4, 12, PAPER, EDGE, 1.4) + "\n"
        + "\n".join(parts) + "\n</svg>\n"
    )


def main() -> None:
    for output in OUTPUTS:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(draw(), encoding="utf-8", newline="\n")
        print(f"wrote {output.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    main()
