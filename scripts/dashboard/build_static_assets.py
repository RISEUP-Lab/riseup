#!/usr/bin/env python
"""
Build the dashboard's packaged images from the original artwork.

Two jobs, both of which turn a file a designer produced into one the app can
serve: the **wordmark**, which ships twice because the app follows the reader's
theme, and the **workflow diagram**, which is merely made small enough to
inline. The diagram is not packaged until it is redrawn, and its step runs only
where its original is present.

The app follows the reader's light or dark theme, and **one flat image cannot
serve both**. To clear a 3:1 contrast ratio against white *and* against a dark
page, an ink's relative luminance has to sit between about 0.12 and 0.30 -- a
narrow mid-tone band, which is another way of saying that anything rich enough
to look deep by day is invisible at night. So the wordmark ships twice, the two
files differing only in their inks:

    static/logo-on-light.svg    navy lettering, for a light page
    static/logo-on-dark.svg     lifted inks,    for a dark page

Named for the **ground they sit on**, not for the colour they are, because that
is the question the caller is answering.

The wordmark
------------
Built from ``static/logo.svg``, the source drawing: black, vector, and split
into four named groups -- ``sun`` (the arc), ``rays``, ``wave`` (the trace, the
waves and the rising arrow, one path) and ``wordmark`` (the six letters, the
arrow on the U being part of the U). The colour is **assigned here**, one ink
per group (:data:`ROLES`), and the build refuses rather than guesses if a
group goes missing, a new one appears or a shape sits outside every group.

Each output is written out rather than patched into the source, so it carries
the geometry and nothing else: no editor metadata and no title.

The workflow diagram
--------------------
Resized and quantised, and **its white background is kept**. The diagram is
black line art -- frame, arrows, labels -- over pastel fills, so keying the
white out would leave the fills floating with every outline and label erased on
a dark page. It is therefore drawn on a white card in both themes, which is
what the stylesheet's ``--riseup-figure`` token is for. Revisit when the
diagram itself is redrawn.

The colours are **not defined here**. They come from
``riseup.dashboard.style.LIGHT`` and ``riseup.dashboard.style.DARK``, which are
the same constants the page tokens and the Streamlit theme are built from -- so
a recolour is one edit in one place, then a re-run of this script.

Usage
-----
    uv run python scripts/dashboard/build_static_assets.py --overwrite

Exit codes: 0 written, 1 an output exists and ``--overwrite`` was not given, or
the artwork is missing.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import xml.etree.ElementTree as ET

from PIL import Image

from riseup.dashboard import style

#: The source drawing, kept in the package directory as the provenance of both
#: outputs and never packaged itself (``pyproject.toml`` names the files a wheel
#: carries). Black, four named groups.
ARTWORK = "logo.svg"

#: Which ink each named group of :data:`ARTWORK` is drawn in, as the
#: :class:`riseup.dashboard.style.Palette` field holding it.
#:
#: The source is one black drawing, so nothing in it says which shape is the
#: sun; the group ids do, and this is what each one means. In document order.
ROLES: dict[str, str] = {
    "sun": "ink_accent",  # the arc
    "rays": "ink_accent",  # thirteen rays
    "wave": "ink_mid",  # the trace, the waves and the rising arrow, one path
    "wordmark": "ink_deep",  # R I S E U P; the arrow on the U is the U's own path
}

_SVG = "http://www.w3.org/2000/svg"

#: The workflow diagram: the original, the copy the app would draw, and how wide
#: it is written. The page never draws it above ~1,100 CSS pixels, and the original is
#: 1,580 wide and 355 KB -- which the page would carry as ~470 KB of base64.
DIAGRAM_SOURCE = "workflow-source.png"
DIAGRAM = "workflow.png"
DIAGRAM_WIDTH = 1200
DIAGRAM_COLOURS = 128


def read_groups(source: pathlib.Path) -> tuple[str, dict[str, list[str]]]:
    """The artwork's ``viewBox`` and, per named group, its paths' ``d`` attributes.

    Raises
    ------
    ValueError
        If a group :data:`ROLES` names is missing or empty, if the drawing has a
        named group :data:`ROLES` does not know, or if any path sits outside
        those groups. Each means the artwork was redrawn, and a wordmark with a
        shape in the wrong ink is worse than one that failed to build.
    """
    root = ET.fromstring(source.read_text(encoding="utf-8"))
    view_box = root.get("viewBox")
    if not view_box:
        raise ValueError(f"{source.name} declares no viewBox")

    groups: dict[str, list[str]] = {}
    for element in root.iter(f"{{{_SVG}}}g"):
        name = element.get("id")
        if name is None:
            continue
        if name not in ROLES:
            raise ValueError(
                f"{source.name} has a group {name!r} that ROLES does not name; "
                "decide which ink it takes before rebuilding."
            )
        groups[name] = [path.get("d", "") for path in element.iter(f"{{{_SVG}}}path")]

    missing = [name for name in ROLES if not groups.get(name)]
    if missing:
        raise ValueError(f"{source.name} has no shapes in the group(s) {missing}")
    total = sum(1 for _ in root.iter(f"{{{_SVG}}}path"))
    grouped = sum(len(paths) for paths in groups.values())
    if total != grouped:
        raise ValueError(
            f"{source.name} has {total - grouped} path(s) outside the named groups; "
            "they would be drawn in no ink of ours."
        )
    return view_box, groups


def wordmark(view_box: str, groups: dict[str, list[str]], palette: style.Palette) -> str:
    """The wordmark in one palette's inks, as a complete SVG document."""
    body = "".join(
        f'<g id="{name}" fill="{getattr(palette, ROLES[name])}">'
        + "".join(f'<path d="{d}"/>' for d in groups[name])
        + "</g>"
        for name in ROLES
    )
    return (
        f'<svg xmlns="{_SVG}" viewBox="{view_box}" role="img" aria-label="RISE UP">'
        f"{body}</svg>\n"
    )


def build_diagram(source: pathlib.Path, target: pathlib.Path) -> None:
    """Resize and quantise the workflow diagram, white background and all."""
    diagram = Image.open(source).convert("RGB")
    height = round(DIAGRAM_WIDTH * diagram.size[1] / diagram.size[0])
    diagram = diagram.resize((DIAGRAM_WIDTH, height), Image.LANCZOS)
    diagram.quantize(colors=DIAGRAM_COLOURS, method=Image.MEDIANCUT).save(
        target, optimize=True
    )


def run(args: argparse.Namespace) -> int:
    static = pathlib.Path(style.__file__).parent / "static"
    artwork = static / ARTWORK
    if not artwork.is_file():
        print(f"the artwork is missing: {artwork}")
        return 1

    targets = {palette: static / palette.logo for palette in (style.LIGHT, style.DARK)}
    diagram_source, diagram = static / DIAGRAM_SOURCE, static / DIAGRAM

    # The OVERWRITE guard, before any work.
    existing = [path for path in (*targets.values(), diagram) if path.exists()]
    if existing and not args.overwrite:
        print(
            f"\n{'!' * 70}\n  REFUSING TO OVERWRITE\n"
            + "\n".join(f"    {path}" for path in existing)
            + f"\n  Pass --overwrite to replace them.\n{'!' * 70}"
        )
        return 1

    view_box, groups = read_groups(artwork)
    for palette, target in targets.items():
        target.write_text(wordmark(view_box, groups, palette), "utf-8", newline="\n")
        print(
            f"{target.name:22} {palette.name:5} "
            f"{palette.ink_deep} / {palette.ink_mid} / {palette.ink_accent}  "
            f"{target.stat().st_size / 1024:.0f} KiB"
        )

    if diagram_source.is_file():
        build_diagram(diagram_source, diagram)
        print(f"{diagram.name:22} {diagram.stat().st_size / 1024:.0f} KiB")
    else:
        print(f"no {DIAGRAM_SOURCE}; the diagram was not rebuilt")
    return 0


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing outputs. Without it an existing file stops "
        "the run, so nothing is replaced by accident.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(get_args()))
