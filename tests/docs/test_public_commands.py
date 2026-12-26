"""Each command card agrees with its command's parser.

A command card (``docs/reference/commands/<name>.md``, for ``python -m riseup.run.<name>``) lists
the command's options in tables whose first two columns are Option and Default. These tests read
the parser from ``riseup.run.<name>.build_parser`` and hold the card to it:

- every option of the parser appears on the card, and every option on the card is the parser's;
- each default reads as the parser's: ``required`` for a required option, ``off`` for a flag, the
  value in code format (a list as its items joined by spaces), or words (or a template such as
  ``<Acronym>_E4``) where the parser's default is ``None`` because the value is worked out at run
  time;
- every ``python -m riseup.run.<name> …`` line in a ``bash`` block of any public page parses with
  that command's parser, unless it holds a ``<placeholder>`` or ``[options]``.

They hold what each of these commands prints for ``--help`` too: a short account of what it does, for
the person running it, then its card's address, then examples its own parser takes.

They import the runners and run nothing.
"""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
from pathlib import Path

import pytest

from riseup import docs_site

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
COMMANDS = DOCS / "reference" / "commands"
#: The public track, as ``properdocs.yml`` serves it: the home page, getting started and two folders.
PUBLIC_DIRS = ("index.md", "getting-started.md", "user-guide", "reference")

ROW = re.compile(r"^\|\s*`(--[\w-]+)[^`]*`\s*\|\s*([^|]*?)\s*\|", re.MULTILINE)
FENCE = re.compile(r"^```bash[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
COMMAND_LINE = re.compile(r"^python -m riseup\.run\.(\w+)(\s.*)?$")


def command_cards() -> list[Path]:
    return sorted(COMMANDS.glob("*.md"))


def parser_for(name: str, **modes: bool) -> argparse.ArgumentParser:
    return importlib.import_module(f"riseup.run.{name}").build_parser(**modes)


def _long_option(action: argparse.Action) -> str:
    longs = [s for s in action.option_strings if s.startswith("--")]
    return longs[0] if longs else action.option_strings[0]


def _options(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return {
        _long_option(a): a
        for a in parser._actions  # noqa: SLF001 - argparse has no public list of its actions
        if a.option_strings and not isinstance(a, argparse._HelpAction)  # noqa: SLF001
    }


def _expected_default(action: argparse.Action) -> str | None:
    """The default as the card writes it in code format, or None where words are expected."""
    if action.required:
        return "required"
    if action.nargs == 0:
        return "off"
    default = action.default
    if default is None or default is argparse.SUPPRESS:
        return None
    if isinstance(default, (list, tuple)):
        # An empty list is "none given": the card says so in words, as it does for None.
        return " ".join(str(v) for v in default) or None
    return str(default)


@pytest.mark.parametrize("card", command_cards(), ids=lambda p: p.stem)
def test_card_lists_every_option_with_its_default(card: Path) -> None:
    options = _options(parser_for(card.stem))
    rows = dict(ROW.findall(card.read_text(encoding="utf-8")))
    # A hidden option (an old name still accepted) is not one the card has to list.
    shown = {option for option, action in options.items() if action.help != argparse.SUPPRESS}
    missing = sorted(shown - set(rows))
    unknown = sorted(set(rows) - set(options))
    assert not missing, f"options of the parser not on the card: {missing}"
    assert not unknown, f"options on the card the parser does not have: {unknown}"
    wrong = []
    for option in sorted(set(options) & set(rows)):
        cell, expected = rows[option], _expected_default(options[option])
        if expected == "required":
            ok = cell.startswith("required")
        elif expected == "off":
            ok = cell == "off"
        elif expected is None:
            # Words, or a template such as `<Acronym>_E4`; never a bare value the parser lacks.
            ok = cell != "" and not re.fullmatch(r"`[^`<]*`", cell)
        else:
            ok = f"`{expected}`" in cell
        if not ok:
            wrong.append(f"{option}: card says {cell!r}, parser's default is {options[option].default!r}")
    assert not wrong, "defaults that differ:\n" + "\n".join(wrong)


def _command_lines() -> list[tuple[str, str]]:
    found = []
    paths = [DOCS / d for d in PUBLIC_DIRS]
    for page in sorted(p for path in paths for p in ([path] if path.is_file() else path.rglob("*.md"))):
        for block in FENCE.findall(page.read_text(encoding="utf-8")):
            for line in block.splitlines():
                line = " ".join(line.split())
                if COMMAND_LINE.match(line) and "<" not in line and "[options]" not in line:
                    found.append((page.relative_to(DOCS).as_posix(), line))
    return found


# Each named after its page, so that ``-k getting-started`` selects that page's command lines.
@pytest.mark.parametrize(("page", "line"), _command_lines(), ids=[page for page, _ in _command_lines()])
def test_command_lines_parse(page: str, line: str) -> None:
    name, rest = COMMAND_LINE.match(line).groups()
    parser = parser_for(name)
    parser.exit_on_error = False
    try:
        parser.parse_args(shlex.split(rest or ""))
    except (argparse.ArgumentError, SystemExit) as error:
        pytest.fail(f"{page}: `{line}` does not parse: {error}")


# --- --help: what the command does for its user, then where its card is -------------------------------------

#: The most lines ``--help`` prints before the card's address: what a reader sees without scrolling past it.
HELP_LINES = 25
#: The width argparse wraps to in a terminal of 80 columns. An example command is printed on one line, whatever its
#: length, so that it can be copied.
HELP_WIDTH = 78

#: What belongs in a comment or the developer track, never in ``--help``: reStructuredText, a path into the package's
#: own modules, and the project's own words for what a user calls a dataset folder, an adapter or a device.
DEVELOPER_TEXT = re.compile(
    r"``|:(?:func|data|mod|class):|(?<!:)::(?!:)|(?<![\w./])(?:models|io|tables|windowing|outcomes|viz)/\w+"
    r"|\w+\.py\b|\b(?:runner|slug|canonical store|dataset root|vendor|skdh|OVERWRITE guard)\b", re.IGNORECASE)


def _help_opening(name: str) -> tuple[list[str], str]:
    """What ``--help`` prints before the options, as the lines above the card's address and the address."""
    lines = parser_for(name).description.splitlines()
    return lines[:-3], lines[-1].strip()


@pytest.mark.parametrize("card", command_cards(), ids=lambda p: p.stem)
def test_help_says_what_the_command_does_then_where_its_card_is(card: Path, monkeypatch) -> None:
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE, raising=False)
    lines, address = _help_opening(card.stem)
    assert address == docs_site.docs_url(card.relative_to(DOCS).as_posix())
    assert len(lines) <= HELP_LINES, f"{len(lines)} lines before the card's address"
    assert len(lines[0]) <= HELP_WIDTH and lines[0].endswith(".") and not lines[1], "a one-line summary, then a gap"
    long = [line for line in lines if len(line) > HELP_WIDTH and not line.startswith("  python -m riseup.run.")]
    assert not long, long


@pytest.mark.parametrize("card", command_cards(), ids=lambda p: p.stem)
def test_every_option_says_what_it_does_and_no_line_is_wider_than_the_terminal(card: Path, monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", str(HELP_WIDTH + 2))
    parser = parser_for(card.stem)
    assert not [name for name, action in _options(parser).items() if not action.help]
    wide = [line for line in parser.format_help().splitlines()
            if len(line) > HELP_WIDTH and not line.startswith(("  python -m riseup.run.", "  # "))]
    assert not wide, wide


@pytest.mark.parametrize("card", command_cards(), ids=lambda p: p.stem)
def test_help_holds_no_developer_text(card: Path) -> None:
    said = parser_for(card.stem).format_help()
    found = sorted({m.group(0) for m in DEVELOPER_TEXT.finditer(said)})
    assert not found, found


@pytest.mark.parametrize("card", command_cards(), ids=lambda p: p.stem)
def test_every_example_of_the_help_parses(card: Path) -> None:
    """Every ``python -m riseup.run.<name>`` line of ``--help``, its continued lines joined, with its own parser."""
    parser = parser_for(card.stem)
    text = re.sub(r"\\\n\s*", " ", f"{parser.description}\n{parser.epilog or ''}")
    commands = [match for line in text.splitlines() if (match := COMMAND_LINE.match(line.strip()))]
    assert commands, "no example"
    for match in commands:
        name, rest = match.groups()
        argv = shlex.split(rest or "")
        # EmbracePlus's command requires fewer options in the modes that read no signal, which its ``get_args`` tells
        # its parser from the line itself.
        modes = {"backfill_sessions": "--backfill-sessions" in argv, "reconcile_only": "--reconcile-only" in argv}
        parser_for(name, **(modes if name == "eplus" else {})).parse_args(argv)


def test_a_copy_of_the_site_is_where_the_help_points(monkeypatch) -> None:
    """The dashboard's own rule, since the address has one definition: the variable beats it, and no site, no line."""
    monkeypatch.setenv(docs_site.DOCS_URL_VARIABLE, "http://127.0.0.1:8000")
    assert "http://127.0.0.1:8000/reference/commands/coverage/" in parser_for("coverage").format_help()
    monkeypatch.delenv(docs_site.DOCS_URL_VARIABLE)
    monkeypatch.setattr(docs_site, "DOCS_BASE_URL", None)
    assert "http" not in parser_for("coverage").description
