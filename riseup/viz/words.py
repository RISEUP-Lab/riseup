"""Small helpers every view writes its sentences with.

One definition of how a count is said, so "3 sessions" and "1 day" read the
same on every page, never "3 session(s)"; and one of how a size is said, in
the decimal megabytes and gigabytes a file browser shows ("137 MB"), so a few
kilobytes read "under 0.1 MB", never "about 0.0 MB". The runners' own messages
keep ``budget.human``'s binary units, which their ``--byte-budget-gib`` flag
is written in.
"""

from __future__ import annotations

import os

#: Endings that take "-es" in the plural (``stretch`` -> ``stretches``).
_ES_ENDINGS: tuple[str, ...] = ("ch", "sh", "s", "x", "z")

#: A megabyte and a gigabyte as a file browser counts them: decimal.
_MB: float = 1e6
_GB: float = 1e9

#: Below this many bytes a size would read ``0.0 MB``, so :func:`size_words` says ``under 0.1 MB``.
_UNDER_A_TENTH_MB: float = 0.05 * _MB


def plural(n: int, word: str, many: str | None = None) -> str:
    """``n`` and ``word``, the word made plural unless ``n`` is 1: ``plural(3, "day")`` is ``"3 days"``.

    Only the last word of ``word`` is inflected, so a phrase works too
    (``plural(2, "whole day")`` is ``"2 whole days"``). Regular English plurals
    only; an irregular word gives its plural as ``many``
    (``plural(1, "person", "people")`` is ``"1 person"``, and ``"2 people"``
    for 2).
    """
    if n == 1:
        return f"{n:,} {word}"
    if many is not None:
        return f"{n:,} {many}"
    suffix = "es" if word.endswith(_ES_ENDINGS) else "s"
    return f"{n:,} {word}{suffix}"


def size_words(n_bytes: float | None, *, about: bool = False) -> str:
    """A size for a sentence, in decimal units: ``3.2 MB`` below 10 MB, ``137 MB``
    from there, ``1.4 GB`` from a gigabyte, and ``under 0.1 MB`` where it would
    read ``0.0 MB``.

    ``about`` marks an estimate (``about 3.2 MB``); ``under 0.1 MB`` needs no
    ``about``. ``None``, a size that could not be measured, is
    ``an unknown amount``.
    """
    if n_bytes is None:
        return "an unknown amount"
    if n_bytes < _UNDER_A_TENTH_MB:
        return "under 0.1 MB"
    if n_bytes >= _GB:
        size = f"{n_bytes / _GB:,.1f} GB"
    elif n_bytes >= 10 * _MB:
        size = f"{n_bytes / _MB:,.0f} MB"
    else:
        size = f"{n_bytes / _MB:.1f} MB"
    return ("about " if about else "") + size


def example_path(*parts: str) -> str:
    """A made-up path on this machine for a page's examples, in its own form.

    ``example_path("data", "my_labels.csv")`` is ``/data/my_labels.csv`` on
    macOS and Linux and ``C:\\data\\my_labels.csv`` on Windows.
    """
    return "C:\\" + "\\".join(parts) if os.name == "nt" else "/" + "/".join(parts)


__all__ = ["example_path", "plural", "size_words"]
