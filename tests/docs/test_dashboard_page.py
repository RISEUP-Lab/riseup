"""The site's dashboard page takes its title from the guide's first line.

``docs/user-guide/dashboard.md`` includes ``GUIDE.md`` in two parts, line 1 as the page's title and
the rest after the page's own opening. A line added above the guide's title would put the opening
above the title, and the strict build would not notice, so this test does.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_the_guide_opens_with_its_title() -> None:
    first = (REPO / "GUIDE.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("# "), (
        "GUIDE.md's first line is not its title ('# …'): docs/user-guide/dashboard.md includes line 1 "
        f"as the page's title and the rest after its own opening, so the opening would render above "
        f"the title. Line 1 is: {first!r}"
    )
