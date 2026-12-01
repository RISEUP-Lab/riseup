"""Walking this machine's folders, so a root can be picked instead of typed.

**A fact about the machine, not about the dataset.** Nothing here reads a
recording, opens a table or judges what a directory contains -- it lists
sub-folders and answers where "up" goes. That is why it sits in the dashboard
rather than in :mod:`riseup.viz`, whose job is to decide things about a
*dataset*, and it is also why it stops where it does: whether a folder is a RISE
UP root is answered in one place, ``viz.views.dataset.describe_root``, and a
second, weaker version of that question ("does it contain a
``dataset_description.json``?") drawn as a tick beside every row would be a
rule with two definitions.

**Streamlit is deliberately not imported.** Every function here is pure enough
to run in a test with a ``tmp_path`` and no browser, which is the same split
the rest of the project draws between what decides and what draws.

**Why the server may list the user's disk at all.** The app binds loopback and
nothing else (:mod:`riseup.dashboard.guards`), so the machine running this code
*is* the machine the person is sitting at. The browser cannot hand back a
folder path -- no browser will, and rightly -- so the listing has to happen
server-side or not at all. Where the two are not the same machine, the control
is not offered: see :func:`riseup.dashboard.guards.offers_filesystem_browser`.
"""

from __future__ import annotations

import dataclasses
import pathlib

#: How many sub-folders one listing will return.
#:
#: A recording root's parent can hold thousands of participant folders, and a
#: dialog is not the place to render five thousand buttons. The cap is a
#: display limit rather than a judgement, so what is dropped is *said* to be
#: dropped -- :attr:`Listing.truncated` exists for that sentence, because a
#: quietly shortened list is a list that looks complete.
ENTRY_LIMIT: int = 250


@dataclasses.dataclass(frozen=True)
class Listing:
    """What one folder offers, and why it might offer nothing.

    Attributes
    ----------
    path : pathlib.Path
        The folder that was listed.
    entries : tuple of pathlib.Path
        Its sub-folders, sorted the way a person reads them -- case-insensitively
        -- and capped at :data:`ENTRY_LIMIT`.
    truncated : bool
        Whether the cap dropped anything.
    error : str or None
        Why the listing is empty, when it is empty for a reason. ``None`` means
        the folder was read and genuinely holds no sub-folders. The distinction
        is the project's recurring rule: absence must not look like data.
    """

    path: pathlib.Path
    entries: tuple[pathlib.Path, ...] = ()
    truncated: bool = False
    error: str | None = None


def listing(path: pathlib.Path, *, show_hidden: bool = False) -> Listing:
    """The sub-folders of *path*, or the reason there are none to show.

    Parameters
    ----------
    path : pathlib.Path
        The folder to list.
    show_hidden : bool, optional
        Include dot-folders. Off by default: they are noise in a picker, and a
        user who wants one can type the path.

    Returns
    -------
    Listing

    Notes
    -----
    A permission error is an ordinary state here, not a fault. A home directory
    on any shared machine holds folders its owner may not open, and the picker
    has to keep working when the user steps into one -- so the error is carried
    on the result and rendered as a sentence, rather than raised into a
    traceback on a researcher's screen.
    """
    try:
        children = sorted(
            (child for child in path.iterdir() if child.is_dir()),
            key=lambda child: child.name.lower(),
        )
    except PermissionError:
        return Listing(path, error="You do not have permission to open this folder.")
    except OSError as exc:
        return Listing(path, error=f"This folder could not be read: {exc.strerror}.")

    if not show_hidden:
        children = [child for child in children if not child.name.startswith(".")]

    return Listing(
        path,
        entries=tuple(children[:ENTRY_LIMIT]),
        truncated=len(children) > ENTRY_LIMIT,
    )


def parent(path: pathlib.Path) -> pathlib.Path:
    """Where "up" goes, which at the top of the tree is where you already are.

    ``Path("/").parent`` is ``Path("/")``, so this is only a name for that
    behaviour -- but it is the name the caller needs, because it is what tells
    the dialog to disable its own "up" control rather than offer a button that
    does nothing.
    """
    return path.parent


def at_top(path: pathlib.Path) -> bool:
    """Whether *path* has nowhere further up."""
    return parent(path) == path


def start_from(typed: str | None) -> pathlib.Path:
    """Where to open the picker, given whatever is currently in the box.

    Resolving is done by walking *up* rather than by falling straight back to
    home: a half-typed or since-deleted path -- ``~/studies/ober-2019`` where
    only ``~/studies`` survives -- still lands the user one click from where
    they meant to be, which is the whole point of the control. A path naming a
    file opens the folder holding it, because that is what a person who pasted
    a file path is pointing at.

    Parameters
    ----------
    typed : str or None
        The contents of the root box. Empty, whitespace or ``None`` open home.

    Returns
    -------
    pathlib.Path
        An existing directory, always. Home is the last resort, and the
        filesystem root is the resort after that -- so this never returns
        somewhere that cannot be listed.
    """
    text = (typed or "").strip()
    if not text:
        return pathlib.Path.home()

    # A bucket URI is not a path on this machine, and `expanduser` would make a
    # nonsense of it. The caller gates on this too; being wrong here would only
    # open the picker in a strange place, but it is cheap to be right.
    if "://" in text:
        return pathlib.Path.home()

    candidate = pathlib.Path(text).expanduser()
    if candidate.is_file():
        candidate = candidate.parent

    while not candidate.is_dir() and not at_top(candidate):
        candidate = parent(candidate)

    if candidate.is_dir():
        return candidate
    home = pathlib.Path.home()
    return home if home.is_dir() else pathlib.Path(candidate.anchor or "/")
