"""Where the app binds, and whether the root is governed.

Two mechanisms:

1. **The bind rule.** The server never listens on anything but loopback, so
   there is no interface to misconfigure.
2. **Governed-root detection**, from the resolved root rather than a switch an
   operator has to remember. It raises a reminder banner and nothing else.

**What the app does not do is police what its own user sees.** Every count,
table and figure is shown exactly, individual-level data included, on every
root. A data use agreement such as All of Us' forbids *disseminating*
individual-level data or small-cell statistics, not looking at them inside the
governed environment, and keeping to it is the researcher's responsibility, not
the tool's. A disclosure floor, where a
dataset declares one, applies at an explicit export step and never at display.

🛑 **None of this is a perimeter, and claiming otherwise would create
confidence someone then relies on.** This is an open-source Python package
(CC BY 4.0): a user has the source, and any check here is one edit away. The only true
perimeter is the platform's own network egress control.
"""

from __future__ import annotations

import typing as t

from riseup.preprocessing.io import paths, workbench

#: The only interface the server may listen on.
#:
#: Unconditional, not "refuse a public interface when the data is sensitive".
#: A conditional bind has a condition that can be wrong; this one has nothing
#: to get wrong. On a governed analysis platform the app runs on the VM and is
#: reached through the platform's own port forwarding, exactly as a notebook
#: server already is, so no port is exposed in either mode.
LOOPBACK_ADDRESS: str = "127.0.0.1"

def flag_options(
    *, port: int | None = None, headless: bool = False
) -> dict[str, t.Any]:
    """Server options for :func:`streamlit.web.bootstrap.run`.

    Passed as *flag* options, which is what makes them beat a user's own
    ``~/.streamlit/config.toml``. Setting the address here rather than
    documenting it means an existing config file cannot quietly widen the
    bind -- the failure this exists to prevent is an accident, not an attack,
    and an accident is exactly what a stale config file produces.

    Parameters
    ----------
    port : int, optional
        Leave unset for Streamlit's default.
    headless : bool, optional
        Do not try to open a browser. The right setting on a remote VM, where
        there is no browser to open and the connection arrives through port
        forwarding.

    Returns
    -------
    dict
    """
    options: dict[str, t.Any] = {
        "server.address": LOOPBACK_ADDRESS,
        "server.headless": headless,
        "browser.serverAddress": LOOPBACK_ADDRESS,
        "browser.gatherUsageStats": False,
        # Streamlit's own menu with a reader's items only, so the reader can
        # pick the theme: System, Light and Dark, then Print and Record screen,
        # each acting in the reader's own browser and sending nothing anywhere
        # (Streamlit 1.63). "viewer" leaves out the developer's items -- Rerun,
        # Clear cache, and "Deploy this app", a meaningless and slightly
        # alarming offer for something reading a governed cohort on a local
        # machine -- which "auto" shows to anyone on loopback; "minimal" hides
        # the menu, and the theme with it, when the app sets no menu items.
        "client.toolbarMode": "viewer",
        # Not a guard, a cost. Streamlit watches the app's source files so that
        # an edit reruns it: after any rerun that imported a new module it
        # walks every module loaded to choose the files to watch, and where the
        # `watchdog` package is missing (RISE UP does not depend on it) it polls
        # each watched file five times a second. An installed app is not
        # edited while it runs. A developer's own `streamlit run` passes no
        # such flag, and keeps the watcher.
        "server.fileWatcherType": "none",
        # Streamlit's own start-up messages are for app developers: they
        # include (Streamlit 1.63) an offer, in the terminal and as a button in the page,
        # to install "agent skills" into the app's folder (the installed
        # package) wherever an AI coding assistant is found on the machine.
        # This is the one switch that withholds both. It also withholds
        # Streamlit's address line, so `riseup-dashboard` prints its own
        # (`cli.address_line`).
        "logger.hideWelcomeMessage": True,
    }
    if port is not None:
        options["server.port"] = port
    return options


def offers_filesystem_browser() -> bool:
    """Whether to offer a folder picker beside the root box.

    **The question is "is the disk under this server the disk the user is
    looking at", not "is this a virtual machine".** They come apart in both
    directions: someone running Linux in a VM on their own laptop should get
    the picker, and a governed analysis VM should not -- there the person is at
    a browser somewhere else entirely, the VM's own disk is the one place bulk
    data may not be kept, and the root is a bucket URI
    that no directory listing can reach. So this is keyed on the platform,
    through :func:`riseup.preprocessing.io.workbench.on_workbench`.

    Returns
    -------
    bool
        ``True`` when a local folder picker makes sense here.

    Notes
    -----
    **Nothing hangs on this being right.** Wrong in one direction, a researcher
    types a path as they do today; wrong in the other, a picker opens on a VM's
    home directory and finds nothing worth opening. No rule about where data may
    be read or written is enforced by it, and none may be: the governance checks are keyed on the
    resolved root (:func:`is_governed_root`), which is evidence about where the
    data is rather than an inference about where the code runs.
    """
    return not workbench.on_workbench()


def is_governed_root(root: paths.StorePath) -> bool:
    """Whether the resolved root lives on a governed analysis platform.

    **Detected, not declared.** Keyed on the root being remote, so no operator
    has to remember to switch it on, and a local session against synthetic
    data is not nagged about a rule that does not apply to it.

    A bucket URI is the signal because that is how a governed store is
    addressed: the local modes of this project read local paths, and the
    governed mode reads a bucket. This is a heuristic about deployment, not a
    statement about the sensitivity of any particular byte -- a local root can
    hold real data too. Three things hang on it: the banner; the Study design,
    Models and Results tabs' rule that a run on a governed root is started from a
    terminal (the page shows the command and writes or launches nothing:
    ``riseup.dashboard.pane.governed_or``); and Explore ▸ Cohort's
    tables, saved into the dataset folder (``viz.extracts``) rather than
    downloaded, since a download would copy individual-level rows off the
    platform.
    """
    return str(paths.as_location(root)).startswith(("gs://", "s3://", "az://"))


def governance_notice(root: paths.StorePath) -> str | None:
    """The banner text for a governed root, or ``None`` when there is none.

    Returns the string rather than drawing it, so the same sentence can appear
    on every page, and in a log, without the wordings drifting apart.
    """
    if not is_governed_root(root):
        return None
    return (
        "This dataset is in cloud storage. What may leave it, and what you "
        "may publish from it, is set by your data's policy."
    )
