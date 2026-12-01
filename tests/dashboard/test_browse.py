"""The folder picker's logic, with no browser and no dialog.

Everything the picker decides -- what a folder offers, where "up" goes, where
to open when the box holds half a path -- is a pure function over a directory
tree, so all of it is tested here against ``tmp_path``. What is left for the
Streamlit tests is the part that genuinely needs a render: whether the control
is offered at all, and whether clicking through it resolves a root.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

from riseup.dashboard import browse
from riseup.dashboard import guards
from riseup.preprocessing.io import workbench


@pytest.fixture()
def tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A folder holding sub-folders, a file, and a hidden folder."""
    for name in ("Zebra", "alpha", "Beta"):
        (tmp_path / name).mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("not a folder", encoding="utf-8", newline="\n")
    return tmp_path


# --- listing ----------------------------------------------------------------


def test_only_folders_are_listed(tree):
    """A picker that offers files offers something it cannot open."""
    names = [entry.name for entry in browse.listing(tree).entries]
    assert "notes.txt" not in names


def test_folders_are_ordered_the_way_a_person_reads_them(tree):
    """Case-insensitively: `Zebra` after `alpha`, which byte order gets wrong."""
    assert [entry.name for entry in browse.listing(tree).entries] == [
        "alpha",
        "Beta",
        "Zebra",
    ]


def test_hidden_folders_are_out_of_the_way_but_reachable(tree):
    assert ".hidden" not in [e.name for e in browse.listing(tree).entries]
    assert ".hidden" in [
        e.name for e in browse.listing(tree, show_hidden=True).entries
    ]


def test_an_empty_folder_is_not_reported_as_an_error(tmp_path):
    """Empty and unreadable are different claims, and the caller says both."""
    listing = browse.listing(tmp_path)
    assert listing.entries == ()
    assert listing.error is None


@pytest.mark.skipif(sys.platform == "win32", reason="chmod sets only the read-only flag on Windows; "
                    "the ACL test below is Windows' twin")
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root can read anything")
def test_a_folder_that_cannot_be_read_says_so_rather_than_raising(tmp_path):
    """Stepping into a forbidden folder must not end the session.

    Any shared machine has folders their owner may not open, and a traceback on
    a researcher's screen is a worse answer than a sentence and a way back up.
    """
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        listing = browse.listing(locked)
        assert listing.entries == ()
        assert listing.error and "permission" in listing.error.lower()
    finally:
        locked.chmod(0o700)


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows ACL; chmod is the POSIX test above")
def test_a_folder_windows_will_not_list_says_so_rather_than_raising(tmp_path):
    """The same claim on Windows, where a folder is closed by denying its listing in its ACL."""
    import getpass
    import subprocess

    locked = tmp_path / "locked"
    locked.mkdir()
    subprocess.run(["icacls", str(locked), "/deny", f"{getpass.getuser()}:(RD)"], check=True,
                   capture_output=True)
    try:
        listing = browse.listing(locked)
        assert listing.entries == ()
        assert listing.error and "permission" in listing.error.lower()
    finally:
        subprocess.run(["icacls", str(locked), "/remove:d", getpass.getuser()], check=True,
                       capture_output=True)


def test_a_long_listing_is_capped_and_says_that_it_was(tmp_path, monkeypatch):
    """A silently shortened list is a list that looks complete."""
    monkeypatch.setattr(browse, "ENTRY_LIMIT", 3)
    for index in range(5):
        (tmp_path / f"sub-{index:02d}").mkdir()

    listing = browse.listing(tmp_path)
    assert len(listing.entries) == 3
    assert listing.truncated


# --- moving around ----------------------------------------------------------


def test_the_top_of_the_tree_has_nowhere_further_up():
    root = pathlib.Path(pathlib.Path.cwd().anchor or "/")
    assert browse.at_top(root)
    assert browse.parent(root) == root


# --- where the picker opens -------------------------------------------------


def test_an_empty_box_opens_at_home():
    assert browse.start_from("") == pathlib.Path.home()
    assert browse.start_from(None) == pathlib.Path.home()


def test_a_bucket_uri_is_not_treated_as_a_path_on_this_machine():
    """`gs://bucket/study` is not a folder, and must not become `./gs:/...`.

    The same collapse that made a bucket root read as a missing file in
    ``tables/participants``; here it would merely open the picker somewhere
    strange, which is a reason to get it right cheaply rather than a reason not
    to bother.
    """
    assert browse.start_from("gs://my-bucket/my-study") == pathlib.Path.home()


def test_an_existing_folder_opens_where_it_says(tree):
    assert browse.start_from(str(tree)) == tree


def test_a_file_opens_the_folder_holding_it(tree):
    assert browse.start_from(str(tree / "notes.txt")) == tree


def test_a_path_that_has_gone_stale_opens_at_its_nearest_surviving_parent(tree):
    """Half a path is still most of an answer.

    Falling back to home from `~/studies/ober-2019` when only `~/studies`
    exists throws away the part the user got right, which is the part that
    makes the control quicker than typing.
    """
    assert browse.start_from(str(tree / "gone" / "deeper")) == tree


def test_user_home_is_expanded_rather_than_taken_literally(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what `~` means on Windows
    (tmp_path / "studies").mkdir()
    assert browse.start_from("~/studies") == tmp_path / "studies"


# --- whether the control is offered at all ----------------------------------


def test_the_picker_is_offered_on_a_machine_the_user_is_sitting_at(monkeypatch):
    monkeypatch.setattr(workbench, "SYSTEM_WB_PATH", "/nonexistent/wb")
    assert not workbench.on_workbench()
    assert guards.offers_filesystem_browser()


def test_the_picker_is_withheld_on_the_governed_platform(monkeypatch, tmp_path):
    """There the data is in a bucket and the user is at another machine entirely.

    Detected from the platform's own CLI rather than from hypervisor
    inspection: a researcher running a VM on their own laptop is on a virtual
    machine and should still get the picker.
    """
    fake_cli = tmp_path / "wb"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
    fake_cli.chmod(0o755)
    monkeypatch.setattr(workbench, "SYSTEM_WB_PATH", str(fake_cli))

    assert workbench.on_workbench()
    assert not guards.offers_filesystem_browser()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no executable bit (os.access(X_OK) is true of "
                    "any file), and the Workbench is Linux")
def test_a_cli_that_is_present_but_not_executable_is_not_the_platform(
    monkeypatch, tmp_path
):
    present = tmp_path / "wb"
    present.write_text("", encoding="utf-8", newline="\n")
    present.chmod(0o644)
    monkeypatch.setattr(workbench, "SYSTEM_WB_PATH", str(present))

    assert not workbench.on_workbench()
