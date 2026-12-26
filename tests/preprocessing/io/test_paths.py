"""``preprocessing/io/paths``: the local-path / bucket-URI algebra's predicates and writes."""

from __future__ import annotations

import os
import pathlib
import re
import sys
import threading

import pytest

from riseup.preprocessing.io import paths


@pytest.mark.parametrize(
    ("root", "remote", "gcs"),
    [
        ("gs://bucket/study", True, True),
        ("s3://bucket/study", True, False),
        ("abfs://container/study", True, False),
        ("/local/study", False, False),
        (pathlib.Path("data/ICL"), False, False),
        # pathlib collapses a URI to the relative local path gs:/bucket/study.
        (pathlib.Path("gs://bucket/study"), False, False),
    ],
)
def test_a_root_is_remote_by_its_scheme_and_governed_storage_only_on_gs(root, remote, gcs):
    """One rule for "a bucket, not a folder here", the one ``as_location`` classifies by.

    Governed storage is the narrower question: a ``gs://`` root, and no other scheme.
    """
    assert paths.is_remote(root) is remote
    assert paths.is_remote(root) is isinstance(paths.as_location(root), str)
    assert paths.is_gcs(root) is gcs


def test_two_concurrent_writers_of_one_path_never_share_a_temporary_file(tmp_path):
    """``write_bytes`` renames a temporary sibling into place; its name carries the process id and a random token, so
    two writers of one path each land their bytes whole and leave no temporary file behind."""
    target = tmp_path / "shared.json"
    contents = [b"A" * 4096, b"B" * 4096]
    errors: list[BaseException] = []

    def writer(payload: bytes) -> None:
        try:
            for _ in range(200):
                paths.write_bytes(target, payload, None)
        except BaseException as error:  # noqa: BLE001 -- reported by the assertion below
            errors.append(error)

    threads = [threading.Thread(target=writer, args=(payload,)) for payload in contents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert target.read_bytes() in contents, "the file holds one writer's bytes whole"
    assert [p.name for p in tmp_path.iterdir()] == ["shared.json"], "no temporary file left behind"


def test_a_temporary_name_is_short_dot_prefixed_and_carries_the_process_id_and_eight_random_characters():
    """A Windows with long paths off counts the temporary name in the path: it adds at most
    ``TEMPORARY_NAME_EXTRA`` characters (a model run crashed at 267 characters when it carried 32)."""
    name = "select_predictions.parquet"
    made = {paths.temporary_name(name) for _ in range(50)}
    pattern = re.compile(rf"^\.{re.escape(name)}\.{os.getpid()}\.[0-9a-f]{{{paths.TEMPORARY_TOKEN_CHARS}}}\.tmp$")
    assert all(pattern.match(m) for m in made), made
    assert paths.TEMPORARY_TOKEN_CHARS == 8 and len(made) == 50, "a fresh token every time"
    assert all(len(m) - len(name) <= paths.TEMPORARY_NAME_EXTRA for m in made)
    # The pid at its widest (a 32-bit number) still fits the budget.
    assert len(f".{name}.{2**32 - 1}.{'0' * paths.TEMPORARY_TOKEN_CHARS}.tmp") - len(name) == paths.TEMPORARY_NAME_EXTRA


def test_a_temporary_name_reads_back_as_the_file_it_is_for_and_the_process_that_wrote_it():
    """What a clean-up reads to tell a killed writer's temporary file from a live one's; nothing else is one."""
    for name in ("select_predictions.parquet", "host-1-0a1b2c3d.json", ".hidden", "a.b.c.12.tmp"):
        assert paths.parse_temporary_name(paths.temporary_name(name)) == (name, os.getpid())
    assert paths.parse_temporary_name(paths.longest_temporary_name("x.json")) == ("x.json", 9_999_999_999)
    for other in ("x.json", ".x.json", ".x.json.tmp", ".x.json.12.0a1b2c3.tmp", ".x.json.12.0A1B2C3D.tmp",
                  "x.json.12.0a1b2c3d.tmp", ".x.json.-12.0a1b2c3d.tmp", ".x.json.12.0a1b2c3d.tmp.part"):
        assert paths.parse_temporary_name(other) is None, other


def test_write_bytes_writes_through_the_temporary_name(tmp_path, monkeypatch):
    seen = []
    replace = paths.Path.replace

    def watched(self, other):
        seen.append(self.name)
        return replace(self, other)

    monkeypatch.setattr(paths.Path, "replace", watched)
    paths.write_bytes(tmp_path / "out.json", b"{}", None)
    [name] = seen
    assert re.match(rf"^\.out\.json\.{os.getpid()}\.[0-9a-f]{{8}}\.tmp$", name), name
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_a_small_text_file_is_written_as_utf8_with_its_newlines_as_given(tmp_path):
    paths.write_text(tmp_path / "a.json", '{\n  "é": 1\n}\n', None)
    assert (tmp_path / "a.json").read_bytes() == '{\n  "é": 1\n}\n'.encode("utf-8")


def test_a_small_text_file_written_part_way_leaves_the_previous_one_whole(tmp_path, monkeypatch):
    """A shard folder's completion marker, a quality summary or a feature set's settings: renamed into place, so a
    kill or a full disk part way leaves the file as it was, never empty or torn."""
    from riseup.preprocessing.io import canonical

    directory = tmp_path / "epoch_60s"
    canonical.write_complete_marker(directory, "parquet", n_shards=3)
    marker = canonical.complete_marker_path(directory)
    before = marker.read_bytes()

    def half_then_full_disk(self, data, *args, **kwargs):
        """The disk fills half-way through the write, wherever the bytes go."""
        with open(self, "wb") as handle:
            handle.write(data[: len(data) // 2] if isinstance(data, bytes) else data[: len(data) // 2].encode())
        raise OSError("No space left on device")

    monkeypatch.setattr(pathlib.Path, "write_bytes", half_then_full_disk)
    monkeypatch.setattr(pathlib.Path, "write_text", half_then_full_disk)
    with pytest.raises(OSError, match="No space left"):
        canonical.write_complete_marker(directory, "parquet", n_shards=4)
    assert marker.read_bytes() == before
    assert [p.name for p in directory.iterdir()] == [canonical.COMPLETE_MARKER]  # no temporary file left


@pytest.mark.skipif(os.name != "nt", reason="POSIX renames onto an open file; only Windows refuses")
def test_on_windows_a_reader_holding_the_file_delays_the_write_and_does_not_fail_it(tmp_path):
    """The dashboard reading a JSON for a moment while a runner rewrites it."""
    target = tmp_path / "held.json"
    target.write_bytes(b"old")
    handle = open(target, "rb")  # noqa: SIM115 -- closed by the timer, mid-write
    threading.Timer(0.1, handle.close).start()
    paths.write_bytes(target, b"new", None)
    assert target.read_bytes() == b"new"


def test_a_rename_still_refused_after_the_waits_raises_and_leaves_nothing(tmp_path, monkeypatch):
    """On Windows the rename is tried once per wait and once more; on POSIX once, as it always was."""
    tried = []

    def refused(self, other):
        tried.append(other)
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(paths.Path, "replace", refused)
    monkeypatch.setattr(paths.time, "sleep", lambda seconds: None)
    with pytest.raises(PermissionError):
        paths.write_bytes(tmp_path / "out.bin", b"x", None)
    assert len(tried) == (len(paths.WINDOWS_REPLACE_WAITS_S) + 1 if os.name == "nt" else 1)
    assert list(tmp_path.iterdir()) == []


def test_a_temporary_file_is_removed_when_the_write_fails(tmp_path, monkeypatch):
    target = tmp_path / "out.bin"

    def failing(self, other):
        raise OSError("disk full")

    monkeypatch.setattr(paths.Path, "replace", failing)
    try:
        paths.write_bytes(target, b"x", None)
    except OSError:
        pass
    assert list(tmp_path.iterdir()) == []


def test_the_path_limit_is_windows_only_and_gone_with_long_paths_on(monkeypatch):
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem")
        try:
            enabled = winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
        except OSError:
            enabled = False
        # The registry setting, which the Python that runs the tests honours (its manifest opts in).
        assert paths.path_length_limit() == (None if enabled else paths.WINDOWS_MAX_PATH)
    monkeypatch.setattr(paths.os, "name", "posix")
    assert paths.path_length_limit() is None


def test_a_typed_path_loses_its_spaces_and_on_windows_the_quotes_copy_as_path_adds(monkeypatch):
    monkeypatch.setattr(paths.os, "name", "nt")
    assert paths.typed_path('  "C:\\My data\\labels.csv"  ') == "C:\\My data\\labels.csv"
    assert paths.typed_path("C:\\data\\x.csv ") == "C:\\data\\x.csv"
    assert paths.typed_path('""') == ""
    assert paths.typed_path('"') == '"'  # one quote is not a pair
    monkeypatch.setattr(paths.os, "name", "posix")
    assert paths.typed_path('  "/data/odd name"  ') == '"/data/odd name"'  # a POSIX name may hold quotes
    assert paths.typed_path(" gs://bucket/study ") == "gs://bucket/study"
