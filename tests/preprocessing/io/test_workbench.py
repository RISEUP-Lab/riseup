"""Tests for the Verily Workbench platform half (``io/workbench.py``).

Every ``wb`` invocation is stubbed at the ``subprocess.run`` seam, so these run
with no workbench, no credentials and no network. The AoU half (its resource
ids, the CDR and the BigQuery client) is tested with its pathway.
"""

import json
import os
import subprocess
import sys

import pytest

from riseup.preprocessing.io import workbench
# --- fixtures ---

RESOURCES = [
    {
        "resourceType": "GCS_BUCKET",
        "id": "example-cache",
        "bucketName": "example-cache-abc123",
    },
    {
        "resourceType": "GCS_BUCKET",
        "id": "example-scratch",
        "bucketName": "example-scratch-abc123",
    },
    {
        "resourceType": "BQ_DATASET",
        "projectId": "test-project",
        "datasetId": "C2000Q1R1",
    },
    {
        "resourceType": "BQ_DATASET",
        "projectId": "test-project",
        "datasetId": "scratch_notes",
    },
]


class _Completed:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = ""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


def _patch_wb(monkeypatch, payload=RESOURCES, *, record=None):
    """Stub ``subprocess.run`` so `wb resource list` returns ``payload``."""

    def fake_run(args, **kwargs):
        if record is not None:
            record.append(args)
        return _Completed(stdout=json.dumps(payload))

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)


# --- resource resolution ---

def test_resolve_bucket_returns_the_suffixed_bucket_name(monkeypatch):
    _patch_wb(monkeypatch)
    assert (
        workbench.resolve_bucket("example-cache")
        == "gs://example-cache-abc123"
    )


def test_resolve_bucket_returns_none_rather_than_a_fallback(monkeypatch):
    """A missing resource must not resolve to some other bucket.

    The pre-migration code carried a hardcoded fallback that differed from the
    resource actually looked up, so an environment without ``wb`` silently wrote
    somewhere nobody read. ``None`` makes the absence visible.
    """
    _patch_wb(monkeypatch)
    assert workbench.resolve_bucket("no-such-resource") is None


# --- no default bucket ---

def test_a_root_given_is_resolved_without_consulting_wb(monkeypatch, tmp_path):
    calls: list = []
    _patch_wb(monkeypatch, record=calls)
    root, filesystem = workbench.resolve_data_root(str(tmp_path))
    assert root == tmp_path and filesystem is None
    assert calls == []


def test_no_root_and_no_resource_is_refused_without_consulting_wb(monkeypatch):
    """The platform has no default bucket: a workspace may hold any study."""
    calls: list = []
    _patch_wb(monkeypatch, record=calls)
    with pytest.raises(workbench.WorkbenchError, match="no default one"):
        workbench.resolve_data_root(None)
    assert calls == []


def test_a_named_resource_resolves_to_its_bucket(monkeypatch):
    _patch_wb(monkeypatch)
    root, filesystem = workbench.resolve_data_root(None, resource_id="example-scratch")
    assert root == "gs://example-scratch-abc123"
    assert filesystem is not None and filesystem.type_name == "gcs"


def test_a_named_resource_that_does_not_resolve_is_refused(monkeypatch):
    _patch_wb(monkeypatch)
    with pytest.raises(workbench.WorkbenchError, match="--data-root"):
        workbench.resolve_data_root(None, resource_id="no-such-resource")


def test_ensure_bucket_takes_no_default_resource():
    import inspect

    assert inspect.signature(workbench.ensure_bucket).parameters["resource_id"].default is inspect.Parameter.empty


# --- locating the CLI ---
#
# `uv run` puts the virtualenv's bin/ first on PATH. Anything named `wb` there
# shadows the real CLI, and the resulting failure looks like a workspace problem
# rather than a PATH problem -- the same command works in the shell.

def test_the_system_binary_wins_over_path(monkeypatch, tmp_path):
    shadow = tmp_path / "venv" / "bin"
    shadow.mkdir(parents=True)
    (shadow / "wb").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8", newline="\n")
    (shadow / "wb").chmod(0o755)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "venv"))
    monkeypatch.setenv("PATH", str(shadow))
    monkeypatch.setattr(workbench.os.path, "isfile", lambda p: p == workbench.SYSTEM_WB_PATH)
    monkeypatch.setattr(workbench.os, "access", lambda p, mode: p == workbench.SYSTEM_WB_PATH)

    assert workbench._find_system_wb() == workbench.SYSTEM_WB_PATH


@pytest.mark.skipif(sys.platform == "win32", reason="the Workbench CLI is a Linux binary; shutil.which on Windows "
                    "finds only names with a PATHEXT extension")
def test_a_virtualenv_wb_is_skipped_when_there_is_no_system_binary(monkeypatch, tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "wb").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8", newline="\n")
    (venv / "bin" / "wb").chmod(0o755)
    real = tmp_path / "usr"
    real.mkdir()
    (real / "wb").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8", newline="\n")
    (real / "wb").chmod(0o755)

    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv / "bin"), str(real)]))
    monkeypatch.setattr(workbench.os.path, "isfile", lambda p: False)

    # The venv copy comes first on PATH and is deliberately passed over.
    assert workbench._find_system_wb() == str(real / "wb")


def test_the_bare_name_is_the_fallback(monkeypatch):
    # Keeps _run_wb's FileNotFoundError branch reachable off the Workbench,
    # which is what makes every wb-absent path testable.
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(workbench.os.path, "isfile", lambda p: False)
    assert workbench._find_system_wb() == "wb"


def test_the_resolved_binary_is_named_in_the_error(monkeypatch):
    monkeypatch.setattr(workbench, "_find_system_wb", lambda: "/usr/bin/wb")

    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, stderr="boom")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    with pytest.raises(workbench.WorkbenchError, match=r"/usr/bin/wb resource list"):
        workbench.list_resources()


def test_stdout_is_used_when_stderr_is_empty(monkeypatch):
    # The CLI reports some failures on stdout; an exit code with no text is the
    # least useful thing this can hand back.
    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, output="on stdout", stderr="")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    with pytest.raises(workbench.WorkbenchError, match="on stdout"):
        workbench.list_resources()


def test_an_exit_code_with_no_output_still_says_something(monkeypatch):
    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(3, args, output="", stderr="")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    with pytest.raises(workbench.WorkbenchError, match="no error output provided"):
        workbench.list_resources()


def test_the_json_format_flag_is_uppercase(monkeypatch):
    # The Workbench CLI is the authority here, not our preference: this is the
    # spelling verified against `wb` on the workbench. Both call sites are
    # checked, since they were changed together.
    calls: list = []
    _patch_wb(monkeypatch, record=calls)
    workbench.list_resources()

    monkeypatch.setattr(
        workbench.subprocess,
        "run",
        lambda args, **kw: calls.append(args) or _Completed(
            stdout=json.dumps({"googleProjectId": "p"})
        ),
    )
    workbench.workspace_suffix()

    assert len(calls) == 2
    assert all("--format=JSON" in call for call in calls)


# --- errors from the CLI ---

def test_missing_wb_cli_raises_a_workbench_error(monkeypatch):
    def fake_run(args, **kwargs):
        raise FileNotFoundError("wb")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    with pytest.raises(workbench.WorkbenchError, match="not found on PATH"):
        workbench.list_resources()


def test_failing_wb_cli_raises_with_its_stderr(monkeypatch):
    def fake_run(args, **kwargs):
        raise subprocess.CalledProcessError(2, args, stderr="not logged in")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    with pytest.raises(workbench.WorkbenchError, match="not logged in"):
        workbench.list_resources()


def test_unparseable_json_raises(monkeypatch):
    monkeypatch.setattr(
        workbench.subprocess, "run", lambda args, **kw: _Completed(stdout="not json")
    )
    with pytest.raises(workbench.WorkbenchError, match="could not parse"):
        workbench.list_resources()


# --- validate_root ---
#
# The one input that bypasses workspace resource resolution, so it is the one
# place individual-level rows could be directed outside governed storage.

@pytest.mark.parametrize(
    "root",
    [
        "/home/jupyter/cache",       # gsutil copies here happily, and silently
        "./cache",
        "example-cache-abc123",   # bucket name without a scheme
        "s3://someone-elses-bucket",
        "file:///tmp/cache",
    ],
)
def test_a_non_gcs_root_is_rejected_without_consulting_wb(monkeypatch, root):
    calls: list = []
    _patch_wb(monkeypatch, record=calls)
    with pytest.raises(ValueError, match="gs://"):
        workbench.validate_root(root)
    assert calls == []  # the scheme check needs no workbench


def test_a_bucketless_uri_is_rejected():
    with pytest.raises(ValueError, match="no bucket"):
        workbench.validate_root("gs://", resources=RESOURCES)


def test_a_registered_bucket_passes():
    assert (
        workbench.validate_root(
            "gs://example-cache-abc123", resources=RESOURCES
        )
        == "gs://example-cache-abc123"
    )


def test_a_trailing_slash_is_normalised():
    assert (
        workbench.validate_root(
            "gs://example-scratch-abc123/", resources=RESOURCES
        )
        == "gs://example-scratch-abc123"
    )


def test_a_prefix_within_a_registered_bucket_passes():
    # Only the bucket is governed; a sub-prefix within it is an ordinary layout
    # choice, so this must not be mistaken for an unregistered destination.
    assert (
        workbench.validate_root(
            "gs://example-scratch-abc123/scratch/v2", resources=RESOURCES
        )
        == "gs://example-scratch-abc123/scratch/v2"
    )


def test_an_unregistered_bucket_raises_and_names_the_registered_ones():
    with pytest.raises(workbench.WorkbenchError) as excinfo:
        workbench.validate_root("gs://my-personal-scratch", resources=RESOURCES)
    message = str(excinfo.value)
    assert "not a registered resource" in message
    assert "example-cache-abc123" in message


def test_a_bq_dataset_resource_does_not_register_a_bucket():
    # Only GCS_BUCKET resources count; matching on id alone would let a dataset
    # id vouch for a bucket of the same name.
    with pytest.raises(workbench.WorkbenchError):
        workbench.validate_root("gs://C2000Q1R1", resources=RESOURCES)


def test_the_registration_check_is_skipped_when_wb_is_absent(monkeypatch, capsys):
    # Off the Workbench there is no governed data to misplace, and that is the
    # environment the adapters and fixtures are meant to run in. The scheme
    # check still applied above.
    def fake_run(args, **kwargs):
        raise FileNotFoundError("wb")

    monkeypatch.setattr(workbench.subprocess, "run", fake_run)
    assert workbench.validate_root("gs://anything") == "gs://anything"
    assert "could not be checked" in capsys.readouterr().out
