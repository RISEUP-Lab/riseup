"""``riseup.run.axivity``: a crashed ``--overwrite`` never leaves the previous build looking current.

The sequence the Windows check found, through the runner itself: a store built for one
participant (``--subjects``), then the whole cohort rebuilt under ``--overwrite`` with the
others crashing, so the only batch is not written. No signal is read: the input gate opens no
``.cwa`` (empty files pass it), and ``process_subject`` is replaced by a stand-in that returns
small conformant tables or raises ``MemoryError``.
"""

from __future__ import annotations

import json

from riseup.preprocessing.datasets.axivity import fetch
from riseup.preprocessing.datasets.axivity import synthetic
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.run import axivity
from riseup.run import check_tables
from tests.preprocessing.io.test_batch_run import _Process

SUBJECTS = ["sub-001", "sub-002", "sub-003"]


def _root(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "synthetic", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n")
    for subject in SUBJECTS:
        modality = tmp_path / "sourcedata" / subject / fetch.MODALITY_DIR
        modality.mkdir(parents=True)
        (modality / f"{subject}.cwa").write_bytes(b"")
        (modality / fetch.SIDECAR_NAME).write_text(
            json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")
    return tmp_path


def _stand_in(monkeypatch, *, crash=()):
    """``process_subject`` answering from :class:`_Process`; ``crash`` raise ``MemoryError``."""
    tables = _Process()

    def process_subject(data_root, participant, **kwargs):
        if participant in crash:
            raise MemoryError(f"stand-in: {participant} ran out of memory")
        return tables(participant)

    monkeypatch.setattr(axivity, "process_subject", process_subject)


def _states(root):
    return {
        (table, length): canonical.canonical_table_state(root, table, epoch_length_s=length)
        for table, length in canonical.table_resolutions([60], canonical.CANONICAL_TABLES)
    }


def test_a_crashed_overwrite_leaves_the_store_unfinished_not_the_previous_build(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    flags = ["--data-root", str(root), "--aggregate-to", NO_AGGREGATE]
    _stand_in(monkeypatch)
    assert axivity.main([*flags, "--subjects", "sub-001"]) == 0
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    assert canonical.complete_build_id(root) is not None

    _stand_in(monkeypatch, crash={"sub-002", "sub-003"})
    assert axivity.main([*flags, "--overwrite"]) == 1
    out = capsys.readouterr()
    assert "PENDING" in out.err and "--overwrite: removed the previous build" in out.out
    # Before the fix the previous build's six single files stayed, each reading as complete.
    assert set(_states(root).values()) == {canonical.STATE_ABSENT}
    assert canonical.complete_build_id(root) is None
    assert check_tables.main(["--data-root", str(root)]) == 1
    assert "did not finish" in capsys.readouterr().out

    # The cause fixed, a plain re-run finishes the rebuild with everyone.
    _stand_in(monkeypatch)
    assert axivity.main(flags) == 0
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    stored = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    assert set(stored["participant_id"]) == set(SUBJECTS)
    assert check_tables.main(["--data-root", str(root)]) == 0
