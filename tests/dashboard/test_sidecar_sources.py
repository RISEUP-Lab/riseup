"""A saved figure's sidecar names the files it was drawn from where their owners put them.

The folders of a root are each owned by one module (``analysis/io/results``,
``outcomes/labels``, ``io/canonical``, ``io/paths``), so a sidecar path is
composed from the owner's definitions; one spelled as text in a tab keeps
pointing at the old place when the owner's folder is renamed.
"""

from __future__ import annotations

import ast
from pathlib import Path

from riseup.analysis.io import results as results_io
from riseup.viz import figures
from riseup.viz.views import dataset as dataset_view

DASHBOARD = Path(__file__).resolve().parents[2] / "riseup" / "dashboard"
AID = "ex-0123456789abcdef"


def test_a_results_sidecar_names_the_record_where_results_io_writes_it(tmp_path, monkeypatch):
    from riseup.dashboard.tabs import results

    monkeypatch.setattr(results_io, "ANALYSIS_DIR", "analyses")  # the owner's folder, renamed
    written = figures.relative_to_root(tmp_path, f"{results_io.analysis_dir(tmp_path, AID)}/{results_io.RECORD}")
    named = results._provenance(str(tmp_path), AID, "rung", "roc_figure")["source"]["record"]
    assert named == written == f"analyses/{AID}/{results_io.RECORD}"


def test_no_tab_spells_a_root_folder_as_text():
    heads = tuple(f"{entry}/" for entry in dataset_view.KNOWN_ROOT_ENTRIES)
    found = []
    for path in sorted(DASHBOARD.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(heads):
                found.append(f"{path.relative_to(DASHBOARD)}:{node.lineno} {node.value[:40]!r}")
    assert not found, f"a root folder's name spelled as text, not taken from its owner: {found}"
