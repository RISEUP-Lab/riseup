"""A pathway whose package is not installed is not offered, and nothing crashes for its absence.

The public package ships without All of Us's pathway (the package ``riseup.preprocessing.datasets.aou``
and its runners ``riseup.run.aou``, ``riseup.run.aou_materialize``). Generic code that names the pathway asks
``datasets.pathway_available`` first, so the same code serves an installation with the pathway and one without:

- where it is installed, All of Us is offered as before, in the same place;
- where it is not, it is not offered, its runner's words are not defined, and nothing imports it.

The second case is checked here on any tree, in a fresh interpreter whose import system hides the
package (``importlib.util.find_spec`` reports it absent, and an import of it fails), and on the public
tree itself by the tests that ship with it.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from riseup.preprocessing import datasets
from riseup.run import status
from riseup.viz.views import preprocess as pp
from riseup.viz.views import raw as raw_view
from tests._requires import AOU, REPO

#: The modules the public package leaves out.
HIDDEN = ("riseup.preprocessing.datasets.aou", "riseup.run.aou", "riseup.run.aou_materialize")

#: Hide :data:`HIDDEN` from the interpreter that runs this preamble.
_HIDE = f"""
import importlib.abc, importlib.util, sys

HIDDEN = {HIDDEN!r}


def _hidden(name):
    return any(name == h or name.startswith(h + ".") for h in HIDDEN)


class _Absent(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if _hidden(name):
            raise ModuleNotFoundError(f"No module named {{name!r}} (hidden by the test)", name=name)
        return None


sys.meta_path.insert(0, _Absent())
_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, package=None: None if _hidden(name) else _find_spec(name, package)

from riseup.models import openmp

openmp.load_torch_first()
"""


def _run(code: str, *args: str) -> dict:
    done = subprocess.run([sys.executable, "-c", code, *args], cwd=REPO, capture_output=True, text=True,
                          timeout=600, encoding="utf-8", check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


# --- the helper ----------------------------------------------------------------------------------


def test_a_pathway_is_found_without_being_imported():
    """``find_spec`` locates the package without executing it: asking loads no cohort module."""
    found = _run(
        "import json, sys\n"
        "from riseup.preprocessing import datasets\n"
        "answers = {n: datasets.pathway_available(n) for n in ('axivity', 'e4', 'eplus', 'aou', 'no_such_pathway')}\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('riseup.preprocessing.datasets.')\n"
        "                and m != 'riseup.preprocessing.datasets.compliance')\n"
        "print(json.dumps({'answers': answers, 'loaded': loaded}))\n"
    )
    aou_on_disk = (REPO / "riseup" / "preprocessing" / "datasets" / "aou" / "__init__.py").is_file()
    assert found["answers"] == {"axivity": True, "e4": True, "eplus": True, "aou": aou_on_disk, "no_such_pathway": False}
    assert found["loaded"] == []


@pytest.mark.parametrize("name", ["", "aou.adapt", "../aou", "a b"])
def test_a_name_that_is_not_one_identifier_is_refused(name):
    with pytest.raises(ValueError, match="one identifier"):
        datasets.pathway_available(name)


# --- this tree -----------------------------------------------------------------------------------


def test_all_of_us_is_offered_exactly_where_it_is_installed_and_in_its_place():
    """Where it is installed: offered, between the devices and the user's own tables, as before."""
    assert AOU == datasets.pathway_available("aou") == pp.AOU_INSTALLED
    assert tuple(pp.PATHWAYS) == ("axivity", "e4", "eplus", *(("aou",) if AOU else ()), pp.OWN_TABLES)
    assert pp.offered_pathways("gs://bucket/root") == (*(("aou",) if AOU else ()), pp.OWN_TABLES)
    assert ("aou" in pp.RUNNER_GUIDE) == ("aou" in pp.COMMON_SETTINGS) == ("aou" in status._DEFAULT_ROOTS) == AOU


# --- a tree without All of Us --------------------------------------------------------------------


def test_without_all_of_us_it_is_not_offered_and_nothing_crashes(tmp_path):
    """The public tree's answers, from a fresh interpreter that cannot see the package."""
    pytest.importorskip("streamlit")
    found = _run(_HIDE + """
import json, pathlib, sys

from riseup.preprocessing import datasets
from riseup.run import status
from riseup.viz.views import preprocess as pp
from riseup.viz.views import raw as raw_view
from riseup.dashboard import cache
from riseup.dashboard.tabs import explore_raw
from tests.viz import _fixtures as fx

stranger = fx.write_root(pathlib.Path(sys.argv[1]) / "nk")
reports = {k: pp.check_pathway(k, stranger).ok for k in pp.offered_pathways(stranger)}
try:
    pp.check_pathway("aou", stranger)
    refused = None
except ValueError as error:
    refused = str(error)
try:
    raw_view.sessions(stranger, "aou", "x")
    raw = None
except raw_view.RawNotReadable as error:
    raw = str(error)
print(json.dumps({
    "available": datasets.pathway_available("aou"),
    "installed": pp.AOU_INSTALLED,
    "pathways": list(pp.PATHWAYS),
    "bucket": list(pp.offered_pathways("gs://bucket/root")),
    "local": list(pp.offered_pathways(str(stranger))),
    "guides": sorted(pp.RUNNER_GUIDE), "common": sorted(pp.COMMON_SETTINGS),
    "suggested": pp.suggest_pathway({k: pp.check_pathway(k, stranger) for k in reports},
                                    has_recordings=False).key,
    "refused": refused, "raw": raw,
    "default_roots": sorted(status._DEFAULT_ROOTS),
    "bucket_lookup": cache.aou_cache_bucket(),
    "raw_pathway": explore_raw.pathway_of(str(stranger), None),
    "loaded": sorted(m for m in sys.modules if any(m == h or m.startswith(h + ".") for h in HIDDEN)),
}))
""", str(tmp_path))
    assert found["available"] is False and found["installed"] is False
    assert found["pathways"] == ["axivity", "e4", "eplus", pp.OWN_TABLES]
    assert found["bucket"] == [pp.OWN_TABLES]
    assert found["local"] == ["axivity", "e4", "eplus", pp.OWN_TABLES]
    assert "aou" not in found["guides"] and "aou" not in found["common"]
    assert found["suggested"] == pp.OWN_TABLES
    assert "no pathway 'aou' here" in found["refused"]
    assert found["raw"] == raw_view.NO_READER  # no reader here, rather than All of Us's words
    assert "aou" not in found["default_roots"]
    assert found["bucket_lookup"] is None and found["raw_pathway"] is None
    assert found["loaded"] == []
