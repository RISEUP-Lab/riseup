"""Layering of ``riseup/models``: one W&B importer, nothing from the layers above, a torch-free registry."""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys
import textwrap

import pytest

import riseup.models

ROOT = pathlib.Path(riseup.models.__file__).parent
RISEUP = ROOT.parent
WANDB_MODULE = ROOT / "train" / "logging" / "wandb_sink.py"


def _modules(root):
    return sorted(root.rglob("*.py"))


def _dotted_imports(path):
    """Every import in the file, nested ones included."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _imports_package(path, package):
    return {n for n in _dotted_imports(path) if n == package or n.startswith(f"{package}.")}


def test_there_are_modules_to_check():
    assert len(_modules(ROOT)) >= 15


@pytest.mark.parametrize("path", _modules(RISEUP), ids=lambda p: str(p.relative_to(RISEUP)))
def test_only_the_sink_imports_wandb(path):
    """The one export route is one module, so its allow-list cannot be walked around."""
    if path == WANDB_MODULE:
        assert _imports_package(path, "wandb")
    else:
        assert not _imports_package(path, "wandb")


@pytest.mark.parametrize("path", _modules(ROOT), ids=lambda p: str(p.relative_to(ROOT)))
def test_models_imports_nothing_from_the_layers_above_it_or_from_src(path):
    for package in ("riseup.dashboard", "riseup.viz", "riseup.analysis", "riseup.experiments", "riseup.run",
                    "src"):
        assert not _imports_package(path, package), package


def test_listing_the_registry_imports_neither_torch_nor_preprocessing():
    code = (
        "import sys; from riseup.models import registry; "
        "assert registry.MODELS.keys() and registry.OBJECTIVES.keys(); "
        "assert registry.MODELS.get('causal_transformer').spec.objectives == ('next_token',); "
        "bad = [m for m in ('torch', 'skdh', 'riseup.preprocessing') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_every_registered_part_is_buildable_or_says_why_not():
    pytest.importorskip("torch")
    from riseup.models import registry

    for reg in (registry.MODELS, registry.OBJECTIVES, registry.OPTIMISERS, registry.SCHEDULERS,
                registry.EPOCH_SCHEDULERS, registry.TRAINING_LOSSES):
        for key in reg.keys():
            available, reason = reg.availability(key)
            assert available or reason
            module, _, attribute = reg.get(key).builder.partition(":")
            assert hasattr(__import__(module, fromlist=[attribute]), attribute), key
    with pytest.raises(KeyError, match="known"):
        registry.MODELS.get("nonsense")


def test_torch_loads_before_skdh_when_the_runner_is_imported():
    """The macOS OpenMP ordering (riseup/models/openmp.py): torch first, or one thread."""
    code = (
        "import sys; import riseup.run.pretrain; "
        "names = list(sys.modules); "
        "assert 'torch' in names and names.index('torch') < names.index('skdh')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_table_only_experiment_leaves_torch_unloaded():
    """🛑 A table-only experiment loads no torch, so nothing warns that skdh came before it and XGBoost runs
    multi-threaded. The runner loads torch only for a spec that needs it (``registry.needs_torch``) and never
    imports ``models.data.arrays``, which imports ``models.data.reader``, which loads torch: the arrays' memory
    refusal is looked up where a run imported arrays, and a run that did not has none to catch."""
    runner = RISEUP / "run" / "experiment.py"
    imported = [n for n in ast.walk(ast.parse(runner.read_text(encoding="utf-8")))
                if isinstance(n, ast.ImportFrom) and n.module in ("riseup.models.data", "riseup.models.data.arrays")
                and (n.module.endswith("arrays") or any(a.name == "arrays" for a in n.names))]
    assert not imported, "the experiment runner imports models.data.arrays, and with it torch"
    code = (
        "import sys, warnings; warnings.simplefilter('error'); import riseup.preprocessing; "
        "import riseup.run.experiment as runner; "
        "assert runner._arrays_refusal() == (); "
        "assert 'torch' not in sys.modules, 'torch loaded'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_clustering_experiments_dry_run_leaves_torch_unloaded(tmp_path):
    """🛑 A dry run of a clustering experiment, under ``single_split`` or ``descriptive``, loads no torch: the
    clustering preview and ``descriptive``'s planning check read their memory ceiling from ``models.data.memory``,
    which imports nothing, never from ``models.data.arrays``, which loads torch."""
    import json

    from tests.models import _kept_root as kr

    model = RISEUP / "models" / "experiment.py"
    imported = [n for n in ast.walk(ast.parse(model.read_text(encoding="utf-8")))
                if isinstance(n, ast.ImportFrom) and n.module in ("riseup.models.data", "riseup.models.data.arrays")
                and (n.module.endswith("arrays") or any(a.name == "arrays" for a in n.names))]
    assert not imported, "models.experiment imports models.data.arrays, and with it torch"
    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    task = {**{k: v for k, v in kr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
    common = {"task": task, "weighting": "none", "level_aggregation": {"units": "key_value", "blocks": "mean"},
              "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    metrics = {"report": ["ami", "ari", "silhouette"], "threshold_policy": None}
    specs = {
        "split.json": {**common, "protocol": "single_split", "metrics": metrics,
                       "rungs": {"kmeans2": {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}},
                       "selection": {"metric": "ami", "level": "participant"}},
        "describe.json": {**common, "protocol": "descriptive", "metrics": metrics,
                          "rungs": {"ward": {"model": "ward", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}}},
    }
    for name, body in specs.items():
        path = tmp_path / name
        path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
        code = (
            "import sys, warnings; warnings.simplefilter('error'); import riseup.preprocessing; "
            "import riseup.run.experiment as runner; "
            f"code = runner.main(['--data-root', {str(root)!r}, '--experiment', {str(path)!r}, '--dry-run']); "
            "assert code in (0, None), code; "
            "assert 'torch' not in sys.modules, 'torch loaded'"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8")
        assert done.returncode == 0, f"{name}: {done.stderr[-2000:]}"
        if name == "describe.json":
            assert "memory: at least" in done.stdout  # Ward's estimate against the ceiling was printed


@pytest.mark.skipif(sys.platform != "darwin", reason="the OpenMP ordering crash is macOS's")
@pytest.mark.parametrize("threads", [None, "4"], ids=["OMP_NUM_THREADS-unset", "OMP_NUM_THREADS-4"])
@pytest.mark.parametrize(
    "imports",
    ["import skdh; from riseup.models.data import reader", "import skdh, torch; from riseup.models.data import reader"],
    ids=["skdh-then-reader", "skdh-then-torch-then-reader"],
)
def test_the_crashing_import_order_is_survived_on_one_thread(imports, threads):
    """The orders the guard cannot prevent must degrade, not segfault, whatever ``OMP_NUM_THREADS`` asks for: more
    than one thread crashes in this order as the unset default does. The variable is set in the child only."""
    import os

    pytest.importorskip("torch")
    code = (
        "import warnings; warnings.simplefilter('ignore'); "
        f"{imports}; import torch; "
        "assert torch.get_num_threads() == 1; "
        "layer = torch.nn.TransformerEncoderLayer(16, 2, 32, batch_first=True); "
        "layer(torch.rand(64, 167, 16)).sum().backward(); print('survived')"
    )
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    if threads is not None:
        env["OMP_NUM_THREADS"] = threads
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env)
    assert result.returncode == 0 and "survived" in result.stdout, result.stderr[-500:]


def test_without_torch_the_guard_neither_warns_nor_pins_openmp():
    """Where torch is not installed (no ``riseup[models]``) there is nothing to protect, so the macOS
    branch says nothing and leaves ``OMP_NUM_THREADS`` alone, even with ``skdh`` loaded."""
    code = (
        "import importlib.util, os, sys, types, warnings; "
        "real = importlib.util.find_spec; "
        "importlib.util.find_spec = lambda name, *a, **k: None if name == 'torch' else real(name, *a, **k); "
        "sys.modules.setdefault('skdh', types.ModuleType('skdh')); sys.platform = 'darwin'; "
        "os.environ.pop('OMP_NUM_THREADS', None); "
        "from riseup.models import openmp; "
        "warnings.simplefilter('error'); openmp.load_torch_first(); "
        "assert 'OMP_NUM_THREADS' not in os.environ"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_torch_that_is_found_but_does_not_import_leaves_one_thread_pinned_and_says_so():
    """With ``skdh`` loaded and the variable unset, the guard sets ``OMP_NUM_THREADS=1`` before importing torch; a
    torch that is found but fails to import leaves the variable set for the process, so the guard still warns."""
    code = textwrap.dedent("""
        import importlib.util, os, sys, types, warnings

        real = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a, **k: object() if name == "torch" else real(name, *a, **k)


        class Broken:
            def find_spec(self, name, path=None, target=None):
                if name == "torch":
                    raise ImportError("a broken torch")


        sys.meta_path.insert(0, Broken())
        sys.modules.setdefault("skdh", types.ModuleType("skdh"))
        sys.platform = "darwin"
        os.environ.pop("OMP_NUM_THREADS", None)
        from riseup.models import openmp

        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            openmp.load_torch_first()
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert [w for w in said if issubclass(w.category, RuntimeWarning) and "one CPU thread" in str(w.message)], said
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("given", [None, "4", "0", "1"], ids=["unset", "four", "zero", "one"])
def test_the_xgboost_guard_pins_one_thread_whatever_the_user_set(monkeypatch, given):
    """Beside a loaded torch on macOS, XGBoost's runtime crashes with more than one thread whether the user set
    ``OMP_NUM_THREADS`` or not: the guard sets 1 and warns, naming a value it replaced; the user's own 1 is kept, and
    nothing is said. The environment is monkeypatched, and restored after."""
    import os
    import types
    import warnings

    from riseup.models import openmp

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "torch", sys.modules.get("torch") or types.ModuleType("torch"))
    if given is None:
        # Set first so the deletion is undone: a deletion of an unset variable registers no restore, and the guard's
        # 1 would then outlive the test.
        monkeypatch.setenv("OMP_NUM_THREADS", "unset")
        monkeypatch.delenv("OMP_NUM_THREADS")
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", given)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        openmp.guard_second_runtime("a_package_never_imported")
    assert os.environ["OMP_NUM_THREADS"] == "1"
    words = [str(w.message) for w in said if issubclass(w.category, RuntimeWarning)]
    if given == "1":
        assert words == []
    else:
        assert len(words) == 1 and "one thread" in words[0], words
        assert (f"OMP_NUM_THREADS was {given!r}" in words[0]) == (given is not None), words


def test_with_skdh_first_a_set_thread_count_is_pinned_before_torch_loads(tmp_path):
    """With ``skdh`` loaded first and ``OMP_NUM_THREADS=4`` set, ``load_torch_first`` sets the variable to 1 before
    torch is imported (a stand-in torch records the value it found at import) as well as one torch thread after, and
    the warning names the 4 it replaced."""
    (tmp_path / "torch.py").write_text(
        "import os\nSEEN = os.environ.get('OMP_NUM_THREADS')\nTHREADS = []\n\n\n"
        "def set_num_threads(n):\n    THREADS.append(n)\n", encoding="utf-8", newline="\n")
    code = textwrap.dedent(f"""
        import os, sys, types, warnings

        sys.path.insert(0, {str(tmp_path)!r})
        sys.modules.setdefault("skdh", types.ModuleType("skdh"))
        sys.platform = "darwin"
        os.environ["OMP_NUM_THREADS"] = "4"
        from riseup.models import openmp

        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            openmp.load_torch_first()
        import torch

        assert torch.__file__.startswith({str(tmp_path)!r}), torch.__file__
        assert torch.SEEN == "1" and torch.THREADS == [1], (torch.SEEN, torch.THREADS)
        assert os.environ["OMP_NUM_THREADS"] == "1"
        words = [str(w.message) for w in said if issubclass(w.category, RuntimeWarning)]
        assert len(words) == 1 and "OMP_NUM_THREADS was '4'" in words[0], words
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_embeddings_cache_imports_no_torch_and_no_model_package():
    """Planning an embedding run builds the embedder's class and never its weights (``foundation/cache``), so the
    cache module loads neither torch nor a model's package at import."""
    code = (
        "import sys; from riseup.models.foundation import cache; "
        "bad = [m for m in ('torch', 'chronos', 'momentfm', 'mantis', 'transformers') if m in sys.modules]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


_PLAN_A_SET = r"""
import pathlib, sys, tempfile
from riseup.models import experiment as ex
from tests.models import _kept_root as kr

root = kr.write_root(pathlib.Path(tempfile.mkdtemp()) / "root")
spec = ex.load_experiment({
    "task": dict(kr.TASK), "protocol": "single_split", "weighting": "per_person",
    "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
    "rungs": {"probe": {"model": "logreg", "params": {"C": 1.0}, "sources": ["embeddings:chronos"]}},
    "selection": {"metric": "auroc", "level": "participant"},
    "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 5, "seed": 0}, "seed": 0,
    "embedding_sets": {"chronos": {"embedder": "chronos2", "params": {"pooling": "reg"},
                                   "channels": ["steps", "hr_avg"], "transforms": {"steps": "raw", "hr_avg": "raw"}}}})
plans = ex.embedding_plans(root, spec)
assert plans["chronos"][None].run_id.startswith("predict-")
plan = ex.plan_experiment(root, spec)
assert plan.embeddings["chronos"]["state"] == "absent"
bad = [m for m in ("torch", "chronos", "momentfm", "mantis", "transformers") if m in sys.modules]
assert not bad, bad
"""


def test_planning_an_embedding_set_imports_no_torch():
    """A set is loaded, resolved to its run and planned (``models.experiment.embedding_plans``,
    ``plan_experiment``) with no torch and no model package: a readout-only experiment keeps torch out of its process,
    so XGBoost rungs beside it stay multi-threaded on macOS (``models/openmp.guard_second_runtime``)."""
    repo = pathlib.Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", _PLAN_A_SET], check=True, cwd=repo)
