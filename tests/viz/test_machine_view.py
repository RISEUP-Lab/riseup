"""The line on Models ⑤ saying what this computer offers a run. Pure: it takes the facts and says them."""

from __future__ import annotations

from riseup.viz.views import machine as view

GB = 1024 ** 3


def _line(**changes) -> str:
    facts = {"cores": 8, "memory_bytes": 24 * GB, "within_limit": False, "engine": "mps", "engine_name": "mps"}
    return view.machine_line(view.Machine(**{**facts, **changes}))


def test_apple_gpu():
    assert _line() == ("This computer: 8 processor cores and 24 GB of memory. "
                       "Deep-learning models would run on its GPU (Apple MPS).")


def test_an_nvidia_gpu_is_named_as_training_records_it():
    assert _line(engine="cuda", engine_name="NVIDIA A100-SXM4-40GB").endswith(
        "Deep-learning models would run on its GPU (NVIDIA A100-SXM4-40GB).")


def test_processor_only():
    assert _line(engine="cpu", engine_name="cpu").endswith(
        "Deep-learning models would run on the processor: no GPU was found.")


def test_no_pytorch_names_what_would_unlock_it():
    assert _line(engine=view.NO_PYTORCH, engine_name=None).endswith(
        "Deep-learning models need PyTorch, which is not installed here: install `riseup[models]` to run them.")


def test_an_engine_that_could_not_be_asked_is_not_said_to_be_absent():
    line = _line(engine=None, engine_name=None)
    assert line.endswith("could not be checked.")
    assert "no GPU was found" not in line and "not installed" not in line


def test_a_container_limit_is_said():
    assert _line(cores=4, memory_bytes=16 * GB, within_limit=True).startswith(
        "This computer: 4 processor cores and 16 GB of memory (the share of the computer this app may use). ")


def test_one_core_and_a_small_memory():
    assert _line(cores=1, memory_bytes=GB // 2).startswith("This computer: 1 processor core and 0.5 GB of memory.")


def test_what_could_not_be_read_is_left_out():
    assert _line(cores=None).startswith("This computer: 24 GB of memory.")
    assert _line(memory_bytes=None).startswith("This computer: 8 processor cores.")
    assert _line(cores=None, memory_bytes=None) == "Deep-learning models would run on its GPU (Apple MPS)."


# --- while an experiment runs: what its count measures -------------------------------------------------------------


def _progress(**changes) -> str:
    facts = {"cores": 8, "memory_bytes": 24 * GB, "within_limit": False, "engine": "mps", "engine_name": "mps"}
    return view.progress_words(view.Machine(**{**facts, **changes}))


def test_the_count_is_of_model_rounds_not_time():
    """The count is the runner's progress bar's (``models.experiment.PROGRESS_LABEL``), named as the bar names it,
    and said to count model rounds, one model in one round: never *fits*, which the plan counts differently (a model
    round may train its model several times)."""
    from riseup.models import experiment as ex

    assert view.PROGRESS_LABEL == ex.PROGRESS_LABEL  # said again, since viz may not import models
    words = _progress()
    assert f"({ex.PROGRESS_LABEL}: 12/18, for example) is of model rounds, one model in one round each, not of time." \
        in words
    assert "A model round may train its model several times, so the plan's count of models trained is larger." in words
    assert "fit" not in words.lower()
    assert "a neural network such as the CNN can take several minutes for each round" in words
    assert words.endswith("Here it trains on the GPU (Apple MPS).")


def test_with_no_gpu_the_network_trains_on_the_processor():
    assert _progress(engine="cpu", engine_name="cpu").endswith(
        "Here it trains on this computer's processor, as no GPU was found.")


def test_where_the_engine_is_unknown_or_absent_nothing_is_said_of_it():
    for engine in (None, view.NO_PYTORCH):
        words = _progress(engine=engine, engine_name=None)
        assert words.endswith("so the count can seem to stall.") and "Here it trains" not in words


def test_a_missing_package_of_the_models_extra_names_the_install_and_any_other_module_is_left_to_raise():
    words = view.models_extra_words(ModuleNotFoundError("No module named 'pydantic'", name="pydantic"))
    assert words == view.MODELS_EXTRA_WORDS
    assert view.models_extra_words(ModuleNotFoundError(name="torch.nn")) == words  # a submodule, by its package
    assert words.startswith("Designing and training a study needs the `models` extra, which is not installed here")
    assert '`uv tool install "riseup[dashboard,models]"`' in words
    assert '`pip install "riseup[dashboard,models]"`' in words
    assert words.endswith("then restart the app.")
    of_results = view.models_extra_words(ModuleNotFoundError(name="pydantic"), "Reading each model in detail")
    assert of_results == words.replace("Designing and training a study", "Reading each model in detail")
    # Installing the models extra would not bring these: another extra's package, the package's own, an unnamed one.
    for name in ("xgboost", "shap", "neurokit2", "riseup.not_shipped_here", None):
        assert view.models_extra_words(ModuleNotFoundError(name=name)) is None, name


def test_the_models_extra_s_modules_are_its_requirements_by_the_names_python_imports():
    """Held to ``pyproject.toml``'s ``models`` extra: each requirement by its import name (the three whose names
    differ written out here), and, where the extra is installed, each one importable under that name."""
    import importlib.util
    import pathlib
    import re
    import tomllib

    import pytest

    repository = pathlib.Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = pyproject["project"]["optional-dependencies"]["models"]
    distributions = {re.match(r"[A-Za-z0-9._-]+", r).group(0).lower() for r in requirements}
    imported_as = {"pillow": "PIL", "ruamel.yaml": "ruamel", "scikit-learn": "sklearn"}
    assert view.MODELS_EXTRA_MODULES == {imported_as.get(d, d) for d in distributions}
    pytest.importorskip("torch")
    assert [m for m in sorted(view.MODELS_EXTRA_MODULES) if importlib.util.find_spec(m) is None] == []
