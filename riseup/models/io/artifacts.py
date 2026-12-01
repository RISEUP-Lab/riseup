"""THE model store: weights plus the spec that made them.

A fitted artifact is **weights and the spec together**, never weights alone. A
checkpoint without its input spec -- channel set, epoch length, window shape,
normalisation, mask semantics -- is unusable by anyone else, and unusable by us
on a second cohort. That is the release artifact; this module makes it the
on-disk one too, so the two cannot drift.

```
<directory>/
├── spec.json            the input contract, the fitted normalisation, the provenance
└── model.safetensors    the parameters
```

**One format.** ``pretrain`` writes its artifact into its own run directory
(``runs/<run_id>/``), which is what ``predict`` reads. A model store at an
address that outlives any one run, ``<root>/models/<model_id>/``, is named and
listed here (:func:`model_dir`, :func:`list_models`) but not built: no command
writes a model there. This module is the one writer of weights.

🛑 **Location-independent, by the same signature as the table stores.**
``directory: Path | str`` plus an optional ``filesystem=``, because a model
trained on cohort A is applied to cohort B and the two may not live in the same
place. On the Workbench a checkpoint is *bulk and persistent*, so it
belongs in a bucket, not on the VM disk. So every function here that reads,
writes or lists calls ``paths.location`` on its directory first, which refuses
a bucket URI given no ``filesystem=``: ``pathlib.Path("gs://b/k")`` is the
relative local path ``gs:/b/k``, and the weights would land on the machine's own
disk with nothing to say so (``io/runs.py``, "Two refusals at the store's edge").

🛑 **Nothing here uploads anywhere.** Publishing weights (to Hugging Face, say)
is not built. Weights trained on data under a data-use agreement may be released
only where its terms permit it -- a question whose substance is memorisation and
membership inference, not paperwork.

Kept models: one writer, three formats, never a pickle
-------------------------------------------------------
A **kept model** is a fitted
model written into its round's ``model/`` directory of the run tree, by
:func:`save_model` and read back by :func:`load_model` -- the one writer and
reader of weights, whatever the model:

=========================  ============================================================
a network                  ``spec.json`` + ``model.safetensors`` (:func:`save_artifact`)
XGBoost (``xgboost``,      ``model.json`` (XGBoost's own JSON) + ``wrapper.json``
``xgboost_regressor``)
every other table model    ``model.skops``: RISE UP's ``TableModel`` wrapper around the
                           fitted scikit-learn estimator
=========================  ============================================================

🛑 **Never a pickle**, which runs code when it is loaded. A ``skops`` file is
loaded trusting **skops's own default types and an exact list of names, nothing
else**: :data:`TRUSTED_TYPES`, RISE UP's wrapper (:data:`TRUSTED_WRAPPERS`) and
each scikit-learn or NumPy type a kept table model was found to need, every one
named with its reason. The types the file asks to be trusted
(``skops.io.get_untrusted_types``, which reads its schema and constructs nothing)
are checked against that list by :func:`trusted_types`; one outside it refuses
the file (:class:`UntrustedModel`, naming it) before anything in it is built, and
the list itself is what ``skops.io.loads`` is given. Trusting a whole library
would not do: a class can run code when its state is restored (SciPy's
distributions ``exec`` a string they hold), so a name is trusted only when it
has been looked at. A kept model asking for a type outside the list is written
with a warning (:func:`save_model`) and refused when loaded, until its type is
added here with a reason.

**The weights' checksum.** :func:`save_model` writes ``written.json`` last
(:data:`WRITTEN_NAME`): each file of the model with its SHA-256 (the same as
``shasum -a 256 <file>`` prints), and the code and package versions that wrote
them. ``kept.json`` and the experiment's pointer copy the checksum
(``models.kept``), and :func:`load_model`, given it, compares it on the bytes it
reads before building anything (:class:`WeightsMismatch`). A model written
before the checksum was recorded has none: *unknown*, never a mismatch. Writing
a model again gives other bytes for the same fit (``skops`` names its members by
object id), so a rewritten ``model/`` is other weights.

Why the spec is plain JSON and the weights are safetensors
----------------------------------------------------------

So that reading *what a model expects* costs no torch import: the dashboard's
Models tab has to answer *which models can I run here?* from a root's
capabilities and the model declarations, and ``viz`` may not import ``models``
at all, let alone torch. Declarations arrive as data, the fitted normalisation
included (``ChannelTransform.state_dict`` is plain lists). And safetensors
carries no pickle, so loading weights from a shared bucket executes nothing.
"""

from __future__ import annotations

import json
import typing as t

from riseup.preprocessing.io import paths

__all__ = [
    "MODELS_DIRNAME",
    "MODEL_FORMATS",
    "SKOPS_NAME",
    "SPEC_NAME",
    "TRUSTED_TYPES",
    "TRUSTED_WRAPPERS",
    "UntrustedModel",
    "WEIGHTS_NAME",
    "WRITTEN_NAME",
    "WeightsMismatch",
    "WRAPPER_NAME",
    "XGBOOST_NAME",
    "has_model",
    "list_models",
    "load_model",
    "load_weights",
    "model_dir",
    "model_format",
    "read_spec",
    "read_written",
    "save_artifact",
    "save_model",
    "trusted_types",
    "weights_checksum",
]

#: Where fitted models live under a root, at the address that outlives a run.
MODELS_DIRNAME: str = paths.MODELS_DIRNAME

SPEC_NAME: str = "spec.json"
WEIGHTS_NAME: str = "model.safetensors"


def model_dir(root: paths.StorePath, model_id: str) -> paths.StorePath:
    """The directory one fitted model occupies in the model store, without creating it."""
    from riseup.models.schema import ID_PATTERN

    if not ID_PATTERN.fullmatch(model_id):
        raise ValueError(
            f"{model_id!r} must match {ID_PATTERN.pattern}; it becomes a directory name"
        )
    return paths.join(root, MODELS_DIRNAME, model_id)


def save_artifact(
    directory: paths.StorePath,
    *,
    spec: t.Mapping[str, t.Any],
    state_dict: t.Mapping[str, t.Any],
    filesystem: "t.Any | None" = None,
    digests: dict[str, str] | None = None,
) -> paths.StorePath:
    """Write the spec, then the weights; ``digests``, when given, is filled with each file's SHA-256.

    Parameters
    ----------
    directory : Path or str
        A run directory, or :func:`model_dir`'s answer.
    spec : mapping
        The input contract and provenance, the fitted normalisation included
        (``"normalisation": transform.state_dict()``). Plain JSON-able data --
        readable without importing torch.
    state_dict : mapping
        The model parameters; tensors, moved to the CPU here.

    Returns
    -------
    The directory.
    """
    from safetensors.torch import save as save_safetensors

    paths.location(directory, filesystem)
    # The spec goes down FIRST. A directory holding weights with no spec is
    # worse than an empty one: it looks complete and cannot be used, and
    # nothing downstream can tell what input it expects.
    spec_bytes = json.dumps(spec, indent=2, sort_keys=True).encode("utf-8")
    paths.write_bytes(paths.join(directory, SPEC_NAME), spec_bytes, filesystem)
    tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in state_dict.items()}
    weights = save_safetensors(tensors)
    paths.write_bytes(paths.join(directory, WEIGHTS_NAME), weights, filesystem)
    if digests is not None:
        digests.update({SPEC_NAME: sha256_hex(spec_bytes), WEIGHTS_NAME: sha256_hex(weights)})
    return directory


def sha256_hex(data: bytes) -> str:
    """A file's SHA-256 as ``shasum -a 256`` prints it: the one checksum of a kept model's files."""
    import hashlib

    return hashlib.sha256(data).hexdigest()


def read_spec(directory: paths.StorePath, *, filesystem: "t.Any | None" = None) -> dict:
    """One artifact's input contract and provenance, with no torch import.

    This is what the capability matrix is built from: the
    model declares what it needs, the root declares what it holds, and the
    matrix falls out.
    """
    paths.location(directory, filesystem)
    path = paths.join(directory, SPEC_NAME)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no spec at {path}")
    return json.loads(paths.read_bytes(path, filesystem).decode("utf-8"))


def load_weights(directory: paths.StorePath, *, filesystem: "t.Any | None" = None) -> dict:
    """One artifact's parameters, as CPU tensors."""
    from safetensors.torch import load as load_safetensors

    paths.location(directory, filesystem)
    path = paths.join(directory, WEIGHTS_NAME)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no weights at {path}")
    return load_safetensors(paths.read_bytes(path, filesystem))


def list_models(root: paths.StorePath, *, filesystem: "t.Any | None" = None) -> list[str]:
    """Every fitted model in the model store under a root, sorted. Listings only."""
    paths.location(root, filesystem)
    base = paths.join(root, MODELS_DIRNAME)
    if not paths.exists(base, filesystem):
        return []
    return sorted(name for name, is_file in paths.list_dir(base, filesystem) if not is_file)


# --- kept models (module docstring) ----------------------------------------------------

#: A kept model's formats (module docstring): a network's, XGBoost's own, ``skops`` for the rest, and ``none``
#: for a model that fits nothing across people (a per-person detector): its
#: ``model/spec.json`` holds its key and setting and no weight, since it re-learns each new person online.
MODEL_FORMATS: tuple[str, ...] = ("safetensors", "xgboost_json", "skops", "none")
#: The weightless format's name (:data:`MODEL_FORMATS`).
WEIGHTLESS: str = "none"

#: A kept table model (not XGBoost): RISE UP's ``TableModel`` around its estimator, as ``skops``.
SKOPS_NAME: str = "model.skops"
#: A kept XGBoost model's booster, in XGBoost's own JSON format.
XGBOOST_NAME: str = "model.json"
#: Beside it, what RISE UP's wrapper decided (``TableModel.fitted_state``), as JSON: written last.
WRAPPER_NAME: str = "wrapper.json"
#: Written last into ``model/`` by :func:`save_model`: each file's SHA-256 and the versions that wrote them.
WRITTEN_NAME: str = "written.json"
#: The files of each format (:data:`MODEL_FORMATS`), as :func:`save_model` writes them.
FORMAT_FILES: dict[str, tuple[str, ...]] = {"safetensors": (SPEC_NAME, WEIGHTS_NAME),
                                            "xgboost_json": (XGBOOST_NAME, WRAPPER_NAME),
                                            "skops": (SKOPS_NAME,), WEIGHTLESS: (SPEC_NAME,)}

#: RISE UP's own types a kept ``skops`` file may ask to be trusted: the table models' wrapper.
TRUSTED_WRAPPERS: tuple[str, ...] = ("riseup.models.tabular.models.TableModel",
                                     "riseup.models.tabular.models.ClusterModel")

_KNN = ("a nearest-neighbours classifier or regressor (KNeighbors, RadiusNeighbors; the generic sklearn and "
        "sklearn_regressor rungs)")
_TWEEDIE = ("TweedieRegressor's fitted loss (the generic sklearn_regressor rung); a scikit-learn loss holding data "
            "only, restored by __new__ and its __dict__ (it defines no __setstate__), its Cython loss through skops's "
            "own allowed list")

#: Every type, beyond skops's own defaults, a kept ``skops`` file may ask to be trusted: exact names,
#: each with the reason a fitted model needs it, and nothing else (no library is trusted whole: a
#: class may run code when its state is restored). Found by keeping the registry's table models,
#: every scikit-learn classifier the generic ``sklearn`` rung builds, with two and three classes,
#: and every scikit-learn regressor the generic ``sklearn_regressor`` rung builds, and listing what
#: each file asks for (``skops.io.get_untrusted_types``). A name is added only with its reason, and
#: only after reading what restoring that class does.
TRUSTED_TYPES: dict[str, str] = {
    "riseup.models.tabular.models.TableModel":
        "RISE UP's table-model wrapper: its state is data, its builder rebuilt from the registry",
    "riseup.models.tabular.models.ClusterModel":
        "RISE UP's clustering wrapper (a TableModel subclass: kmeans, gaussian_mixture, ward, dummy_cluster): its "
        "state is data (Ward's fitted keys as a dict of text to cluster index), its builder rebuilt from the "
        "registry",
    "numpy.dtype": "the dtype of every fitted estimator's arrays",
    "sklearn.tree._tree.Tree":
        "a fitted decision tree's structure (random_forest, random_forest_regressor; the generic rungs' trees, "
        "forests, bagging, AdaBoost, gradient boosting)",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor":
        "a fitted HistGradientBoostingClassifier's or HistGradientBoostingRegressor's trees (hgb, hgb_regressor)",
    "sklearn.neighbors._kd_tree.KDTree": f"the index of {_KNN}, algorithm 'kd_tree' (or 'auto' choosing it)",
    "sklearn.neighbors._ball_tree.BallTree": f"the index of {_KNN}, algorithm 'ball_tree'",
    "sklearn.metrics._dist_metrics.EuclideanDistance64":
        f"the index's distance in {_KNN}, metric 'euclidean' or 'l2' (the default minkowski, p=2)",
    "sklearn.metrics._dist_metrics.ManhattanDistance64":
        f"the index's distance in {_KNN}, metric 'manhattan', 'cityblock' or 'l1'",
    "sklearn.metrics._dist_metrics.ChebyshevDistance64":
        f"the index's distance in {_KNN}, metric 'chebyshev' or 'infinity'",
    "sklearn.metrics._dist_metrics.MinkowskiDistance64":
        f"the index's distance in {_KNN}, minkowski with p other than 1 or 2",
    "sklearn.calibration._CalibratedClassifier": "CalibratedClassifierCV's fitted (classifier, calibrators) pairs",
    "sklearn.calibration._SigmoidCalibration": "CalibratedClassifierCV's calibrator, method 'sigmoid' (the default)",
    "sklearn.calibration._TemperatureScaling": "CalibratedClassifierCV's calibrator, method 'temperature'",
    "sklearn.gaussian_process._gpc._BinaryGaussianProcessClassifierLaplace":
        "GaussianProcessClassifier's fitted binary model(s)",
    "sklearn.gaussian_process.kernels.ConstantKernel":
        "GaussianProcessClassifier's and GaussianProcessRegressor's default kernel, 1.0 * RBF(1.0)",
    "sklearn.gaussian_process.kernels.Product":
        "GaussianProcessClassifier's and GaussianProcessRegressor's default kernel, 1.0 * RBF(1.0)",
    "sklearn.gaussian_process.kernels.RBF":
        "GaussianProcessClassifier's and GaussianProcessRegressor's default kernel, 1.0 * RBF(1.0)",
    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer":
        "MLPClassifier's and MLPRegressor's solver state, solver 'adam' (the default)",
    "sklearn.neural_network._stochastic_optimizers.SGDOptimizer":
        "MLPClassifier's and MLPRegressor's solver state, solver 'sgd'",
    "sklearn._loss.loss.HalfTweedieLoss": f"{_TWEEDIE}: a log link (power above 0 by default, or link 'log')",
    "sklearn._loss.loss.HalfTweedieLossIdentity": f"{_TWEEDIE}: an identity link (power 0, the default, or link "
                                                  "'identity')",
}


def _skops_io():
    """``skops.io``, imported **without loading torch** into a process that has not loaded it.

    Importing ``skops.io`` walks scikit-learn's modules, one of which imports
    torch when it is installed. A table-only experiment must not load torch: on
    macOS torch must load before ``riseup.preprocessing`` (skdh) and XGBoost runs
    single-threaded beside it (``models/openmp.py``). So, while torch is not
    loaded, the import runs with torch's import refused (a scikit-learn module
    that finds torch absent leaves it out, as on a machine without it); a
    process that has loaded torch imports ``skops.io`` as it is.
    """
    import importlib.abc
    import sys

    if "skops.io" in sys.modules or "torch" in sys.modules:
        from skops import io as skops_io

        return skops_io

    class _NoTorch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "torch" or name.startswith("torch."):
                raise ImportError(f"{name} is not loaded while skops.io is imported (models/io/artifacts.py)")
            return None

    finder = _NoTorch()
    sys.meta_path.insert(0, finder)
    try:
        from skops import io as skops_io
    finally:
        sys.meta_path.remove(finder)
    return skops_io


class UntrustedModel(ValueError):
    """A kept model file asking to trust a type outside :data:`TRUSTED_TYPES`: refused, nothing built."""


class WeightsMismatch(ValueError):
    """A kept model's files are not the bytes recorded when it was kept (:func:`load_model`): refused, nothing built."""


def trusted_types(names: t.Iterable[str]) -> list[str]:
    """The exact list a kept ``skops`` file is loaded with, once every type it asks for is on it; else a refusal.

    ``names`` are the types the file asks to be trusted beyond skops's own
    defaults (``skops.io.get_untrusted_types``, read from its schema: nothing
    constructed). Each must be a key of :data:`TRUSTED_TYPES`, by its exact
    name; the list returned, the one ``skops.io.loads`` is given, is
    :data:`TRUSTED_TYPES` itself, so what is trusted never depends on the file.

    Raises
    ------
    UntrustedModel
        Naming every type the file asks for that is not on the list.
    """
    refused = sorted(set(names) - set(TRUSTED_TYPES))
    if refused:
        raise UntrustedModel(
            f"the kept model file asks to trust type(s) {refused}, which RISE UP does not trust: a kept model is "
            "loaded trusting skops's defaults and the exact types of artifacts.TRUSTED_TYPES alone; "
            "the file is refused and nothing in it was built")
    return sorted(TRUSTED_TYPES)


def model_format(model: t.Any) -> str:
    """The format :func:`save_model` writes ``model`` in (:data:`MODEL_FORMATS`): XGBoost's JSON for the keys of
    ``tabular.models.XGBOOST_ESTIMATORS``, ``skops`` for every other table model, safetensors for a network."""
    from riseup.models.tabular.models import XGBOOST_ESTIMATORS, TableModel

    if getattr(model, "fits_across_people", True) is False:
        return WEIGHTLESS
    if isinstance(model, TableModel):
        return "xgboost_json" if model.key in XGBOOST_ESTIMATORS else "skops"
    if hasattr(model, "kept_state") and hasattr(model, "network_"):
        return "safetensors"
    raise ValueError(f"no kept-model format for a {type(model).__name__}: a table model or a supervised array "
                     "model is kept")


def kept_format(key: str) -> str:
    """The format a model of registry key ``key`` is kept in: :func:`model_format`'s rule, read from its declaration.

    Its ``ModelSpec`` (``registry.MODELS``): a per-person detector (``fits_across_people`` false) keeps no weights,
    a table model is kept as XGBoost's JSON (``tabular.models.XGBOOST_ESTIMATORS``) or ``skops``, an array model as
    safetensors. What a check of a round's path length counts in its ``model/`` (``runs.round_files``);
    ``tests/models/io/test_run_path_length.py`` holds it to :func:`model_format` on every registered model.

    Raises
    ------
    KeyError
        A key the registry does not hold.
    ValueError
        A model of no kept-model format (a pre-training model).
    """
    from riseup.models import registry
    from riseup.models.tabular.models import XGBOOST_ESTIMATORS

    spec = registry.MODELS.get(key).spec
    if spec is not None and not spec.fits_across_people:
        return WEIGHTLESS
    if spec is not None and spec.input_kind == "table":
        return "xgboost_json" if key in XGBOOST_ESTIMATORS else "skops"
    if spec is not None and spec.input_kind == "array" and not spec.objectives:
        return "safetensors"
    raise ValueError(f"model {key!r} is kept in no format: a table model or a supervised array model is kept")


def has_model(directory: paths.StorePath, *, filesystem: "t.Any | None" = None) -> str | None:
    """The format of the whole kept model in ``directory`` (a round's ``model/``), or ``None``.

    Whole: every file of its format is there (a write that died half-way is no model).
    """
    paths.location(directory, filesystem)

    def present(*names: str) -> bool:
        return all(paths.exists(paths.join(directory, name), filesystem) for name in names)

    if present(SPEC_NAME, WEIGHTS_NAME):
        return "safetensors"
    if present(XGBOOST_NAME, WRAPPER_NAME):
        return "xgboost_json"
    if present(SKOPS_NAME):
        return "skops"
    if present(SPEC_NAME):
        spec = json.loads(paths.read_bytes(paths.join(directory, SPEC_NAME), filesystem).decode("utf-8"))
        if spec.get("format") == WEIGHTLESS:
            return WEIGHTLESS
    return None


def save_model(
    directory: paths.StorePath,
    model: t.Any,
    *,
    key: str,
    normalisation: t.Mapping[str, t.Any] | None = None,
    filesystem: "t.Any | None" = None,
) -> str:
    """Write a fitted model into ``directory`` (a round's ``model/``) in its format; return the format.

    Parameters
    ----------
    directory : Path or str
    model : TableModel or SupervisedArrayModel
        Fitted.
    key : str
        Its registry key (``registry.MODELS``), recorded so it is rebuilt by the same builder.
    normalisation : mapping, optional
        A network's fitted input statistics (``data.arrays.standardise``'s record), written into
        its ``spec.json`` with it: weights never travel without their input contract.
    filesystem : pyarrow.fs.FileSystem, optional

    Raises
    ------
    ValueError
        A model of no kept-model format.
    """
    paths.location(directory, filesystem)
    fmt = model_format(model)
    paths.mkdir(directory, filesystem)
    # The record of the files goes first, and is written again last: a write that dies half-way leaves no
    # checksum describing files it replaced.
    written = paths.join(directory, WRITTEN_NAME)
    if paths.exists(written, filesystem):
        paths.remove_file(written, filesystem)
    digests: dict[str, str] = {}

    def write(name: str, data: bytes) -> None:
        paths.write_bytes(paths.join(directory, name), data, filesystem)
        digests[name] = sha256_hex(data)

    if fmt == WEIGHTLESS:
        # No weight: the key and the setting it is rebuilt from, nothing person-level; and what the model says
        # it was scored with beside its setting (a directional contrast's target id), never read back as a setting.
        spec = {"format": WEIGHTLESS, "model": key, "setting": dict(model.setting())}
        facts = getattr(model, "weightless_facts", None)
        extra = {} if facts is None else dict(facts())
        clash = sorted(set(extra) & set(spec))
        if clash:
            raise ValueError(f"a weightless model's facts may not restate {clash}")
        spec.update(extra)
        write(SPEC_NAME, json.dumps(spec, indent=2, sort_keys=True).encode("utf-8"))
    elif fmt == "skops":
        skops_io = _skops_io()
        data = skops_io.dumps(model)
        outside = sorted(set(skops_io.get_untrusted_types(data=data)) - set(TRUSTED_TYPES))
        if outside:  # kept all the same: the experiment's results do not hang on it; applying it is refused
            import warnings

            warnings.warn(f"model {key!r} is kept in {directory}, and loading it will be refused: it needs type(s) "
                          f"{outside}, which artifacts.TRUSTED_TYPES does not list", stacklevel=2)
        write(SKOPS_NAME, data)
    elif fmt == "xgboost_json":
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as scratch:
            local = pathlib.Path(scratch) / XGBOOST_NAME
            model._estimator.save_model(str(local))
            write(XGBOOST_NAME, local.read_bytes())
        # The wrapper last: has_model reads a model as whole once it is there.
        write(WRAPPER_NAME, json.dumps(model.fitted_state(), indent=2, sort_keys=True).encode("utf-8"))
    else:
        spec = {"format": "safetensors", "model": key, "state": model.kept_state(),
                "normalisation": None if normalisation is None else dict(normalisation)}
        save_artifact(directory, spec=spec, state_dict=model.network_.state_dict(), filesystem=filesystem,
                      digests=digests)
    _write_written(directory, fmt, digests, filesystem=filesystem)
    return fmt


def _write_written(directory: paths.StorePath, fmt: str, digests: t.Mapping[str, str], *, filesystem) -> None:
    from riseup.models.io import runs

    paths.location(directory, filesystem)
    body = {"format": fmt, "files": {name: digests[name] for name in sorted(digests)},
            "code_version": runs.code_version(), "packages": runs.package_versions()}
    paths.write_bytes(paths.join(directory, WRITTEN_NAME), json.dumps(body, indent=2, sort_keys=True).encode("utf-8"),
                      filesystem)


def read_written(directory: paths.StorePath, *, filesystem: "t.Any | None" = None) -> dict | None:
    """``model/written.json`` (:data:`WRITTEN_NAME`): ``{"format", "files": {<file>: <sha256>}, "code_version",
    "packages"}``, or ``None`` for a model written before it was recorded (or no model)."""
    paths.location(directory, filesystem)
    path = paths.join(directory, WRITTEN_NAME)
    if not paths.exists(path, filesystem):
        return None
    return json.loads(paths.read_bytes(path, filesystem).decode("utf-8"))


def weights_checksum(directory: paths.StorePath, *, filesystem: "t.Any | None" = None) -> dict[str, str] | None:
    """The SHA-256 of each file of the model in ``directory`` as :func:`save_model` recorded it, or ``None`` (unknown).

    What ``kept.json`` and an experiment's pointer pin (``weights_sha256``),
    and :func:`load_model` checks. Read from ``written.json``, never computed
    from the files: a checksum made at reading time would vouch for whatever
    is there.
    """
    written = read_written(directory, filesystem=filesystem)
    return None if written is None else dict(written["files"])


def load_model(
    directory: paths.StorePath,
    *,
    filesystem: "t.Any | None" = None,
    device: str = "cpu",
    expected_sha256: t.Mapping[str, str] | None = None,
) -> t.Any:
    """Read a kept model back from ``directory`` (a round's ``model/``), in the format its files say.

    ``expected_sha256`` (``{<file>: <sha256>}``, :func:`weights_checksum` as
    recorded when the model was kept; ``models.kept.load_model`` passes it) is
    compared with the bytes read, every file before anything is built: other
    bytes are refused (:class:`WeightsMismatch`). ``None`` checks nothing (a
    round that is no kept model, or a checksum unknown).

    A ``skops`` file is loaded with the exact list of trusted types
    (:func:`trusted_types`), and must hold a ``TableModel``; XGBoost's JSON is
    loaded into a fresh ``XGBClassifier`` or ``XGBRegressor``, as the wrapper's
    key says (``tabular.models.XGBOOST_ESTIMATORS``); a network is built from its
    ``spec.json`` and given its safetensors weights on ``device``. A table
    model's builder is rebuilt from the registry by the key and parameters the
    file records, and the generic ``sklearn`` rung's builder constructs only a
    scikit-learn estimator class (``tabular.models.sklearn_estimator``): a file
    naming anything else is refused before it is called.

    Raises
    ------
    FileNotFoundError
        No whole kept model in ``directory``.
    UntrustedModel
        A ``skops`` file asking to trust a type outside :data:`TRUSTED_TYPES`, or holding no ``TableModel``.
    WeightsMismatch
        Files other than ``expected_sha256`` records.
    ValueError
        A table model's recorded estimator that is not a scikit-learn estimator class.
    """
    paths.location(directory, filesystem)
    fmt = has_model(directory, filesystem=filesystem)
    if fmt is None:
        raise FileNotFoundError(f"no kept model in {directory}")
    data = {name: paths.read_bytes(paths.join(directory, name), filesystem) for name in FORMAT_FILES[fmt]}
    if expected_sha256 is not None:
        _check_checksum(directory, fmt, data, expected_sha256)
    if fmt == WEIGHTLESS:
        from riseup.models import registry

        spec = json.loads(data[SPEC_NAME].decode("utf-8"))
        return registry.MODELS.build(spec["model"], **spec["setting"])
    if fmt == "skops":
        from riseup.models.tabular.models import TableModel

        skops_io = _skops_io()
        data = data[SKOPS_NAME]
        trusted = trusted_types(skops_io.get_untrusted_types(data=data))
        model = skops_io.loads(data, trusted=trusted)
        if not isinstance(model, TableModel):
            raise UntrustedModel(f"the kept model file in {directory} holds a {type(model).__name__}, not RISE UP's "
                                 "TableModel")
        return model
    if fmt == "xgboost_json":
        import pathlib
        import tempfile

        from riseup.models import openmp
        from riseup.models.tabular.models import XGBOOST_ESTIMATORS, TableModel

        state = json.loads(data[WRAPPER_NAME].decode("utf-8"))
        if state.get("key") not in XGBOOST_ESTIMATORS:
            raise ValueError(f"the kept XGBoost model in {directory} records key {state.get('key')!r}; an XGBoost "
                             f"model is one of {sorted(XGBOOST_ESTIMATORS)}")
        openmp.guard_second_runtime("xgboost")
        import xgboost

        estimator = getattr(xgboost, XGBOOST_ESTIMATORS[state["key"]])()
        with tempfile.TemporaryDirectory() as scratch:
            local = pathlib.Path(scratch) / XGBOOST_NAME
            local.write_bytes(data[XGBOOST_NAME])
            estimator.load_model(str(local))
        return TableModel.restore(state, estimator)
    from safetensors.torch import load as load_safetensors

    from riseup.models import registry

    spec = json.loads(data[SPEC_NAME].decode("utf-8"))
    model = registry.MODELS.build(str(spec["model"]), **dict(spec["state"]["params"]))
    return model.restore(spec["state"], load_safetensors(data[WEIGHTS_NAME]), device=device)


def _check_checksum(directory, fmt: str, data: t.Mapping[str, bytes], expected: t.Mapping[str, str]) -> None:
    """Refuse a kept model whose files are not the bytes ``expected`` records (:func:`load_model`)."""
    if set(expected) != set(data):
        raise WeightsMismatch(f"the kept model in {directory} is a {fmt!r} model of files {sorted(data)}, and was "
                              f"kept as files {sorted(expected)}: it was written again after it was kept. Keep it "
                              "again by running the experiment that keeps it")
    for name in sorted(data):
        read = sha256_hex(data[name])
        if read != expected[name]:
            raise WeightsMismatch(f"the kept model's {name} in {directory} is not the file it was kept with (SHA-256 "
                                  f"{read}, recorded {expected[name]}): it was written again, or changed, after it "
                                  "was kept. Keep it again by running the experiment that keeps it")
