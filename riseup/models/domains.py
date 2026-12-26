"""What each registered model's parameters may be: one Pydantic model per model.

A **domain** is the set of values a parameter may take: its type, its bounds,
its choices, and whether ``null`` is one of them. Each model in
``registry.MODELS`` declares its parameters as a Pydantic model here
(``ModelSpec.params_model``), and three readers use it:

- **the gate** (``models.search.check_domains``):
  a searched value, both ends of a searched range, and a rung's fixed
  ``params`` must lie inside the domain, so ``max_depth: -3`` is refused when
  the experiment is loaded, not hours into a run;
- **the dashboard** (later), which reads ``params_model.model_json_schema()``
  -- obtainable where torch is not: this module imports Pydantic only;
- **a reader**, through :func:`describe_domain`, which says a domain in words.

Where the domains come from
---------------------------
Each bound is the **library's own limit**, never a choice of ours: scikit-learn's
``_parameter_constraints`` for ``logreg``, ``random_forest`` and ``hgb``;
XGBoost's documented ranges for ``xgboost``; torch's checks (``nn.Dropout``'s
probability, the optimisers' non-negative rate and decay, Adam's moment decay
rates in ``[0, 1)``, SGD's non-negative momentum, ``ReduceLROnPlateau``'s factor
below 1, ``huber_loss``'s positive ``delta``) and our networks' own
(``kernel_size``, ``n_layers``, ``batch_size``, ``patience`` and ``step_epochs``
at least 1) for the array models. A **regressor** of a
classifier takes the classifier's domain (``random_forest_regressor`` and
``xgboost_regressor`` the classifier's model itself, the array regressors the
classifier's sizes and training settings with a loss of values and
``huber_delta`` in place of a loss of classes and ``focal_gamma``), since its
key differs from the classifier's in the target alone.
A library's limit is narrowed in two cases
only, each said where it is declared: **the builder casts** (``random_forest``'s
``min_samples_leaf`` is passed through ``int()``, so scikit-learn's fraction form
would be truncated to 0), and **a value with no meaning** (a forest of no trees,
a subsample of no rows, zero boosting rounds of patience, a step or plateau
factor of 0, which would stop the learning).

Values are **strict**: a whole number is no number of a float parameter's kind
only by being written ``2``; ``true`` is never 1, ``"5"`` never 5, and ``2.0``
is not a whole number (``Field(strict=True)``). A float parameter accepts a whole
number (``C: 1`` is ``1.0``).

Defaults
--------
A default stated here is the **builder's own** (the signature
``fit.resolve_params`` reads and records), copied so that the JSON Schema can
show it where the builder cannot be imported (an array model's builder imports
torch). ``tests/models/search/test_param_models.py`` holds every copy equal to
its builder, as ``tests/models/test_registry.py`` holds ``Entry.params`` equal
to the builder's keywords; a field with no default is required (an array
model's ``max_epochs``, the generic rung's ``estimator``). The field names are
the entry's ``params`` (plus ``max_epochs``, ``fit.ARRAY_FIT_SETTINGS``, for a
supervised array model).

Settings read under one choice only
-----------------------------------
A supervised array network's training menus
are flat parameters: ``optimiser``, ``scheduler`` and ``loss`` choose a
part, and each of the other settings is read under some of their choices only
(``momentum`` by ``sgd``, ``focal_gamma`` by ``focal``). Each such field says
which in its JSON Schema, ``read_when`` (``{"optimiser": ["sgd"]}``): the one
declaration :func:`reads` collects, which a page reads without torch, and which
:func:`unread` holds a setting against. **A setting the user sets that its
choice does not read is refused**, naming the choices that would read it: in a
rung's fixed ``params``, in a search's space (``models.search.check_domains``;
a search keeps a conditional setting with its choice in an ``@one_of``
alternative), and by the domain's own validator (``model_fields_set``), so a
setting that would be silently ignored never reaches a run.

Settings read above a count only
--------------------------------
One setting is read by the size of the network rather than by a choice: an
LSTM's ``dropout``, which torch's ``nn.LSTM`` applies to the output of every
stacked layer but the last, so not at all with one layer. Its field says so in
its JSON Schema, ``read_above`` (``{"n_layers": 1}``), collected by
:func:`reads_above`. Its default depends on that count: with one layer it is
0, the value that does nothing; above, 0.1, a regularisation that stacked
layers read (``default_above``). :func:`count_defaults` gives the default a
setting takes for a given count: ``fit.resolve_params`` writes it into the
settings a round records and hashes, and the builder takes the same, so a
round's identity holds the value it ran with. :func:`unread_by_count` refuses a
value other than the one-layer default where
the count can never pass the threshold: fixed with ``n_layers`` 1, or searched
while ``n_layers`` is held at 1. A search drawing the count and the setting
together is allowed, since its trials above the threshold read the setting.
The gate and the domain's own validator hold it as they hold ``read_when``.

Not here: what a pair of values allows together (a transformer's ``d_model``
divisible by ``n_heads``; ``patch_len`` dividing a day's epochs, which depends
on the data; Nesterov's momentum needing a momentum above 0) -- the model
refuses those when it is built -- and the generic ``sklearn`` rung's
``estimator_params``, whose domains are scikit-learn's own validation of the
named estimator (applied by the gate's scikit-learn check).
"""

from __future__ import annotations

import functools
import types
import typing as t

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

__all__ = [
    "CausalTransformer",
    "CNN",
    "CNNRegressor",
    "DayTokeniser",
    "DummyCluster",
    "DummyRandom",
    "ForecasterEnsemble",
    "GaussianMixture",
    "KMeans",
    "HGB",
    "LogReg",
    "LSTM",
    "LSTMRegressor",
    "MaskedEncoder",
    "MedianForecaster",
    "MedianWeekendForecaster",
    "MLP",
    "MLPRegressor",
    "NETWORK_CHOICES",
    "NoParameters",
    "Parameters",
    "RandomForest",
    "Ridge",
    "SeasonalNaive",
    "SequenceLSTM",
    "SequenceTransformer",
    "SklearnEstimator",
    "SklearnRegressorEstimator",
    "Transformer",
    "TransformerRegressor",
    "Ward",
    "XGBoost",
    "adapter",
    "describe_domain",
    "fixed",
    "kinds",
    "kind_adapter",
    "reads",
    "count_defaults",
    "reads_above",
    "resolve",
    "unread",
    "unread_by_count",
]

# --- the value types ---------------------------------------------------------------

#: A whole number of at least 1: a count of trees, layers, units, epochs.
Count = t.Annotated[int, Field(strict=True, ge=1)]
#: A whole number of at least 0.
NonNegativeInt = t.Annotated[int, Field(strict=True, ge=0)]
#: A number above 0.
Positive = t.Annotated[float, Field(strict=True, gt=0)]
#: A number of at least 0.
NonNegative = t.Annotated[float, Field(strict=True, ge=0)]
#: A probability, both ends included (``nn.Dropout``'s ``p``).
Probability = t.Annotated[float, Field(strict=True, ge=0, le=1)]
#: A share of something above none, all of it included (XGBoost's ``subsample``).
Share = t.Annotated[float, Field(strict=True, gt=0, le=1)]
#: A share strictly between 0 and 1: the update gate's threshold, a plateau's reduction factor.
OpenShare = t.Annotated[float, Field(strict=True, gt=0, lt=1)]
#: An exponential decay rate of Adam's moment estimates: torch's limit, ``[0, 1)``.
DecayRate = t.Annotated[float, Field(strict=True, ge=0, lt=1)]
#: True or false, never 1 or ``"yes"``.
Switch = t.Annotated[bool, Field(strict=True)]
#: A scikit-learn class path, ``sklearn.<module>.<Class>``: the generic rungs' ``estimator``.
SklearnPath = t.Annotated[str, Field(strict=True, pattern=r"^sklearn\.[A-Za-z_][\w.]*\.[A-Za-z_]\w*$")]


def _not_zero(value: int) -> int:
    if value == 0:
        raise ValueError("joblib's n_jobs is never 0 (-1 is every CPU)")
    return value


#: joblib's worker count: any whole number but 0 (negative counts from the CPUs).
Workers = t.Annotated[int, Field(strict=True), AfterValidator(_not_zero)]


class Parameters(BaseModel):
    """The base of every model's parameters: unknown names refused, values strict, frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class NoParameters(Parameters):
    """A model that takes no parameter (the ``dummy`` floors but ``dummy_random``)."""


class DummyRandom(Parameters):
    """``dummy_random``: its draw rule, one value (``tabular.models.DRAWS``), so nothing to search (:func:`fixed`)."""

    draw: t.Literal["unit"] = Field("unit", description="How the random scores are drawn: 'unit', one fixed score "
                                                        "per unit and seed.")


# --- table models (scikit-learn, XGBoost) -----------------------------------------------


class LogReg(Parameters):
    """``logreg``: scikit-learn's ``LogisticRegression`` constraints."""

    C: Positive = Field(1.0, description="Inverse regularisation strength; scikit-learn: (0, inf].")
    max_iter: NonNegativeInt = Field(1000, description="Solver iterations; scikit-learn: [0, inf).")


class Ridge(Parameters):
    """``ridge``: scikit-learn's ``Ridge`` constraint on ``alpha`` (the regression probe)."""

    alpha: NonNegative = Field(1.0, description="L2 penalty strength; scikit-learn: [0, inf).")


class RandomForest(Parameters):
    """``random_forest``: scikit-learn's ``RandomForestClassifier`` constraints."""

    # Also random_forest_regressor's domain: RandomForestRegressor's constraints on these parameters are the
    # same, and it takes the classifier's project defaults. Said here, not in the docstring, which is
    # the JSON Schema's description and so random_forest's published declaration.

    n_estimators: Count = Field(100, description="Trees; scikit-learn: [1, inf).")
    max_depth: Count | None = Field(12, description="Deepest tree; null grows to purity. scikit-learn: [1, inf).")
    min_samples_leaf: Count = Field(
        20, description="Rows per leaf, a count: the builder passes it through int(), so scikit-learn's "
                        "fraction form (0, 1) is not offered.")
    max_features: Count | t.Annotated[float, Field(strict=True, gt=0, le=1)] | t.Literal["sqrt", "log2"] | None = (
        Field("sqrt", description="Columns per split: a count >= 1, a share in (0, 1], 'sqrt', 'log2', or null "
                                  "(all); scikit-learn's constraints."))
    n_jobs: Workers = Field(2, description="Workers; joblib refuses 0.")


class HGB(Parameters):
    """``hgb``: scikit-learn's ``HistGradientBoostingClassifier`` constraints.

    ``early_stopping`` is true or false only: scikit-learn's ``"auto"`` would hold
    out a random tenth of rows (``tabular.models.hgb``).
    """

    learning_rate: Positive = Field(0.1, description="Shrinkage; scikit-learn: (0, inf).")
    max_iter: Count = Field(100, description="Boosting iterations; scikit-learn: [1, inf).")
    max_leaf_nodes: t.Annotated[int, Field(strict=True, ge=2)] | None = Field(
        31, description="Leaves per tree, or null for no limit; scikit-learn: [2, inf).")
    max_depth: Count | None = Field(None, description="Depth per tree, or null for no limit; scikit-learn: [1, inf).")
    min_samples_leaf: Count = Field(20, description="Rows per leaf; scikit-learn: [1, inf).")
    l2_regularization: NonNegative = Field(0.0, description="L2 penalty; scikit-learn: [0, inf).")
    early_stopping: Switch = Field(False, description="Stop on the round's tuning data; never scikit-learn's 'auto'.")
    n_iter_no_change: Count = Field(10, description="Iterations without improvement; scikit-learn: [1, inf).")


class XGBoost(Parameters):
    """``xgboost``: XGBoost's documented ranges (and its own checks, which refuse a negative value)."""

    # Also xgboost_regressor's domain: XGBRegressor's ranges on these parameters are the classifier's.

    n_estimators: Count = Field(100, description="Boosting rounds; at least 1 (no rounds, no model).")
    learning_rate: t.Annotated[float, Field(strict=True, ge=0, le=1)] = Field(
        0.3, description="eta; XGBoost's documented range [0, 1].")
    max_depth: NonNegativeInt = Field(6, description="Depth per tree; 0 is no limit under the hist method.")
    min_child_weight: NonNegative = Field(1.0, description="Hessian weight per child; [0, inf).")
    subsample: Share = Field(1.0, description="Rows per tree; XGBoost's documented range (0, 1].")
    colsample_bytree: Share = Field(1.0, description="Columns per tree; XGBoost's documented range (0, 1].")
    reg_lambda: NonNegative = Field(1.0, description="L2 penalty (lambda); [0, inf).")
    early_stopping_rounds: Count | None = Field(
        None, description="Rounds without improvement on the tuning data, or null for no early stopping.")
    n_jobs: t.Annotated[int, Field(strict=True)] = Field(2, description="Threads.")


class SklearnEstimator(Parameters):
    """``sklearn``: any scikit-learn classifier by import path.

    ``estimator_params`` is a mapping a search reaches into by dotted names
    (``estimator_params.C``); what each of its values may be is the
    named estimator's own validation, not declared here.
    """

    estimator: SklearnPath = Field(
        description="A scikit-learn class path, e.g. 'sklearn.svm.SVC'.")
    estimator_params: dict[str, t.Any] | None = Field(None, description="The estimator's constructor arguments.")
    scale: Switch = Field(False, description="Standardise after imputing.")


class SklearnRegressorEstimator(SklearnEstimator):
    """``sklearn_regressor``: any scikit-learn regressor by import path, as :class:`SklearnEstimator` is any
    classifier; ``estimator_params`` is the named estimator's own validation."""

    estimator: SklearnPath = Field(
        description="A scikit-learn regressor's class path, e.g. 'sklearn.linear_model.Ridge'.")


# --- clustering models ----------------------------------------------------------------------------------

#: A number of clusters: a whole number of at least 2 (one cluster finds no group). **No default**: it decides
#: what an assignment means, so a rung gives it or searches it.
Clusters = t.Annotated[int, Field(strict=True, ge=2)]


class DummyCluster(Parameters):
    """``dummy_cluster``: how many clusters its uniform draw assigns among."""

    n_clusters: Clusters = Field(description="Clusters drawn among; at least 2. No default: it decides what an "
                                             "assignment means.")


class KMeans(Parameters):
    """``kmeans``: scikit-learn's ``KMeans`` constraints."""

    n_clusters: Clusters = Field(description="Clusters; scikit-learn: [1, inf), at least 2 here (one cluster "
                                             "finds no group). No default.")
    # A count, never scikit-learn's default "auto" (one run from the k-means++ start): the record says how many runs
    # were made.
    n_init: Count = Field(10, description="Runs from different centroid seeds, the best kept; scikit-learn: [1, "
                                          "inf) (its 'auto' not offered: the count is recorded).")
    max_iter: Count = Field(300, description="Lloyd iterations per run; scikit-learn: [1, inf).")


class GaussianMixture(Parameters):
    """``gaussian_mixture``: scikit-learn's ``GaussianMixture`` constraints, ``covariance_type`` narrowed to two."""

    n_clusters: Clusters = Field(description="Mixture components (scikit-learn's n_components); at least 2 here. "
                                             "No default.")
    # Two of scikit-learn's four: "spherical" is close to k-means, which `kmeans` offers already, and "tied" forces one
    # shape on every cluster.
    covariance_type: t.Literal["diag", "full"] = Field(
        "full", description="Each component's covariance: 'full' (scikit-learn's default) or 'diag'; 'tied' and "
                            "'spherical' are not offered.")
    n_init: Count = Field(1, description="Initialisations, the best kept; scikit-learn: [1, inf).")
    max_iter: Count = Field(100, description="EM iterations; scikit-learn: [0, inf), at least 1 here (0 fits no "
                                             "mixture: scikit-learn then keeps the last initialisation as it is).")


class Ward(Parameters):
    """``ward``: scikit-learn's ``AgglomerativeClustering(linkage="ward")``; the descriptive mode only."""

    n_clusters: Clusters = Field(description="Where the tree is cut; at least 2. No default.")


# --- array models (torch) ---------------------------------------------------------------------

#: The parameters that choose a supervised array network's parts: each of its
#: other training settings is read under some of their choices only (``read_when``).
NETWORK_CHOICES: tuple[str, ...] = ("optimiser", "scheduler", "loss")


def _read_when(choice: str, *values: str) -> dict[str, t.Any]:
    """A field's ``json_schema_extra``: it is read only when ``choice`` is one of ``values`` (module docstring)."""
    return {"read_when": {choice: list(values)}}


def _read_above(count: str, threshold: int, *, default_above: t.Any = None) -> dict[str, t.Any]:
    """A field's ``json_schema_extra``: it is read only when ``count`` is above ``threshold``, and, with
    ``default_above``, defaults to that value there and to the field's own default at or below it (module
    docstring)."""
    extra: dict[str, t.Any] = {"read_above": {count: threshold}}
    if default_above is not None:
        extra["default_above"] = default_above
    return extra


class _Training(Parameters):
    """What every supervised array model takes (``registry.SUPERVISED_TRAINING_PARAMS`` and
    ``registry.NETWORK_TRAINING_PARAMS``) and its fit budget, ``fit.ARRAY_FIT_SETTINGS``
    (``tests/models/test_registry.py`` holds the lists alike). A setting set but not read by its choice is refused
    (:func:`unread`)."""

    lr: NonNegative = Field(1e-3, description="The optimiser's base learning rate; torch: [0, inf).")
    weight_decay: NonNegative = Field(
        0.01, description="Weight decay: decoupled from the gradient step under adamw, an L2 penalty added to the "
                          "gradient under adam and sgd; torch: [0, inf).")
    batch_size: Count = Field(64, description="Units (or sequences) per optimiser step.")
    patience: Count = Field(5, description="Epochs without improvement on the tuning data before stopping.")
    max_epochs: Count = Field(description="The most epochs fitted; required, it decides the result.")
    optimiser: t.Literal["adamw", "adam", "sgd"] = Field(
        "adamw", description="AdamW, Adam, or stochastic gradient descent with momentum.")
    beta1: DecayRate = Field(0.9, description="The first-moment decay rate of Adam and AdamW; torch: [0, 1).",
                             json_schema_extra=_read_when("optimiser", "adamw", "adam"))
    beta2: DecayRate = Field(0.999, description="The second-moment decay rate of Adam and AdamW; torch: [0, 1).",
                             json_schema_extra=_read_when("optimiser", "adamw", "adam"))
    momentum: NonNegative = Field(0.9, description="SGD's momentum; torch: [0, inf), 0 is plain SGD.",
                                  json_schema_extra=_read_when("optimiser", "sgd"))
    nesterov: Switch = Field(False, description="Nesterov's momentum under SGD; needs a momentum above 0.",
                             json_schema_extra=_read_when("optimiser", "sgd"))
    scheduler: t.Literal["constant", "warmup_cosine", "step", "plateau"] = Field(
        "constant", description="How the learning rate moves: constant (after an optional warm-up), a warm-up then a "
                                "cosine decay, a step decay every step_epochs epochs, or a reduction when the score "
                                "early stopping reads stops improving.")
    warmup_fraction: Probability = Field(
        0.0, description="The share of the run's optimiser steps over which the rate rises linearly to its base "
                         "value; 0 is no warm-up.",
        json_schema_extra=_read_when("scheduler", "constant", "warmup_cosine"))
    final_fraction: Probability = Field(
        0.0, description="The rate the cosine decays to by the last epoch, as a share of the base rate.",
        json_schema_extra=_read_when("scheduler", "warmup_cosine"))
    step_epochs: Count = Field(10, description="Epochs between two decays of the step schedule (torch's StepLR "
                                               "step_size); at least 1.",
                               json_schema_extra=_read_when("scheduler", "step"))
    gamma: Positive = Field(0.1, description="What the step schedule multiplies the rate by every step_epochs "
                                             "epochs (torch's StepLR gamma); above 0, a rate is never negative.",
                            json_schema_extra=_read_when("scheduler", "step"))
    # 0.5 and 2, not torch's ReduceLROnPlateau defaults (factor 0.1, patience 10): with a patience of 10 the schedule
    # would never act before early stopping's patience of 5 ends training.
    plateau_factor: OpenShare = Field(
        0.5, description="What the plateau schedule multiplies the rate by when the score early stopping reads has "
                         "not improved for plateau_patience epochs; torch: below 1, and above 0 here (0 stops "
                         "learning).",
        json_schema_extra=_read_when("scheduler", "plateau"))
    plateau_patience: NonNegativeInt = Field(
        2, description="Epochs without improvement before the plateau schedule lowers the rate; torch: [0, inf).",
        json_schema_extra=_read_when("scheduler", "plateau"))

    @model_validator(mode="after")
    def _every_setting_set_is_read(self) -> "_Training":
        """Refuse a setting the user set (``model_fields_set``) that its choice does not read (:func:`unread`), or
        that its count never lets be read (:func:`unread_by_count`)."""
        values = {name: [getattr(self, name)] for name in NETWORK_CHOICES if name in self.model_fields_set}
        refusals = unread(type(self), self.model_fields_set, values)
        refusals += unread_by_count(type(self), {name: [getattr(self, name)] for name in self.model_fields_set})
        if refusals:
            raise ValueError("; ".join(refusals))
        return self


class _Classification(Parameters):
    """What an array classifier takes last (``registry.ARRAY_CLASSIFICATION_PARAMS``): its loss, a key of
    ``registry.TRAINING_LOSSES`` serving classes, and focal's focusing parameter."""

    loss: t.Literal["cross_entropy", "focal"] = Field(
        "cross_entropy", description="The weighted cross-entropy, or the focal loss: the cross-entropy times "
                                     "(1 - p)^focal_gamma, so rows already fitted well count for less.")
    focal_gamma: NonNegative = Field(
        2.0, description="The focal loss's focusing parameter: each row's loss is multiplied by (1 - p)^focal_gamma, "
                         "p the probability given to its own class, scaling its weight by its difficulty; 0 is the "
                         "cross-entropy (Lin et al., 2017, use 2).",
        json_schema_extra=_read_when("loss", "focal"))


class _Regression(Parameters):
    """What an array regressor takes last (``registry.ARRAY_REGRESSION_PARAMS``,
    ``supervised.base.SupervisedArrayRegressor``): its loss, a key of ``registry.TRAINING_LOSSES`` serving values,
    and where Huber's loss turns linear."""

    loss: t.Literal["mse", "mae", "huber"] = Field(
        "mse", description="The weighted squared error, absolute error, or Huber's loss of the standardised target.")
    huber_delta: Positive = Field(
        1.0, description="Where Huber's loss turns linear, in SD units of the target; torch: (0, inf).",
        json_schema_extra=_read_when("loss", "huber"))


def _dropout() -> t.Any:
    return Field(0.1, description="Dropout probability; torch: [0, 1].")


def _patch() -> t.Any:
    return Field(None, description="Slots per token, or null for one hour.")


class _MLPSizes(_Training):
    hidden_dim: Count = Field(128, description="Units per hidden layer.")
    dropout: Probability = _dropout()


class _CNNSizes(_Training):
    n_filters: Count = Field(32, description="Filters per convolution.")
    kernel_size: Count = Field(5, description="Slots per convolution kernel.")
    n_layers: Count = Field(3, description="Convolution blocks.")
    dropout: Probability = _dropout()


class _LSTMSizes(_Training):
    hidden_dim: Count = Field(64, description="LSTM units.")
    n_layers: Count = Field(1, description="Stacked LSTM layers.")
    # torch's nn.LSTM applies its dropout between stacked layers only: 0 with one layer, the value that does nothing,
    # and 0.1 between stacked layers (module docstring).
    dropout: Probability = Field(
        0.0, description="Dropout between stacked LSTM layers, as torch's nn.LSTM applies it, so read only when "
                         "n_layers is above 1; 0 with one layer and 0.1 above by default; torch: [0, 1].",
        json_schema_extra=_read_above("n_layers", 1, default_above=0.1))
    patch_len: Count | None = _patch()


class _TransformerSizes(_Training):
    d_model: Count = Field(32, description="Token width.")
    n_layers: Count = Field(2, description="Encoder layers.")
    n_heads: Count = Field(4, description="Attention heads; d_model must divide by it (checked when built).")
    dropout: Probability = _dropout()
    patch_len: Count | None = _patch()


class _SequenceLSTMSizes(_Training):
    trunk_filters: Count = Field(32, description="Filters per convolution of the per-unit trunk.")
    trunk_layers: Count = Field(3, description="Convolution blocks of the trunk.")
    kernel_size: Count = Field(5, description="Slots per trunk kernel.")
    d_model: Count = Field(32, description="Width across units.")
    seq_layers: Count = Field(1, description="LSTM layers across units.")
    dropout: Probability = Field(
        0.1, description="Dropout probability, in the trunk at any depth; the LSTM across units applies it only "
                         "between its stacked layers, as torch's nn.LSTM does; torch: [0, 1].")
    batch_size: Count = Field(16, description="Sequences per optimiser step.")


class _SequenceTransformerSizes(_Training):
    trunk_filters: Count = Field(32, description="Filters per convolution of the per-unit trunk.")
    trunk_layers: Count = Field(3, description="Convolution blocks of the trunk.")
    kernel_size: Count = Field(5, description="Slots per trunk kernel.")
    d_model: Count = Field(32, description="Width across units.")
    seq_layers: Count = Field(2, description="Transformer layers across units.")
    n_heads: Count = Field(4, description="Attention heads; d_model must divide by it (checked when built).")
    dropout: Probability = _dropout()
    batch_size: Count = Field(16, description="Sequences per optimiser step.")


# A model's domain is its sizes' and a loss's: the loss's class first in the bases, so its fields come last.


class MLP(_Classification, _MLPSizes):
    """``mlp``."""


class CNN(_Classification, _CNNSizes):
    """``cnn``."""


class LSTM(_Classification, _LSTMSizes):
    """``lstm``."""


class Transformer(_Classification, _TransformerSizes):
    """``transformer``."""


class SequenceLSTM(_Classification, _SequenceLSTMSizes):
    """``seq_lstm``."""


class SequenceTransformer(_Classification, _SequenceTransformerSizes):
    """``seq_transformer``."""


class MLPRegressor(_Regression, _MLPSizes):
    """``mlp_regressor``."""


class CNNRegressor(_Regression, _CNNSizes):
    """``cnn_regressor``."""


class LSTMRegressor(_Regression, _LSTMSizes):
    """``lstm_regressor``."""


class TransformerRegressor(_Regression, _TransformerSizes):
    """``transformer_regressor``."""


class _Backbone(Parameters):
    """The two transformer placeholders of pre-training (``registry.TRANSFORMER_PARAMS``)."""

    d_model: Count = Field(64, description="Token width.")
    n_layers: Count = Field(2, description="Encoder layers.")
    n_heads: Count = Field(4, description="Attention heads; d_model must divide by it (checked when built).")
    dropout: Probability = _dropout()


class CausalTransformer(_Backbone):
    """``causal_transformer``."""


class MaskedEncoder(_Backbone):
    """``masked_encoder``."""


class DayTokeniser(Parameters):
    """``day_tokeniser`` (every default provisional)."""

    d_model: Count = Field(128, description="Hour embedding and encoder width.")
    n_layers: Count = Field(4, description="Encoder layers.")
    n_heads: Count = Field(4, description="Attention heads; d_model must divide by it (checked when built).")
    dropout: Probability = _dropout()
    n_queries: Count = Field(4, description="Learned pooling queries, K.")
    d_day: Count = Field(64, description="The day token's width.")
    d_head: Count = Field(128, description="The reconstruction head's width.")


class SeasonalNaive(Parameters):
    """``seasonal_naive``."""

    period_days: Count = Field(7, description="Days back to the same weekday; at least 1 (its own check).")


# --- stream models: the per-person detectors of novelty detection --------------------------------
# models.novelty.models. Every value decides the scores, so window and
# gate are required, and the rest are None unless the setting reads them (models.novelty.models.resolved_setting).

#: A one-sided feature's direction.
Direction = t.Literal["low", "high"]


class _Stream(Parameters):
    """What every stream model takes: its training window, its update gate and the direction of its features."""

    window: t.Literal["expanding", "sliding", "lagged"] = Field(
        description="The reference days: every accepted day since the burn-in began, the last window_days, or the "
                    "last window_days dated before the lag. Required.")
    gate: t.Literal["vote", "none"] = Field(
        description="Whether a day joins the reference: a vote over its domains, or always. Required.")
    window_days: Count | None = Field(None, description="Accepted days a sliding or lagged reference holds; read by "
                                                        "those windows only.")
    lag_days: Count | None = Field(None, description="How old a day must be to join a lagged reference; read by the "
                                                     "lagged window only.")
    q_update: OpenShare | None = Field(None, description="Above this two-sided re-ranked score a domain is unusual; "
                                                         "read by the vote gate only.")
    direction: dict[str, Direction] | None = Field(None, description="Each one-sided feature's direction, written "
                                                                     "from the experiment's direction.")


class MedianForecaster(_Stream):
    """``median_forecaster``: F-a, the reference median."""


class MedianWeekendForecaster(_Stream):
    """``median_weekend_forecaster``: F-b, the reference median plus a weekend offset."""


class DirectionalContrast(_Stream):
    """``directional_contrast``: the contrast on the median forecaster's residuals (``models.novelty.contrast``)."""


class PopulationReference(Parameters):
    """``population_reference``: the population comparator. A rung gives nothing, or the days averaged into one score,
    both together; the direction the planner writes from the experiment's, and its table's settings are the experiment's
    ``population_reference`` field."""

    recent_days: Count | None = Field(None, description="The days averaged into one score: the last recent_days, today "
                                                        "included. Not given: one day at a time.")
    min_recent: Count | None = Field(None, description="The fewest valid days among them for a score; given with "
                                                       "recent_days, and only then.")
    direction: dict[str, Direction] | None = Field(None, description="Each one-sided feature's direction, written "
                                                                     "from the experiment's direction.")


class RecentChange(Parameters):
    """``recent_change``: one feature's recent days against the person's usual ones. Every value decides the scores, so
    each is required; the builder checks them together (the stretches never overlap, and can hold the days asked)."""

    recent_days: Count = Field(description="The recent days: the last recent_days, today included. Required.")
    usual_ends: Count = Field(description="How many days ago the usual days end; at least recent_days, so that a change "
                                          "in progress has not entered them. Required.")
    usual_days: Count | None = Field(description="How long the usual stretch is; null for everything since the "
                                                 "detector last learned afresh. Required.")
    min_recent: Count = Field(description="The fewest valid days among the recent ones for a score. Required.")
    min_usual: Count = Field(description="The fewest valid days among the usual ones for a score. Required.")
    compare: t.Literal["places", "averages"] = Field(
        description="The recent days' average place among the usual ones, or the difference of the two averages in the "
                    "feature's units. Required.")
    direction: dict[str, Direction] | None = Field(None, description="Each one-sided feature's direction, written "
                                                                     "from the experiment's direction.")


class ForecasterEnsemble(_Stream):
    """``forecaster_ensemble``: its members under one gate."""

    members: t.Annotated[list[t.Literal["median_forecaster", "median_weekend_forecaster"]],
                         Field(min_length=2)] = Field(description="The member models, two or more, each once.")


# --- reading a domain --------------------------------------------------------------------------


def _strip(annotation: t.Any) -> t.Any:
    """The type under ``Annotated[...]``."""
    while t.get_origin(annotation) is t.Annotated:
        annotation = t.get_args(annotation)[0]
    return annotation


def _members(annotation: t.Any) -> list[t.Any]:
    """A union's members (each still annotated with its constraints), or the one type."""
    base = _strip(annotation)
    if t.get_origin(base) in (t.Union, types.UnionType):
        out = []
        for member in t.get_args(base):
            out.extend(_members(member))
        return out
    return [annotation]


def _kind(member: t.Any) -> str:
    """``"int"``, ``"float"``, ``"bool"``, ``"null"``, ``"mapping"``, ``"model"`` or ``"other"``."""
    base = _strip(member)
    if base is bool:
        return "bool"
    if base is int:
        return "int"
    if base is float:
        return "float"
    if base is type(None):
        return "null"
    if base is dict or t.get_origin(base) is dict:
        return "mapping"
    if isinstance(base, type) and issubclass(base, BaseModel):
        return "model"
    return "other"


def _field(model: type[BaseModel], name: str):
    field = model.model_fields.get(name)
    if field is None:
        raise KeyError(name)
    return field


@functools.lru_cache(maxsize=None)
def adapter(model: type[BaseModel], name: str) -> TypeAdapter:
    """A validator of one field's values, constraints included (``validate_python`` raises outside the domain)."""
    return TypeAdapter(_field(model, name).rebuild_annotation())


def fixed(model: type[BaseModel], name: str) -> bool:
    """Whether one field's domain is a single value (a ``Literal`` of one): a rule recorded with the run, not a
    hyperparameter, so nothing a search could vary (``registry.search_refusal``)."""
    members = _members(_field(model, name).rebuild_annotation())
    base = _strip(members[0]) if len(members) == 1 else None
    return t.get_origin(base) is t.Literal and len(t.get_args(base)) == 1


def kinds(model: type[BaseModel], name: str) -> frozenset[str]:
    """The kinds of value one field takes (:func:`_kind`'s words): which ranges may be drawn for it."""
    return frozenset(_kind(m) for m in _members(_field(model, name).rebuild_annotation()))


@functools.lru_cache(maxsize=None)
def kind_adapter(model: type[BaseModel], name: str, kind: str) -> TypeAdapter | None:
    """A validator of the field's values of one kind only (``"int"`` or ``"float"``), or ``None`` when it has none.

    A range is drawn as one kind, so its ends are checked against that kind's
    constraints alone: an ``int`` range on a field taking ``int >= 1`` or a
    share in ``(0, 1]`` must not pass because ``1`` is also a share.
    """
    members = [m for m in _members(_field(model, name).rebuild_annotation()) if _kind(m) == kind]
    if not members:
        return None
    return TypeAdapter(members[0] if len(members) == 1 else t.Union[tuple(members)])


def resolve(model: type[BaseModel], name: str) -> tuple[type[BaseModel], str] | None:
    """Where a (dotted) parameter name's domain is declared: ``(model, field)``, or ``None`` when nowhere here.

    A plain name is a field of ``model``. A dotted name reaches
    into a field that is a nested Pydantic model, followed field by field, or
    into a mapping -- the generic rung's ``estimator_params``, whose keys are
    the named estimator's own -- where the domain is that estimator's
    validation and not declared here: ``None``.

    Raises
    ------
    KeyError
        The model has no field of that name (a dotted name's first part, or a
        nested model's).
    ValueError
        A dotted name reaching into a field that is neither a model nor a mapping.
    """
    head, _, rest = name.partition(".")
    field = _field(model, head)
    if not rest:
        return model, head
    member_kinds = {_kind(m): m for m in _members(field.rebuild_annotation())}
    if "model" in member_kinds:
        return resolve(_strip(member_kinds["model"]), rest)
    if "mapping" in member_kinds:
        return None
    raise ValueError(f"{name}: {head} is {describe_domain(model, head)}, not a mapping, so a dotted name cannot reach into it")


def reads(model: type[BaseModel]) -> dict[str, tuple[str, tuple[t.Any, ...]]]:
    """Each setting of ``model`` read under some choices only, and which: ``{name: (choice, the values reading it)}``.

    Collected from the fields' ``read_when`` (module docstring), the one
    declaration; a field without it is read whatever the choices. Torch-free,
    so a page can tell which settings belong with which choice.
    """
    out: dict[str, tuple[str, tuple[t.Any, ...]]] = {}
    for name, field in model.model_fields.items():
        extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
        when = extra.get("read_when")
        if when:
            ((choice, values),) = when.items()
            out[name] = (choice, tuple(values))
    return out


def unread(model: type[BaseModel], set_names: t.Iterable[str],
           values: t.Mapping[str, t.Iterable[t.Any]] | None = None) -> list[str]:
    """Why each setting the user set is not read by its choice: one sentence per such setting, none when all are.

    Parameters
    ----------
    model : type
        A domain (a ``Parameters`` subclass).
    set_names : iterable of str
        The settings the user set: a rung's ``params``, plus a search
        alternative's names.
    values : mapping, optional
        For each choosing parameter set, every value it may take (one when
        fixed, a search's list when searched); a choosing parameter not given
        takes its default.

    Returns
    -------
    list of str
        A setting is refused when **any** value its choice may take does not
        read it: a search drawing ``optimiser`` from ``["adamw", "sgd"]`` must
        not carry ``momentum`` beside it, since half its trials would ignore it
        (put each choice in its own ``@one_of`` alternative).
    """
    values = dict(values or {})
    rules = reads(model)
    refusals = []
    for name in sorted(set(set_names)):
        rule = rules.get(name)
        if rule is None:
            continue
        choice, readers = rule
        field = model.model_fields[choice]
        possible = list(values.get(choice, [field.get_default(call_default_factory=True)]))
        ignored = [value for value in possible if value not in readers]
        if ignored:
            default = choice not in values
            refusals.append(f"{name} is read only when {choice} is one of {list(readers)}, and {choice} "
                            f"{'is' if len(possible) == 1 else 'may be'} {ignored[0]!r} here"
                            f"{' (its default)' if default else ''}: leave {name} out, or set {choice} to one of "
                            f"those{'' if default or len(possible) == 1 else ' in its own one_of alternative'}")
    return refusals


def reads_above(model: type[BaseModel]) -> dict[str, tuple[str, int]]:
    """Each setting of ``model`` read only above a count, and which: ``{name: (count, threshold)}``.

    Collected from the fields' ``read_above`` (module docstring), the one declaration; torch-free.
    """
    out: dict[str, tuple[str, int]] = {}
    for name, field in model.model_fields.items():
        extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
        above = extra.get("read_above")
        if above:
            ((count, threshold),) = above.items()
            out[name] = (count, int(threshold))
    return out


def count_defaults(model: type[BaseModel], given: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The default of each setting of ``model`` that depends on a count, for the values ``given``: ``{name: value}``.

    For a field declaring ``default_above`` (module docstring) that ``given`` leaves out: that value where the count
    (given, or its own default) is above the threshold, the field's own default where it is not. A setting given is
    not returned. ``fit.resolve_params`` writes these into the settings a round records and hashes, and the builders
    take the same, so one declaration decides both; torch-free.
    """
    out: dict[str, t.Any] = {}
    for name, field in model.model_fields.items():
        extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
        if name in given or "default_above" not in extra:
            continue
        ((count, threshold),) = extra["read_above"].items()
        value = given.get(count, model.model_fields[count].get_default(call_default_factory=True))
        try:
            above = int(value) > int(threshold)
        except (TypeError, ValueError):
            above = False  # a count outside its domain: the domain check refuses it, naming the count
        out[name] = extra["default_above"] if above else field.get_default(call_default_factory=True)
    return out


def unread_by_count(model: type[BaseModel], values: t.Mapping[str, t.Iterable[t.Any]]) -> list[str]:
    """Why each setting given a value its count never lets be read is refused: one sentence each, none when all are.

    Parameters
    ----------
    model : type
        A domain (a ``Parameters`` subclass).
    values : mapping
        For each parameter the user set, every value it may take: one when
        fixed, a search's list when searched, a range's two ends; a parameter
        not given takes its default.

    Returns
    -------
    list of str
        A setting read only above a count (:func:`reads_above`) is refused
        where it may take a value other than its default (the value that does
        nothing) and **no** value the count may take is above the threshold.
        Unlike :func:`unread`, a search drawing the count and the setting
        together passes: its trials above the threshold read the setting.
    """
    refusals = []
    for name, (count, threshold) in sorted(reads_above(model).items()):
        if name not in values:
            continue
        default = model.model_fields[name].get_default(call_default_factory=True)
        if all(value == default for value in values[name]):
            continue
        counts = list(values.get(count, [model.model_fields[count].get_default(call_default_factory=True)]))
        if any(c > threshold for c in counts):
            continue
        held = f"{count} is {counts[-1]!r} here" + ("" if count in values else " (its default)")
        refusals.append(f"{name} is read only when {count} is above {threshold}, and {held}: leave {name} at "
                        f"{default!r}, or let {count} be above {threshold} (a search may draw the two together)")
    return refusals


_TYPE_WORDS = {"integer": "an integer", "number": "a number", "boolean": "true or false", "string": "a string",
               "object": "a mapping", "null": "null", "array": "a list"}


def _say(schema: t.Mapping[str, t.Any]) -> str:
    if "anyOf" in schema:
        return ", or ".join(_say(member) for member in schema["anyOf"])
    if "enum" in schema:
        return "one of " + ", ".join(repr(v) for v in schema["enum"])
    if "const" in schema:
        return repr(schema["const"])
    words = _TYPE_WORDS.get(schema.get("type"), "a value")
    bounds = []
    for key, sign in (("minimum", ">="), ("exclusiveMinimum", ">"), ("maximum", "<="), ("exclusiveMaximum", "<")):
        if key in schema:
            bounds.append(f"{sign} {schema[key]}")
    if "pattern" in schema:
        bounds.append(f"matching {schema['pattern']}")
    return words + (" " + " and ".join(bounds) if bounds else "")


def describe_domain(model: type[BaseModel], name: str) -> str:
    """One field's domain in words, from its JSON Schema: ``"an integer >= 1, or null"``."""
    return _say(adapter(model, name).json_schema())
