"""The table models and the one interface ``models/fit.py`` calls.

A **table model** reads one row of named columns per unit (``models/data/tabular.py``
builds the table) and gives each row a probability per class, or a number (a
regressor). Every builder here returns a :class:`TableModel`; the registry
(``registry.MODELS``, entries with ``input_kind="table"``) names them by key, and
its ``params`` list is exactly each builder's keyword arguments (a test holds it).

The interface
-------------
``fit(X, y, sample_weight, *, X_tune, y_tune, w_tune, seed)`` then
``predict(X, keys=...) -> (n_rows, n_outputs)``, the one prediction method, which
dispatches on :attr:`TableModel.output_kind` (declared by every builder, never
defaulted). ``keys`` is the units' key (``models.schema.UNIT_KEY``) of ``X``'s
rows, in their order: every caller in the package passes it, and only the
random floor reads it (:func:`dummy_random`, which refuses rows without it):

- ``"probability"`` or ``"score"`` (a classifier): ``y`` holds class indices
  ``0 .. n_classes - 1`` in the task spec's order of classes (a binary task: 1 is
  the positive class), and column ``c`` of ``predict`` -- ``predict_proba`` --
  is class ``c``; ``"score"`` is an estimator with ``decision_function`` only
  (larger means more, and a calibration metric does not apply);
- ``"regression"`` (a regressor, a value task): ``y`` holds the numbers
  (``float64``, finite), and ``predict`` gives one column, the point prediction
  in the target's units;
- a model fitted **without labels** is handed ``y`` ``None`` (a label-free fit:
  no target reaches it);
- ``"assignment"`` (a **clustering** model, :class:`ClusterModel`):
  fitted with ``y`` ``None`` on one pooled row per
  scoring key, its ``predict`` gives column 0 the assignment (a cluster index
  as a number) and columns 1 .. *k* each cluster's score (:meth:`ClusterModel.outputs`).

Weights
-------
``sample_weight`` is per row; ``fit`` passes it to the estimator. A model whose
estimator takes none has ``accepts_weights = False`` and is refused for a
weighted fit by ``models/fit.py`` -- never fitted unweighted in silence.
Note that weights do not change a threshold that
counts **rows**: ``HistGradientBoostingClassifier``'s ``min_samples_leaf`` and the
random forest's are row counts, so a heavy wearer still contributes more rows to
a leaf's minimum than a light one.

The tuning fold
---------------
A round hands ``fit`` its selection data as a tuning fold (``X_tune``,
``y_tune``, ``w_tune``): people the model is not fitted on (the select part,
or ``task_select``). Two models use it, each only when its early stopping is
switched on, and with their own validation loss, weighted like the fit:

- ``hgb`` and ``hgb_regressor`` with ``early_stopping=True``
  (``X_val``/``y_val``/``sample_weight_val``, scikit-learn >= 1.6). With it off
  -- the default -- ``max_iter`` is fixed: scikit-learn's own ``"auto"`` would
  hold out a random tenth of *rows*, putting one person's weeks on both sides;
- ``xgboost`` and ``xgboost_regressor`` with ``early_stopping_rounds`` set
  (their ``eval_set``: class indices for the classifier, the numbers as
  ``float64`` for the regressor).

Asking for early stopping in a round with no tuning fold is refused; a model
with nothing to choose ignores a tuning fold it is given (the protocol still
fits it on the same people as everyone else). What a model chose is
:meth:`TableModel.chosen`, recorded in the fit run's manifest.

What a fit reports
------------------
A **boosting** model (:data:`BOOSTING`: ``hgb``, ``xgboost`` and their
regressors) reports once after its fit, through the round's trial context
(``train/context.py``), the per-iteration curve its library recorded while
fitting: ``fit/loss`` and ``select/loss`` (``hgb``, ``hgb_regressor``:
scikit-learn's ``train_score_`` and ``validation_score_``, negated from scores
to losses, iteration 0 the ensemble before its first tree), or ``select/loss``
alone (``xgboost``, ``xgboost_regressor``: its ``evals_result()`` on the tuning
fold, iteration 1 its first tree), each scalar's step the iteration and the
call's ``epoch`` ``context.ITERATIONS``. Each loss is the library's own,
weighted, on the objective it minimised -- a classifier's log loss, a
regressor's squared error (XGBoost's root mean squared error): nothing is
computed here. A library records its curve only while early stopping
runs, so a boosting fit without it (a refit, a fixed setting) reports an
empty curve, once. No other table model reports.

Kept models
-----------
A fitted table model is written only when it is **kept**:
the deployable model
of a rung, or the select rounds' models a rung's ``keep_weights`` asks for. It
is written by ``models/io/artifacts.py`` alone, never as a pickle (which runs
code when loaded): an XGBoost model (:data:`XGBOOST_ESTIMATORS`) as XGBoost's
own JSON, every other one as a ``skops`` file of this module's
:class:`TableModel` -- which is why :meth:`TableModel.__getstate__` leaves out
the builder's closure and :meth:`TableModel.__setstate__` rebuilds it from the
registry by the model's key and parameters, so the file holds data only and the
types it asks to be trusted are this wrapper's and the exact scikit-learn and
NumPy types ``artifacts.TRUSTED_TYPES`` lists. Those parameters are the file's,
so the generic rungs' builders (``sklearn``, ``sklearn_regressor``) construct
nothing but a scikit-learn estimator class (``_estimator_class``).
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib
import typing as t

import numpy as np
import pandas as pd

from riseup.models import registry

__all__ = [
    "BOOSTING",
    "CLUSTER_SEPARATOR",
    "ClusterModel",
    "LABEL_FREE_CRITERIA",
    "dummy_cluster",
    "gaussian_mixture",
    "kmeans",
    "ward",
    "DRAWS",
    "CALIBRATION_FOLDS",
    "FOLDS_THAT_FIT",
    "CHOICES_ON_FIT_DATA",
    "INTERNAL_CHOICE_ARGUMENTS",
    "TableModel",
    "as_recorded",
    "XGBOOST_ESTIMATORS",
    "dummy_mean",
    "dummy_median",
    "dummy_prior",
    "dummy_random",
    "fixed_iteration_params",
    "grouped_calibration_folds",
    "hgb",
    "hgb_regressor",
    "logreg",
    "random_forest",
    "random_forest_regressor",
    "ridge",
    "sklearn_estimator",
    "sklearn_regressor_estimator",
    "unit_uniforms",
    "validate_estimator_params",
    "xgboost",
    "xgboost_regressor",
]

#: The pipeline step name of the fitted estimator (a classifier or a regressor), so a
#: weight reaches it through a pipeline (``<step>__sample_weight``). Kept as written
#: when regressors arrived: it names a step, and a kept model's file holds it.
_STEP = "classifier"


#: What a table model's predictions may be (``models.schema.SCORED_OUTPUT_KINDS``, written out: this module
#: imports no ``models.schema``, so a test holds the two equal).
_OUTPUT_KINDS: tuple[str, ...] = ("probability", "score", "regression", "assignment")


class TableModel:
    """One table model, built and ready to fit.

    Attributes
    ----------
    key : str
        The registry key.
    params : dict
        The hyperparameters it was built with, resolved (defaults included).
    output_kind : str
        ``"probability"``, ``"score"`` or ``"regression"``
        (``models.schema.SCORED_OUTPUT_KINDS``), declared by the builder.
    accepts_weights : bool
        Whether :meth:`fit` passes ``sample_weight`` to the estimator.
    uses_tuning_fold : bool
        Whether fitting needs, and uses, a tuning fold (early stopping on).
    """

    @property
    def reports_curve(self) -> bool:
        """Whether a fit reports a training curve with points in it (:meth:`curve`): a boosting model
        (:data:`BOOSTING`) with early stopping on, whose library records a loss per iteration only then (without it
        the fit reports once with no point, which writes nothing). A round of it then holds TensorBoard's event
        file, which a check of a round's path length counts (``models.experiment.round_shapes``)."""
        return self.key in BOOSTING and self.uses_tuning_fold

    def __init__(
        self,
        *,
        key: str,
        params: dict[str, t.Any],
        make: t.Callable[[int], t.Any] | None,
        output_kind: str,
        accepts_weights: bool = True,
        tuning: str | None = None,
    ) -> None:
        if output_kind not in _OUTPUT_KINDS:
            raise ValueError(f"model {key!r}: output_kind must be one of {_OUTPUT_KINDS}, got {output_kind!r}")
        self.key = key
        self.params = dict(params)
        self._make = make
        self.output_kind = output_kind
        self.accepts_weights = accepts_weights
        self._tuning = tuning
        self.uses_tuning_fold = tuning is not None
        self._estimator: t.Any = None
        self._n_classes: int | None = None
        self._seed: int | None = None
        self._chosen: dict[str, t.Any] = {}

    # -- fitting -----------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        X_tune: pd.DataFrame | None = None,
        y_tune: np.ndarray | None = None,
        w_tune: np.ndarray | None = None,
        n_classes: int,
        seed: int,
        context: t.Any = None,
        people: t.Mapping[str, int] | None = None,
        groups: np.ndarray | None = None,
    ) -> "TableModel":
        """Fit on ``X``/``y``; choose on the tuning fold when early stopping is on.

        Parameters
        ----------
        X : pandas.DataFrame
            One row per unit, float columns; missing values as NaN.
        y : numpy.ndarray or None
            Class indices ``0 .. n_classes - 1`` (a classifier); the numbers,
            finite (a regressor); ``None`` for a fit without labels.
        sample_weight : numpy.ndarray, optional
            Per-row weights; refused when :attr:`accepts_weights` is False.
        X_tune, y_tune, w_tune : optional
            The tuning fold, used only when :attr:`uses_tuning_fold`.
        n_classes : int
            How many classes the task has; every one must appear in ``y``. A
            regressor's task has none (0).
        seed : int
        context : TrialContext, optional
            A boosting model reports its per-iteration curve to it once, after
            the fit (module docstring); every other model ignores it.
        people : mapping, optional
            ``{"fit": n, "select": n}``: how many people the fit rows and the
            tuning fold hold, what each reported loss is a statistic of.
        groups : numpy.ndarray, optional
            Each fit row's person. Read only by an estimator whose own folds
            fit part of the model (:data:`FOLDS_THAT_FIT`), whose folds are
            grouped by it (:func:`grouped_calibration_folds`); every other
            model ignores it.

        Raises
        ------
        ValueError
            A class absent from ``y``; weights given to a model that takes none;
            early stopping asked for with no tuning fold; an estimator of
            :data:`FOLDS_THAT_FIT` fitted without ``groups``, or on people its
            grouped folds cannot divide.
        """
        regression = self.output_kind == "regression"
        if y is not None and regression:
            y = np.asarray(y, dtype="float64")
            if not np.isfinite(y).all():
                raise ValueError(f"the fit's targets hold {int((~np.isfinite(y)).sum())} value(s) that are not finite")
        elif y is not None:
            y = np.asarray(y, dtype="int64")
            present = set(np.unique(y).tolist())
            absent = sorted(set(range(n_classes)) - present)
            if absent:
                raise ValueError(f"the fit holds no row of class index(es) {absent}; every class must be present")
        if sample_weight is not None and not self.accepts_weights:
            raise ValueError(f"model {self.key!r} takes no sample weights; refused for a weighted fit")
        if self.uses_tuning_fold and X_tune is None:
            raise ValueError(
                f"model {self.key!r} has early stopping on, which chooses on a tuning fold, and this round has "
                "none: give the round selection data, or switch early stopping off"
            )
        self._n_classes = int(n_classes)
        self._seed = int(seed)
        self._chosen = {}
        if self._make is None:  # the random-scores floor: nothing to fit
            return self
        estimator = self._make(int(seed))
        folded = _folds_that_fit(estimator)
        given_cv = None if folded is None else folded.get_params()["cv"]
        if folded is not None:
            if groups is None:
                raise ValueError(f"model {self.key!r}: {type(folded).__name__} fits part of the model on folds of "
                                 "the fit rows, which RISE UP groups by person, and this fit was given no person for "
                                 "each row (groups=)")
            folded.set_params(cv=grouped_calibration_folds(y, groups, _fold_count(folded)))
        kwargs: dict[str, t.Any] = {}
        if sample_weight is not None:
            kwargs[f"{_STEP}__sample_weight" if _is_pipeline(estimator) else "sample_weight"] = np.asarray(
                sample_weight, dtype="float64")
        if self._tuning == "hgb":
            kwargs.update(X_val=X_tune, y_val=np.asarray(y_tune, dtype="float64" if regression else "int64"),
                          sample_weight_val=None if w_tune is None else np.asarray(w_tune, dtype="float64"))
        elif self._tuning == "xgboost":
            kwargs.update(eval_set=[(X_tune, np.asarray(y_tune, dtype="float64" if regression else "int64"))],
                          verbose=False)
            if w_tune is not None:
                kwargs["sample_weight_eval_set"] = [np.asarray(w_tune, dtype="float64")]
        try:
            if y is None:  # a fit without labels: no target reaches the estimator
                estimator.fit(X, **kwargs)
            else:
                estimator.fit(X, y, **kwargs)
        finally:
            if folded is not None:
                # The folds are row positions of this fit, not a setting: the estimator keeps the cv it was built with.
                folded.set_params(cv=given_cv)
        self._estimator = estimator
        if self._tuning == "hgb":
            self._chosen = {"n_iter": int(estimator.n_iter_)}
        elif self._tuning == "xgboost":
            self._chosen = {"best_iteration": int(estimator.best_iteration)}
        if self.key in BOOSTING:
            self._report_curve(context, people or {})
        return self

    def calibration_folds(self) -> int | None:
        """How many folds, grouped by person, the model's estimator fits part of itself on; ``None`` for a model whose
        estimator has no such folds.

        An estimator of :data:`FOLDS_THAT_FIT` is given its ``cv`` folds (:data:`CALIBRATION_FOLDS` when left out),
        made by :func:`grouped_calibration_folds` from each fit's rows, the count :meth:`fit` reads too. Read when an
        experiment is planned (``models.experiment.check_calibration_folds``), so a fit whose people those folds
        cannot divide is refused before any model is trained. Builds the estimator, and fits nothing.
        """
        if self._make is None:
            return None
        folded = _folds_that_fit(self._make(0))
        return None if folded is None else _fold_count(folded)

    def curve(self) -> list[tuple[str, int, float]]:
        """The per-iteration losses the library recorded while fitting, as ``(set, iteration, loss)``.

        Empty for a model that is not boosting, or one fitted without early
        stopping (its library records no curve then). Module docstring.
        """
        estimator = self._estimator
        out: list[tuple[str, int, float]] = []
        if estimator is None or self.key not in BOOSTING:
            return out
        if self._tuning == "hgb" or self.key in _HGB_KEYS:
            # scikit-learn records scores, the negated loss with scoring="loss"; entry 0 precedes the first tree.
            for set_name, scores in (("fit", getattr(estimator, "train_score_", ())),
                                     ("select", getattr(estimator, "validation_score_", ()))):
                out += [(set_name, i, -float(v)) for i, v in enumerate(scores)]
        elif self._tuning == "xgboost":
            results = estimator.evals_result()
            for series in (results.get("validation_0") or {}).values():
                out += [("select", i + 1, float(v)) for i, v in enumerate(series)]
                break  # the one eval metric the fit monitors
        return out

    def _report_curve(self, context: t.Any, people: t.Mapping[str, int]) -> None:
        """Report :meth:`curve` once, each loss at its iteration, the call's epoch ``context.ITERATIONS``."""
        from riseup.models.train import context as trial_context
        from riseup.models.train.meters import Scalar

        if trial_context.is_null(context):
            return
        points = self.curve()
        # A loss is a statistic of the people behind it, never a value with no count (which W&B's sink sends
        # as no statistic of anyone's data): a set reported without its count is refused.
        uncounted = sorted({set_name for set_name, _, _ in points} - set(people))
        if uncounted:
            raise ValueError(f"model {self.key!r} reports its loss on {uncounted}, and the fit was given no count "
                             "of the people there (people=): a reported loss carries the participants it is a "
                             "statistic of")
        scalars = [Scalar(trial_context.scalar_name(set_name, "loss"), value, iteration, int(people[set_name]))
                   for set_name, iteration, value in points]
        last = max((iteration for _, iteration, _ in points), default=0)
        context.report(last, scalars, epoch=trial_context.ITERATIONS)

    def chosen(self) -> dict[str, t.Any]:
        """What fitting chose on the tuning fold (e.g. the number of boosting iterations); empty otherwise."""
        return dict(self._chosen)

    def iterations_chosen(self) -> int | None:
        """How many boosting iterations early stopping kept, as a count; ``None`` when it chose none.

        ``hgb`` keeps every iteration it ran (``n_iter_``); ``xgboost`` predicts
        with its best iteration, an index from 0, so it keeps ``best_iteration + 1``.
        What a fixed-iteration refit (:func:`fixed_iteration_params`) is given.
        """
        if self._tuning == "hgb" and "n_iter" in self._chosen:
            return int(self._chosen["n_iter"])
        if self._tuning == "xgboost" and "best_iteration" in self._chosen:
            return int(self._chosen["best_iteration"]) + 1
        return None

    # -- keeping -----------------------------------------------------------------

    def __getstate__(self) -> dict[str, t.Any]:
        """The fitted state as data: every attribute but the builder's closure (module docstring, *Kept models*).

        What ``skops`` writes of a kept model (``models/io/artifacts.py``): the
        closure is code, and is rebuilt on load from the registry by the key and
        the parameters (:meth:`__setstate__`).
        """
        state = dict(self.__dict__)
        state.pop("_make", None)
        return state

    def __setstate__(self, state: t.Mapping[str, t.Any]) -> None:
        """Restore :meth:`__getstate__`'s state, the builder's closure rebuilt from the registry."""
        from riseup.models import registry

        self.__dict__.update(state)
        with as_recorded():
            self._make = registry.MODELS.build(self.key, **self.params)._make

    def fitted_state(self) -> dict[str, t.Any]:
        """What a fit decided beside the estimator: the class count, the seed, what it chose. Plain data.

        With :meth:`restore`, how a kept model whose estimator is written in its
        library's own format (XGBoost's JSON) travels without the estimator.
        """
        if self._n_classes is None:
            raise RuntimeError(f"model {self.key!r} is not fitted")
        return {"key": self.key, "params": dict(self.params), "n_classes": int(self._n_classes),
                "seed": None if self._seed is None else int(self._seed), "chosen": dict(self._chosen)}

    @classmethod
    def restore(cls, state: t.Mapping[str, t.Any], estimator: t.Any) -> "TableModel":
        """A fitted model from :meth:`fitted_state`'s ``state`` and its fitted ``estimator``.

        Built from the registry by the recorded key and parameters (so it is the
        model a rung of that key builds), then given the fitted facts.
        """
        from riseup.models import registry

        model = registry.MODELS.build(str(state["key"]), **dict(state["params"]))
        model._n_classes = int(state["n_classes"])
        model._seed = None if state.get("seed") is None else int(state["seed"])
        model._chosen = dict(state.get("chosen") or {})
        model._estimator = estimator
        return model

    # -- predicting --------------------------------------------------------------

    def predict(self, X: pd.DataFrame, *, keys: pd.DataFrame | None = None) -> np.ndarray:
        """The one prediction method: ``(n_rows, n_outputs)``, dispatched on :attr:`output_kind`.

        A classifier's columns are :meth:`predict_proba`'s (one per class); a
        regressor's one column is its point prediction, in the target's units.
        ``keys`` is passed on to :meth:`predict_proba`.
        """
        if self.output_kind != "regression":
            return self.predict_proba(X, keys=keys)
        if self._n_classes is None:
            raise RuntimeError(f"model {self.key!r} is not fitted")
        out = np.asarray(self._estimator.predict(X), dtype="float64").reshape(-1, 1)
        if out.shape != (len(X), 1):
            raise RuntimeError(f"model {self.key!r} returned shape {out.shape}, expected {(len(X), 1)}")
        return out

    def predict_proba(self, X: pd.DataFrame, *, keys: pd.DataFrame | None = None) -> np.ndarray:
        """One column per class, in class-index order: probabilities, or scores (:attr:`output_kind`).

        Parameters
        ----------
        X : pandas.DataFrame
            One row per unit.
        keys : pandas.DataFrame, optional
            The ``models.schema.UNIT_KEY`` columns of ``X``'s units, one row per
            row of ``X`` in its order. Read by the random floor only
            (:func:`dummy_random`), which scores each unit by its key and
            refuses to score without it.

        Raises
        ------
        ValueError
            The random floor given no ``keys``, or keys that are not one per
            row of ``X`` (:func:`unit_uniforms`).
        """
        if self._n_classes is None:
            raise RuntimeError(f"model {self.key!r} is not fitted")
        if self.output_kind == "regression":
            raise RuntimeError(f"model {self.key!r} is a regressor: it predicts a number per row (predict)")
        n = len(X)
        if self._make is None:
            if keys is None:
                raise ValueError(f"model {self.key!r} scores each unit by its key, and these rows come without "
                                 "their units' key: pass keys (models.schema.UNIT_KEY), one row per row of X")
            if len(keys) != n:
                raise ValueError(f"model {self.key!r} was given {len(keys)} unit key(s) for {n} row(s)")
            if self._n_classes == 2:
                positive = unit_uniforms(keys, seed=self._seed, class_index=1)
                return np.column_stack([1.0 - positive, positive])
            # A flat Dirichlet draw: one exponential variate per class, -log(u), normalised to sum 1.
            spread = np.column_stack([-np.log(unit_uniforms(keys, seed=self._seed, class_index=k))
                                      for k in range(self._n_classes)])
            return spread / spread.sum(axis=1, keepdims=True)
        if self.output_kind == "probability":
            out = np.asarray(self._estimator.predict_proba(X), dtype="float64")
        else:
            scores = np.asarray(self._estimator.decision_function(X), dtype="float64")
            out = np.column_stack([-scores, scores]) if scores.ndim == 1 else scores
        if out.shape != (n, self._n_classes):
            raise RuntimeError(f"model {self.key!r} returned shape {out.shape}, expected {(n, self._n_classes)}")
        return out


#: The boosting models: each reports its per-iteration curve once after a fit (module docstring). Read from the
#: registry's declaration (``registry.ModelSpec.reports_curve``, a table model's), so the models a fit reports a
#: curve for and the ones a check of a round's path length counts TensorBoard's event file for are one list.
BOOSTING: tuple[str, ...] = tuple(
    key for key in registry.MODELS.keys()
    if (spec := registry.MODELS.get(key).spec) is not None and spec.input_kind == "table" and spec.reports_curve)

#: The models kept as XGBoost's own JSON (``models/io/artifacts.py``), and the XGBoost class each is read back
#: into: the one list of which keys are XGBoost's.
XGBOOST_ESTIMATORS: dict[str, str] = {"xgboost": "XGBClassifier", "xgboost_regressor": "XGBRegressor"}

#: The scikit-learn histogram gradient-boosting models, classifier and regressor: one curve, one early stopping.
_HGB_KEYS: tuple[str, ...] = ("hgb", "hgb_regressor")

#: Per model whose early stopping chooses an iteration count: the parameter that
#: fixes the count, and the parameter (and its value) that switches early stopping off.
_ITERATION_PARAMS: dict[str, tuple[str, str, t.Any]] = {
    "hgb": ("max_iter", "early_stopping", False),
    "xgboost": ("n_estimators", "early_stopping_rounds", None),
    "hgb_regressor": ("max_iter", "early_stopping", False),
    "xgboost_regressor": ("n_estimators", "early_stopping_rounds", None),
}


def curve_switch(key: str) -> str | None:
    """The parameter that turns ``key``'s early stopping, and so its training curve (``TableModel.reports_curve``),
    on or off: ``early_stopping`` (``hgb``), ``early_stopping_rounds`` (``xgboost``); ``None`` for a model with none."""
    entry = _ITERATION_PARAMS.get(key)
    return None if entry is None else entry[1]


def fixed_iteration_params(key: str, params: t.Mapping[str, t.Any], n_iterations: int) -> dict[str, t.Any]:
    """``params`` for a refit that runs exactly ``n_iterations`` boosting iterations, early stopping off.

    A round's refit is fitted on the parts its trials were fitted and chosen
    on, so no selection data are left to stop on; it runs instead for the
    iteration count the trials chose (``models/fit.py``): ``hgb``'s (and
    ``hgb_regressor``'s) ``max_iter``, ``xgboost``'s (and
    ``xgboost_regressor``'s) ``n_estimators``.

    Raises
    ------
    ValueError
        A model with no early stopping, or a count below 1.
    """
    if key not in _ITERATION_PARAMS:
        raise ValueError(f"model {key!r} has no early stopping to replace by a fixed iteration count")
    if int(n_iterations) < 1:
        raise ValueError(f"a fixed-iteration refit runs at least 1 iteration, got {n_iterations}")
    count, switch, off = _ITERATION_PARAMS[key]
    return {**params, count: int(n_iterations), switch: off}


def _is_pipeline(estimator: t.Any) -> bool:
    return type(estimator).__name__ == "Pipeline"


def _impute(estimator: t.Any, *, scale: bool) -> t.Any:
    """``estimator`` behind median imputation (and scaling): one pipeline, weights routed to the estimator.

    The median, not ``SimpleImputer``'s default mean: wearable features are often skewed, and a median is not
    pulled by extreme values. ``keep_empty_features=True`` keeps a column that is wholly missing in a fit
    (imputed as 0) rather than dropping it, so the columns a model is fitted on
    are the columns it predicts from. The scaler is unweighted.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps: list[tuple[str, t.Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append((_STEP, estimator))
    return Pipeline(steps)


def _folds_that_fit(estimator: t.Any) -> t.Any:
    """The estimator (inside its pipeline) whose own folds fit part of the model (:data:`FOLDS_THAT_FIT`); ``None``
    for every other."""
    final = estimator.named_steps[_STEP] if _is_pipeline(estimator) else estimator
    return final if type(final).__name__ in FOLDS_THAT_FIT else None


#: How many folds an estimator of :data:`FOLDS_THAT_FIT` is given when its ``cv`` is left out: scikit-learn's
#: default, 5.
CALIBRATION_FOLDS: int = 5


def _fold_count(folded: t.Any) -> int:
    """How many folds an estimator of :data:`FOLDS_THAT_FIT` is given: its ``cv``, else :data:`CALIBRATION_FOLDS`.
    The one rule, read by :meth:`TableModel.fit` and :meth:`TableModel.calibration_folds`."""
    return folded.get_params()["cv"] or CALIBRATION_FOLDS


def grouped_calibration_folds(y: np.ndarray, groups: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The folds an estimator of :data:`FOLDS_THAT_FIT` fits on: stratified by class and grouped by person.

    ``CalibratedClassifierCV`` fits its base estimator on part of the fit rows and its calibration map on the rest.
    Its own folds for a classifier, ``StratifiedKFold``, split rows, so with several windows per person the map is
    fitted on windows of people the base estimator saw, and is calibrated to them, not to new people. Here every
    person's rows fall in one part: ``StratifiedGroupKFold`` (scikit-learn's grouped form of the same folds, unshuffled
    as they are), passed as the precomputed iterable of splits scikit-learn's ``cv`` documents.

    Parameters
    ----------
    y : numpy.ndarray
        Each fit row's class index.
    groups : numpy.ndarray
        Each fit row's person.
    n_splits : int
        How many folds: the estimator's ``cv``, else :data:`CALIBRATION_FOLDS`.

    Returns
    -------
    list of tuple
        ``(training rows, held-out rows)`` per fold, as row positions.

    Raises
    ------
    ValueError
        ``groups`` not one per row; fewer people than folds; or a fold whose training or held-out part holds no
        row of a class, which scikit-learn refuses in its own folds for the same reason (fewer rows of a class
        than folds): a calibration map fitted without a class says nothing about it.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    y, groups = np.asarray(y), np.asarray(groups)
    if len(groups) != len(y):
        raise ValueError(f"groups holds {len(groups)} value(s) for {len(y)} fit row(s): one person per row")
    n_people = len(np.unique(groups))
    if n_people < n_splits:
        raise ValueError(f"CalibratedClassifierCV's folds are grouped by person, and the fit holds {n_people} "
                         f"people for {n_splits} folds: give a smaller cv, 2 at least, or fit on more people")
    folds = list(StratifiedGroupKFold(n_splits=n_splits).split(np.zeros((len(y), 1)), y, groups))
    classes = np.unique(y)
    for k, (train, held_out) in enumerate(folds):
        for part, rows in (("training", train), ("held-out", held_out)):
            lacking = np.setdiff1d(classes, y[rows])
            if lacking.size:
                raise ValueError(f"CalibratedClassifierCV's folds are grouped by person, and fold {k}'s {part} part "
                                 f"holds no person of class index(es) {lacking.tolist()}: give a smaller cv, 2 at "
                                 "least, or fit on more people of each class")
    return [(np.asarray(train), np.asarray(held_out)) for train, held_out in folds]


# --- the builders (registry.MODELS, input_kind "table") -----------------------


#: The draw rules of :func:`dummy_random`: one, ``"unit"`` (a fixed score per unit and seed).
DRAWS: tuple[str, ...] = ("unit",)


def dummy_random(*, draw: str = "unit") -> TableModel:
    """Uniform random scores, one fixed per unit and seed: the supervised floor.

    Reads no column. Each unit it scores gets a number *u* in (0, 1) from a hash
    of the rung's seed, the unit's key and a class index (:func:`unit_uniforms`):
    a binary task's positive class scores *u*; a multiclass task's class *k*
    scores ``-log(u_k)`` normalised over the classes, a flat Dirichlet draw. So a
    unit's score depends on the seed and the unit alone, never on the order its
    rows arrive in, the round or part scoring it, a refit or a rebuild: two
    rounds scoring one unit give it one score, and two units' scores are
    independent wherever they are scored. It refuses rows that come without
    their units' key (:meth:`TableModel.predict_proba`). Several seeds give the
    null's spread, which a constant would not (an AUROC of exactly 0.5 with no
    width).

    Parameters
    ----------
    draw : str
        The draw rule, one of :data:`DRAWS`: ``"unit"``. A resolved parameter
        (``fit.resolve_params``), so the rule is recorded with every round and
        hashed at its setting level (``runs.FIELD_LEVELS``): a round is read
        back only under the rule that drew its scores.
    """
    if draw not in DRAWS:
        raise ValueError(f"dummy_random's draw must be one of {DRAWS}, got {draw!r}")
    return TableModel(key="dummy_random", params={"draw": draw}, make=None, output_kind="probability")


#: The bytes between the fields :func:`unit_uniforms` hashes: the ASCII unit separator, which no
#: participant id (``[A-Za-z0-9._-]``), timestamp or number holds.
_SEPARATOR: str = "\x1f"


def unit_uniforms(keys: pd.DataFrame, *, seed: int, class_index: int) -> np.ndarray:
    """One number in (0, 1) per unit, fixed by the seed, the unit's key and a class index: :func:`dummy_random`'s draw.

    Each unit's text is its fields joined by :data:`_SEPARATOR` -- the seed, the
    participant id, the window's start and end (ISO 8601 to the second) and the
    class index -- and its number is the first 52 bits *n* of the text's
    BLAKE2b digest (8 bytes, big-endian) as ``(2n + 1) / 2**53``: exact in
    float64, uniform over (0, 1) and never 0 or 1, so ``-log`` of it is finite.
    A cryptographic hash, never Python's ``hash()``, which is salted per
    process.

    Parameters
    ----------
    keys : pandas.DataFrame
        The ``models.schema.UNIT_KEY`` columns: the participant id and the
        window's start and end, naive ``datetime64``.
    seed : int
        The rung's replicate seed.
    class_index : int
        The class the number is for, in the task's order of classes.

    Raises
    ------
    ValueError
        A key column missing or null, or a window bound that is not a naive
        datetime.
    """
    from riseup.models import schema  # the unit key's one definition

    pid, start, end = schema.UNIT_KEY
    missing = [c for c in schema.UNIT_KEY if c not in keys.columns]
    if missing:
        raise ValueError(f"the unit keys lack column(s) {missing}; a unit is keyed by {list(schema.UNIT_KEY)}")
    nulls = [c for c in schema.UNIT_KEY if keys[c].isna().any()]
    if nulls:
        raise ValueError(f"the unit keys hold nulls in {nulls}")
    bounds = []
    for column in (start, end):
        if not pd.api.types.is_datetime64_dtype(keys[column].dtype):
            raise ValueError(f"the unit keys' {column!r} must be a naive datetime, got {keys[column].dtype}")
        bounds.append(np.datetime_as_string(keys[column].to_numpy(dtype="datetime64[s]"), unit="s"))
    head, tail = f"{int(seed)}{_SEPARATOR}", f"{_SEPARATOR}{int(class_index)}"
    texts = (f"{head}{p}{_SEPARATOR}{a}{_SEPARATOR}{b}{tail}"
             for p, a, b in zip(keys[pid].astype(str).tolist(), bounds[0].tolist(), bounds[1].tolist()))
    bits = np.fromiter((int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big") >> 12
                        for text in texts), dtype=np.uint64, count=len(keys))
    return (2 * bits + 1).astype("float64") / 2.0 ** 53


def dummy_prior() -> TableModel:
    """The base rate: every row scores each class's share among the rows it was fitted on, weighted as the fit is.

    Reads no column. Wraps ``sklearn.dummy.DummyClassifier(strategy="prior")``,
    given the fit's sample weights: under ``per_person`` weighting each person
    counts once, so at task level ``participant`` the positive score is the
    share of cases among the people fitted on
    (the fit parts for the select part's scores, then the fit and
    select parts after the refit); under ``none``, the share of units.

    It ranks no one, so its AUROC is exactly 0.5; it is the no-skill reference
    for the probability metrics (the Brier score, log loss) and the
    prevalence-dependent ones, beside :func:`dummy_random`, which gives chance
    and its spread on the ranking metrics.
    """

    def make(seed: int):
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="prior")

    return TableModel(key="dummy_prior", params={}, make=make, output_kind="probability")


def logreg(*, C: float = 1.0, max_iter: int = 1000) -> TableModel:
    """Logistic regression after median imputation and standardisation; also the probe on embeddings.

    Parameters
    ----------
    C : float
        Inverse regularisation strength (scikit-learn's default, 1.0).
    max_iter : int
        Solver iterations; 1000 rather than scikit-learn's 100, so that the
        solver is not cut short at 100, where scikit-learn warns it has not
        converged. A fit that converges sooner stops sooner.
    """
    params = {"C": float(C), "max_iter": int(max_iter)}

    def make(seed: int):
        from sklearn.linear_model import LogisticRegression

        return _impute(LogisticRegression(C=params["C"], max_iter=params["max_iter"], random_state=seed), scale=True)

    return TableModel(key="logreg", params=params, make=make, output_kind="probability")


def random_forest(
    *,
    n_estimators: int = 100,
    max_depth: int | None = 12,
    min_samples_leaf: int = 20,
    max_features: str | float = "sqrt",
    n_jobs: int = 2,
) -> TableModel:
    """scikit-learn's random forest after median imputation, **bounded** by default.

    scikit-learn grows every tree to purity (``max_depth=None``,
    ``min_samples_leaf=1``); on millions of unit rows that is many GB of
    trees. ``max_depth=12`` and ``min_samples_leaf=20`` bound it; ``n_jobs=2``
    leaves half of a 4-CPU machine free. Every one is a parameter.
    """
    params = {"n_estimators": int(n_estimators), "max_depth": None if max_depth is None else int(max_depth),
              "min_samples_leaf": int(min_samples_leaf), "max_features": max_features, "n_jobs": int(n_jobs)}

    def make(seed: int):
        from sklearn.ensemble import RandomForestClassifier

        return _impute(RandomForestClassifier(random_state=seed, **params), scale=False)

    return TableModel(key="random_forest", params=params, make=make, output_kind="probability")


def hgb(
    *,
    learning_rate: float = 0.1,
    max_iter: int = 100,
    max_leaf_nodes: int | None = 31,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
    early_stopping: bool = False,
    n_iter_no_change: int = 10,
) -> TableModel:
    """scikit-learn's ``HistGradientBoostingClassifier``: the default classical model.

    Missing values are handled natively (no imputation), which matters where a
    week has descriptive features but no circadian ones. The defaults are
    scikit-learn's published values, stated here rather than inherited, except
    ``early_stopping``: ``False``, never scikit-learn's ``"auto"`` (module
    docstring). With ``early_stopping=True`` the round must have a tuning fold,
    and ``max_iter`` becomes the most iterations allowed.
    """
    params = {"learning_rate": float(learning_rate), "max_iter": int(max_iter),
              "max_leaf_nodes": None if max_leaf_nodes is None else int(max_leaf_nodes),
              "max_depth": None if max_depth is None else int(max_depth),
              "min_samples_leaf": int(min_samples_leaf), "l2_regularization": float(l2_regularization),
              "early_stopping": bool(early_stopping), "n_iter_no_change": int(n_iter_no_change)}

    def make(seed: int):
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(random_state=seed, scoring="loss", **params)

    return TableModel(key="hgb", params=params, make=make, output_kind="probability",
                      tuning="hgb" if params["early_stopping"] else None)


def xgboost(
    *,
    n_estimators: int = 100,
    learning_rate: float = 0.3,
    max_depth: int = 6,
    min_child_weight: float = 1.0,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    reg_lambda: float = 1.0,
    early_stopping_rounds: int | None = None,
    n_jobs: int = 2,
) -> TableModel:
    """XGBoost's ``XGBClassifier`` (the optional extra ``riseup[xgboost]``, Apache-2.0).

    XGBoost's own defaults, stated. Missing values are native. With
    ``early_stopping_rounds`` set, the round must have a tuning fold, and
    prediction uses the best iteration on it.
    """
    params = {"n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "max_depth": int(max_depth),
              "min_child_weight": float(min_child_weight), "subsample": float(subsample),
              "colsample_bytree": float(colsample_bytree), "reg_lambda": float(reg_lambda),
              "early_stopping_rounds": None if early_stopping_rounds is None else int(early_stopping_rounds),
              "n_jobs": int(n_jobs)}

    def make(seed: int):
        from riseup.models import openmp

        openmp.guard_second_runtime("xgboost")
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, tree_method="hist", verbosity=0, **params)

    return TableModel(key="xgboost", params=params, make=make, output_kind="probability",
                      tuning="xgboost" if params["early_stopping_rounds"] is not None else None)


# --- the regression builders ---------------------------------------------------


def dummy_mean() -> TableModel:
    """The weighted mean target of the rows it was fitted on: the regression floor.

    Reads no column. Wraps ``sklearn.dummy.DummyRegressor(strategy="mean")``,
    given the fit's sample weights: under ``per_person`` weighting each person
    counts once (their units' weights sum to the same total), so its prediction
    is the mean of the people's mean values, not of the units'. The reference
    ``skill`` is read against (1 − MSE / its MSE on the same people).
    """

    def make(seed: int):
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")

    return TableModel(key="dummy_mean", params={}, make=make, output_kind="regression")


def dummy_median() -> TableModel:
    """The weighted median target of the rows it was fitted on: the floor MAE is read against.

    Reads no column. ``sklearn.dummy.DummyRegressor(strategy="median")``,
    given the fit's sample weights (each person once under ``per_person``):
    the constant that minimises the weighted absolute error on the fit rows.
    """

    def make(seed: int):
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="median")

    return TableModel(key="dummy_median", params={}, make=make, output_kind="regression")


def hgb_regressor(
    *,
    learning_rate: float = 0.1,
    max_iter: int = 100,
    max_leaf_nodes: int | None = 31,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_regularization: float = 0.0,
    early_stopping: bool = False,
    n_iter_no_change: int = 10,
) -> TableModel:
    """scikit-learn's ``HistGradientBoostingRegressor``: the regression twin of :func:`hgb`, its parameters.

    A key of its own (``hgb_regressor``) rather than a widened ``hgb``: a
    model's key names what it is, and ``hgb``'s entry declares classification.
    Squared-error loss (scikit-learn's default), missing values native, early
    stopping off by default as for :func:`hgb` (never scikit-learn's
    ``"auto"``).
    """
    params = {"learning_rate": float(learning_rate), "max_iter": int(max_iter),
              "max_leaf_nodes": None if max_leaf_nodes is None else int(max_leaf_nodes),
              "max_depth": None if max_depth is None else int(max_depth),
              "min_samples_leaf": int(min_samples_leaf), "l2_regularization": float(l2_regularization),
              "early_stopping": bool(early_stopping), "n_iter_no_change": int(n_iter_no_change)}

    def make(seed: int):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(random_state=seed, scoring="loss", **params)

    return TableModel(key="hgb_regressor", params=params, make=make, output_kind="regression",
                      tuning="hgb" if params["early_stopping"] else None)


def ridge(*, alpha: float = 1.0) -> TableModel:
    """Ridge regression after median imputation and standardisation: the regression probe on embeddings.

    Parameters
    ----------
    alpha : float
        L2 penalty strength (scikit-learn's default, 1.0).
    """
    params = {"alpha": float(alpha)}

    def make(seed: int):
        from sklearn.linear_model import Ridge

        return _impute(Ridge(alpha=params["alpha"]), scale=True)

    return TableModel(key="ridge", params=params, make=make, output_kind="regression")


def random_forest_regressor(
    *,
    n_estimators: int = 100,
    max_depth: int | None = 12,
    min_samples_leaf: int = 20,
    max_features: str | float = "sqrt",
    n_jobs: int = 2,
) -> TableModel:
    """scikit-learn's ``RandomForestRegressor`` after median imputation: the regression twin of :func:`random_forest`.

    **The classifier's project defaults**:
    100 trees, depth 12, 20 rows per leaf, ``max_features="sqrt"``,
    ``n_jobs=2``, so the two forests differ in their target alone.
    scikit-learn's own regressor defaults differ (``max_features=1.0``, trees
    grown to purity); the bound matters for the same reason as the
    classifier's (:func:`random_forest`). Squared-error splits (scikit-learn's
    default ``criterion``).
    """
    params = {"n_estimators": int(n_estimators), "max_depth": None if max_depth is None else int(max_depth),
              "min_samples_leaf": int(min_samples_leaf), "max_features": max_features, "n_jobs": int(n_jobs)}

    def make(seed: int):
        from sklearn.ensemble import RandomForestRegressor

        return _impute(RandomForestRegressor(random_state=seed, **params), scale=False)

    return TableModel(key="random_forest_regressor", params=params, make=make, output_kind="regression")


def xgboost_regressor(
    *,
    n_estimators: int = 100,
    learning_rate: float = 0.3,
    max_depth: int = 6,
    min_child_weight: float = 1.0,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    reg_lambda: float = 1.0,
    early_stopping_rounds: int | None = None,
    n_jobs: int = 2,
) -> TableModel:
    """XGBoost's ``XGBRegressor``: the regression twin of :func:`xgboost`, its parameters and defaults.

    ``tree_method="hist"``, squared-error loss (XGBoost's default objective),
    missing values native. With ``early_stopping_rounds`` set, the round must
    have a tuning fold, and prediction uses the best iteration on it (its
    ``eval_set`` holds the tuning fold's numbers as ``float64``). Imported
    behind ``openmp.guard_second_runtime`` as the classifier is.
    """
    params = {"n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "max_depth": int(max_depth),
              "min_child_weight": float(min_child_weight), "subsample": float(subsample),
              "colsample_bytree": float(colsample_bytree), "reg_lambda": float(reg_lambda),
              "early_stopping_rounds": None if early_stopping_rounds is None else int(early_stopping_rounds),
              "n_jobs": int(n_jobs)}

    def make(seed: int):
        from riseup.models import openmp

        openmp.guard_second_runtime("xgboost")
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, tree_method="hist", verbosity=0, **params)

    return TableModel(key="xgboost_regressor", params=params, make=make, output_kind="regression",
                      tuning="xgboost" if params["early_stopping_rounds"] is not None else None)


def _estimator_class(estimator: str) -> type:
    """The scikit-learn estimator class an ``estimator`` path names, or a refusal (:func:`sklearn_estimator`).

    Held to a **class deriving from scikit-learn's ``BaseEstimator`` and
    defined in scikit-learn**, checked before anything is called: the path
    comes from an experiment spec or from a kept model's file (rebuilt by
    :meth:`TableModel.__setstate__` and :meth:`TableModel.restore`), and a
    function a scikit-learn module holds or imports, called with the given
    arguments, could run anything (one of scikit-learn's test helpers runs a
    Python script).
    """
    if not isinstance(estimator, str) or not estimator.startswith("sklearn.") or estimator.count(".") < 2:
        raise ValueError(f"estimator must be a scikit-learn class path like 'sklearn.svm.SVC', got {estimator!r}")
    module_name, _, attribute = estimator.rpartition(".")
    try:
        value = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"no scikit-learn class {estimator!r}: {error}") from error
    from sklearn.base import BaseEstimator

    if not (isinstance(value, type) and issubclass(value, BaseEstimator)
            and str(getattr(value, "__module__", "")).startswith("sklearn.")):
        raise ValueError(f"{estimator!r} is not a scikit-learn estimator class (a class deriving from "
                         "sklearn.base.BaseEstimator, defined in scikit-learn); nothing else is built, so a spec or a "
                         "kept model's file naming a function runs nothing")
    return value


#: The scikit-learn arguments that turn on a choice inside the estimator's own fit, on a part of the fit data it
#: holds out itself: refused on a generic rung, since only ``task_select`` chooses.
#: ``early_stopping`` also defaults to on in some estimators
#: (``HistGradientBoosting*``'s ``"auto"``, above 10,000 rows), so where the estimator takes it and the rung does
#: not give it, it is set ``False``; ``n_iter_no_change`` turns the held-out stopping on by itself only where the
#: estimator has no ``early_stopping`` (``GradientBoosting*``), and elsewhere watches the training loss.
INTERNAL_CHOICE_ARGUMENTS: tuple[str, ...] = ("early_stopping", "n_iter_no_change")
#: The ``*CV`` estimators that choose nothing, so a generic rung builds them: their folds fit part of the model
#: (``CalibratedClassifierCV``: a calibration map, fitted on folds of the fit data it holds out from its base
#: estimator), where every other ``*CV`` estimator chooses a setting by cross-validation and is refused. Their folds
#: are grouped by person (:func:`grouped_calibration_folds`), so their ``cv`` is a count of folds only.
FOLDS_THAT_FIT: tuple[str, ...] = ("CalibratedClassifierCV",)
#: The estimators that choose a setting on the very rows they are fitted on, by a criterion computed on those rows
#: (an information criterion, or the marginal likelihood: empirical Bayes), refused on a generic rung as a ``*CV``
#: estimator is, since only ``task_select`` chooses. Each maps to what it chooses, the argument and value that turn
#: the choice off (``None`` where nothing does, and the class is refused), what to give instead, and the argument
#: without which it chooses nothing (``None``: it chooses with its defaults).
#:
#: ``GaussianProcessClassifier`` is refused only when given a kernel: its default kernel's two hyperparameters are
#: fixed (``1.0 * RBF(1.0)`` with fixed bounds), so its optimiser has nothing to choose, and a spec file cannot name
#: a kernel (an object, no JSON value); a spec given as a Python mapping can. The regressor's default kernel has
#: free bounds, so it is refused with its defaults.
#:
#: Not on the list either, since none compares candidates: an optimiser's convergence test (``tol`` with
#: ``n_iter_no_change`` on the training loss while ``early_stopping`` is off, as in ``SGD*``, ``Perceptron``,
#: ``PassiveAggressive*`` and ``MLP*``; a convex solver's ``tol``), which says when the optimiser has converged and
#: on a loss that cannot measure how a model does on new people; ``LinearDiscriminantAnalysis(shrinkage="auto")``,
#: the Ledoit-Wolf formula, an estimate in closed form; and fixed rules (``RANSACRegressor``'s residual threshold,
#: the median absolute deviation of the target; ``OrthogonalMatchingPursuit``'s tenth of the features).
_MARGINAL_LIKELIHOOD = "by maximising the marginal likelihood of the data it is fitted on"
CHOICES_ON_FIT_DATA: dict[str, tuple[str, tuple[str, t.Any] | None, str, str | None]] = {
    "LassoLarsIC": ("its penalty (alpha) by AIC or BIC computed on the data it is fitted on", None,
                    "name sklearn.linear_model.LassoLars, with a search over alpha", None),
    "BayesianRidge": (f"its regularisation (the precisions alpha and lambda) {_MARGINAL_LIKELIHOOD}", None,
                      "name sklearn.linear_model.Ridge, with a search over alpha", None),
    "ARDRegression": (f"a regularisation for each coefficient (the precisions alpha and lambda) "
                      f"{_MARGINAL_LIKELIHOOD}", None, "name sklearn.linear_model.Ridge, with a search over alpha",
                      None),
    "GaussianProcessRegressor": (f"its default kernel's hyperparameters (1.0 * RBF(1.0), the scale and the length "
                                 f"scale) {_MARGINAL_LIKELIHOOD}", ("optimizer", None),
                                 "give optimizer=None (null in the spec), which keeps them at 1.0", None),
    "GaussianProcessClassifier": (f"the hyperparameters of the kernel it is given {_MARGINAL_LIKELIHOOD}",
                                  ("optimizer", None), "give optimizer=None, which keeps them as given, or no kernel "
                                  "(its default kernel's are fixed)", "kernel"),
}

#: Set inside :func:`as_recorded`.
_AS_RECORDED: contextvars.ContextVar[bool] = contextvars.ContextVar("as_recorded", default=False)


@contextlib.contextmanager
def as_recorded() -> t.Iterator[None]:
    """Read what was recorded as it was recorded: inside it, :data:`CHOICES_ON_FIT_DATA` refuses nothing.

    Two readers use it, around a rebuild that fits nothing: a kept model's builder rebuilt on load
    (:meth:`TableModel.__setstate__`), and a recorded experiment's spec loaded again to read its rows back
    (``experiments.readers``). Each estimator passed the refusals in force when it was fitted, so the list, which
    grew after some were, strands none of them. Nothing new is fitted inside it: a run, a rescore included, loads
    its spec outside it and is refused.
    """
    token = _AS_RECORDED.set(True)
    try:
        yield
    finally:
        _AS_RECORDED.reset(token)


def _no_internal_choice(estimator: str, cls: type, given: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A generic rung's arguments with no choice left inside the estimator's fit (:data:`INTERNAL_CHOICE_ARGUMENTS`),
    or a refusal: an estimator named ``*CV`` (it chooses by its own cross-validation; but :data:`FOLDS_THAT_FIT`,
    whose ``cv`` is refused unless a count of folds of 2 or more, since its folds are grouped by person),
    one choosing on its own fit data by a criterion (:data:`CHOICES_ON_FIT_DATA`, unless the argument that turns its
    choice off is given),
    ``early_stopping`` given on,
    ``n_iter_no_change`` given where it alone turns stopping on. ``early_stopping`` is added as ``False`` where the
    estimator takes it and it is not given, so the arguments recorded are the ones the model is built with."""
    import inspect

    if cls.__name__.endswith("CV") and cls.__name__ not in FOLDS_THAT_FIT:
        raise ValueError(f"{estimator} chooses a setting by its own cross-validation on the fit data, and only "
                         "task_select chooses: name the estimator it tunes, and give the rung a search")
    cv = given.get("cv")
    if cls.__name__ in FOLDS_THAT_FIT and cv is not None and (isinstance(cv, bool) or not isinstance(cv, int)
                                                             or cv < 2):
        raise ValueError(f"{estimator}: cv={cv!r}, and RISE UP gives it folds grouped by person, so that no person's "
                         "rows are split between the part fitting its classifier and the part fitting its "
                         "calibration: cv is how many folds, a whole number of 2 or more, or left out for 5")
    if cls.__name__ in CHOICES_ON_FIT_DATA and not _AS_RECORDED.get():
        chooses, off, instead, given_only = CHOICES_ON_FIT_DATA[cls.__name__]
        if (given_only is None or given_only in given) and (
                off is None or off[0] not in given or given[off[0]] is not off[1]):
            raise ValueError(f"{estimator} chooses {chooses}, and only task_select chooses: {instead}")
    takes = set(inspect.signature(cls).parameters)
    given = dict(given)
    if "early_stopping" in given and given["early_stopping"] is not False:
        raise ValueError(f"{estimator}: early_stopping={given['early_stopping']!r} stops on a part of the fit data "
                         "the estimator holds out itself, and only task_select chooses: leave it off (hgb and xgboost "
                         "stop early on task_select)")
    if ("early_stopping" not in takes and "validation_fraction" in takes
            and given.get("n_iter_no_change") is not None):
        raise ValueError(f"{estimator}: n_iter_no_change={given['n_iter_no_change']!r} stops on a part of the fit "
                         "data the estimator holds out itself, and only task_select chooses: leave it unset")
    if "early_stopping" in takes and "early_stopping" not in given:
        given["early_stopping"] = False
    return given


def validate_estimator_params(estimator: str, estimator_params: t.Mapping[str, t.Any]) -> None:
    """Scikit-learn's own parameter validation of a generic rung's ``estimator_params``.

    The gate's domains for the generic ``sklearn`` rung are the estimator's
    own ``_parameter_constraints``, applied by scikit-learn's
    ``BaseEstimator._validate_params`` -- what ``fit`` would apply hours in --
    to the constructor arguments given, at planning. Wrapped, not rebuilt:
    the constraints and their messages are
    scikit-learn's.

    Raises
    ------
    ValueError
        A name the estimator's constructor does not take, or a value outside
        its constraints, in scikit-learn's own words (naming the parameter and
        the value).
    """
    cls = _estimator_class(estimator)
    try:
        probe = cls(**_no_internal_choice(estimator, cls, estimator_params))
    except TypeError as error:
        raise ValueError(f"{estimator}: {error}") from error
    validate = getattr(probe, "_validate_params", None)
    if validate is None:  # an estimator without scikit-learn's constraints: nothing it could tell us
        return
    try:
        validate()
    except ValueError as error:  # scikit-learn's InvalidParameterError is a ValueError (no private import)
        raise ValueError(f"{estimator}: {error}") from error


def sklearn_estimator(
    *, estimator: str, estimator_params: dict[str, t.Any] | None = None, scale: bool = False,
) -> TableModel:
    """Any scikit-learn classifier, by import path, behind median imputation.

    Parameters
    ----------
    estimator : str
        ``"sklearn.<module>.<Class>"``, e.g. ``"sklearn.svm.SVC"``. Held to
        scikit-learn: an arbitrary import path would run arbitrary code from an
        experiment spec, and nothing else promises the estimator API.
    estimator_params : dict, optional
        Its constructor arguments. A ``random_state`` it accepts and is not
        given is set to the round's seed.
    scale : bool
        Standardise after imputing (for a linear or distance-based estimator).

    Raises
    ------
    ValueError
        Not a scikit-learn path, not a classifier, or neither ``predict_proba``
        nor ``decision_function``; a choice inside its own fit
        (:data:`INTERNAL_CHOICE_ARGUMENTS`: ``*CV``, ``early_stopping`` on,
        ``n_iter_no_change`` alone; :data:`CHOICES_ON_FIT_DATA`: a kernel
        given without ``optimizer=None``).
    """
    from sklearn.base import is_classifier

    cls, given, probe = _generic_probe(estimator, estimator_params)
    if not is_classifier(probe):
        raise ValueError(f"{estimator} is not a classifier")
    if hasattr(probe, "predict_proba"):
        output_kind = "probability"
    elif hasattr(probe, "decision_function"):
        output_kind = "score"
    else:
        raise ValueError(f"{estimator} has neither predict_proba nor decision_function")
    return _generic_model("sklearn", estimator, cls, given, probe, scale=scale, output_kind=output_kind)


def sklearn_regressor_estimator(
    *, estimator: str, estimator_params: dict[str, t.Any] | None = None, scale: bool = False,
) -> TableModel:
    """Any scikit-learn regressor, by import path, behind median imputation: the regression twin of the generic rung.

    As :func:`sklearn_estimator`, which builds any classifier:
    the same path rule, imputation,
    ``scale``, weights read from the estimator and ``random_state`` set to the
    round's seed when it takes one and is not given one. Its one prediction is
    the estimator's ``predict``, a number per row in the target's units
    (``output_kind`` ``"regression"``).

    Parameters
    ----------
    estimator : str
        ``"sklearn.<module>.<Class>"``, e.g. ``"sklearn.linear_model.Ridge"``.
    estimator_params : dict, optional
        Its constructor arguments.
    scale : bool
        Standardise after imputing.

    Raises
    ------
    ValueError
        Not a scikit-learn path, or not a regressor (``sklearn.base.is_regressor``);
        a choice inside its own fit, as :func:`sklearn_estimator` refuses it
        (``LassoLarsIC``, ``BayesianRidge``, ``ARDRegression``, and
        ``GaussianProcessRegressor`` unless ``optimizer=None``:
        :data:`CHOICES_ON_FIT_DATA`).
    """
    from sklearn.base import is_regressor

    cls, given, probe = _generic_probe(estimator, estimator_params)
    if not is_regressor(probe):
        raise ValueError(f"{estimator} is not a regressor")
    return _generic_model("sklearn_regressor", estimator, cls, given, probe, scale=scale,
                          output_kind="regression")


def _generic_probe(estimator: str, estimator_params: t.Mapping[str, t.Any] | None) -> tuple[type, dict, t.Any]:
    """The generic rungs' estimator class (:func:`_estimator_class`), its arguments and an unfitted instance of it."""
    cls = _estimator_class(estimator)
    given = _no_internal_choice(estimator, cls, estimator_params or {})
    return cls, given, cls(**given)


def _generic_model(key: str, estimator: str, cls: type, given: dict, probe: t.Any, *, scale: bool,
                   output_kind: str) -> TableModel:
    """A generic rung's :class:`TableModel` (``sklearn``, ``sklearn_regressor``): whether it takes weights read from
    the estimator, ``random_state`` set to the round's seed when the estimator takes one and is not given one,
    median imputation (and scaling); its parameters the path and the arguments it is built with (as given, with
    ``early_stopping`` set off where the estimator takes it: :func:`_no_internal_choice`)."""
    from sklearn.utils.validation import has_fit_parameter

    accepts_weights = bool(has_fit_parameter(probe, "sample_weight"))
    seeded = "random_state" in probe.get_params() and "random_state" not in given
    params = {"estimator": estimator, "estimator_params": given, "scale": bool(scale)}

    def make(seed: int):
        return _impute(cls(**given, **({"random_state": seed} if seeded else {})), scale=params["scale"])

    return TableModel(key=key, params=params, make=make, output_kind=output_kind, accepts_weights=accepts_weights)


# --- the clustering models -------------------------------------------------------------------------------

#: The label-free criteria a clustering model reports on a set of keys (:meth:`ClusterModel.report_selection`):
#: the silhouette (the default label-free target), the held-out mean log-likelihood
#: (a mixture's), and the Davies-Bouldin and Calinski-Harabasz indices (tracked, never targets). Each is computed
#: in the fitted pipeline's standardised space and registered in ``analysis.metrics.registry`` as model-reported.
LABEL_FREE_CRITERIA: tuple[str, ...] = ("silhouette", "log_likelihood", "davies_bouldin", "calinski_harabasz")

#: The byte between the fields :func:`dummy_cluster` hashes and between a key's fields for :func:`ward`'s record
#: of the keys it was fitted on (the ASCII unit separator, as :data:`_SEPARATOR`).
CLUSTER_SEPARATOR: str = _SEPARATOR


def _key_texts(keys: pd.DataFrame) -> list[str]:
    """Each key's identity as text: participant, span start and end (ISO 8601 to the second), unit-separated."""
    from riseup.models import schema  # the unit key's one definition

    pid, start, end = schema.UNIT_KEY
    missing = [c for c in schema.UNIT_KEY if c not in keys.columns]
    if missing:
        raise ValueError(f"the keys lack column(s) {missing}; a key is keyed by {list(schema.UNIT_KEY)}")
    bounds = [np.datetime_as_string(keys[c].to_numpy(dtype="datetime64[s]"), unit="s") for c in (start, end)]
    return [f"{p}{_SEPARATOR}{a}{_SEPARATOR}{b}"
            for p, a, b in zip(keys[pid].astype(str).tolist(), bounds[0].tolist(), bounds[1].tolist())]


class ClusterModel(TableModel):
    """A clustering model: fitted on one pooled row per scoring key, no labels.

    Fitted with ``y`` ``None`` (a target handed to it is refused) and no
    weights, on the round's fit keys; :meth:`predict` gives, per key, its
    **assignment** (column 0, a cluster index 0 .. *k* - 1 as a number) and,
    where the model has them, a **score** per cluster (columns 1 .. *k*;
    :meth:`outputs` names them ``assignment``, ``cluster_0`` ...): for k-means
    minus the squared distance to centre *j* in the standardised space, for a
    Gaussian mixture the posterior of component *j*, for the floor 1 for its
    drawn cluster and 0 for the others. Ward gives the assignment alone and
    assigns only the keys it was fitted on (:attr:`assigns_new` false).

    Attributes
    ----------
    n_clusters : int
    assigns_new : bool
        Whether :meth:`predict` assigns a key the model was not fitted on.
    has_scores : bool
        Whether it gives a score per cluster.
    """

    def __init__(self, *, key: str, params: dict[str, t.Any], make: t.Callable[[int], t.Any] | None,
                 assigns_new: bool = True, has_scores: bool = True) -> None:
        super().__init__(key=key, params=params, make=make, output_kind="assignment", accepts_weights=False)
        self.n_clusters = int(params["n_clusters"])
        self.assigns_new = bool(assigns_new)
        self.has_scores = bool(has_scores)
        self._round_key: str | None = None
        self._fitted_keys: dict[str, int] | None = None

    def outputs(self) -> list[str]:
        """The outputs its predictions write: ``assignment``, then ``cluster_<j>`` where it has scores."""
        from riseup.models import schema

        names = schema.clustering_outputs(self.n_clusters)
        return names if self.has_scores else names[:1]

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None, sample_weight: np.ndarray | None = None, *,
            X_tune: pd.DataFrame | None = None, y_tune: np.ndarray | None = None, w_tune: np.ndarray | None = None,
            n_classes: int = 0, seed: int, context: t.Any = None, people: t.Mapping[str, int] | None = None,
            keys: pd.DataFrame | None = None, round_key: str | None = None) -> "ClusterModel":
        """Fit on the keys' pooled rows ``X``: no target, no weight, no tuning fold.

        Parameters
        ----------
        X : pandas.DataFrame
            One pooled row per fit key (``data.tabular.pool``), missing as NaN.
        y, sample_weight, X_tune, y_tune, w_tune
            Refused when given: a clustering model reads no labels and takes no
            weights; its selection data are scored after the fit, never read by it.
        seed : int
            The rung's seed, the estimator's ``random_state``.
        keys : pandas.DataFrame, optional
            The fit keys' ``models.schema.UNIT_KEY`` (participant, span), one
            per row of ``X``: what Ward records it assigned.
        round_key : str, optional
            The round's identity the floor draws by (:func:`dummy_cluster`).

        Raises
        ------
        ValueError
            A target, weights or a tuning fold handed to it; fewer keys than clusters.
        """
        if y is not None or y_tune is not None:
            raise ValueError(f"model {self.key!r} reads no labels: no target reaches a clustering fit")
        if sample_weight is not None or w_tune is not None:
            raise ValueError(f"model {self.key!r} takes no sample weights; refused for a weighted fit")
        if len(X) < self.n_clusters:
            raise ValueError(f"{len(X)} key(s) cannot be split into {self.n_clusters} clusters")
        self._n_classes = 0
        self._seed = int(seed)
        self._chosen = {}
        self._round_key = None if round_key is None else str(round_key)
        if self._make is None:  # the floor: nothing to fit
            if self._round_key is None:
                raise ValueError(f"model {self.key!r} draws by the round it is fitted in: pass round_key")
            return self
        estimator = self._make(int(seed))
        if self.assigns_new:
            estimator.fit(X)
        else:
            if keys is None or len(keys) != len(X):
                raise ValueError(f"model {self.key!r} records the keys it assigns: pass keys, one per row of X")
            labels = np.asarray(estimator.fit_predict(X), dtype="int64")
            self._fitted_keys = dict(zip(_key_texts(keys), labels.tolist()))
        self._estimator = estimator
        return self

    def predict(self, X: pd.DataFrame, *, keys: pd.DataFrame | None = None) -> np.ndarray:
        """``(n_keys, len(outputs()))``: column 0 the assignment, then each cluster's score (class docstring).

        Raises
        ------
        ValueError
            The floor, or Ward, given no ``keys``; Ward given a key it was not
            fitted on (it assigns no new key).
        """
        if self._n_classes is None:
            raise RuntimeError(f"model {self.key!r} is not fitted")
        n = len(X)
        if self._make is None or not self.assigns_new:
            if keys is None or len(keys) != n:
                raise ValueError(f"model {self.key!r} assigns each key by its identity: pass keys, one per row of X")
        if self._make is None:
            assignment = self._drawn(keys)
            scores = np.zeros((n, self.n_clusters), dtype="float64")
            scores[np.arange(n), assignment] = 1.0
            return np.column_stack([assignment.astype("float64"), scores])
        if not self.assigns_new:
            texts = _key_texts(keys)
            unknown = sum(1 for k in texts if k not in self._fitted_keys)
            if unknown:
                raise ValueError(f"model {self.key!r} assigns the keys it was fitted on and no other, and "
                                 f"{unknown} of the {n} key(s) asked for are new")
            return np.asarray([self._fitted_keys[k] for k in texts], dtype="float64").reshape(n, 1)
        assignment = np.asarray(self._estimator.predict(X), dtype="float64")
        if self.key == "kmeans":
            standardised = self._estimator[:-1].transform(X)
            scores = -np.asarray(self._estimator[-1].transform(standardised), dtype="float64") ** 2
        else:
            scores = np.asarray(self._estimator.predict_proba(X), dtype="float64")
        out = np.column_stack([assignment, scores])
        if out.shape != (n, 1 + self.n_clusters):
            raise RuntimeError(f"model {self.key!r} returned shape {out.shape}, expected {(n, 1 + self.n_clusters)}")
        return out

    def predict_proba(self, X: pd.DataFrame, *, keys: pd.DataFrame | None = None) -> np.ndarray:
        raise RuntimeError(f"model {self.key!r} is a clustering model: it assigns keys to clusters (predict)")

    def _drawn(self, keys: pd.DataFrame) -> np.ndarray:
        """The floor's draw: each key's cluster, uniform among *k*, from the seed, the round and the key."""
        texts = (f"{self._seed}{_SEPARATOR}{self._round_key}{_SEPARATOR}{k}" for k in _key_texts(keys))
        bits = np.fromiter((int.from_bytes(hashlib.blake2b(t_.encode("utf-8"), digest_size=8).digest(), "big")
                            for t_ in texts), dtype=np.uint64, count=len(keys))
        return (bits % np.uint64(self.n_clusters)).astype("int64")

    def standardised(self, X: pd.DataFrame) -> np.ndarray | None:
        """``X`` as the fitted pipeline sees it before its estimator: imputed, standardised; ``None`` for the floor."""
        if self._estimator is None:
            return None
        return np.asarray(self._estimator[:-1].transform(X), dtype="float64")

    def report_selection(self, X: pd.DataFrame, *, keys: pd.DataFrame | None = None) -> dict[str, float | None]:
        """The label-free criteria (:data:`LABEL_FREE_CRITERIA`) of this fit on the keys ``X``: plain numbers.

        Computed in the fitted pipeline's standardised space: the silhouette
        (``sklearn.metrics.silhouette_score``, exact), the Davies-Bouldin and
        Calinski-Harabasz indices, and for a mixture its mean log-likelihood
        (``GaussianMixture.score``). A criterion undefined on these keys (one
        cluster among them, as many clusters as keys) is ``None``; the floor,
        which reads no column, reports none (an empty mapping).
        """
        from sklearn import metrics as skmetrics

        Z = self.standardised(X)
        if Z is None or Z.shape[1] == 0:
            return {}
        labels = self.predict(X, keys=keys)[:, 0].astype("int64")
        present = len(np.unique(labels))
        defined = 2 <= present <= len(labels) - 1
        out: dict[str, float | None] = {
            "silhouette": float(skmetrics.silhouette_score(Z, labels)) if defined else None,
            "davies_bouldin": float(skmetrics.davies_bouldin_score(Z, labels)) if defined else None,
            "calinski_harabasz": float(skmetrics.calinski_harabasz_score(Z, labels)) if defined else None,
        }
        if self.key == "gaussian_mixture":
            out["log_likelihood"] = float(self._estimator[-1].score(Z))
        return out

    def __setstate__(self, state: t.Mapping[str, t.Any]) -> None:
        """Restore :meth:`TableModel.__getstate__`'s state, the builder's closure rebuilt from the registry."""
        super().__setstate__(state)


def dummy_cluster(*, n_clusters: int) -> ClusterModel:
    """Uniform random clusters, one fixed per key, seed and round: the clustering floor.

    Reads no column. A key's cluster is the first 8 bytes of the BLAKE2b
    digest of the rung's seed, the round (the fit people's fingerprint,
    ``fit``'s ``round_key``) and the key (participant and span), modulo *k*:
    uniform among the *k* clusters, independent between keys, and different
    between rounds -- a ``single_split`` round and a ``nested_cv`` round of one
    seed draw differently, so the floor never repeats one sequence across rounds
    -- and never tied to the order of the ids. Its score per cluster is 1 for
    its drawn cluster and 0 for the others.

    Parameters
    ----------
    n_clusters : int
        Clusters drawn among (at least 2; no default).
    """
    return ClusterModel(key="dummy_cluster", params={"n_clusters": int(n_clusters)}, make=None)


def kmeans(*, n_clusters: int, n_init: int = 10, max_iter: int = 300) -> ClusterModel:
    """scikit-learn's ``KMeans`` after median imputation and standardisation.

    A cluster's score is minus the squared distance to its centre in the
    standardised space, so the nearest centre scores highest.

    Parameters
    ----------
    n_clusters : int
        No default (it decides what an assignment means).
    n_init : int
        Runs from different centroid seeds, the best kept (scikit-learn's ``"auto"`` resolves to 1 or 10 by the
        initialisation; 10 stated).
    max_iter : int
        scikit-learn's default, 300.
    """
    params = {"n_clusters": int(n_clusters), "n_init": int(n_init), "max_iter": int(max_iter)}

    def make(seed: int):
        from sklearn.cluster import KMeans

        return _impute(KMeans(n_clusters=params["n_clusters"], n_init=params["n_init"], max_iter=params["max_iter"],
                              random_state=seed), scale=True)

    return ClusterModel(key="kmeans", params=params, make=make)


def gaussian_mixture(*, n_clusters: int, covariance_type: str = "full", n_init: int = 1,
                     max_iter: int = 100) -> ClusterModel:
    """scikit-learn's ``GaussianMixture`` after median imputation and standardisation.

    A cluster's score is the posterior of its component.

    Parameters
    ----------
    n_clusters : int
        Components (scikit-learn's ``n_components``); no default.
    covariance_type : {"full", "diag"}
        scikit-learn's default, ``"full"``. scikit-learn's two others are not offered: ``"spherical"`` is close to
        k-means, which ``kmeans`` offers already, and ``"tied"`` forces one shape on every cluster.
    n_init, max_iter : int
        scikit-learn's defaults, 1 and 100.
    """
    if covariance_type not in ("full", "diag"):
        raise ValueError(f"gaussian_mixture's covariance_type is 'full' or 'diag', got {covariance_type!r}")
    params = {"n_clusters": int(n_clusters), "covariance_type": covariance_type, "n_init": int(n_init),
              "max_iter": int(max_iter)}

    def make(seed: int):
        from sklearn.mixture import GaussianMixture

        return _impute(GaussianMixture(n_components=params["n_clusters"], covariance_type=params["covariance_type"],
                                       n_init=params["n_init"], max_iter=params["max_iter"], random_state=seed),
                       scale=True)

    return ClusterModel(key="gaussian_mixture", params=params, make=make)


def ward(*, n_clusters: int) -> ClusterModel:
    """scikit-learn's ``AgglomerativeClustering(linkage="ward")`` after median imputation and standardisation.

    It assigns the keys it is fitted on and no other (no ``predict``), and
    gives no score per cluster: the descriptive mode only. Its
    memory is at least *n*² · 8 / 2 bytes for *n* keys (the condensed distances,
    ``models.experiment.ward_bytes``), refused above the memory limit at planning.
    """
    params = {"n_clusters": int(n_clusters)}

    def make(seed: int):
        from sklearn.cluster import AgglomerativeClustering

        return _impute(AgglomerativeClustering(n_clusters=params["n_clusters"], linkage="ward"), scale=True)

    return ClusterModel(key="ward", params=params, make=make, assigns_new=False, has_scores=False)

