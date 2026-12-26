# Model families

A *learner* is an algorithm RISE UP can fit, named in an experiment's spec by a short name such as
`logreg` for logistic regression or `hgb` for gradient boosting. This card describes every learner
an experiment can use, family by family: the trivial baselines, the learners that read a table of
features, any scikit-learn estimator, the networks that read the recordings themselves, and the
clustering learners. For each it names the library that implements it, the settings RISE UP passes
with their defaults, every place where a default differs from the library's own and why, and how to
search for better settings. The [experiments introduction](../experiments.md) says what an
experiment is; the [protocols card](protocols.md) says how its rounds fit and score each model.

## Why several learners

No learner is best for every question. A logistic regression on a week of step-count features draws
a straight boundary between two groups and is easy to read; gradient boosting finds interactions and
thresholds in the same features that a straight boundary misses, at the price of more settings to
choose; a network reads the recording itself and may find a pattern no feature was designed to
catch, given enough people to learn from. A study usually compares several, from the simplest up, on
the same people, and lets the model-selection set decide between them.

The table and clustering learners are algorithms of published libraries, scikit-learn and XGBoost,
so a methods section can name the library and its version, and anyone can read what the algorithm
does. The networks are RISE UP's own architectures, built from PyTorch's layers, and the two random
baselines are RISE UP's own code; this card describes each. What RISE UP adds is what repeated
recordings of people need: each person can weigh the same however many windows they recorded, every
choice made by comparing scores (a setting, when training stops, a tuned cut-off, which model) is
made on people the model was not trained on, and every seed is recorded, so a run can be repeated.

## From a learner to a model

An experiment's spec lists its models under `rungs` (the spec's word for its list of models), each
under a name of your choice. A *model* there is one learner with everything it needs to be fitted:

- the learner, in the `model` field;
- its inputs: `sources` for a learner that reads a table (a feature set, for example), `channels`
  for a network, which reads the epochs themselves;
- its settings, in `params`: one value for each hyperparameter, a value fixed before the model
  learns; any hyperparameter you leave out takes its default, given in the tables below;
- optionally a `search`, which tries several settings and keeps the one that scores best on the
  model-selection set (see [Writing a search](#writing-a-search));
- its seed, which fixes every random draw the fit makes. A model takes the experiment's `seed` unless
  it gives `seeds`, a list, which makes one model per seed.

Here are the models of one of the example experiments: a trivial baseline, two logistic regressions on
different features, and gradient boosting.

```json
{
  "baseline": {"model": "dummy_prior", "sources": []},
  "logreg_steps": {
    "model": "logreg",
    "sources": ["features:E3600_L7_S1_steps[descriptive]"]
  },
  "logreg_steps_hr": {
    "model": "logreg",
    "sources": ["features:E3600_L7_S1_steps[descriptive]", "features:E3600_L7_S1_hr_avg[descriptive]"]
  },
  "hgb_steps": {
    "model": "hgb",
    "sources": ["features:E3600_L7_S1_steps[descriptive]"]
  }
}
```

None of them gives `params`, so each runs with its learner's defaults. The [experiment spec
card](../../reference/experiment-spec.md) gives every field and the syntax of `sources`.

```mermaid
flowchart LR
    L["Learner<br/>model"] --> M["A model of<br/>the experiment"]
    S["Settings<br/>params, or a search"] --> M
    I["Inputs<br/>sources or channels"] --> M
    E["Seed<br/>seeds"] --> M
    M --> R["Fitted in each round<br/>of the protocol"]
    R --> K["The kept model"]
```

In the diagram, the four things a model's entry gives join into one model, which every round of the
protocol fits on its own training set and the experiment keeps once the rounds are done.

**Weights.** People recorded for longer give more windows, and without weights a person with a year
of recordings would outweigh a person with two weeks many times over. With
`"weighting": "per_person"` in the spec, each of a person's windows weighs one over that person's
number of windows (scaled so the weights average 1), so every person counts the same in total. A
learner that takes no weights is refused under that weighting, never fitted unweighted. Weights
reach the learner itself: each window's part in its loss, and, in a random forest, each tree's draw
of rows, which scikit-learn 1.9.0 makes in proportion to the weights. They reach nothing computed
before it: the medians that fill missing values, the standardisation of the columns, a network's
input statistics and a network regressor's target standardisation are computed over windows,
unweighted, so a person with many windows moves them more. And a setting that counts rows, such as
the forests' and gradient boosting's `min_samples_leaf`, counts windows, so a person with many
windows still fills a leaf faster than a person with few. A clustering experiment is refused unless
its `"weighting"` is `"none"`: each person (or session) is already one pooled row, counted once.

[`python -m riseup.run.learners`](../../reference/commands/learners.md) lists every learner with what
it reads and whether it takes weights or can be searched. In the dashboard, the **Models** tab lists
the learners a question can use, shows each one's settings with their allowed values, and writes the
same fields into the spec.

## The trivial baselines

A score means little on its own: an AUROC of 0.6 (the area under the ROC curve: how often the model
scores a person who has the outcome above one who has not; 0.5 is chance) may be a real signal or
what a model would reach by chance on these people. A *trivial baseline* gives the level to compare
with. It reads no input and predicts from the training labels alone (each group's share, the mean or
median value) or at random; a model that does not clearly beat it has not shown that its inputs say
anything about the label. For a clustering, random clusters are a check that the scores behave, not
a level to beat.

| Learner | For | What it predicts | Library |
|---|---|---|---|
| `dummy_prior` | groups | each group's share in the training set, the same for every window, so its AUROC is exactly 0.5 | scikit-learn's `DummyClassifier(strategy="prior")` |
| `dummy_random` | groups | a random score for each window, fixed by the seed and the window; with more than two groups, a random share for each group | RISE UP's own code |
| `dummy_mean` | a number | the training set's mean value | scikit-learn's `DummyRegressor(strategy="mean")` |
| `dummy_median` | a number | the training set's median value | scikit-learn's `DummyRegressor(strategy="median")` |
| `dummy_cluster` | clusters | a random cluster for each person or session, fixed by the seed, the round and the person or session | RISE UP's own code |

Under per-person weighting, `dummy_prior`, `dummy_mean` and `dummy_median` count each person once, so
`dummy_mean` predicts the mean of the people's mean values, not of their windows'. `dummy_random` gives
a window the same score in every round that scores it; run it with several `seeds` to see how far
chance alone moves a score. `dummy_cluster` needs `n_clusters`, the number of clusters to draw, in
its `params`, and `dummy_random` takes `draw`, whose one value, `"unit"`, is its default. No trivial
baseline takes a search: one that reads no input differs from one setting to the next only in its
random draw, so a search would keep the draw that happened to score best.

The dashboard's Models tab adds `dummy_prior` (for groups), `dummy_mean` (for a number) or the
random clusters `dummy_cluster` (for a clustering) to every experiment it composes, unless you
remove it. A spec you write yourself holds only the models it lists; when it has no trivial
baseline, the experiment's record says so. In the record, a trivial baseline's role is `reference`.
The permutation control, described on the [protocols card](protocols.md), is the other check a study
can run against chance.

## The table learners

A *table learner* reads one row of named columns per unit (a window of a person's recording): the
features of a feature set, the window checks, night summaries, demographics, the calendar,
covariates or a foundation model's embeddings, as the model's `sources` say. Each section below
gives the learner's settings in a table: its name, RISE UP's default, the values allowed, and the
library's default wherever it differs from RISE UP's, with the reason. A value outside what is
allowed is refused when the experiment is loaded, before anything is fitted.

### What every table learner shares

**Missing values** are filled before the learner sees them, except by gradient boosting and XGBoost,
which handle them themselves. Each column's missing values are replaced by that column's median over
the rows the model is fitted on (scikit-learn's `SimpleImputer` fills with the mean unless told
otherwise): wearable features are often skewed, and a median is not pulled by extreme values. A
column with no value at all in those rows is kept and filled with 0, where `SimpleImputer` would
drop it, so the columns a model is fitted on are the columns it predicts from.

**Scaling.** Logistic and ridge regression, and the clustering learners, compare columns on one
scale, so each column is standardised to mean 0 and standard deviation 1 over the rows the model is
fitted on (scikit-learn's `StandardScaler`, unweighted) after its missing values are filled. Trees
compare one column at a time and need no scaling, so the forests, gradient boosting and XGBoost get
none.

**The seed** is passed as the estimator's `random_state` wherever the estimator draws at random, so
a repeated run draws the same.

All of them run on the CPU.

### Logistic and ridge regression

`logreg` is scikit-learn's `LogisticRegression` for groups; `ridge` is scikit-learn's `Ridge` for a
number. Both are linear models with an L2 penalty that shrinks every weight towards 0, which keeps
them stable when there are many correlated features and few people. Both are also the readouts the
[foundation models card](foundation-models.md) uses on embeddings. Logistic regression keeps
scikit-learn's own choice of penalty, the L2 penalty, and of solver, `lbfgs`.

| Setting | RISE UP's default | Allowed | scikit-learn 1.9.0's default, where it differs, and why |
|---|---|---|---|
| `logreg`'s `C` | `1.0` | a number above 0 | the same. The inverse of the penalty's strength: a smaller `C` shrinks the weights more |
| `logreg`'s `max_iter` | `1000` | a whole number, 0 or more | `100`. RISE UP raises it so that the solver is not cut short at 100 iterations, where scikit-learn would warn that it had not converged; a fit that converges sooner stops sooner |
| `ridge`'s `alpha` | `1.0` | a number, 0 or more | the same. The penalty's strength: a larger `alpha` shrinks the weights more |

### Random forests

`random_forest` is scikit-learn's `RandomForestClassifier`, and `random_forest_regressor` its
`RandomForestRegressor`. A random forest grows many decision trees, each on a resampled set of rows
and choosing among a random subset of columns at each split, and averages them. Each tree splits on
scikit-learn's default criterion (Gini impurity for groups, squared error for a number).

| Setting | RISE UP's default | Allowed | scikit-learn 1.9.0's default, where it differs, and why |
|---|---|---|---|
| `n_estimators` | `100` | a whole number, 1 or more | the same. The number of trees |
| `max_depth` | `12` | a whole number, 1 or more, or `null` for no limit | `None`: each tree grows until its leaves are pure or too small to split. On millions of windows, trees grown that far take many gigabytes of memory; a depth of 12 and a leaf of at least 20 rows bound them |
| `min_samples_leaf` | `20` | a whole number, 1 or more: a count of rows | `1`, for the same reason as `max_depth`. scikit-learn also takes a fraction of the rows, which is not offered here |
| `max_features` | `"sqrt"` | a count of columns, 1 or more; a share above 0 and up to 1; `"sqrt"`; `"log2"`; or `null` for every column | for groups, the same. For a number, `1.0` (every column): RISE UP gives the regressor the classifier's settings, so the two forests differ in their target alone |
| `n_jobs` | `2` | any whole number except 0 (`-1` uses every CPU) | `None`, one worker unless run inside a joblib parallel context. Two workers leave half of a four-CPU machine free |

### Gradient boosting

`hgb` is scikit-learn's `HistGradientBoostingClassifier`, and `hgb_regressor` its
`HistGradientBoostingRegressor`. Gradient boosting adds small trees one at a time, each correcting
the errors of those before it, on columns binned into histograms so that it stays fast on many rows.
It handles missing values itself, with no imputation, which matters where a week has descriptive
features but no circadian ones. RISE UP states scikit-learn's published defaults rather than
inheriting them, except one: early stopping.

| Setting | RISE UP's default | Allowed | scikit-learn 1.9.0's default, where it differs, and why |
|---|---|---|---|
| `learning_rate` | `0.1` | a number above 0 | the same. How much each tree's correction counts |
| `max_iter` | `100` | a whole number, 1 or more | the same. The number of boosting iterations; with early stopping on, the most it may run |
| `max_leaf_nodes` | `31` | a whole number, 2 or more, or `null` for no limit | the same |
| `max_depth` | `null` | a whole number, 1 or more, or `null` for no limit | the same |
| `min_samples_leaf` | `20` | a whole number, 1 or more: a count of rows | the same |
| `l2_regularization` | `0.0` | a number, 0 or more | the same |
| `early_stopping` | `false` | `true` or `false`, set in `params` and never searched | `"auto"`, which turns early stopping on above 10,000 rows and holds out a random tenth of the training rows to watch. Random rows put one person's windows on both sides, so the held-out rows would not be new people. RISE UP leaves it off; turned on, it stops on the round's model-selection set instead |
| `n_iter_no_change` | `10` | a whole number, 1 or more | the same. With early stopping on, how many iterations may pass without the loss on the model-selection set improving before it stops |

With `early_stopping` on, the model watches its loss on the model-selection set (scikit-learn's
`scoring="loss"`, which RISE UP passes) and stops once `n_iter_no_change` iterations pass without
improvement. The number of iterations it ran is the choice: if the protocol fits the chosen model
again on the training and model-selection sets together, it runs exactly that many, with early
stopping off. The [protocols card](protocols.md) says how that number is carried under nested
cross-validation.

### XGBoost

`xgboost` is XGBoost's `XGBClassifier`, and `xgboost_regressor` its `XGBRegressor`, from XGBoost
3.4.1, another implementation of gradient boosting. It needs its own extra (`pip install
"riseup[xgboost]"`) and handles missing values itself. RISE UP builds its trees with the histogram
method (`tree_method="hist"`, which XGBoost 3.4.1 also uses when left to choose on the CPU) and keeps
XGBoost silent (`verbosity=0`).

| Setting | RISE UP's default | Allowed | XGBoost 3.4.1's default, where it differs, and why |
|---|---|---|---|
| `n_estimators` | `100` | a whole number, 1 or more | the same. The number of boosting rounds |
| `learning_rate` | `0.3` | a number from 0 to 1 | the same (XGBoost's `eta`) |
| `max_depth` | `6` | a whole number, 0 or more (0: no limit) | the same |
| `min_child_weight` | `1.0` | a number, 0 or more | the same |
| `subsample` | `1.0` | a number above 0 and up to 1 | the same |
| `colsample_bytree` | `1.0` | a number above 0 and up to 1 | the same |
| `reg_lambda` | `1.0` | a number, 0 or more | the same (XGBoost's `lambda`) |
| `early_stopping_rounds` | `null` (off) | a whole number, 1 or more, or `null`; set in `params` and never searched | the same (off) |
| `n_jobs` | `2` | a whole number | unset, which uses every thread the machine has; RISE UP uses two |

With `early_stopping_rounds` set, XGBoost scores each round on the round's model-selection set (with
its default evaluation metric for the objective), stops after that many rounds without improvement and
predicts with its best round; if the protocol fits the chosen model again on the training and
model-selection sets together, it runs that best round's number of rounds.

### Any scikit-learn estimator

`sklearn` fits any scikit-learn classifier, and `sklearn_regressor` any scikit-learn regressor, named
by its class path (the Python class that implements it): a support vector machine, extra trees, a
nearest-neighbours classifier. It is for a
method this card does not list. Each model names one class, in its `params`, and a spec that leaves
`estimator` out, or has a search draw it, is refused when it is loaded: what a class gives, probabilities
or only scores, decides which metrics can be computed, so it must be known before anything is trained.
To compare several classes, give each a model of its own in the spec.

| Setting | RISE UP's default | Allowed |
|---|---|---|
| `estimator` | required, in `params` | a class path starting `sklearn.`, such as `"sklearn.ensemble.ExtraTreesClassifier"` |
| `estimator_params` | `null` | the class's own arguments, as a mapping; left out, they take scikit-learn's defaults |
| `scale` | `false` | `true` adds the standardisation step before the estimator |

The settings and the behaviour of a wrapped class are scikit-learn's, not RISE UP's: this card states
no default for them, and scikit-learn's own documentation is the reference. RISE UP adds the same
median imputation as the other table learners, the scaling if `scale` asks for it, and the model's
seed as `random_state` when the class takes one and `estimator_params` does not set it. Every value
passes scikit-learn's own validation when the experiment is loaded, and so does each value a search
lists and both ends of each range it draws from.

What the class must be:

- a scikit-learn class: the path must name a class defined in scikit-learn and derived from its
  `BaseEstimator`, so a spec cannot make RISE UP run a function, or code from another package;
- a classifier for `sklearn` and a regressor for `sklearn_regressor`;
- for `sklearn`, a classifier with `predict_proba` (probabilities) or at least `decision_function`
  (scores, on which a metric that reads probabilities is refused: the Brier score, the mean squared
  difference between probability and outcome, and the log-loss, the mean of minus the logarithm of
  the probability given to the true group); one with neither is refused;
- able to take sample weights in its `fit` if the experiment weights per person
  (`KNeighborsClassifier`, for example, cannot, and is refused under that weighting).

**An estimator that chooses a setting inside its own fit is refused.** Some scikit-learn classes
choose something from data while they are fitted. `LogisticRegressionCV` and the other classes whose
names end in `CV` choose a setting by cross-validation, and early stopping (`early_stopping=True`,
or `n_iter_no_change` in `GradientBoostingClassifier`) chooses when to stop. Each does so on rows it
holds out from its own training rows (folds of them, or a random share), not on the model-selection
set, and the held-out rows are chosen among rows, not people, so one person's windows sit on both
sides. Others choose on the training rows themselves, by a criterion computed on them:
`LassoLarsIC` chooses its penalty by AIC or BIC; `BayesianRidge` and `ARDRegression` choose their
regularisation, and `GaussianProcessRegressor` its default kernel's two settings, by maximising
the marginal likelihood of the training data. Either way the
choice escapes the rule that every choice made by comparing scores is made on people the model was
not trained on. RISE UP recognises such a class by its name and its arguments: a class whose name
ends in `CV` is refused, with one exception, and so are early stopping turned on, `LassoLarsIC`,
`BayesianRidge`, `ARDRegression`, and `GaussianProcessRegressor` unless it is given
`"optimizer": null`, which keeps its kernel's settings at 1.0. For such a model, name the estimator it tunes
(`LogisticRegression` for `LogisticRegressionCV`, `LassoLars` for `LassoLarsIC`, `Ridge` for the two
Bayesian regressions) and give the model a search. Where a class turns
early stopping on by itself (scikit-learn's `HistGradientBoostingClassifier` does above 10,000
rows), RISE UP sets its `early_stopping` to `false`. The exception is `CalibratedClassifierCV`,
whose folds choose nothing: they fit a calibration map, part of the model, on rows held out from its
base estimator. RISE UP gives it folds grouped by person, so that every person's windows fall in one
part and the map is fitted on people its base estimator has not seen, as it will be used: the folds
of scikit-learn's `StratifiedGroupKFold`, the grouped form of the stratified folds scikit-learn would
use, passed as the list of splits its `cv` accepts. `cv` is then the number of folds, 2 or more (5
if left out); any other value is refused. A fit is refused where the folds cannot divide its people:
fewer people than folds, or a fold whose part for the base estimator or for the map holds nobody of
a class, as scikit-learn refuses its own folds when a class has fewer rows than folds.

A model with such a fit is refused when the experiment is planned, its dry run included, before any
model is trained, so the models listed before it are not trained for nothing. RISE UP divides the
people of every fit the model may make, as that fit would divide them, and refuses with the same
reason, naming the model and the fit. That includes a fit the run may never make: the model trained
again on more people after its search, or in the final round, which the run leaves out where no
setting of the model could be scored. Its people are not the search's, so such an experiment can be
refused where its run would only have left the model out there. Two kinds of model are checked only
when they are fitted, each for its own reason. One reading an
[embedding set](foundation-models.md#embedding-sets-in-a-spec) (a vector per window from a
foundation model) leaves out of its fits a window the set has no vector for, so their people are
known only then. One whose search draws its `cv` has its people known, but its number of folds is
drawn only as the search runs.

**What compares no candidates is not a choice, and is allowed.** An optimiser's test of convergence
stays on: `tol` with `n_iter_no_change` on the training loss in `SGDClassifier`, `Perceptron` or
`MLPClassifier` while early stopping is off (scikit-learn's default for each), and the `tol` of a
solver for a convex problem. It says when the optimiser has converged, compares no candidates, and
reads a loss on the training rows, which cannot say how a model does on new people. An estimate
computed by a formula rather than a comparison stays on too (`LinearDiscriminantAnalysis`'s
`shrinkage="auto"`, by Ledoit and Wolf's), and so does a fixed rule (`RANSACRegressor`'s default
residual threshold, the median absolute deviation of the target; `OrthogonalMatchingPursuit`'s
default number of coefficients, a tenth of the features or one, whichever is greater). What early
stopping adds, a share of the training rows held out to stop on, is what is refused.
`GaussianProcessClassifier` is allowed as it is: its default kernel's settings are fixed, and a spec
file cannot name another kernel, so its optimiser has nothing to choose. Given a kernel in a spec
written in Python, it is refused unless it is also given `"optimizer": None`.

A search names the class's arguments with a dotted name, `estimator_params.<argument>`, as in the
example under [Writing a search](#writing-a-search). `probability`, which switches some classes
between probabilities and scores, is set in `estimator_params` and never searched, since every
setting a search tries must give the same kind of output.

## The networks

A *network* reads the epochs of a window themselves (the fixed slices of time the canonical tables
summarise, an hour each in the demo data), not features computed from them, so it can learn a
pattern no feature describes. Each epoch of each channel the model's `channels` name gives the network
two numbers: the value (0 where it is missing) and whether it was observed. Before the network sees
them, each channel's observed values are standardised to mean 0 and standard deviation 1, with
statistics from the windows it is trained on only (`steps` and `enmo` after a logarithm). Networks
are PyTorch code written for RISE UP from PyTorch's layers; their sizes are small starting points to
compare, not architectures chosen for a dataset.

### The four encoders and the two sequence models

Four learners read one window at a time, and each has a regressor twin for a number (`mlp_regressor`,
`cnn_regressor`, `lstm_regressor`, `transformer_regressor`). Two learners read a person's windows in
order, for groups only.

| Learner | What it does | Its settings and their defaults |
|---|---|---|
| `mlp` | the whole window, flattened, through two hidden layers | `hidden_dim` 128, `dropout` 0.1 |
| `cnn` | one-dimensional convolutions along the window's epochs, averaged over time | `n_filters` 32, `kernel_size` 5, `n_layers` 3, `dropout` 0.1 |
| `lstm` | an LSTM reading the window step by step | `hidden_dim` 64, `n_layers` 1, `dropout` 0 with one layer and 0.1 with more (applied between layers, so read only with more than one), `patch_len` `null` |
| `transformer` | a Transformer encoder over the window's steps, averaged | `d_model` 32, `n_layers` 2, `n_heads` 4, `dropout` 0.1, `patch_len` `null` |
| `seq_lstm` | a CNN encodes each window, then an LSTM reads a person's windows in time order | `trunk_filters` 32, `trunk_layers` 3, `kernel_size` 5, `d_model` 32, `seq_layers` 1, `dropout` 0.1 (in the CNN, and between the LSTM's layers, so none there with one layer) |
| `seq_transformer` | a CNN encodes each window, then a Transformer reads a person's windows | `trunk_filters` 32, `trunk_layers` 3, `kernel_size` 5, `d_model` 32, `seq_layers` 2, `n_heads` 4, `dropout` 0.1 |

Every size is a whole number, 1 or more, and `dropout` a number from 0 to 1. `patch_len` groups that
many epochs into one step of the LSTM or the Transformer (`null`: an hour's epochs, one step per
hour, where a day holds whole hours of epochs; otherwise one epoch). Three pairs are
checked when the network is built rather than when the experiment is loaded: `d_model` must divide by
`n_heads`, `patch_len` must divide a day's epochs, and Nesterov's momentum needs a `momentum` above 0.

The LSTM's `dropout` (in `lstm` and `lstm_regressor`) is PyTorch's: applied to the output of every
layer but the last, so with one layer it does nothing. Left out, it is 0 with one layer and 0.1
with more, and the run records the value it used. A `dropout`
above 0 that one layer would ignore is refused when the experiment is loaded, whether it is fixed or
searched while `n_layers` stays at 1; a search that draws `n_layers` and `dropout` together is
allowed, since its trials with more than one layer read the dropout. The sequence LSTM's `dropout`
is read by its CNN at any depth, so it keeps 0.1.

A sequence model reads the windows of one person that lie in an unbroken stretch of recording, with
no gap longer than the experiment's `sequence_max_gap_days` (7 days unless the spec says otherwise),
gives each window its position by its day in the stretch, and gives one prediction for the stretch.

### How a network is trained

Each epoch of training (one pass over the training windows, in a seeded random order and in batches)
lowers the network's weighted loss, with each step's gradients clipped to a total norm of 1, a fixed
guard against an occasional exploding step in an LSTM. After each epoch the network is scored on the
round's model-selection set: by the experiment's selection metric (`"early_stopping_on":
"selection"`, the default) or by its loss there (`"loss"`). The best epoch's state is kept, and
training stops once `patience` epochs pass without improvement. **`max_epochs` is required**: it is
the most epochs a network may train, and RISE UP sets no default for it. Under nested
cross-validation a network is refused under `"inner": "cv"`, and with a `bayes` search or the
`plateau` scheduler, as the protocols card says under [Choosing by an inner
cross-validation](protocols.md#choosing-by-an-inner-cross-validation) and [The final round and the
kept model](protocols.md#the-final-round-and-the-kept-model). If the protocol fits the
chosen model again on the training and model-selection sets together, it trains for the number of
epochs chosen and replays the learning rates its round used.

A regressor learns a standardised target (the training values' mean subtracted, divided by their
standard deviation), so that its first epochs are not spent finding the scale, and its predictions are
returned in the target's own units. A network runs on the device the experiment command's `--device`
names (by default an NVIDIA GPU if there is one, then Apple's GPU, then the CPU). Networks need
PyTorch, which the models extra installs.

### The training settings

Every network takes these settings. Some are read only under one choice (an SGD momentum only with
`"optimiser": "sgd"`), and a setting given where its choice does not read it is refused.

| Setting | RISE UP's default | Allowed | PyTorch 2.13.0's default, where it differs, and why |
|---|---|---|---|
| `lr` | `0.001` | a number, 0 or more | the same. The learning rate |
| `weight_decay` | `0.01` | a number, 0 or more | AdamW's is the same; Adam's and SGD's is 0. RISE UP keeps 0.01 for all three, so choosing another optimiser changes the optimiser and nothing else. Under AdamW it is decoupled from the gradient step; under Adam and SGD it is an L2 penalty added to the gradient |
| `batch_size` | `64` (16 for the sequence models) | a whole number, 1 or more | RISE UP's own: windows, or sequences, per step |
| `patience` | `5` | a whole number, 1 or more | RISE UP's own: epochs without improvement before training stops |
| `max_epochs` | required | a whole number, 1 or more; set in `params`, never searched | RISE UP's own |
| `optimiser` | `"adamw"` | `"adamw"`, `"adam"` or `"sgd"` | RISE UP's own choice among PyTorch's `AdamW`, `Adam` and `SGD` |
| `beta1`, `beta2` | `0.9`, `0.999` | a number from 0 up to, not including, 1; read by AdamW and Adam | the same |
| `momentum` | `0.9` | a number, 0 or more; read by SGD | `0`. RISE UP uses 0.9, the usual setting |
| `nesterov` | `false` | `true` or `false`; read by SGD | the same |
| `scheduler` | `"constant"` | `"constant"`, `"warmup_cosine"`, `"step"` or `"plateau"` | RISE UP's own: how the learning rate moves during training (held, warmed up then lowered along a cosine, lowered in steps, or lowered when the score stops improving) |
| `warmup_fraction` | `0.0` | a number from 0 to 1; read by `constant` and `warmup_cosine` | RISE UP's own: the share of `max_epochs` spent raising the rate linearly to `lr` |
| `final_fraction` | `0.0` | a number from 0 to 1; read by `warmup_cosine` | RISE UP's own: the rate at the end, as a share of `lr` |
| `step_epochs`, `gamma` | `10`, `0.1` | a whole number, 1 or more; a number above 0; read by `step` | PyTorch's `StepLR` has no default step and the same `gamma`: every `step_epochs` epochs, the rate is multiplied by `gamma` |
| `plateau_factor`, `plateau_patience` | `0.5`, `2` | a number above 0 and below 1; a whole number, 0 or more; read by `plateau` | `0.1` and `10` in PyTorch's `ReduceLROnPlateau`. RISE UP halves the rate after 2 epochs without improvement, so that it acts before early stopping (patience 5) ends training, which a patience of 10 would not |
| `loss` | `"cross_entropy"` (groups), `"mse"` (a number) | `"cross_entropy"` or `"focal"` for groups; `"mse"`, `"mae"` or `"huber"` for a number | RISE UP's own: the cross-entropy or the focal loss (below); the squared error, the absolute error or Huber's loss; each weighted by the experiment's weights |
| `focal_gamma` | `2.0` | a number, 0 or more; read by `focal` | see below |
| `huber_delta` | `1.0` | a number above 0; read by `huber` | PyTorch's `huber_loss` default; here in standard deviations of the target |

`plateau` lowers the rate when the score early stopping reads stops improving, so it needs the
model-selection set. Beyond these settings the optimisers keep PyTorch's other defaults (such as
`eps`), with one departure: RISE UP applies weight decay to the network's weights but not to its
biases, its normalisation layers, the Transformer's learned position embeddings or any other
one-dimensional parameter, where PyTorch would apply it to every parameter it is given. Embeddings
are left out because the decay shrinks every row of an embedding table at every step, so the rows of
inputs seen rarely would fade for being rare, not for being unhelpful.

### The loss for groups

The cross-entropy is the usual loss for groups. The focal loss (Lin et al., 2017) multiplies each
window's (or, for a sequence model, each sequence's) cross-entropy by (1 − *p*)<sup>γ</sup>, where
*p* is the probability the network gives its true group, so windows it already gets right count for
less and hard windows for more; with γ = 0 it is the cross-entropy. Lin et al. "found γ = 2 to work
best in our experiments" (section 3), on object detection, and RISE UP's `focal_gamma` defaults
to 2. Their paper also uses a variant weighted by group, with a weight α chosen together with γ
("for γ = 2, α = 0.25 works best", section 4.1); RISE UP's focal loss has no α, since what each
window weighs is set by the experiment's weights.

## Clustering

A *clustering learner* reads no labels: it groups people, or sessions, whose wearable data are alike.
Each person's (or session's) windows are first pooled into one row: each column's mean over the
windows (`"pool": "mean"`, the default) or its mean and its standard deviation across them
(`"mean_sd"`). Every clustering learner but the random clusters fills missing values with the median and
standardises the columns, as the table learners do; each needs `n_clusters`, the number of clusters,
which has no default, since it decides what a cluster means. The trivial baseline for a clustering is
`dummy_cluster`.

`kmeans` is scikit-learn's `KMeans`, which places each person in the cluster with the nearest
centre; a cluster's score for a person is minus the squared distance to its centre, so the nearest
scores highest. It keeps scikit-learn's k-means++ start, which spreads the first centres apart by
drawing each new one far from those already chosen.

| Setting | RISE UP's default | Allowed | scikit-learn 1.9.0's default, where it differs, and why |
|---|---|---|---|
| `n_clusters` | required | a whole number, 2 or more | `8`. RISE UP asks for it, and refuses 1, which finds no group |
| `n_init` | `10` | a whole number, 1 or more | `"auto"`, which makes one run with the k-means++ start. RISE UP takes a number, so the record says how many runs were made, and keeps the best of 10 |
| `max_iter` | `300` | a whole number, 1 or more | the same |

`gaussian_mixture` is scikit-learn's `GaussianMixture`, which models the people as drawn from a mix of
Gaussian distributions, one per cluster; a cluster's score for a person is the probability that the
person belongs to it.

| Setting | RISE UP's default | Allowed | scikit-learn 1.9.0's default, where it differs, and why |
|---|---|---|---|
| `n_clusters` | required | a whole number, 2 or more | scikit-learn's `n_components`, `1` |
| `covariance_type` | `"full"` | `"full"` or `"diag"` | the same; scikit-learn's `"spherical"` is not offered, since it is close to k-means, which `kmeans` offers already, and nor is `"tied"`, which forces one shape on every cluster |
| `n_init` | `1` | a whole number, 1 or more | the same |
| `max_iter` | `100` | a whole number, 1 or more | the same; scikit-learn also takes 0, which fits no mixture |

`ward` is scikit-learn's `AgglomerativeClustering` with Ward's linkage, which merges people into
clusters step by step and cuts the tree at `n_clusters`; scikit-learn's default for its `n_clusters` is
`2`, and RISE UP asks for it. Ward's method places only the people it was fitted on and gives no score
per cluster, so it runs only in a descriptive experiment, which fits and reads everyone at once. Its
memory grows with the square of the number of people (about *n*² × 4 bytes for *n* people), and an
experiment that would need more than the memory allowed is refused when it is planned.

**The scores that read no label.** A clustering can be judged without labels. For every clustering
learner but the random clusters, RISE UP computes such scores on each set of people a round scores
(on everyone, in a descriptive experiment), in the standardised columns: the silhouette and the
Davies–Bouldin and Calinski–Harabasz indices, and for a Gaussian mixture its mean log-likelihood as
well. Two of them may choose. A model given its own `"selection": {"metric": "silhouette"}` (or
`"log_likelihood"`, for a Gaussian mixture) has its search choose its settings, such as
`n_clusters`, by that score; without it, a search ranks settings by the experiment's selection
metric. The Davies–Bouldin and Calinski–Harabasz indices are reported and never choose. A person's
silhouette (Rousseeuw, 1987) compares their average distance to the others in their cluster, *a*,
with their average distance to the people of the nearest other cluster, *b*: (*b* − *a*) / max(*a*,
*b*), from −1 to 1, high when the person sits well inside their cluster. The score is the average
over the people, and Rousseeuw gives, as one way to choose the number of clusters, the number for
which it is largest. RISE UP computes it with scikit-learn's `silhouette_score`, on Euclidean
distances. The silhouette is undefined when a round's people fall in a single cluster, or in as many
clusters as there are people; it is then left empty.

## Writing a search

A hyperparameter changes what a model learns, and no default, the library's or RISE UP's, was chosen
for any one study. A *search* tries several settings and keeps the one that scores best. **RISE UP
ships no search space for any learner**: a search tries only the values you write. (The one
exception is the dashboard's readout of a foundation model, which tries logistic or ridge regression
with six fixed values of the penalty; the [foundation models card](foundation-models.md) describes
it.)

Every choice an experiment makes from data (a search's setting, when a network stops training, a tuned
cut-off, which model is chosen) is made on the model-selection set: people the models being compared
were not trained on, and never the evaluation set. Under nested cross-validation each round has its
own (one fold, or the inner folds). A cut-off may instead be stated in the spec, or set to the
positive group's share among the training people. RISE UP runs its own search rather than
scikit-learn's `GridSearchCV` or `RandomizedSearchCV`. By default those split rows, not people, and
score rows; and RISE UP's search also serves networks, which are not scikit-learn models, records
every setting as it finishes so that a stopped experiment takes its search up again, and offers a
Bayesian search.

A search is written in a model's `search` field, or in a `.yaml`, `.yml` or `.json` file whose path
the field gives. This model searches gradient boosting's settings with 20 random draws:

```json
{
  "model": "hgb",
  "sources": ["features:E3600_L7_S1_steps[descriptive]"],
  "search": {
    "method": "random",
    "seed": 0,
    "n_trials": 20,
    "parameters": {
      "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
      "max_leaf_nodes": {"values": [7, 15, 31]},
      "min_samples_leaf": {"distribution": "int_uniform", "min": 5, "max": 50}
    }
  }
}
```

The fields of a search:

| Field | Required | Meaning |
|---|---|---|
| `method` | yes | `"grid"`, `"random"` or `"bayes"` (below) |
| `seed` | yes | which settings are tried: a whole number from 0 up to, not including, 2<sup>32</sup>. It is the search's own seed, apart from the model's |
| `n_trials` | for `random` and `bayes`; refused for `grid` | how many settings to try |
| `stop` | no | end the search early: at `target`, once a setting's score reaches that value (needs `n_trials`); or after `patience` settings in a row that do not improve the best score by more than `min_delta` (the two go together) |
| `parameters` | yes, unless `one_of` names them | the hyperparameters to try, by name |
| `one_of` | no | alternatives, each with its own parameters, for settings read only under one choice (below) |

Each parameter is given in one of three forms:

| Form | Meaning |
|---|---|
| `{"values": [...]}` | a list of values, tried in the order written, none twice |
| `{"value": x}` | one value, fixed (most useful within an alternative of `one_of`) |
| `{"distribution": ..., "min": ..., "max": ...}` | a range, both ends included: `uniform` and `log_uniform_values` draw numbers, `int_uniform` and `q_log_uniform_values` (with `"q": 1`) whole numbers; a log range needs `min` above 0. Not under `grid` |

The syntax is a subset of the sweep format of Weights & Biases, without its controller; its
`log_uniform` (whose ends are logarithms: say `log_uniform_values`), its normal distributions, `metric`
(the score a search ranks by is the experiment's selection metric), `early_terminate` and `run_cap`
(say `n_trials`) are refused, each with its reason. Every value, and both ends of every range, must lie
within what the learner's table above allows (for a generic scikit-learn estimator, what
scikit-learn's own validation accepts), and a name both fixed in `params` and searched is refused.
The switches `early_stopping` and `early_stopping_rounds` are set in `params`, never searched.

**The three methods.**

- `grid` tries every combination of the listed values, in a fixed order, with scikit-learn's
  `ParameterGrid`.
- `random` draws `n_trials` settings with scikit-learn's `ParameterSampler`, seeded by the search's
  `seed`: it draws an alternative, then a value for each parameter. When every parameter is a list of
  values, it draws combinations without repeating one, and asking for more trials than there are
  combinations is refused (use `grid` to try them all).
- `bayes` uses Optuna's TPE sampler (Optuna 5.0.0; `pip install "riseup[search]"`), which learns from
  the settings tried so far which regions score well and draws its next setting there. RISE UP passes
  only the seed and runs the trials one at a time, so a seed gives the same trials. Two of Optuna's
  defaults matter: settings are drawn at random until 10 have been scored, before the sampler starts
  modelling (`n_startup_trials`), so a `bayes` search of 10 trials or fewer is a random search; and,
  ranking by one score, it models jointly the parameters that every setting has (`multivariate`),
  while a parameter of only some alternatives of `one_of` is drawn on its own. An alternative of
  `one_of` is drawn as one more choice. A network with a `bayes` search is refused under nested
  cross-validation.

Under nested cross-validation, `grid` and `random` try the same settings in every round, since the
search's seed decides them.

**Alternatives.** A setting read only under one choice goes in an alternative of its own, so it is
never tried where it means nothing. This search of a generic estimator tries a linear and a radial
kernel for a support vector machine, and the kernel's width only with the radial one. Without
`probability` in `estimator_params`, scikit-learn's `SVC` gives scores rather than probabilities
(scikit-learn 1.9 deprecates `probability` and warns when it is set), so the experiment may report
only metrics that read scores, such as the AUROC:

```json
{
  "model": "sklearn",
  "sources": ["features:E3600_L7_S1_steps[descriptive]"],
  "params": {"estimator": "sklearn.svm.SVC", "scale": true},
  "search": {
    "method": "random",
    "seed": 0,
    "n_trials": 20,
    "parameters": {
      "estimator_params.C": {"distribution": "log_uniform_values", "min": 0.001, "max": 100}
    },
    "one_of": [
      {"estimator_params.kernel": {"value": "linear"}},
      {"estimator_params.kernel": {"value": "rbf"},
       "estimator_params.gamma": {"distribution": "log_uniform_values", "min": 0.0001, "max": 1}}
    ]
  }
}
```

**What a search records.** A setting whose model diverges, or whose score cannot be computed or is
not a finite number, is recorded with its reason and the search goes on; any other error is treated as
a fault and stops the search; when every setting fails, the model has
no result in that round and the experiment goes on with the others. When several settings share the
best score (equal to within 10⁻¹², or within 10⁻¹² of their size for a score above one, so that one
score rounded two ways is a tie), one is drawn with the model's seed, and the tie is recorded. The search's record
is written after every setting, so a stopped experiment, run again, takes the search up where it
stopped. A descriptive experiment, which chooses nothing,
refuses a search: write each setting as a model of its own.

## What to install

The learners come in three extras:

| Extra | Brings | For |
|---|---|---|
| `riseup[models]` | scikit-learn and PyTorch | every learner on this card but XGBoost, and the `grid` and `random` searches |
| `riseup[xgboost]` | XGBoost | `xgboost`, `xgboost_regressor` |
| `riseup[search]` | Optuna | the `bayes` search |

An extra is installed with the package, as in `pip install "riseup[models,xgboost,search]"`. A learner
whose package is missing is refused when an experiment uses it, with the package's name, and a
`bayes` search without Optuna is refused with the extra to install.

## On macOS

On macOS, two libraries RISE UP uses can crash the Python session when they run threaded work beside
PyTorch: scikit-digital-health, which the preprocessing uses, if it was loaded before PyTorch, and
XGBoost. RISE UP prevents the crash by limiting the work to one thread, and says so with a warning;
the work goes on, only slower.

If a notebook imported the preprocessing before PyTorch, the warning begins "riseup.preprocessing
(skdh) was imported before torch". On macOS, in a notebook that will train or apply a network, call
`riseup.models.openmp.load_torch_first()` before importing `riseup.experiments`.

If PyTorch is loaded when XGBoost is first used, the warning reads "torch is loaded, and on macOS
xgboost's OpenMP runtime crashes beside torch's; OpenMP is limited to one thread for this process."
Run an experiment with XGBoost in a session that has not loaded PyTorch: a new notebook kernel, or
the [`python -m riseup.run.experiment`](../../reference/commands/experiment.md) command, which loads
PyTorch only for an experiment with a network or one that applies a kept model. If you have set
`OMP_NUM_THREADS` yourself to anything but 1, RISE UP sets it to 1 for the session all the same,
since a larger value crashes just as the default does, and the warning names the value it
replaced: "(OMP_NUM_THREADS was '4'; it is now 1)".

## Where next

The [protocols card](protocols.md) says how each round fits, chooses and scores these models, the
[experiment spec card](../../reference/experiment-spec.md) gives every field of a model's entry, and
the [foundation models card](foundation-models.md) describes the frozen models whose embeddings a
table learner can read.

## References

The methods:

- Lin T-Y, Goyal P, Girshick R, He K, Dollár P (2017) Focal loss for dense object detection.
  arXiv:1708.02002, version 2.
  [arxiv.org/abs/1708.02002](https://arxiv.org/abs/1708.02002)
- Rousseeuw PJ (1987) Silhouettes: a graphical aid to the interpretation and validation of cluster
  analysis. *J Comput Appl Math* 20:53–65.
  [doi:10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7)

The libraries that implement them:

The learners and the `grid` and `random` searches are scikit-learn, version 1.9.0: Pedregosa F et al.
(2011) Scikit-learn: machine learning in Python. *J Mach Learn Res* 12:2825–2830.
[scikit-learn.org](https://scikit-learn.org)

`xgboost` and `xgboost_regressor` are XGBoost, version 3.4.1: Chen T, Guestrin C (2016) XGBoost: a
scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on
Knowledge Discovery and Data Mining*, 785–794.
[doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

The networks are built with PyTorch, version 2.13.0: Ansel J et al. (2024) PyTorch 2: faster machine
learning through dynamic Python bytecode transformation and graph compilation. *Proceedings of the
29th ACM International Conference on Architectural Support for Programming Languages and Operating
Systems, Volume 2*. [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)

The `bayes` search is Optuna, version 5.0.0: Akiba T, Sano S, Yanase T, Ohta T, Koyama M (2019)
Optuna: a next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD
International Conference on Knowledge Discovery & Data Mining*, 2623–2631.
[doi:10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)
