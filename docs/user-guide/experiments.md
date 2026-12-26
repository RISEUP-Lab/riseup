# Experiments and models

An *experiment* answers the question a study stated on [Study design](study-design.md) with several
models side by side. Every model is given the same windows of the same people; the experiment
chooses among them on the model-selection set and scores the choice on the evaluation set, so that
the models are compared fairly and the score that is reported comes from people who played no part
in training or choosing the model it scores. It is the step between study design and
[reading the results](results.md): in the dashboard it is the **Models** tab, from a terminal the
command [`python -m riseup.run.experiment`](../reference/commands/experiment.md), and in Python the
function [`riseup.experiments.run`](../reference/api/run.md). This page explains why an experiment
is built this way, which models and inputs RISE UP offers, and how to run one, and ends with an
example you can run.

## Why compare models in an experiment

A score on its own says little. In the example at the end of this page, logistic regression on
simple summaries of a week of hourly step counts tells the demo's cases from its controls with an
area under the ROC curve (AUROC) of 0.65, where 1 would rank every case above every control. Whether
0.65 is worth anything depends first on what a model with nothing to learn from scores: one that
gives everyone the same score has an AUROC of 0.5, whatever the data. So an experiment should hold a
*trivial baseline*, a model that reads no input at all, and every other model is read against it. It
depends next on whom the model is scored on: only people it never learnt from show how it would do
on new people, which the split arranges ([Study design](study-design.md#split) explains its sets and
folds).

A third point is less obvious: choosing among models on the people they are scored on flatters the
choice. Suppose four models are scored on the evaluation set and the best of them is reported. Each
score holds some luck, from the particular people who happened to be scored, and the best of four is
likely to be the one the luck favoured most, so it is likely to score less on new people. The same
holds for any other choice made from the data, such as the values of a model's *hyperparameters*,
the settings it is given before it learns (how many trees a random forest grows, say), when several
values are tried and the best chosen: a *search*. Cawley and Talbot (2010) measured this bias on
thirteen benchmark datasets: for kernel ridge regression, choosing two hyperparameters once on all
the data, then estimating the error by 10-fold cross-validation on the same data, gave a lower
estimate of the error, on average over repeated random partitions of each dataset, than repeating
the choice inside each fold, on all thirteen (section 5.3, Table 8). To avoid this bias, they write,
model selection must be "performed afresh every time a model is fitted to a new sample of data"
(page 2080). RISE UP therefore keeps choosing and scoring apart: the evaluation set chooses nothing;
it only scores.

Last, a model can tell groups apart for reasons that have nothing to do with the patterns in the
wearable data: [Study design](study-design.md#keeping-the-evaluation-honest) gives examples, such as
cases recruited in another season, or a device worn less often when unwell. An experiment can hold
models that read only such things: age and sex, the dates of the windows, how much of each window
was recorded and worn. From the trivial baseline, through models on these simple inputs, to models
on the wearable features, an experiment's models form a ladder, in which each step shows what its
inputs add beyond the steps below. The *spec*, the file that describes an experiment, lists its
models under `rungs`, the steps of that ladder.

## The big picture

An experiment reads the question from Study design and the inputs its models read, and writes what
it found into the dataset folder:

```mermaid
flowchart LR
    Q["The question<br/>from Study design"] --> U["The windows,<br/>their labels and inputs"]
    F["Feature sets<br/>and other inputs"] --> U
    U --> R["Rounds:<br/>train, choose, score"]
    R --> K["Each round's models<br/>and the kept models,<br/>under runs/"]
    R --> A["The experiment record,<br/>under analysis/"]
```

The experiment first builds, once, the windows the question asks for, each with its label, and the
inputs each model reads for them; every model is given these same windows. It then works in
*rounds*. A round trains the models on some people, chooses among them on others, and scores the
choice on people it neither trained on nor chose on. How many rounds there are follows the design
chosen at Study design's Split step: Hold-out is one round; Nested cross-validation is one round for
each fold of the split, then a final round for each model, trained on everyone, whose model is the
one kept; Describe, for a clustering, trains each model once on everyone and chooses nothing. Each
round's trained models are saved under `runs/` in the dataset folder, with the trained copy each
model keeps. The scores, the choice and a record of what was done are written last, as the
*experiment record*, under `analysis/`, in a folder named by the experiment's id (`ex-` followed by
16 characters). [Experiment protocols](models/protocols.md) says who trains, chooses and is scored
in each round.

## The models

A *model*, in an experiment, is one *learner* (an algorithm, named by its spec name, such as
`logreg` for logistic regression) with the values of its hyperparameters and the inputs it reads.
Two models can share a learner and differ in what they read, as the example's two logistic
regressions do. RISE UP offers five kinds.

**Trivial baselines** read no input at all and predict from the training labels alone (each group's
share, the mean or median value) or at random: for a classification, `dummy_prior` gives everyone
each group's share and `dummy_random` a random score; for a regression, `dummy_mean` and
`dummy_median` give everyone the mean or the median. A model that does not clearly beat its trivial
baseline has not shown that its inputs say anything about the label. A model that reads age or sex
alone is not a trivial baseline but a model like any other, on simple inputs. For a clustering,
`dummy_cluster` puts people in clusters at random: a check that the scores behave, not a level to
beat. The Models tab adds a trivial baseline for you; a spec you write holds one only if you add it.

**Classical machine learning** reads a table with one row per window, built from the inputs below:
logistic regression (`logreg`), random forests (`random_forest`), histogram gradient boosting
(`hgb`) and ridge regression for a number (`ridge`), from [scikit-learn](https://scikit-learn.org/);
gradient boosting from [XGBoost](https://xgboost.readthedocs.io/) (`xgboost`); and a scikit-learn
classifier or regressor of your choice, named by its import path (`sklearn`, `sklearn_regressor`),
unless it chooses its own settings inside its fit, by its own cross-validation or by stopping early
on data it holds out itself, since only the model-selection set chooses. The random forest and both
gradient boostings each have a twin for a number.

**Deep learning** networks, in [PyTorch](https://pytorch.org/), read the recording itself rather
than features: a multilayer perceptron (`mlp`), a convolutional network (`cnn`), an LSTM (`lstm`)
and a Transformer (`transformer`), each reading the values of the signals you name through a window,
and each with a twin for a number; and, for a classification, an LSTM or a Transformer over a
person's consecutive windows (`seq_lstm`, `seq_transformer`). A network's training is stopped early,
once its score (or its loss) on the model-selection set has stopped improving.

**Foundation models for time series** are networks trained by others on other data and used
unchanged: [Chronos-2 and Chronos-3](https://github.com/amazon-science/chronos-forecasting),
[TimesFM 2.5](https://github.com/google-research/timesfm),
[MOMENT](https://github.com/moment-timeseries-foundation-model/moment),
[MantisV2](https://pypi.org/project/mantis-tsfm/) and the
[Pretrained Actigraphy Transformer](https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer).
Each reads one window and gives one vector of numbers, and RISE UP trains only a small model on the
vectors: logistic regression for groups or ridge regression for a number on the Models tab, any
classical model in a spec you write. None was trained for your study; PAT learned from a US survey's
wrist and hip recordings, and MOMENT's training collection includes public recordings of people
(ECG, EEG, gait), so what each was trained on is the first thing to read. The vectors are computed
before the experiment, by [`python -m riseup.run.embed`](../reference/commands/embed.md) or in step
⑤ of the Models tab, and a model's published weights are downloaded only when you ask.

**Clustering** models put each person, or each recording session, in a cluster without being told
any label: k-means (`kmeans`), a Gaussian mixture (`gaussian_mixture`) and Ward's hierarchical
clustering (`ward`), all from scikit-learn. They read a table like the classical models, pooled into
one row per person or session, by default the mean of each input over their windows. Ward's
clustering describes only the people it was fitted on, so it runs under Describe only.

[Model families](models/families.md) gives each learner's library, its settings with their defaults
and every departure from the library's own, and how to write a search;
[Foundation models](models/foundation-models.md) compares the six foundation models.

## What a model reads

A classical or clustering model reads a table assembled from *sources*, each a set of columns joined
on the window, and named in the spec as below:

| Source, as the spec names it | What the model reads for each window | On the Models tab |
|---|---|---|
| `features:<feature set>[families]` | the features of a [feature set](features.md): the families named in brackets (`cosinor`; `nonparametric`, for IS, IV, L5, M10, RA and the onsets; `descriptive`, for the mean, standard deviation and coefficient of variation) or columns named one by one, and all three families without brackets. The two circadian families are left missing on a window that failed its quality checks | yes |
| `window_qc:<feature set>` | the same feature set's quality measures: how many of the window's hours and days were worn enough to count, how many hours of its average day hold a value, and whether it passed its quality checks. A model on these alone asks whether how much was recorded tells the groups apart | yes |
| `demographics[age=<column>,sex=<column>]` | age and sex, from the columns of the participants file you name (`birth_year=<column>` works age out from a year or a date of birth); either may be named alone. A source naming the column the study's label file was made from is refused | yes |
| `calendar` | the month the window starts in (as a point on a circle), its year, and the days since the person's first recorded day. A model on these alone asks whether the groups differ by when they were recorded | no |
| `covariates:<set>` | dated facts from outside the recording, from the dataset's [covariates table](tables/outcome-tables.md#the-covariates-table), each as it stood before the window's first day; the set, declared in the spec's `covariate_sets`, says how old a value may be | no |
| `nights:<set>` | the mean, the standard deviation or the number of usable nights, over the window's nights, of measures of the `intervals` table (one row per night) such as total sleep time; the set is declared in the spec's `night_sets` | yes, except for a clustering |
| `embeddings:<set>` | a foundation model's vector, from the embedding set declared in the spec's `embedding_sets` | yes, as a foundation model |

A network reads no table: it names `channels`, columns of the `epochs` table such as `steps` and
`hr_avg`, and reads their values through each window at the study's resolution.

Two rules hold. A feature set is read only if its windows are the study's: computed from the
dataset's current tables with the same resolution, length, step and gap, with windows kept inside
sessions, and complete; any other is refused before anything is trained, naming what it holds. And a
window that a source has no value for is kept, with missing values, which are counted for each
source and each group: a share of missing values that differs between the groups is itself something
a model can learn from, which is the reason for a model on the quality measures alone. The one
exception is a window with no embedding: a model that reads embeddings leaves that window out of
training and scoring, whatever else it reads, and the windows left out are counted.

## Three analyses

An experiment answers one of the three analyses of [Study design](study-design.md#analysis), and the
analysis decides what each model gives for each *result* (a person, a recording session or an
occasion, as the study's [level](study-design.md#level) says) and which scores can choose among the
models:

| Analysis | Each model gives, for each result | Scores that can choose |
|---|---|---|
| Classification | a probability for each group (or a score, from a scikit-learn model of your choice that gives no probabilities) | how well the probabilities rank one group above another (the AUROC, and with two groups the area under the precision-recall curve), and how close they are to what happened (the log loss, and with two groups the Brier score) |
| Regression | a number | how far the numbers fall from the labels (the mean absolute error, the mean squared error and its root), the share of their spread they explain (R²), and how well they rank the labels (the concordance) |
| Clustering | a cluster | among others, how well apart the clusters are, read without any label (the silhouette), and, with a label file, how well the clusters match its categories beyond chance (the adjusted mutual information and the adjusted Rand index) |

An experiment can report more scores than the one it chooses by, among them those that need a
*cut-off*, the threshold that turns a probability into a group. [Reading the results](results.md)
explains each score and how to read it.

## How an experiment chooses

Every choice an experiment makes from data (a search's setting, when a network stops training, a
tuned cut-off, which model is chosen) is made on the model-selection set: people the models being
compared were not trained on, and never the evaluation set. Under nested cross-validation each round
has its own (one fold, or the inner folds). A cut-off may instead be stated in the spec, or set to
the positive group's share among the training people.

A model's hyperparameters can each be given one value or be searched: several *settings*, each a
combination of their values, are tried, over a grid, at random, or by a Bayesian search with
[Optuna](https://optuna.org/), each trained on the training people and scored on the model-selection
set (under an inner cross-validation, on each inner fold in turn), and the best one is chosen. The
experiment then chooses among its models by the same score: the *overall choice*. Under Hold-out
(`single_split` in a spec), each model, with its chosen setting, is scored once on the evaluation
set, by default after learning again from the training and model-selection sets together (not when
the spec sets `refit` to false, nor when its cut-off was chosen on the model-selection set); the
chosen model's score there estimates how that model does on people like these it has not seen.

Nested cross-validation (`nested_cv`) comes in two forms, and RISE UP calls both by that name: with
an inner hold-out (`"inner": "holdout"`), each round chooses on one fold, the one after the fold it
scores; with an inner cross-validation (`"inner": "cv"`), each round chooses by a cross-validation
over the other folds. The first takes no cut-off chosen on the model-selection set; the second
trains each setting once for every fold left, so it is slower, and takes no network. Either way,
since every fold helps choose in another round, the estimate to read is the procedure's, a row of
its own (`overall_choice@rounds`) holding each round's choice scored on that round's evaluation
fold. Varma and Simon (2006) describe the second form, an inner cross-validation that tunes a model
inside an outer one that estimates its error (section "Background"); Study design gives
[their result](study-design.md#split). Under Describe (`descriptive`), for a clustering, nothing is
chosen.

Two more terms recur on the results pages. A *permutation control* is a model trained and scored
again with the labels shuffled among the people of each fold, as many times as its draws; it should
score at chance. A *kept model* is the one trained copy each model keeps: under Hold-out the model
scored on the evaluation set, under nested cross-validation the final round's, trained on everyone,
and under Describe the model fitted on everyone; a permutation control keeps none, nor does Ward's
clustering. [Experiment protocols](models/protocols.md) says who chooses on which people under each
design, how scores are pooled over the rounds and how each interval is drawn, and
[Reading the results](results.md) how to read a control and how to apply a kept model to another
study's tables.

## In the dashboard

The **Models** tab follows Study design. It opens on Your study, the study designed there in a line
per step, then asks five steps, one on screen at a time, named on its step bar as Selection, Models,
Score, Controls and Launch:

1. ① Model selection says how the best model is chosen, which follows the design chosen at Study
   design's Split step. Under Hold-out it is the model-selection set, and nothing is asked. Under
   Nested cross-validation it asks *How should each round choose its best model?*: *On the next
   fold, as its model-selection set* or *By cross-validation over the remaining folds*. Above the
   question it says how many of the study's people one fold holds, of each group where the study
   has groups, and, once the models are chosen in ②, how many candidate settings each round
   compares: each model once for each combination of hyperparameters it tries. For a study with
   labels or values it adds one line of advice, the same for every study: choosing on a single
   fold is quicker, but with few people in it the choice depends heavily on who happens to be
   there, and averaging over the remaining folds is steadier and the usual choice when groups are
   small. No answer is marked as recommended, because no published threshold says when a fold is
   too small. Under Describe nothing is chosen.
2. ② The models holds the trivial baseline the tab adds, and a card, Add a model, which asks which
   kind of model (*Trivial baseline*, *Classical machine learning*, *Deep learning* or *Foundation
   models for time series*), then the model by its plain name, what it reads, and how its
   hyperparameters are set: *Give each one value*, *Search for the best combination* or *Write them
   in YAML*. Each model added then has a card of its own that says whether it is ready. For a
   clustering, the tick *Compare with a trivial baseline: people put in clusters at random* holds
   the baseline, with its number of clusters, and Add a model asks the model directly.
3. ③ Criterion for model selection, and the cut-off asks the score every choice is made on, which
   has no default because it decides what "best" means, and, for two groups, where the cut-off
   between them comes from: none, a number you state, the share of the group a high score points to
   among the people each model learnt from, or one chosen on the model-selection set to make a score
   of your choosing as large as possible.
4. ④ Controls adds permutation controls, if you want them, each with its number of draws (20 by
   default); none can be added under Describe.
5. ⑤ Check and launch checks your choices together, then reads the dataset's files and counts the
   windows, the people and the trainings the experiment would take, as the dry run below does. The
   button Save without launching saves the experiment's two files, its question and its models,
   under `specs/` in the dataset folder, where you can open, edit and run them from a terminal; the
   button Launch saves them and runs the experiment in the background, and you can close the page
   while it runs.

A few settings the tab does not ask, such as the number of resamples each interval draws (1,000) and
that each person counts the same in training, are shown read only in ⑤, under Settings this page
does not ask (read only); to change one, save the experiment, edit its file and run it from a
terminal. Below the steps, Experiments recorded on this dataset lists the experiments the dataset
holds, each with its design, its split, the model it chose and its id, and the button Start a new
experiment from this one opens one on Study design and Models as it ran, to change and save under a
new name. Reading what an experiment found is the Results tab's. The
[dashboard guide](dashboard.md#models) walks through the tab.

## From a terminal or Python

From a terminal, an experiment is a JSON file, its spec, holding the question (its `task`, written
in the spec or named as the path of a file holding it) and the models (its `rungs`), run with
`python -m riseup.run.experiment`. The [experiment spec](../reference/experiment-spec.md) card gives
every field, and the [command card](../reference/commands/experiment.md) every option. Run it with
`--dry-run` first:

```bash
python -m riseup.run.experiment --data-root my-study --experiment my-experiment.json --dry-run
```

The dry run reads and checks the spec, builds the windows, plans every round, prices every read,
prints that plan and stops: it trains nothing and writes nothing. It refuses whatever the experiment
would refuse before training, such as a feature set whose windows are not the study's, or a fold
with nobody in one of the groups, so a mistake costs seconds rather than the hours a large
experiment can take. Without `--dry-run`, the same command prints the plan and runs it.

Each round's models are saved under `runs/` as soon as they are trained, so an experiment that
stops, or is stopped, resumes at the round it had reached when the same command is run again, and
two experiments that need the same training share it. An experiment already recorded is not run
again: the command stops with exit code 3, and `--rescore` or `--overwrite` redoes it, in the ways
the command card describes.

In Python, [`riseup.experiments.run`](../reference/api/run.md) runs an experiment from its spec,
given as a file or as a dictionary, and [`riseup.experiments.load`](../reference/api/load.md) checks
a spec without reading any data, as the dry run's first step does:

```python
from riseup import experiments

done = experiments.run("my-study", "my-experiment.json")
```

On macOS, in a notebook that will train or apply a network, call
`riseup.models.openmp.load_torch_first()` before importing `riseup.experiments`; the command does
this itself. For a long experiment the command is the better route, since it prints its plan before
training anything, which `riseup.experiments.run` does not.

## An example

The models demo is made like the study demo of [Study design](study-design.md#an-example), with 60
invented people instead of 20: 30 in the group `case` and 30 in `control`, who wore a wristband in
daily life for up to 24 weeks. As in every demo, the cases were made less active than the controls,
with a flatter daily pattern and a higher resting heart rate; the
[`demo` command](../reference/commands/demo.md) lists every planted difference. Make it, write the
label file of `group`, draw a split balanced on it, and compute the feature sets of steps and pulse
rate, with the commands Study design and [Features](features.md) use on the study demo:

```bash
python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
```

The split deals the 60 people into five folds of 12, six of each group in every fold. The
experiment's spec is the file [`group-nested.json`](examples/group-nested.json): save it in the
folder you run the commands from, beside `riseup-demo-models` rather than inside it.

```json
--8<-- "docs/user-guide/examples/group-nested.json"
```

Its `task` is the question, as Study design would write it: a classification of `group`, `case`
against `control`, with one result per person (`"level": "participant"`) and a high score pointing
to `case`, on windows of 7 days of hourly values started every day and bridging gaps of up to a day
(the windows of the two feature sets), with the split `by_group_5folds`. The design is Nested
cross-validation with an inner hold-out. The four models are the trivial baseline `dummy_prior`,
logistic regression on the descriptive features of steps, the same on steps and pulse rate, and
gradient boosting on steps, each named in the spec and given no hyperparameter values, so each takes
its learner's defaults. Every choice is made by the AUROC per person, the AUROC and the Brier score
are reported, no cut-off is set, and each interval draws 1,000 resamples. Of the other fields,
`weighting` makes each person count the same in training, and `level_aggregation` says how a
person's windows are combined into their result. `"representative": "all"` declares that the demo's
people were drawn from the population the question is about, which is what lets the Brier score be
computed; it is set here only to show such a score. A study that recruited a chosen number of cases
and controls, as the demo's 30 and 30 would be in real life, leaves the field out, and an experiment
that reports the Brier score is then refused before anything is trained
([Study design](study-design.md#sampling) explains why). The
[spec card](../reference/experiment-spec.md) gives every field. Check the plan, then run it:

```bash
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json --dry-run
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
```

The dry run takes a few seconds and prints the plan, shortened here:

```text
dataset folder   : riseup-demo-models
experiment       : group-nested.json
task             : group {'case': ('case',), 'control': ('control',)} -> binary, unit L=7 step 1
  case           : 3,850 units, 30 participants
  control        : 3,850 units, 30 participants
…
protocol         : nested_cv (inner holdout), 5 outer rounds over K = 5 parts (read from the split), each fitted on K - 2 parts, chosen on the next part, refitted on both, scoring the held-out part; then the final round, the setting with the best mean over the outer rounds, fitted on every part: the kept model (…)
…
  rung baseline          : dummy_prior (table, unit) on no input
                        no search, scored on the select part, then a refit on the fit and select parts: 11 models trained over 5 rounds + the final round (1 of them)
…
  rung hgb_steps         : hgb (table, unit) on features:E3600_L7_S1_steps[descriptive]
                        no search, scored on the select part, then a refit on the fit and select parts: 11 models trained over 5 rounds + the final round (1 of them)
…
models trained   : 44 in total (…)
…
  read features:E3600_L7_S1_steps[descriptive] : ~0.8 MiB
  read features:E3600_L7_S1_hr_avg[descriptive]: ~0.9 MiB
…
--dry-run: nothing fitted, nothing written. …
```

The first line names the dataset folder. The *units* are the windows: 3,850 seven-day windows in
each group, from its 30 people. The *parts* are the split's folds, and each *rung* is a model. In
each of the five rounds a model is trained on three folds, scored on the model-selection fold, and
trained again on all four folds before it scores the evaluation fold; with the final round, that is
11 trainings for each model, and 44 for the four. The last lines price what the experiment reads.

The run prints the same plan and a progress bar, takes about 40 seconds on an Apple M4 Pro, and ends
with what it found, shortened here:

```text
…
analysis         : ex-adc9b96f338b1b43
written to       : riseup-demo-models/analysis/ex-adc9b96f338b1b43
overall choice   : hgb_steps, auroc 0.672 on each outer round's select part (the mean over the outer rounds)
  competing      : baseline, logreg_steps, logreg_steps_hr, hgb_steps
  round 0        : logreg_steps_hr chosen, auroc 0.750
  round 1        : hgb_steps chosen, auroc 0.722
  round 2        : hgb_steps chosen, auroc 0.611
  round 3        : logreg_steps chosen, auroc 0.694
  round 4        : logreg_steps_hr chosen, auroc 0.722
  …
leaderboard (b)  : auroc, unmatched, everyone, the mean over the evaluate parts; each score [its 95 % interval]
  baseline               reference       not_chosen                      0.500 [0.500, 0.500]
  logreg_steps           learner         not_chosen                      0.650 [0.489, 0.789]
  logreg_steps_hr        learner         not_chosen                      0.644 [0.489, 0.800]
  hgb_steps              learner         chosen_on_its_evaluation_parts  0.617 [0.450, 0.767]
  overall_choice@rounds  overall_choice  chosen                          0.633 [0.467, 0.778]
```

`analysis` is the experiment's id, which is computed from the spec, the windows and the build of the
dataset's tables, so it differs on every new build of the demo: yours will not be the one shown.
Each round chose its own model on its model-selection fold, and the overall choice is gradient
boosting, whose AUROC over the five model-selection folds was the best on average (0.67). The
leaderboard gives a row for each model: its name, its role (`reference` for the trivial baseline,
`learner` for a model that reads inputs, `overall_choice` for the procedure's row), its mark, and
its AUROC on the evaluation folds, the mean over the five, with its 95 % interval over people in
brackets. The trivial baseline scores 0.50, as it
must, and each of the other models a little above it. The last row is the procedure's: each round's
own choice scored on that round's evaluation fold, 0.63 on average, the experiment's estimate of how
well choosing among these four models, then training the one chosen, does on people like these. Each
round's choice had scored between 0.61 and 0.75, 0.70 on average, on the fold it was chosen on: the
best of four scores on 12 people is likely to be high partly by luck, which is why the score to read
comes from folds that played no part in the choice. Gradient boosting's own row is marked
`chosen_on_its_evaluation_parts` for the same reason: each of its evaluation folds was a
model-selection fold in another round, so the people behind that row helped choose it.
[Reading the results](results.md) explains the leaderboards, their headings (such as
`unmatched, everyone`), their marks and the interval that comes with each score.

In Python, `riseup.experiments.load` reads the same spec and checks it, reading no data:

```python
>>> from riseup import experiments
>>> spec = experiments.load("group-nested.json")
>>> spec.protocol, spec.inner
('nested_cv', 'holdout')
>>> [rung.name for rung in spec.rungs]
['baseline', 'logreg_steps', 'logreg_steps_hr', 'hgb_steps']
```

## Where to go next

[Reading the results](results.md) explains what an experiment writes, how to read it, and how to
apply a kept model to another study. [Experiment protocols](models/protocols.md) describes each
design's rounds, the intervals and the permutation control, with a paragraph for a methods section.
[Model families](models/families.md) and [Foundation models](models/foundation-models.md) describe
the models, [The experiment spec](../reference/experiment-spec.md) every field of a spec, and
[`python -m riseup.run.experiment`](../reference/commands/experiment.md) every option of the
command.

## References

Cawley GC, Talbot NLC (2010). On over-fitting in model selection and subsequent selection bias in
performance evaluation. *Journal of Machine Learning Research* 11:2079–2107.
[jmlr.org/papers/v11/cawley10a.html](https://jmlr.org/papers/v11/cawley10a.html)

Varma S, Simon R (2006). Bias in error estimation when using cross-validation for model selection.
*BMC Bioinformatics* 7:91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91)
