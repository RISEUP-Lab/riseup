# The experiment spec

An *experiment spec* is the file that says what an experiment does: the question it answers, how
the people of the study are used, which models are compared, and how they are chosen and scored.
It is a JSON file. The dashboard's **Models** tab writes one when you save or launch an experiment
on a local folder, as `specs/experiments/<name>.json` in the dataset folder, with the question it
answers beside it as `specs/tasks/<name>.json` (on a `gs://` folder it shows both files and the
command instead). From a terminal you write the file yourself, or edit one the tab wrote, and run
it with [`python -m riseup.run.experiment`](commands/experiment.md). This card lists every field: its
type, its default, the values it takes, what it changes, and the refusal you meet when it is
wrong. [Experiments and models](../user-guide/experiments.md) says what an experiment is and why it
is built this way.

## A spec at a glance

This is the models demo's experiment under nested cross-validation, which compares a trivial
baseline with three models on the 60 invented people of the demo dataset `riseup-demo-models`:

```json
--8<-- "docs/user-guide/examples/group-nested.json"
```

A spec has three parts. `task` is the question, the answers to the six steps of the **Study
design** tab: here, telling the people of the group `case` from those of `control`, as the label
file `group` records them, from windows of seven days of hourly data, with one result per person
and the people dealt into sets by the split `by_group_5folds`. `protocol` and `inner` say how those
people are used to train, choose and score. The spec's `rungs` lists the models compared, each
under a name you choose (`baseline`, `logreg_steps`, …): a *model* here is one *learner*, the
algorithm named by `model`, with its settings and the inputs it reads. The remaining fields say
how much each person counts while a model learns, how a model's scores of a person's windows
become one result, which score chooses between the models, what is reported, and how the
intervals around each score are drawn.

The file is one of the examples this site's pages run. Saved as `group-nested.json` in the folder
you run the command from, beside the demo dataset, it is run by
`python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json`.

## How a spec is checked

A spec is checked twice, and both checks come before anything is trained.

1. **On its own.** [`riseup.experiments.load`](api/load.md) reads the spec and checks its fields:
   that each field's name is known, that every required field is there, the values (with the
   exceptions the tables below note), and the combinations that cannot work together (a metric
   that needs a cut-off, in a spec that states none, say). The command runs this check first, so
   a wrong spec is refused at once, with a message naming the field and an exit code of 2. The
   refusals quoted on this card are the loader's own words.
2. **Against the dataset folder.** Planning the experiment, which the command's `--dry-run` does
   alone, checks what the files must hold: the label file and its categories, the split's sets and
   folds, each group in every set or fold that needs it, the feature sets the models read and
   whether their windows are the question's, and the covariates, night and embedding sets. A spec
   refused there stops the command with an exit code of 1.

In Python, `load` raises `riseup.experiments.SpecRefused` with the same message:

```python
>>> import json
>>> from pathlib import Path
>>> from riseup import experiments
>>> _ = experiments.load("group-nested.json")
>>> spec = json.loads(Path("group-nested.json").read_text())
>>> spec["rungs"]["logreg_steps"]["params"] = {"C": -1}
>>> try:
...     experiments.load(spec)
... except experiments.SpecRefused as refusal:
...     print(refusal)
rung 'logreg_steps': params.C: -1 is outside the domain of C, which takes a number > 0
```

The experiment's id (`ex-` and 16 characters) is computed from the spec as it runs and from the
data it reads: the build of the dataset's canonical tables, the label file, the split, and the
feature sets and other inputs its models read. A change to what the experiment does makes another
experiment, with an id of its own, and so does a command's `--set` or `--rungs` that makes one.
`description`, a clustering's `groupings` and a field written out at its default value leave the
id as it is, and so does moving the task's file, or renaming it.

## No default, on purpose

Most fields have no default. In the loader's words, "each changes what a result means, so none has
a default": a spec that could leave out its protocol, its weighting or its seed would give results
that depend on a choice nobody made. Leave one out and the spec is refused, with every missing
field named:

```python
>>> spec = json.loads(Path("group-nested.json").read_text())
>>> del spec["seed"]
>>> try:
...     experiments.load(spec)
... except experiments.SpecRefused as refusal:
...     print(refusal)
missing required field(s) ['seed']: each changes what a result means, so none has a default
```

The tables below say "none, on purpose" for each such field. The few fields with a default have
one plain answer, such as keeping only the chosen model's weights. The record of an experiment
keeps the spec as it ran, with `refit` and `sequence_max_gap_days` written in.

## Required fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `task` | object, or a path | none, on purpose | The question: the label file, its groups, the windows, the level of a result and the split ([The task](#the-task)). Written inline, as in the examples, or as the path of a JSON file that holds it, read from the folder you run the command from when it is there, otherwise beside the experiment spec. |
| `protocol` | text | none, on purpose | How the people of the split are used: `single_split`, one round that trains on the training set, chooses on the model-selection set and scores the evaluation set once; `nested_cv`, nested cross-validation, rotating over the split's folds; `descriptive`, for a clustering only, fitted on everyone with nobody held out; or `apply`, where kept models score people and nothing is trained. A classification or a regression takes `single_split`, `nested_cv` or `apply`; a clustering takes those and `descriptive`. The names `holdout`, `cv`, `cv_tuned` and `nested` are refused, each with the protocol that replaces it. [Experiment protocols](../user-guide/models/protocols.md) describes each protocol. |
| `weighting` | text | none, on purpose | How much each window counts while a model learns. `per_person`: each window of a person with *n* windows weighs 1/*n*, so every person counts the same however long they were recorded, and all the weights are then scaled so that their mean is 1, which changes no ratio between them; the model-selection set is weighted the same way, and predictions are not weighted. `none`: every window counts once, so a person with more windows counts for more. A clustering takes `none` only. A learner that takes no weights is refused with `per_person` when the experiment is planned, rather than trained unweighted. |
| `level_aggregation` | object | none, on purpose | How a model's scores of the windows of one person (or one session, or one occasion) become one result. Exactly two keys, `units` and `blocks`. `units` is `mean_probability`, the mean of the windows' probabilities, for a classification; `majority_vote`, for a question of two groups, a vote of the windows: each window whose probability is at or above the cut-off votes for the positive group, and the result is that group when at least half its windows vote for it, with the cut-off stated as a fixed value ([Cut-offs](#cut-offs)); `mean_value`, the mean of the predicted numbers, for a regression; or `key_value`, the cluster a clustering model gives each person or session, which is never averaged. `blocks` is read by the two sequence models alone (`seq_lstm`, `seq_transformer`), which score a run of a person's windows at once: `length_weighted` gives every window its run's score, so a longer run counts for more (in the mean, or in the vote) and the result stands on the same footing as a model that scores windows one by one; `mean` counts every run once. Every other model ignores `blocks`, but it must be given. |
| `rungs` | object | none, on purpose | The models compared. Each key is a name you choose, of letters, digits, `.`, `_` and `-`; each value holds one model's fields ([Models](#models-the-specs-rungs)). At least one. |
| `metrics` | object | none, on purpose | What is scored: `{"report": [...], "threshold_policy": ...}`. `report` is a list of the metrics computed for every model, at least one and none twice ([Metrics for each kind of question](#metrics-for-each-kind-of-question)). `threshold_policy` says where the cut-off lies, or is `null` or left out for none ([Cut-offs](#cut-offs)). Any other key in `metrics` is refused, naming the two it may hold. |
| `bootstrap` | object | none, on purpose | The interval around each score: exactly `{"n": <draws>, "seed": <seed>}`. `n` is how many times the people scored are drawn again, with replacement, to make each interval (the Models tab writes 1,000; 0 gives scores with no interval), and `seed` makes the draws repeatable. Both are whole numbers written without a decimal point (`1000`, not `1000.0`), 0 or more: a fraction, text, `true` or `false`, or a negative number is refused when the spec is read. [Experiment protocols](../user-guide/models/protocols.md) describes the interval. |
| `seed` | whole number | none, on purpose | The seed of every model that lists no `seeds` of its own, so the same spec trains the same models. `true` and `false` are refused. |

## Optional fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `inner` | text | none, on purpose: required under `nested_cv`, refused under any other protocol | How each round of nested cross-validation chooses. `holdout`: round *k* scores fold *k*, chooses on the next fold and trains on the rest. `cv`: round *k* scores fold *k* and chooses by a cross-validation over its other folds, each in turn the model-selection fold. A network and a clustering model's own criterion need `holdout`; a tuned cut-off needs `cv`. |
| `selection` | object | none, on purpose: required under `single_split` and `nested_cv`, refused under `descriptive` and `apply` | The score that chooses between models and between settings, always on the model-selection set: `{"metric": <metric>, "level": <level>}`, with an optional `"goal"`. The metric must be one marked "can choose" in the tables of [metrics](#metrics-for-each-kind-of-question), and must read the scores, not decisions at a cut-off: `f1` can be reported but not chosen on. `level` `person` (or `participant`, the same) first turns each person's window scores into one result, as the results are made, and scores those: one per person, or one per session in a question per session. The Models tab writes `person`. `unit` scores every window as it is, weighted as in training. A clustering takes `person` or `participant`. Another level is refused when the spec is read. `goal`, `maximize` or `minimize`, may be written to make the direction visible, and is refused when it contradicts the metric. |
| `refit` | true or false | `true` under `single_split`, `false` there when the cut-off is tuned | Under `single_split`, whether each model's chosen setting is trained again on the training and model-selection sets together before the evaluation set is scored; with `false`, the model trained on the training set alone is scored and kept. `true` with a tuned cut-off is refused, since the cut-off was chosen for the model before the refit. Under `nested_cv` every round trains again, and `false` is refused. Refused under `descriptive` and `apply`. |
| `choose_among` | list of model names | every model but the permutation controls | Narrows the experiment's overall choice, the one model it chooses among all it compares, to the models named: names from the spec's `rungs`, none twice, never a permutation control. Every model is still trained and scored. Refused under `descriptive` and `apply`, which choose nothing. |
| `description` | text | none | A label for the experiment, kept beside its record. It is not part of the experiment's id, so editing it makes no new experiment. |
| `sequence_max_gap_days` | whole number, 0 or more | `7` | Read by the sequence models alone: the longest run of missing days that one of a person's sequences may bridge. A wider gap starts a new sequence. It is separate from the windows' own `unit.max_gap_days`, since a gap of one day would cut a long recording into many short sequences. |
| `matched_scoring` | object | `{"dates": "case_period"}` | How the split's matched sets are scored, for a question with `"matched": true` only (refused otherwise). `{"dates": <rule>}`, or `{"dates": [<first>, <second>]}` for both readings, the first the main one. `case_period` scores each member of a set over the dates of the set's case (reported as the reading `matched`); `common` scores each set over the dates every member covers (reported as `matched_common`). |
| `groupings` | list of label-file names | none | A clustering's: the label files its clusters are compared with, each a label file of categories in the dataset folder (checked when the experiment is planned). Not part of the experiment's id, so adding one to an experiment already recorded needs only `--rescore`. Refused for any other question. |
| `covariate_sets` | object | none | Sets of covariates that models read through a `covariates:<set>` source ([Covariate, night and embedding sets](#covariate-night-and-embedding-sets)). |
| `night_sets` | object | none | Summaries of each window's nights that models read through a `nights:<set>` source ([Covariate, night and embedding sets](#covariate-night-and-embedding-sets)). |
| `embedding_sets` | object | none | Vectors from a foundation model that models read through an `embeddings:<set>` source ([Covariate, night and embedding sets](#covariate-night-and-embedding-sets)). |

A field the loader does not know is refused with the list of the fields it does, as in "unknown
field(s) ['colour']; an experiment spec holds […]". That list also holds fields that no question
on this card reads, and each of them is refused here. A `search` written at the top of the spec is
refused with "search is a rung's field, since a space is a model's: move it into the rung": each
model has its own ([Searches](#searches)).

## The task

The task is the question, written inline under `task` or in a file of its own. Its first field,
also called `task`, names the kind of question, and fills in four fields the file leaves out:
`level`, `labelling_mode`, `target_rule` and `unit.anchor`. A field the file writes wins. A
regression, from the models demo:

```json
--8<-- "docs/user-guide/examples/symptom-regression.json"
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `task` | text | none, on purpose | The kind of question: `trait_supervised` for a classification or a regression, whose models learn from labels; `trait_unsupervised` for a clustering. A third kind of task, for online novelty detection, is under development, and its fields are not listed here. |
| `labelling` | text, or `null` | none, on purpose | The label file the question reads, by its name: `group` reads `labels/group.parquet`. `null` for a clustering of everyone with recordings, whose windows then come from the recordings alone; such a question takes none of `classes`, `positive_class`, `representative`, `labelling_mode`, `report_groups`, `matched`, `mixed_participants`, `defined_by` and `target_rule`. Any other kind of question refuses `null`. |
| `classes` | object | none, on purpose; not with `target_kind` `value` | The groups (the code's word is *class*): each key is a group's name, each value the list of the label file's categories it holds, as in `{"patients": ["bipolar", "depression"], "control": ["control"]}`. At least two groups; a category in two groups is refused. A category in no group is left out of the question: its windows are in no group, and not in the analysis at all. Three or more groups make a classification of several groups. |
| `positive_class` | text | none, on purpose; required with two groups, refused otherwise | The group a high score points to, one of the names in `classes`. |
| `target_kind` | text | `classes` | `classes` for a question about groups; `value` for a regression, which reads a label file of numbers made in session mode, gives one result per session or per occasion, and takes no `classes`, `positive_class`, `report_groups`, `matched`, `mixed_participants` or `defined_by`. |
| `target_rule` | text | `whole_unit_in_one_state` for groups, `value_of_unit` for numbers | How a window gets its label. `whole_unit_in_one_state`: a window takes a group only when every one of its days carries one and the same category of the label file, and that category is in a group; every other window is left out. `value_of_unit`: each window of a labelled session takes the session's number. |
| `unit` | object | none, on purpose, for its first four fields | The windows the models read: `epoch_length_s`, `length`, `step_size`, `max_gap_days` and, optionally, `anchor`. A field missing is refused with "unit lacks ['length']: each changes which units exist, so none has a default". A window never spans two recording sessions, so there is nothing to set for that. |
| `unit.epoch_length_s` | whole number, 1 or more | none, on purpose | The resolution, in seconds (3600 for hourly rows): of the `coverage` table that places the windows, of the `epochs` table a network reads, and of every feature set a model reads. |
| `unit.length` | whole number, 1 or more | none, on purpose | The window's length, in days. |
| `unit.step_size` | whole number, 1 to `length` | none, on purpose | How many days apart windows start. |
| `unit.max_gap_days` | whole number, 0 or more | none, on purpose | The longest run of missing days a window may bridge. |
| `unit.anchor` | text | `calendar` | What the windows are laid on: `calendar`, the one value, windows of whole calendar days, midnight to midnight, stepping from the first day of each stretch of recording. |
| `level` | text | `participant` | What one result describes. `participant`: one per person, which needs every person to hold one group throughout. `session`: one per recording session. `occasion`: one per occasion, the sessions that the label file groups together in its `occasion_id` column, which needs `labelling_mode` `session`. A regression takes `session` or `occasion`; a clustering, `participant` or `session`, or `occasion` where its label file has occasions. |
| `labelling_mode` | text | `span` | The kind of label file read: `span`, labels on periods of dates, or `session`, one label per recording session. A regression reads `session`. |
| `split` | text, or `null` | none, on purpose | The frozen split, by its name (`splits/<name>.parquet`): who is in the training, model-selection and evaluation sets, and the folds. `null` only for a clustering under `descriptive`, which then reads everyone with recordings, and is refused on a dataset folder that holds a frozen split. |
| `representative` | `"all"`, or an object | none | Which of the people scored were drawn from the population the question is about, the Study design tab's last step. `"all"`: everyone scored. `{"column": <column>, "values": [...]}`: the people whose value in that column of the split is one of the values listed. Left out: nobody, so every metric that depends on how common each group is is refused. A regression's R² and skill are computed on these people, or on everyone, with a note in the record, where there are none. [Study design](../user-guide/study-design.md#sampling) says why. |
| `report_groups` | object | none | More rows in the results, each scoring the people of some of the groups' categories, beside everyone: `{"<name>": [<category>, …]}`, or `{"<name>": {"states": [...], "defined_by": [...]}}` to say which records decide that subset. Each category named must be in a group. Refused for a clustering. |
| `defined_by` | list of text | none | The records that decide who is in each group, as words that a covariate's `derived_from` may share. Required when a model reads covariates, and a covariate sharing a word with it is refused ([the outcome tables](../user-guide/tables/outcome-tables.md#the-covariates-table) give the rule). |
| `matched` | true or false | `false` | Whether the split's [matched sets](../user-guide/tables/outcome-tables.md#matched-sets) are scored too, beside everyone: for two groups, `labelling_mode` `span` and level `participant` only, and never for a clustering. The models are trained once; only the scoring reads the sets. |
| `mixed_participants` | text | left out | `"refuse"` refuses the question when anyone holds two groups, at any level. Left out, such people are kept with a warning in a question per session or per occasion (the split is by person, so nobody is trained on and scored in one round), and refused in a question per person, with the ways out. |
| `question` | text | from `task` | `prediction` for `trait_supervised`, `clustering` for `trait_unsupervised`. The kind of question fixes it, so a spec seldom writes it. |

A clustering with no label file, under `descriptive`, from the models demo:

```json
--8<-- "docs/user-guide/examples/lifestyle-clusters.json"
```

## Models: the spec's `rungs`

Each entry of the spec's `rungs` is one model: a learner, its settings and the inputs it reads.
The name you give it is how the printed output and the results refer to it. Which learners a model
may name depends on the kind of question, and a learner of another kind is refused, naming those
allowed. [Model families](../user-guide/models/families.md) describes each learner, its library and
its settings, and [`python -m riseup.run.learners`](commands/learners.md) lists them.

| Question | Trivial baselines | Learners on tables of inputs | Networks, on the signals |
|---|---|---|---|
| classification | `dummy_prior`, `dummy_random` | `logreg`, `random_forest`, `hgb`, `xgboost`, `sklearn` | `mlp`, `cnn`, `lstm`, `transformer`, and the sequence models `seq_lstm`, `seq_transformer` |
| regression | `dummy_mean`, `dummy_median` | `ridge`, `random_forest_regressor`, `hgb_regressor`, `xgboost_regressor`, `sklearn_regressor` | `mlp_regressor`, `cnn_regressor`, `lstm_regressor`, `transformer_regressor` |
| clustering | `dummy_cluster`, random clusters | `kmeans`, `gaussian_mixture`, and `ward`, which runs under `descriptive` only | none |

A trivial baseline reads no input at all: it predicts from the training labels alone (each group's
share, the mean or median value), or at random.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model` | text | none, on purpose | The learner, one of the table above for the question's kind. |
| `params` | object | the learner's defaults | The learner's settings, each checked against the settings it takes and the values each allows: `{"C": -1}` on `logreg` is refused, since `C` must be above 0. A network needs `max_epochs`, and a clustering model needs `n_clusters`, here or in its search: each decides the result, so neither has a default. A setting cannot be fixed here and searched too. |
| `sources` | list of text | none | A table learner's inputs ([Inputs](#inputs-sources-and-channels)). A trivial baseline takes none, and every other table learner at least one. Refused on a network. |
| `channels` | list of text | none | A network's inputs: the columns of the `epochs` table it reads, epoch by epoch, such as `["steps", "hr_avg"]`; at least one. Refused on a table learner. |
| `seeds` | list of whole numbers | the experiment's `seed` | Several seeds make several copies of the model, named `<name>@seed<k>`, each trained on its own: distinct whole numbers, at least one. Only the first seed's copy keeps a model. `seeds` written inside `params` is refused. |
| `search` | object, or a path | none | The settings to try, and how ([Searches](#searches)). |
| `permute_targets` | text | none | `"persons"` makes the model a *permutation control*: the same learner on the same inputs, trained and scored with the labels shuffled among the people of each fold (or of each set, under `single_split`), one draw for each seed. A control competes for nothing and keeps no model. It is read on the area under the ROC curve (`auroc`, or `auroc_ovr_macro` with three or more groups) or, for a regression, on the `concordance`, or, for a clustering, on `ami`, which `metrics.report` must hold. Refused under `descriptive` and in a clustering with no label file. |
| `keep_weights` | text | `chosen` | What the model keeps beside its kept model: `chosen`, nothing more; `top_k`, the models trained for its `top_k` best settings on the model-selection set; `all`, those of every setting it tried. Only `chosen` under `descriptive`. |
| `top_k` | whole number, 1 or more | none | How many settings `keep_weights` `top_k` keeps; refused with any other `keep_weights`. |
| `early_stopping_on` | text | `selection` | A network's: what its early stopping watches on the model-selection set, the experiment's `selection` metric (`selection`) or the loss (`loss`). Refused on any other learner. |
| `pool` | text | `mean` | A clustering model's: how a person's (or session's) windows become the one row it clusters, `mean` (each input's mean over the windows) or `mean_sd` (its mean and its standard deviation). |
| `selection` | object | the experiment's `selection` | A clustering model's own way of choosing among the settings it tries, by a score that needs no label: `{"metric": "silhouette"}`, or `{"metric": "log_likelihood"}` for `gaussian_mixture`. The overall choice still uses the experiment's `selection`. Refused under `descriptive`, and under `nested_cv` with `inner` `cv`. |

Under `descriptive`, which chooses nothing, a model takes no `search`, no `selection`, no
`permute_targets` and no `keep_weights` but `chosen`: several settings are written as several
models, each reported. Under `nested_cv`, a network may use neither the `plateau` learning-rate
schedule nor a `bayes` search, and with `inner` `cv` no network is allowed. Under `apply`, each
entry holds only `{"kept": "<experiment id>/<model name>"}`, or the path of a kept model's folder,
and the spec takes no `selection`, `refit` or cut-off;
[`python -m riseup.run.apply`](commands/apply.md) applies a kept model without a spec.

A permutation control beside the model it copies, from the models demo's single-split experiment:

```json
--8<-- "docs/user-guide/examples/group-single-split.json"
```

## Inputs: `sources` and `channels`

A table learner reads one row of numbers for each window, put together from its `sources`. Each
source is one of these:

| Source | What it adds to each window's row |
|---|---|
| `features:<set>` | The features of the feature set `features/<set>/`, made by [`python -m riseup.run.windowing`](commands/windowing.md): all three families, or, in brackets, only some families or columns, such as `features:E3600_L7_S1_steps[descriptive]` or `features:E3600_L7_S1_steps[IS,IV,mean]`. The families are `cosinor`, `nonparametric` and `descriptive`, and [Features](../user-guide/features.md) describes them. The feature set's windows must be the question's `unit` (checked when the experiment is planned). |
| `window_qc:<set>` | The same feature set's columns on how complete each window's recording is and how much of it was worn: the inputs of a model of the missing data alone. |
| `demographics[age=<column>,sex=<column>]` | Columns of the participants file, named for each role: age, or `birth_year=<column>`, from which the age at the window's start is worked out, and sex. One role alone is allowed. A bare `demographics` is refused, since no column name is the same in every study, and so is a column the question's label file was made from. |
| `calendar` | The window's month (on a circle), its year, and the days since the person's first recorded day: a negative control, since a model reading only these separates the groups only when they differ in when, or for how long, they were recorded. |
| `covariates:<set>` | The covariates of a set the spec declares under `covariate_sets`. |
| `nights:<set>` | The night summaries of a set the spec declares under `night_sets`. |
| `embeddings:<set>` | The vectors of a set the spec declares under `embedding_sets`, or of one computed run named by its id, which pins that run. |

A source the loader does not know is refused with the list of the forms above. All the models'
sources are put together into one table, so two different `features` sources of one feature set
may not read the same column, in one model or in two: give them separate families, and let a model
that reads more name both. A network reads no sources: its `channels` name columns of the `epochs`
table at the question's resolution, and it reads their values in every epoch of the window.

## Searches

A *search* tries several settings of a model's hyperparameters inside each round and keeps the one
that scores best, by the experiment's `selection` metric, on the round's model-selection set. A
model's `search` is written inline or as the path of a `.yaml`, `.yml` or `.json` file, read from
the folder you run the command from when it is there, otherwise beside the spec. Its keys:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `method` | text | none, on purpose | `grid`, every combination of the values listed, in order; `random`, `n_trials` settings drawn at random; `bayes`, `n_trials` settings drawn one after another by Optuna's TPE sampler, which needs RISE UP installed with its `search` extra. |
| `seed` | whole number | none, on purpose | Which settings are drawn, so that a search can be repeated. |
| `n_trials` | whole number, 1 or more | none: required by `random` and `bayes`, refused by `grid` | How many settings are tried. |
| `parameters` | object | none | Each setting tried, by its name: `{"values": [...]}` for a list, `{"value": x}` for one value, or `{"distribution": ..., "min": ..., "max": ...}` with `uniform`, `log_uniform_values`, `int_uniform` or `q_log_uniform_values` (with `"q": 1`). `grid` takes the first two forms and refuses a range. |
| `one_of` | list of objects | none | Alternatives, each its own parameters beside the shared ones: settings that only make sense together go in one alternative. |
| `stop` | object | none | Ends a search early: `target`, a score that is enough, or `patience` trials without an improvement larger than `min_delta` (the two together). |

```json
"hgb_steps": {
  "model": "hgb",
  "sources": ["features:E3600_L7_S1_steps[descriptive]"],
  "search": {
    "method": "random",
    "seed": 0,
    "n_trials": 20,
    "parameters": {
      "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
      "max_depth": {"values": [2, 3, 4]}
    }
  }
}
```

A search's own `metric` is refused, since the score that chooses is always the experiment's
`selection.metric`, and so are the keys `early_terminate`, `run_cap` (write `n_trials`) and
`space`. A switch that turns a model's early stopping on or off is set in `params`, never
searched. A trivial baseline is never searched either: it reads no input, so its settings differ
only in the random draw they make, and a search would keep the draw that happened to score best on
the model-selection set. `dummy_cluster`'s `n_clusters` is written in `params`, as many clusters as
the models it is the baseline of.
[Model families](../user-guide/models/families.md) gives each learner's settings and how to write a
search for it.

## Cut-offs

A classification's model gives each person a score; a *cut-off* on that score places the person in
one group or the other, and the metrics that read decisions (recall, specificity, F1 and the rest
marked in the tables of metrics) need one. `metrics.threshold_policy` says where it lies, for a
question of two groups only:

| Policy | Written | The cut-off |
|---|---|---|
| none | `null`, or left out | No cut-off, so no metric that reads one may be reported. |
| `fixed` | `{"policy": "fixed", "value": 0.5}` | The value given, a finite number. |
| `train_prevalence` | `{"policy": "train_prevalence"}` | The share of the positive group among what the scoring model was trained on, counted at the question's level (people, sessions or occasions), worked out in each round. |
| `tuned` | `{"policy": "tuned", "objective": "youden"}` | Chosen in each round on the model-selection set's results, as the value that makes the objective largest: `youden` (sensitivity plus specificity, minus 1), `balanced_accuracy`, `accuracy` or `f1`. |

A cut-off metric reported with no policy is refused, and so is any policy for a question of three
or more groups, a regression or a clustering, or under `apply` and `descriptive`. A tuned cut-off
is refused under `nested_cv` with `inner` `holdout`, where each round would keep its model from
before the refit while the kept model is a refit, and under `single_split` with `refit` `true`.
Its objective `accuracy` or `f1` depends on how common each group is, so it needs `representative`
in the task. `recall`, `specificity` and `precision` are refused as objectives, since each is
largest at an extreme cut-off ("sensitivity alone is largest at the lowest score of any positive,
where everyone scoring as high is called positive"), and so are `fnr` and `fpr`, for which a larger
value is worse. [Experiment protocols](../user-guide/models/protocols.md) describes how each
cut-off is worked out in each round.

**A majority vote takes a fixed cut-off only.** With `level_aggregation` `units` `majority_vote`, the
cut-off is applied to each window's probability rather than to the person's score: each window at
or above it votes for the positive group, and the person is placed in that group when at least half
their windows do. A vote over each window's predicted group is the usual "hard vote", and 0.5 is
where a probability model's predicted group changes, as in scikit-learn's `predict`. You state the
number, `{"policy": "fixed", "value": 0.5}`, so nothing is chosen on the data; any other policy, or
none, is refused before anything is trained ("aggregation 'majority_vote' compares each unit's score
with a cut-off, and takes that cut-off only as a fixed value the experiment states"). A vote is
refused under `apply` and `descriptive` too, where no policy is given: `riseup.run.apply` applies a
kept vote model by its own rule instead, and only a clustering question takes `descriptive`.

Under a vote a person's score is the share of their windows that voted for the positive group, so
every metric reads the cut-off, the AUROC included, and so does the score each choice is made by,
except at `selection.level` `"unit"`, where each window is scored on its own probability and no
vote is taken. That share is not a probability, so the metrics that read one, `brier` and
`log_loss`, are refused under a vote before anything is trained (the message names them and says
to drop them from `metrics.report` or `selection.metric`, whichever holds them), `riseup.run.apply`
leaves them out of a kept vote model's scores, and the dashboard draws no calibration curve; the
ranking metrics, `auroc` and `auprc`, and the metrics at the cut-off stay.

## Metrics for each kind of question

`metrics.report` names the metrics computed for every model. A metric of another kind of question,
or one named twice, is refused (for a clustering, only when it is scored, after every model is
trained), and these rules hold for all of them:

- **A metric marked "depends on the mix"** moves with how common each group is among the people
  scored, so it is computed only on the people the task's `representative` names, and refused when
  it names none ([Study design](../user-guide/study-design.md#sampling) says why).
- **A cut-off metric** needs a `threshold_policy` ([Cut-offs](#cut-offs)).
- **`accuracy` is reported only beside `balanced_accuracy`**: name both.
- **A metric that reads probabilities**, the Brier score or the log loss, is refused for a model
  that gives only a score, such as a scikit-learn estimator without probabilities.
- **A permutation control** needs its metric reported: `auroc`, `auroc_ovr_macro`, `concordance` or,
  for a clustering, `ami`.

A metric marked "can choose" may be the experiment's `selection.metric`; every other metric is
only reported.

**A classification of two groups**

| Metric | Measures | Cut-off | Depends on the mix | Can choose |
|---|---|---|---|---|
| `auroc` | the area under the ROC curve: the chance that a random person of the positive group scores above a random person of the other | | | yes |
| `auprc` | the area under the precision-recall curve (average precision) | | yes | yes |
| `brier` | the mean squared difference between the probability and the answer, 0 or 1 | | yes | yes |
| `log_loss` | the mean negative log-likelihood of the right answer | | yes | yes |
| `balanced_accuracy` | the mean of sensitivity and specificity | yes | | |
| `accuracy` | the share of right decisions | yes | yes | |
| `recall` | sensitivity: the share of the positive group decided positive | yes | | |
| `specificity` | the share of the other group decided negative | yes | | |
| `precision` | the share of positive decisions that are right | yes | yes | |
| `f1` | the harmonic mean of precision and recall | yes | yes | |
| `fnr` | the false-negative rate, 1 − recall | yes | | |
| `fpr` | the false-positive rate, 1 − specificity | yes | | |

**A classification of three or more groups.** Its decisions place each person in their most
probable group, so none needs a cut-off.

| Metric | Measures | Depends on the mix | Can choose |
|---|---|---|---|
| `auroc_ovr_macro` | each group against the rest by the area under the ROC curve, averaged over the groups | | yes |
| `auroc_ovr:<group>` | one group against the rest, as for two groups | | yes |
| `log_loss` | the mean negative log-likelihood of the right group | yes | yes |
| `balanced_accuracy` | each group's recall, averaged | | |
| `recall_macro` | each group's recall, averaged | | |
| `accuracy` | the share of people whose most probable group is right | yes | |
| `f1_macro` | each group's F1, averaged | yes | |
| `precision_macro` | each group's precision, averaged | yes | |

**A regression**

| Metric | Measures | Can choose |
|---|---|---|
| `mae` | the mean absolute error, in the label's units | yes |
| `rmse` | the root mean squared error, in the label's units | yes |
| `mse` | the mean squared error, in the label's units squared | yes |
| `r2` | the coefficient of determination, which moves with how widely the numbers spread | yes |
| `concordance` | Harrell's C, over the pairs whose numbers differ: 0.5 is chance | yes |
| `skill` | 1 − the model's mean squared error over that of the experiment's `dummy_mean` model, on the same people; it moves with the spread too | |
| `mean_error` | the mean of predicted minus observed: above 0 predicts too high, 0 is calibrated | |
| `calibration_slope` | the slope of observed on predicted, by least squares: 1 is calibrated | |

`skill` needs exactly one model with the learner `dummy_mean`. `r2` and `skill` are computed on
the people `representative` names, or on everyone, with a note, when it names none.

**A clustering**

| Metric | Measures | Needs labels | Depends on the mix | Can choose |
|---|---|---|---|---|
| `silhouette` | how much closer each person is to their own cluster than to the next | | | yes |
| `log_likelihood` | a Gaussian mixture's mean log-likelihood | | | yes |
| `calinski_harabasz` | the Calinski-Harabasz index | | | |
| `davies_bouldin` | the Davies-Bouldin index: lower is tighter | | | |
| `ami` | the adjusted mutual information between the clusters and the groups: 0 is chance, 1 a perfect match | yes | yes | yes |
| `ari` | the adjusted Rand index between the clusters and the groups: 0 is chance, 1 a perfect match | yes | yes | yes |
| `cluster_auroc` | the area under the ROC curve of the score of the cluster holding the largest share of the positive group, that cluster found on the model-selection set | yes | | yes |

The four that need no labels are computed by the clustering model on the inputs it clustered. A
clustering with no label file may report only those; `cluster_auroc` needs a `positive_class`.

## Covariate, night and embedding sets

Three kinds of input are declared once, at the top of the spec, and read by a model through a
source that names the set. Every set declared must be read by some model, and a source must name
a set that is declared.

**`covariate_sets`** gives each set a name and the fields below. A *covariate* is a dated fact from
outside the recording, such as a weight, read from the covariates table the study supplies, as it
stood strictly before the first day of each window
([the outcome tables](../user-guide/tables/outcome-tables.md#the-covariates-table) describe the
table and its rules).

| Field | Type | Default | Meaning |
|---|---|---|---|
| `inputs` | object | none, on purpose | Each covariate the set reads, with how old a value may be, in whole days, or `null` for any age (what an event takes): `{"weight": 365}`. |
| `exempt` | list of covariate names | none | Covariates spared the rule that refuses one made of the records that decide the groups; only with a `reason`, and only in a set that holds nothing else. |
| `reason` | text | none | Why the exemption is made, kept with the record; refused without `exempt`. |
| `permute` | text | none | `"persons"`: each person reads another person's covariates, at their own windows' dates, so the inputs keep their kind and their gaps while their link to the label is broken. A model reading such a set shows what inputs that never change within a person can give a model with nothing real to learn from them; its seed draws who reads whose. |

A model reads one covariate set at most, and a question with a model that reads covariates needs
`defined_by`, in the task and in each of its `report_groups`. When the experiment is planned, the
dataset folder must hold the covariates table with its dictionary, and each covariate is checked
against them.

**`night_sets`** summarise the nights of the canonical
[`intervals` table](../user-guide/tables/canonical-tables.md#the-intervals-table) over each window,
a night belonging to the window in which its evening falls; a night that fails its checks is left
out. Each set has three fields, all required: "each decides what the summaries mean, so none has a
default".

| Field | Type | Meaning |
|---|---|---|
| `columns` | list of text | Which night columns: `TST`, `WASO`, `sleep_efficiency`, `sleep_latency`, `prv_rmssd_mean`, `prv_sdnn_mean`, `sleep_onset`, `wake_time` and `midpoint`. A clock time is read as hours since the noon of the night's own date, so the mean of onsets either side of midnight falls near midnight. |
| `statistics` | list of text | `mean`, `sd` (the sample standard deviation) and `n`, the number of usable nights. |
| `min_nights` | whole number, 1 or more | How many usable nights a window needs for its `mean` and `sd`; `sd` always needs two. With fewer they are missing, and `n` is still given. |

**`embedding_sets`** each name a frozen foundation model and how it reads the window. The vectors
are computed by [`python -m riseup.run.embed`](commands/embed.md) before the experiment can train
on them. The four fields are all required: "each decides what the vectors mean, so none has a
default".

| Field | Type | Meaning |
|---|---|---|
| `embedder` | text | The foundation model: `chronos2`, `chronos3_small`, `chronos3_tiny`, `timesfm_2p5`, `moment_small`, `moment_base`, `moment_large`, `mantis_v2`, `pat_small`, `pat_medium` or `pat_large`. |
| `params` | object | Exactly the model's settings: `pooling`, and `gap_fill` for MantisV2 and TimesFM 2.5. |
| `channels` | list of text | The columns of the `epochs` table it reads, in order, none twice. |
| `transforms` | object | For each channel, `raw`, `log1p` or `log_mg_plus_1`, applied before the model reads it. |

A set's name may not look like the id of a computed run, which an `embeddings:` source can also
name. Each set is checked against the question's windows when the spec is loaded, and a window
longer than the model reads is refused there. The PAT models standardise their input with
statistics fitted on the training people, so a set of one is refused under `nested_cv` with
`inner` `cv`, and with a `bayes` search under `nested_cv`.
[Foundation models](../user-guide/models/foundation-models.md) describes the models, their
settings and their weights. The models demo's spec with an embedding set:

```json
--8<-- "docs/user-guide/examples/chronos-readout.json"
```

## Where to go next

[Experiments and models](../user-guide/experiments.md) shows how an experiment is put together on
the Models tab, and [Experiment protocols](../user-guide/models/protocols.md) who trains, chooses
and is scored under each protocol. [Model families](../user-guide/models/families.md) and
[Foundation models](../user-guide/models/foundation-models.md) describe the learners and their
settings. [`python -m riseup.run.experiment`](commands/experiment.md) runs a spec, and
[Reading the results](../user-guide/results.md) says what comes out.
