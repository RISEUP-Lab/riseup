# `python -m riseup.run.learners`

`python -m riseup.run.learners` prints the list of learners: every model RISE UP can fit, one row
each, with what it reads, what one prediction covers and how it is fitted. A *learner* is an
algorithm, named by the short name an experiment's spec gives in its `model` field: `logreg` for
logistic regression, `hgb` for gradient boosting. Run it while you write a spec, to check a name, or
whether a learner takes weights or can be searched. It reads no dataset folder and writes nothing.
The [model families card](../../user-guide/models/families.md) describes each learner, its library
and its settings.

## An example

The command takes no dataset folder, so it runs anywhere RISE UP is installed with the models extra
(`pip install "riseup[models]"`):

```bash
python -m riseup.run.learners
```

It printed 38 rows, in under 3 seconds on an Apple M4 Pro (the first run after installing takes a
few seconds longer). Below, the rows of the models this site does not document are left out, each run
of them replaced by `…`:

```text
model                     input  level     labels  weights  searches  across  objectives
…
cnn                       array  unit      yes     ?        yes       yes     -
cnn_regressor             array  unit      yes     ?        yes       yes     -
…
dummy_cluster             table  key       no      no       no        yes     -
dummy_mean                table  unit      yes     yes      no        yes     -
dummy_median              table  unit      yes     yes      no        yes     -
dummy_prior               table  unit      yes     yes      no        yes     -
dummy_random              table  unit      yes     yes      no        yes     -
…
gaussian_mixture          table  key       no      no       yes       yes     -
hgb                       table  unit      yes     yes      yes       yes     -
hgb_regressor             table  unit      yes     yes      yes       yes     -
kmeans                    table  key       no      no       yes       yes     -
logreg                    table  unit      yes     yes      yes       yes     -
lstm                      array  unit      yes     ?        yes       yes     -
lstm_regressor            array  unit      yes     ?        yes       yes     -
…
mlp                       array  unit      yes     ?        yes       yes     -
mlp_regressor             array  unit      yes     ?        yes       yes     -
…
random_forest             table  unit      yes     yes      yes       yes     -
random_forest_regressor   table  unit      yes     yes      yes       yes     -
ridge                     table  unit      yes     yes      yes       yes     -
…
seq_lstm                  array  sequence  yes     ?        yes       yes     -
seq_transformer           array  sequence  yes     ?        yes       yes     -
sklearn                   table  unit      yes     ?        yes       yes     -
sklearn_regressor         table  unit      yes     ?        yes       yes     -
transformer               array  unit      yes     ?        yes       yes     -
transformer_regressor     array  unit      yes     ?        yes       yes     -
ward                      table  key       no      no       yes       yes     -
xgboost                   table  unit      yes     yes      yes       yes     -
xgboost_regressor         table  unit      yes     yes      yes       yes     -
```

The list also holds the models for pre-training a network without labels and those for online
novelty detection, which is under development; this site does not document them. Every row shown
above is a learner an experiment can use, and the model families card has a section for each.

## What the columns say

Each column answers one question about the learner, as the command's `--help` says it.

| Column | What it says |
|---|---|
| `model` | the learner's name, as an experiment's spec writes it in the `model` field |
| `input` | what it reads: `table`, a table of named columns per unit (features, window checks, night summaries, demographics, calendar, covariates, embeddings); `array`, the epochs themselves; or `stream`, one person's days read one after another, for online novelty detection (under development) |
| `level` | what one prediction covers: a `unit` (one window of a person's recording), a `sequence` of a person's units, a scoring `key` (the person, session or occasion a clustering learner groups), or each day of a `stream` |
| `labels` | whether it is fitted on labels: `yes` for a learner that learns a label; `no` for one that does not (a clustering learner, a model pre-trained without labels) |
| `weights` | whether it takes sample weights, which an experiment's `"weighting": "per_person"` needs; `?` where the list does not say: the generic scikit-learn learners (`sklearn`, `sklearn_regressor`) ask the estimator when it is built, and the networks weight their loss |
| `searches` | whether a search may try several settings of its hyperparameters: `no` for a learner with nothing to search, and for every trivial baseline |
| `across` | whether fitting it learns from several people: `no` for a model that learns each person from their own past alone, which no learner on this site does |
| `objectives` | what a pre-training run may train it on; `-` for every learner an experiment fits |

The five trivial baselines (`dummy_prior`, `dummy_mean`, `dummy_median`, `dummy_random` and
`dummy_cluster`) read no input at all, and the `searches` column says `no` for each. The first four
have nothing to search (`dummy_random`'s one setting, `draw`, has a single value). `dummy_cluster`'s
number of clusters is a setting, but a baseline that reads no input differs from one setting to the
next only in its random draw, so a search would keep the draw that happened to score best: its
number of clusters is written in the spec's `params` instead.

## What the folder must hold

Nothing: the command reads no dataset folder and takes no `--data-root`. It reads the list from the
installed package, and needs the models extra, whose packages describe the learners' settings. The
packages a learner needs to be fitted (XGBoost from `riseup[xgboost]`, PyTorch from
`riseup[models]` for the networks) are checked when an experiment uses the learner, not here.

## What it writes

Nothing. The list goes to the terminal only.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--supervised` | off | List only the learners fitted on labels, those whose `labels` column says `yes` |

The option is narrower than what an experiment accepts. `--supervised` prints 24 rows: it leaves out
the clustering learners `kmeans`, `gaussian_mixture` and `ward`, and the random clusters
`dummy_cluster`, though a clustering experiment names them. To see every learner, run the command
without the option.

## When it stops or refuses

The command has no input to refuse. An option it does not know stops it with its usage line and exit
code 2. Without the models extra it stops with Python's own error naming the missing package; install
the extra and run it again.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | the list was printed |
| 1 | a Python error, such as a missing package |
| 2 | an option it does not know |
| 130 | stopped with Ctrl-C |
| 143 | stopped by a stop request (a `SIGTERM`) |

The codes 1, 130 and 143 are what every RISE UP command returns on an error or a stop, though a run
of under 3 seconds rarely leaves time to stop it.
