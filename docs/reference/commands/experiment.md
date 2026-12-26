# `python -m riseup.run.experiment`

Run an experiment on a [dataset folder](../../user-guide/tables/dataset-folder.md): read its
[experiment spec](../experiment-spec.md), train every model the spec compares in every round its
protocol asks for, score them, make the choices the spec asks for, and save the *experiment
record* under `analysis/`. It is the command the dashboard's **Models** tab runs. The spec says
what is done; this command says where, and how the run behaves.
[Experiments and models](../../user-guide/experiments.md) says what an experiment is, and
[Reading the results](../../user-guide/results.md) what the record holds.

```bash
python -m riseup.run.experiment --data-root <folder> --experiment <spec.json> [options]
```

The folder and the spec are required. Every other option has a default.

## An example

The models demo holds 60 invented people, 30 in the group `case` and 30 in `control`, who wear a
wristband for up to 24 weeks. These commands make it, record each person's group as a label file,
deal the people into a split of five folds, and compute the features of steps and pulse rate in
windows of seven days:

```bash
python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
```

The spec card's [first example](../experiment-spec.md#a-spec-at-a-glance), saved as
`group-nested.json` beside the folder, compares a trivial baseline, two logistic regressions and
a gradient-boosted tree under nested cross-validation. A dry run plans it, checks it against the
folder and works out what it would read, without training or writing anything:

```bash
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json --dry-run
```

```text
dataset folder   : riseup-demo-models
experiment       : group-nested.json
task             : group {'case': ('case',), 'control': ('control',)} -> binary, unit L=7 step 1
  case           : 3,850 units, 30 participants
  control        : 3,850 units, 30 participants
analyses         : unmatched
protocol         : nested_cv (inner holdout), 5 outer rounds over K = 5 parts (read from the split), each fitted on K - 2 parts, chosen on the next part, refitted on both, scoring the held-out part; then the final round, the setting with the best mean over the outer rounds, fitted on every part: the kept model (…)
weighting        : per_person
  rung baseline          : dummy_prior (table, unit) on no input
                        no search, scored on the select part, then a refit on the fit and select parts: 11 models trained over 5 rounds + the final round (1 of them)
                        weights kept: ~0.0 MiB (1 set(s) of ~0.0 MiB each: the deployable model; an upper estimate)
…
  rung hgb_steps         : hgb (table, unit) on features:E3600_L7_S1_steps[descriptive]
                        no search, scored on the select part, then a refit on the fit and select parts: 11 models trained over 5 rounds + the final round (1 of them)
                        weights kept: ~0.4 MiB (1 set(s) of ~0.4 MiB each: the deployable model; an upper estimate)
model rounds     : 24, one model in one round each, the final round included (what the progress bar counts) -- 20 absent, 4 unresolved (…)
models trained   : 44 in total (…)
weights kept     : ~0.4 MiB in total (an upper estimate from each rung's settings)
  read features:E3600_L7_S1_steps[descriptive] : ~0.8 MiB
  read features:E3600_L7_S1_hr_avg[descriptive]: ~0.9 MiB
  read daily                                   : ~0.0 MiB
not held out     : 0 of split 'by_group_5folds''s 60 participants are not held out from pre-training: …

--dry-run: nothing fitted, nothing written. Each (rung, round) above would be fitted as rounds of the run tree under riseup-demo-models/runs/ (task-*/learner-*/setting-*/round-*/).
```

The printed plan uses a few words of its own: a *unit* is a window, a *part* is a fold of the split,
and a *rung* is a model, an entry of the spec's `rungs`. Line by line:

| Line | What it says |
|---|---|
| `dataset folder` | The dataset folder. |
| `experiment` | The spec file, and every `--set` given. |
| `task` | The question: the label file, each group with the categories it holds, the kind of question (`binary`, `multiclass`, `regression` or `clustering`), and the windows, `L` days long and starting `step` days apart. |
| `case`, `control` | Each group's windows and people, over the whole split. A regression prints one `units` line instead, and so does a clustering with no label file. |
| `analyses` | The readings: `unmatched`, everyone scored, and, with `matched` in the task, each reading of the matched sets. |
| `protocol` | The protocol in words. Under `nested_cv`, each round's model-selection fold is its "select part", and the fold it scores is its "held-out part". Under `single_split`, the three sets follow, with each group's people in each. |
| `weighting` | The spec's `weighting`. |
| `rung <name>` | One model to a block. Its first line gives the learner, whether it reads a table or the signals (`table` or `array`), what one of its rows is (`unit`, a window; `key`, a person or a session, for a clustering) and its inputs; a permutation control says so in brackets. The second line says how the model chooses and how many models it trains, and the third what it keeps, as an upper estimate. In a dry run a clustering model also prints what it pools, and each covariate, night or embedding set prints a line of its own. |
| `model rounds` | How many pairs of a model and a round the run trains, which the progress bar counts, and their state: `absent`, not yet trained; `complete`, trained already, and reused; `resumable`, left unfinished by a run that stopped or failed; `running`, being trained by another process; `unresolved`, a round that depends on a choice made as the run goes. Here the 4 unresolved rounds are the final rounds, whose setting the outer rounds choose. |
| `models trained` | The models trained in all, each trial of a search and each inner round counted. |
| `weights kept` | The size of everything kept, an upper estimate, which `--weights-budget-gib` is checked against. |
| `read …` | What the run will read, priced before it reads anything, for `--byte-budget-gib`. `daily` is read to record the device a kept model was trained on. |
| `not held out` | People of the split in no fold, kept for pre-training a model: they are never scored. Printed by the dry run only. |

The dry run takes about three seconds on an Apple M4 Pro. Without `--dry-run`, the command prints
the same plan, shows a progress bar over the model rounds and another while the intervals are
drawn, and ends with the record:

```bash
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
```

```text
jobs             : 24 fitted
scored rows      : 240
analysis         : ex-542df7290d969b6a
written to       : riseup-demo-models/analysis/ex-542df7290d969b6a
overall choice   : hgb_steps, auroc 0.672 on each outer round's select part (the mean over the outer rounds)
  competing      : baseline, logreg_steps, logreg_steps_hr, hgb_steps
  round 0        : logreg_steps_hr chosen, auroc 0.750
  round 1        : hgb_steps chosen, auroc 0.722
  round 2        : hgb_steps chosen, auroc 0.611
  round 3        : logreg_steps chosen, auroc 0.694
  round 4        : logreg_steps_hr chosen, auroc 0.722
  no permutation control was run for this task (a rung with permute_targets), and none is added
  the overall choice's performance is estimated by the procedure's row: (b)'s row overall_choice@rounds scores each outer round's evaluate part with the rung chosen in that round; hgb_steps's own pooled row was chosen on parts that are also its evaluation parts (…)
leaderboard (b)  : auroc, unmatched, everyone, the mean over the evaluate parts; each score [its 95 % interval]
  baseline               reference       not_chosen                      0.500 [0.500, 0.500]
  logreg_steps           learner         not_chosen                      0.650 [0.489, 0.789]
  logreg_steps_hr        learner         not_chosen                      0.644 [0.489, 0.800]
  hgb_steps              learner         chosen_on_its_evaluation_parts  0.617 [0.450, 0.767]
  overall_choice@rounds  overall_choice  chosen                          0.633 [0.467, 0.778]
```

`jobs` counts the model rounds trained (`fitted`) and those reused (`skipped`). `scored rows` is
how many scores the record holds. `analysis` is the experiment's id, and `written to` its record.
The overall choice is the model with the best `selection` metric on the model-selection folds,
here the area under the ROC curve, and each round's own choice follows. The last block is the
experiment's main leaderboard: each model's score on the evaluation folds, with its 95 % interval
over people in brackets where the score has one, its role (`reference` for a trivial baseline,
`learner` for a model, `control` for a permutation control) and whether it was chosen. Its last row, `overall_choice@rounds`, scores each round's evaluation fold with the
model chosen in that round: the estimate of what the choice delivers.
[Reading the results](../../user-guide/results.md) reads the leaderboard and the rest of the
record. The run takes about 45 seconds on an Apple M4 Pro.

The ids in these printouts are this run's: an experiment's id holds the data it read, the build
of the dataset's tables among them, so every new build of the demo gives other ids.

## Running it again

A copy of the folder is a safe place to try the options:

```python
>>> import shutil
>>> from pathlib import Path
>>> _ = shutil.copytree("riseup-demo-models", "my-experiment", dirs_exist_ok=True)
>>> rounds = Path("my-experiment/runs").glob("task-group-*/learner-hgb-*/setting-*/round-*")
>>> sorted(path.name.rsplit("-", 1)[0] for path in rounds)
['round-final', 'round-o0-refit', 'round-o0-select', 'round-o1-refit', 'round-o1-select', 'round-o2-refit', 'round-o2-select', 'round-o3-refit', 'round-o3-select', 'round-o4-refit', 'round-o4-select']
```

These are the gradient-boosted tree's rounds. In each of the five outer rounds, one model is
trained on three folds and scored on the model-selection fold (`select`), and one is trained again
on all four and scored on the held-out fold (`refit`); the final round, trained on every fold, is
the kept model. Running the same command on the copy finds every round complete and the
experiment recorded, refuses, and exits with 3:

```bash
python -m riseup.run.experiment --data-root my-experiment --experiment group-nested.json
```

```text
dataset folder   : my-experiment
…
model rounds     : 24, one model in one round each, the final round included (what the progress bar counts) -- 20 complete, 4 unresolved (…)
…
experiment ex-542df7290d969b6a is already recorded under my-experiment/analysis/. Refusing rather than silently redoing it; --rescore rewrites its record from the fit runs, --overwrite refits them too.

jobs             : 24 skipped
scored rows      : 240
```

The refusal and the two lines after it are printed on separate streams, so they may come in
either order: in a terminal, `jobs` and `scored rows` usually come first.

`--rescore` trains nothing: it scores the complete rounds again, drawing the intervals again,
rewrites the record, and prints the same choice and leaderboard. A change that leaves the experiment's
id as it is, such as a grouping added to a clustering, needs only this. `--overwrite` trains every
round again and rewrites the record.

```bash
python -m riseup.run.experiment --data-root my-experiment --experiment group-nested.json --rescore
```

A variant is another experiment. `--set` changes one field of the spec for this run, and `--rungs`
runs only some of its models; either gives the experiment an id of its own, and its record sits
beside the first. For a study of your own, in the folder `my-study`, with a split of five folds:

```bash
python -m riseup.run.experiment --data-root my-study --experiment my-spec.json --set inner=cv --dry-run
python -m riseup.run.experiment --data-root my-study --experiment my-spec.json --set 'rungs.logreg_steps.params={"C": 0.5}' --rungs baseline,logreg_steps --dry-run
```

The plan names the change on its `experiment` line, and the first of these prints the protocol
that `inner` `cv` makes:

```text
experiment       : my-spec.json  (--set inner=cv)
…
protocol         : nested_cv (inner cv), 5 outer rounds over K = 5 parts (read from the split), each chosen by an inner cross-validation over its K - 1 parts, refitted on them, scoring the held-out part; then the final round, by the inner scheme over every part, fitted on every part: the kept model (…)
```

## What the folder must hold

What the spec reads, and nothing else:

- `dataset_description.json`, declaring `Acronym` (every experiment records which dataset it read)
  and `TabularFileFormat`;
- the label file the task names, `labels/<name>.parquet`, with its entry in `labels/_CATALOGUE.json`,
  made by [`python -m riseup.run.labels`](labels.md);
- the frozen split the task names, `splits/<name>.parquet` with its freeze record
  `splits/<name>.frozen.json`, made by [`python -m riseup.run.split`](split.md);
- the `coverage` table at the task's epoch length, which places the windows;
- each feature set a model reads, complete, under `features/`, made by
  [`python -m riseup.run.windowing`](windowing.md), and the `epochs` table, for a network;
- the participants file, for a `demographics` source; the covariates table and its dictionary,
  for a covariate set; the `intervals` table, for a night set; and the computed embeddings, for an
  embedding set, made by [`python -m riseup.run.embed`](embed.md).

An embedding set not computed yet is the one missing input the dry run does not refuse: computing
it is a step of the plan, so the dry run exits 0 and prints the set under `not computed yet`, with
the `riseup.run.embed` command that computes it. The real run refuses it before training anything,
with the same command.

```text
my-experiment/
├── dataset_description.json        declares Acronym and TabularFileFormat
├── labels/
│   ├── _CATALOGUE.json
│   └── group.parquet               the task's label file
├── splits/
│   ├── by_group_5folds.parquet     the task's split
│   └── by_group_5folds.frozen.json
├── wearables/
│   ├── coverage/coverage_3600s.parquet
│   └── daily.parquet               read for a kept model's device
├── features/
│   ├── E3600_L7_S1_steps/          read by the models
│   └── E3600_L7_S1_hr_avg/
├── runs/                           written by this command
└── analysis/                       written by this command
```

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `runs/task-<label file>-<id>/` | The *run tree*: one folder for each question, holding `learner-<learner>-<id>/` for each model, `setting-<id>/` for each setting it tried, and `round-<role>-<id>/` for each round, with the round's predictions for every window it scored and, where it is kept, the trained model. |
| `runs/…/learner-<learner>-<id>/kept/<experiment id>.json` | Which round's model the experiment keeps for this model. |
| `analysis/<experiment id>/` | The experiment record: `record.json` (the spec as it ran, the choices, the rounds read, the versions), `results.parquet` (every score with its interval and its counts), `paired.parquet` (the differences between pairs of models) and, for a question of two groups, `balance.parquet`. |

The run tree holds a prediction for every window of every person it scored, and a record may name
people (those who hold several groups, for one) and count small groups: keep both where the data
they came from may be kept. Each round is written when it finishes, and a complete round is
reused by any later run that needs it, so a run that stopped continues where it stopped, and two
experiments that need the same round share it: the demo's single-split experiment, run after the
nested one, reuses two of its rounds ("20 fitted, 2 skipped"). A round reused from a run under
other versions of RISE UP or its libraries is reused as it is, with a warning that a fresh run may
give other numbers. While it trains a round, the command keeps a marker in the round's folder, so
that no two processes train the same round at once.

## Options

### The folder and the experiment

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder: a local path or a `gs://` address. |
| `--experiment SPEC.json` | required | The [experiment spec](../experiment-spec.md). |
| `--rungs A,B` | every model | Run only these models, by their names in the spec's `rungs`. Recorded with the spec, so it makes another experiment. Refused when it names a model the spec does not hold, or keeps none of the models `choose_among` names. |
| `--set PATH=VALUE` | none | Change one field of the spec for this run: a dotted path and a value, read as JSON when it parses as JSON and as text otherwise, as in `--set inner=cv`, `--set seed=1` or `--set rungs.logreg_steps.model=xgboost`. A path through an object the spec does not hold creates it. Repeat it for several fields. Recorded with the spec, so it makes another experiment; the changed spec is checked like any other. |

### Running

| Option | Default | Meaning |
|---|---|---|
| `--device DEVICE` | `auto` | Where networks are trained: `auto`, `cpu`, `mps` (an Apple GPU) or `cuda` (an NVIDIA GPU). A GPU the computer does not have is refused while the experiment is planned, dry run included, when a model is a network. Every other model trains on the CPU and ignores it. |
| `--dry-run` | off | Plan the experiment, check it against the folder and price every read; train nothing and write nothing. |
| `--rescore` | off | Score the complete rounds again and rewrite the experiment's record; train nothing. Refused when a round the experiment needs is not complete. Not with `--overwrite`. |
| `--overwrite` | off | Train again every round the experiment needs, complete ones included, and rewrite its record. Not with `--rescore`. |
| `--debug` | off | Print the Python traceback beside each error's message. |
| `--memory-limit-gib GIB` | 4 GiB | The most memory a network's arrays, or Ward clustering's distances, may take, worked out while the experiment is planned, dry run included; a larger need is refused before any model is trained. A property of the machine: recorded, but not part of the experiment's id. |
| `--search-hours H` | no limit | Pause a search after this many hours: the trials finished are kept, nothing is scored or recorded, and the command exits with 5. The same command continues the search. |
| `--weights-budget-gib G` | no limit | Refuse the run, dry run included, when what it keeps (each kept model, and what each model's `keep_weights` asks for) is estimated at more than this many GiB. |
| `--keep-scoring-models` | off | Keep, beside each kept model, the model each round scored its held-out people with: under `nested_cv` each outer round's refit, trained on every fold but the one it scores; under `single_split` each permutation control's. Only the first seed of each model; a clustering model keeps nothing more. Counted by `--weights-budget-gib`, and not part of the experiment's id. On an experiment already recorded, the run saves them, training a round again where it kept no model, and exits with 3. Refused under `descriptive` and `apply`. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

### Tracking in Weights & Biases

The command can track each round in a project of your own Weights & Biases (W&B) account, logged
in with `wandb login` or the `WANDB_API_KEY` variable. A round's scores and training curves go as
finite numbers, each computed over more than 20 people, beside values that are no statistic of
anyone's data, such as the learning rate. W&B also receives the round's settings, as plain values
(a setting that looks like a path or an identifier is refused); its group and its name, which are
the question's folder, the learner, and the setting's and round's folders; and the machine's
system metrics, such as how busy its processors and memory are. A model's weights are never sent,
nor the console's output, the code or its git state. On a local folder the rounds are sent as they run; on a `gs://` folder W&B runs
offline, keeping its files in each round's `wandb/` folder and sending nothing. Everything is also
kept in each round's own record.

| Option | Default | Meaning |
|---|---|---|
| `--wandb` | off | Track each round in W&B. Needs `--wandb-project`. |
| `--wandb-project PROJECT` | none | The W&B project the rounds go to; required with `--wandb`. |
| `--wandb-entity ENTITY` | your W&B default | The W&B team or user the project belongs to. |

### Options for online novelty detection (under development)

| Option | Default | Meaning |
|---|---|---|
| `--workers N` | the cores and memory the machine allows | Refused for every other experiment. |
| `--record-workers N` | 2 on a `gs://` folder; otherwise the smaller of `--workers` and the number of models | Refused for every other experiment. |
| `--unseal-evaluate` | off | Refused for every other experiment. |
| `--choose-after-unseal` | off | Refused for every other experiment. |

## When it stops or refuses

**The folder does not exist.** A mistyped path is refused before anything else, the spec included,
with one line naming it and an exit code of 2, as every command that reads a dataset folder answers
it: `error: no such dataset folder: my-folder`.

**The spec is wrong.** The spec is checked next, before the folder is read. A wrong field stops the
command with the loader's message after `bad experiment spec:`, and an exit code of 2; a spec file that does
not exist, with `bad configuration:` and the same code. [The experiment spec](../experiment-spec.md)
lists every field and its refusals. A spec the folder cannot serve is refused while it is planned,
dry run included, with `REFUSED:` and an exit code of 1, for example:

```text
REFUSED: rung 'hgb_steps': no feature store 'E3600_L28_S7_steps' under features/; it holds ['E3600_L7_S1_hr_avg', 'E3600_L7_S1_steps']
```

Among the other refusals at planning are a label file or split the folder does not hold, a group
with no one in a set or fold that needs it, a feature set whose windows are not the question's, a
learner that takes no weights under `per_person`, an estimate above `--memory-limit-gib` or
`--weights-budget-gib`, a `--device` the computer does not have when a model is a network, and a
`CalibratedClassifierCV` model whose folds, grouped by person, cannot divide the people of a fit it
may make. Each is refused before any model is trained, where planning can tell, so the refusal
never comes after the models listed before it are saved. Planning cannot tell for every calibrated
model: [Any scikit-learn estimator](../../user-guide/models/families.md#any-scikit-learn-estimator)
says which are checked only when they are fitted.
A folder whose description declares no `Acronym`, or an empty one, is refused with "the dataset
folder declares no Acronym in dataset_description.json".

**The experiment is recorded already.** The command prints its plan, says which experiment is
recorded, and exits with 3. `--rescore` rewrites the record from the rounds, and `--overwrite`
trains them again.

**`--rescore` finds rounds missing.** Refused before anything is scored, with an exit code of 1:
"--rescore rescores complete rounds only, and 20 of 24 (rung, round) jobs are not complete. Run
without --rescore to fit them."

**The read is over the limit.** The command says how much it would read and exits with 2 before
making that read, as in "error: this run would read about 1.8 MiB (budget 0.1 MiB)." Raise
`--byte-budget-gib`, or add `--force-full-read`.

**It was stopped part-way.** Ctrl-C, the dashboard's Stop button or a computer out of memory stop
the run, and every round already finished is kept. Run the same command again and it continues
where it stopped.

**A search ran out of time.** With `--search-hours`, the search pauses and the command exits with 5:
nothing is scored or recorded yet, and the same command continues the search.

**Every trial of a search failed**, or no model could be scored on the model-selection set in some
round. Nothing is recorded, the finished trials and rounds are kept, and the command exits with 1.

**The rounds could not be scored.** The rounds are kept, and the message after `NOT SCORED:` says
why, with an exit code of 1. Fix the cause and run the same command again, which reuses the rounds.

**Another process is training a round.** The command refuses to start that round and exits with 4.

**Another run is writing what it reads.** From its first round to its record, an experiment marks
the folder as being read, naming what it reads: the tables, and the label files, split and feature
sets it reads. No command rewrites one of them meanwhile: such a command refuses to start, names the
experiment and exits with 4. Started while such a command is writing one of them, the experiment
itself refuses before it trains anything, with `REFUSING TO START` and the exit code 4; run it again
when the other has finished. Commands writing something else (another feature set, a new label
file) run beside it, and two experiments may read one folder at once. An experiment already
recorded, with nothing left to train, marks nothing and answers as usual; `--rescore` marks the folder,
since it reads the label files and the split again.

**The folder cannot be written by this account.** Marking the folder as being read writes a small
file in it, so on a folder this account may read but not write, such as one shared read-only, the
experiment cannot mark it. Where it can still write the folders its results go to, `runs/` and, for
the record, `analysis/`, it runs all the same, after `Warning: this run is not registered as reading
the dataset: …`: whoever can write the folder should not rebuild it until the experiment has
finished. Where it cannot write one of them, it could not keep its rounds or its record, so it
refuses before it trains anything, with `REFUSED: this run cannot register as reading the dataset:
…` and the exit code 1. Only a folder this account is seen not to write is read so: where the
folder can be written but the mark still cannot (a `_READING` folder another account made, a full
disk), or where this computer cannot tell (Windows, a cloud bucket), the experiment refuses with
`REFUSED: this run cannot register as reading the dataset: …` and the exit code 1.

**A `runs/` or `analysis/` folder cannot be written by this account**, on a folder it can write:
another account made it, say. The experiment could not keep its rounds or its record, so it refuses
before it trains anything, with `REFUSED: this run cannot write its results: …` and the exit code 1,
rather than stopping with an error once the rounds are trained. Let this account write the folder
and run the command again.

**The W&B options are incomplete.** `--wandb` without `--wandb-project`, or a project or entity
without `--wandb`, stops the command with an exit code of 2.

## Exit codes

| Code | Means |
|---|---|
| 0 | The experiment was recorded, the dry run finished, or, under `apply`, the predictions were written for a folder with no one to score. |
| 1 | Refused or failed: the folder cannot serve the spec, its `runs/` or `analysis/` folder cannot be written by this account, it cannot be marked as being read although it can be written, an estimate is above a limit, `--rescore` found rounds missing, every trial of a search failed, no model could be chosen, the rounds could not be scored, or an option was given that this experiment refuses. |
| 2 | Bad options or a bad spec, the spec file missing, a dataset folder that does not exist (`error: no such dataset folder: <folder>`), the folder's address not usable, or a read over the limit. Nothing was trained: every read is priced while the experiment is planned. |
| 3 | The experiment is recorded already. Nothing was trained, unless `--keep-scoring-models` asked to save models. |
| 4 | Another run is writing what this run reads in the dataset folder, or another process is training a round this run needs. |
| 5 | Paused by `--search-hours`. The same command continues the search. |
| 6 | The computer ran out of memory. The rounds already finished are kept: run the same command again. |
| 130 | Interrupted with Ctrl-C. The rounds already finished are kept. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. The rounds already finished are kept. |
