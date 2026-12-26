# `python -m riseup.run.apply`

Apply a kept model to a dataset folder: write the model's prediction for each of the folder's
windows and, where the folder holds the question's label file, each labelled window's prediction
beside its label, and print the model's scores over the people it may be scored on. A *kept model* is the trained copy of a model that an experiment keeps, with its
record of purpose, `kept.json`, which says what the model reads and how it decides.
[Reading the results](../../user-guide/results.md#the-kept-model-and-applying-it) says what an
experiment keeps, and whom an applied model may be scored on and why.

```bash
python -m riseup.run.apply --data-root <folder> --kept <experiment id>/<model> [options]
```

The model is named by the experiment that kept it and its name in that experiment's spec. The
command builds the model's windows from the folder's own coverage table, with no label file and no
split, and refuses anything that would make the model's numbers mean something else. When the
application is written, it prints the scores, each with its interval, or why nobody is scored.

## An example

The models demo's single-split experiment keeps its logistic regression, `logreg_steps`;
[Reading the results](../../user-guide/results.md#an-example) makes the demo. Applied to the demo
itself, the model's own cohort, with the experiment's id in place of `<experiment id>`:

```bash
python -m riseup.run.apply --data-root riseup-demo-models --kept <experiment id>/logreg_steps
```

It prints its plan, then what it wrote and the scores, with the ids shortened here:

```text
dataset folder   : riseup-demo-models
kept model       : <experiment id>/logreg_steps
  round          : <task folder>/learner-logreg-…/setting-…/round-o0-refit-… (on riseup-demo-models)
  model          : logreg (skops), kept by a single_split experiment on cohort 'demo_longitudinal'
  decides by     : no cut-off (none was kept: no score needing one is read), aggregation 'mean_probability' at level 'participant'
units            : 7,700 units of 60 participants (L=7 step 1 at 3600 s; no label file or split read for them)
labels           : scored rows too, 30 case, 30 control participants
recruitment      : the kept study's answer, representative 'all' (this is its own cohort)
note             : this model was kept on this dataset folder's own cohort, so the folder may hold people it was chosen and fitted on: its scores may be read only over the people its experiment held out for evaluation, if it held any out (the application's rows hold everyone); read there, they are that experiment's own estimate
application      : riseup-demo-models/runs/apply-… (absent)
  read coverage                                : ~0.0 MiB
  read features:E3600_L7_S1_steps[descriptive] : ~0.8 MiB
  read daily                                   : ~0.0 MiB

predictions      : 7,700 rows; scored rows: 7,700
written to       : riseup-demo-models/runs/apply-…
scores           : over the 12 people its experiment held out for evaluation (this is the model's own cohort)
  auprc          : 0.693 [0.486, 0.948] on 12 people
  auroc          : 0.639 [0.278, 0.944] on 12 people
  brier          : 0.219 [0.155, 0.283] on 12 people
  log_loss       : 0.629 [0.497, 0.761] on 12 people
```

The plan names the kept model's folder (`round`), what kind of model it is, the experiment's
protocol and the cohort it was kept on, and how it decides: here with no cut-off, since the
experiment reported no score that needs one, and one score per person, the mean of the
probabilities of their windows. The model's windows are those of its question, here 7,700 windows
of 7 days, a new one every day, from 60 people. The demo holds the question's label file, so the
windows that carry one label, here all 7,700, also get a row beside their label. The `recruitment`
line says how the people were recruited, which decides whether the scores depending on how common
a group is can be read: on the model's own cohort, the answer of the experiment that kept it. The
lines under `application` price each read before it is made.

The `note` line is there because this is the model's own cohort: the folder holds the people the
model was trained and chosen on. Of them, only the 12 people of that experiment's evaluation set
may be scored, and the `scores` lines are computed on them alone: each score on the 12 people, with
its 95 % interval over people (the people drawn again 1,000 times, with replacement, keeping each
group's number). The AUROC of 0.639 is the experiment's own score on its evaluation set: on its own
cohort a kept model adds no new evidence, and a score on 12 people is coarse, as its interval,
0.278 to 0.944, shows. Where nobody may be scored, as for a model kept under nested
cross-validation on its own cohort, or on a folder without the question's label file, the `scores`
line gives the reason instead. Where the folder's rows cannot be scored, the line says so with the
reason, `scores           : could not be computed: …`, and the command still exits 0: the
application is written and complete.

## Whom the model may be scored on

RISE UP tells a model's own cohort by the `Acronym` in the folder's `dataset_description.json`
alone: a folder with the kept record's `Acronym` is the model's own cohort. RISE UP does not
compare the people: a folder holding people the model was trained on under another `Acronym` is
scored as another cohort, and its scores are then flattered. Whether a folder really holds other
people is yours to check. A model that an earlier version kept on a folder with an empty `Acronym` counts
as another cohort's on every folder, its own included: give the folder its `Acronym`, then run the
experiment again.

- On the model's own cohort, a model kept by a single split may be scored only on that
  experiment's evaluation set, since everyone else helped choose or train it. A model kept under
  nested cross-validation may be scored on nobody, since its final round was trained on every
  fold; the experiment's estimate for it is that of the procedure that made it (the procedure row
  for the model chosen overall, and for any other model its own row, provided you did not pick it
  because that row read well). A model kept by a clustering of everyone may be scored on nobody
  either. `--representative` is refused.
- On another cohort, everyone labelled may be scored, as an external check, and `--representative`
  is required where the folder holds the question's label file: `none` where a number of people was
  chosen for each group, as in a case-control study, so the scores depending on how common a group
  is are not read; `all` where the people were drawn from the population the question is about.
  The answer is recorded in the application.
- A folder without the question's label file gets predictions only, which nothing checks.

The command writes the predictions and the labelled rows, and prints the scores it computes from
them by these rules; it records no score. An experiment whose protocol is `apply` names kept models
in place of models to train, applies each by these rules, and records leaderboard (b) as any
experiment does ([Experiment protocols](../../user-guide/models/protocols.md)).

To apply a model kept on one dataset folder to another, name the folder it was kept on with
`--kept-root`. With a study in `my-study` and another cohort, whose people were drawn from the
population, in `my-other-study`:

```bash
python -m riseup.run.apply --data-root my-other-study --kept <experiment id>/<model> --kept-root my-study --representative all
```

`my-other-study` must hold a feature set computed with the same settings, and with the same
columns, as the one the model read.

## What the folder must hold

- `dataset_description.json` with an `Acronym`, and the `coverage` table, from which the model's
  windows are built;
- every input the model read, as `kept.json` lists them: for a model reading features, the feature
  set with the same settings and columns;
- for scored rows, the question's label file; no split is read;
- the kept model itself, under `runs/` of this folder or of the one `--kept-root` names.

Where the folder's devices or deployment regime differ from those of the people the model was
trained on, the plan says so in a `WARNING` line, and a `note` line says when the cohorts differ.
Neither refuses the application.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `runs/apply-<16 hex>/manifest.json` | the kept model, the rule it decides by, the counts, and how the people were recruited |
| `runs/apply-<16 hex>/predictions.parquet` | the model's prediction for each window, person by person |
| `runs/apply-<16 hex>/scored_rows.parquet` | each labelled window's prediction beside its label, written only where the folder holds the question's label file |

The application's name is a fingerprint of the kept model, the rule it decides by, the folder's
cohort and the build of its tables, the label file, the windows, the inputs and the recruitment
answer: one kept model applied to one folder is one application, whichever form of `--kept` named
it, and a change to any of these is another application. While it runs, the command keeps a
marker saying the application is being written, and removes it when it ends. The files hold a row
per window and per person.

## Options

### The kept model

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder the model is applied to. |
| `--kept REFERENCE` | required | The kept model: `<experiment id>/<model>`, the model as the experiment's spec names it, or the path of the kept model's folder, the one holding `kept.json`. |
| `--kept-root ROOT` | the `--data-root` folder | The dataset folder where an `<experiment id>/<model>` reference is found. A model kept in cloud storage is applied to that folder only. |
| `--representative {none,all}` | not given | How the people of `--data-root` were recruited, for a model kept on another cohort: `none`, a number chosen for each group; `all`, drawn from the population. Required where the folder holds the question's label file; refused on the model's own cohort. |

### The run

| Option | Default | Meaning |
|---|---|---|
| `--device {auto,cpu,mps,cuda}` | `auto` | Where a kept network predicts; a table model runs on the CPU. |
| `--overwrite` | off | Write a complete application again instead of refusing. |
| `--dry-run` | off | Find the model, build the windows, check the inputs and price the reads; write nothing. |
| `--debug` | off | Print the traceback of an error beside its message. |

### Large reads

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## From Python

[`riseup.experiments.apply`](../api/apply.md) does the same and returns the application, with its
predictions and labelled rows as tables, and
[`riseup.experiments.read_application`](../api/read_application.md) reads an application's scores
back, as the command prints them. On macOS, in a notebook that will train or apply a
network, call `riseup.models.openmp.load_torch_first()` before importing `riseup.experiments`.

## When it stops or refuses

| Situation | What happens |
|---|---|
| `--data-root` names a folder that does not exist | `error: no such dataset folder: <folder>`, exit 2, before anything is read |
| No experiment of that id keeps a model in the folder | `REFUSED: no experiment ex-… keeps a model under <folder>/runs/ (…): check the analysis id, or name the dataset folder that holds it (--kept-root)`, exit 1 |
| The folder's windows or level differ from the model's question, a feature set it read is missing or was computed with other settings, columns or column order, or the folder's labels lack a group the model scores | refused with a message naming what differs, exit 1; nothing is written |
| A model kept in cloud storage, applied to another folder | refused before any storage is touched, exit 1 |
| The folder's `dataset_description.json` declares no `Acronym`, or an empty one | `REFUSED: the dataset folder declares no Acronym in dataset_description.json …`, exit 1 |
| The model is one of online novelty detection (under development), which learns each person from their own past days: such a model cannot be applied yet, its own folder included | `REFUSED: the kept model '…' is a model of online novelty detection, which learns each person from their own past days rather than across people: such a model cannot be applied yet, on any dataset folder`, exit 1 |
| The model is not one this version of RISE UP holds | `REFUSED: the kept model '…' is not one this version of riseup holds (python -m riseup.run.learners lists those it does), so it cannot be loaded`, exit 1 |
| The model reads embeddings: such a model cannot be applied yet, its own folder included | `REFUSED: source '…' reads an embedding set, and a kept model that reads embeddings cannot be applied yet, on any dataset folder`, exit 1 |
| The model reads covariates shuffled among people, a reference rather than a model | `REFUSED: source '…' is a null reference (each person reads another's record): it is no model to apply`, exit 1 |
| A kept file that asks to load a type outside RISE UP's list | refused, and nothing in it is built, exit 1 |
| Neither the dataset folder nor its `runs/` folder, where the application is written, can be written by this account | `REFUSED: this run cannot register as reading the dataset: …`, exit 1; nothing is written |
| The dataset folder cannot be written by this account but its `runs/` folder can (a folder shared read-only) | `Warning: this run is not registered as reading the dataset: …`, and the application runs: it cannot mark the folder as being read, so whoever can write the folder should not rebuild it until the application has finished |
| The dataset folder can be written, or this computer cannot tell (Windows, a cloud bucket), but the mark cannot (a `_READING` folder another account made, a full disk) | `REFUSED: this run cannot register as reading the dataset: …`, exit 1; nothing is written |
| The dataset folder can be written but its `runs/` folder cannot (another account made it) | `REFUSED: this run cannot write its results: …`, exit 1; nothing is written |
| `--representative` on the model's own cohort | `REFUSED: the model was kept on this dataset folder's own cohort ('demo_longitudinal'), so its study's answer to how the people were recruited holds here ('all'): give no representative`, exit 2 |
| Another cohort's folder with the question's labels, and no `--representative` | the plan is printed, then the refusal says why the answer matters and gives both answers, exit 2 |
| The reads would pass the byte budget | refused before reading, exit 2 |
| The application is complete already | `application apply-… is already complete under <folder>/runs/apply-…. Refusing rather than silently redoing it; --overwrite writes it again.`, exit 3 |
| Another run is writing what the application reads (the tables, its feature sets, label file or split) | `REFUSING TO START: Another run is writing this dataset: …`, exit 4; nothing is written. While an application runs, the folder is marked as being read, naming what it reads, so a command that would write one of them refuses in its turn and names the application |

## Exit codes

| Code | Means |
|---|---|
| 0 | The application was written and its scores printed (or the reason they could not be computed), or the dry run finished. |
| 1 | Refused: the reference, the folder's `Acronym`, the inputs, the groups, a model kept in cloud storage applied elsewhere, a model of online novelty detection or one this version does not hold, an untrusted file, a kept network asked to run on a device this computer does not have (`--dry-run` included), a dataset folder whose `runs/` folder this account cannot write, or a folder it cannot mark as being read although it can write it. Nothing was written. |
| 2 | Bad options: an option missing, `--representative` missing where it is required or given where it is refused, a dataset folder that does not exist or cannot be reached, or the reads over the byte budget. |
| 3 | The application is complete already. Nothing was done. |
| 4 | Another run is writing what this run reads in the dataset folder, or another process is writing the same application. |
| 6 | The computer ran out of memory. |
| 130 | Interrupted with Ctrl-C. |
| 143 | Stopped by a termination signal. |
