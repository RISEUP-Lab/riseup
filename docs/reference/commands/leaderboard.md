# `python -m riseup.run.leaderboard`

Print what every experiment on one question found: each experiment's choice, and the task view,
each model's best score on the model-selection set across those experiments. A *question* is one
task asked of one split's people, and its folder under `runs/`, the *task folder*, gathers every
experiment that asks it. [Reading the results](../../user-guide/results.md) describes the task view
and why it counts the settings each model tried. The command reads the experiments' records and
writes nothing in the dataset folder.

```bash
python -m riseup.run.leaderboard --data-root <folder> --task <task folder> [options]
```

## An example

The models demo holds two experiments on the question of `group`, one under nested
cross-validation and one under a single split;
[Reading the results](../../user-guide/results.md#an-example) makes it. Its task folder is named
`task-group-` and 16 characters that differ on every new build: list `runs/` to find yours, or read
it in Python with [`riseup.experiments.recorded_task_nodes`](../api/recorded_task_nodes.md).

```bash
python -m riseup.run.leaderboard --data-root riseup-demo-models --task <task folder>
```

It prints, with the ids shortened here (each `<experiment id>` is one of the two experiments, named
by the protocol beside it in the first lines):

```text
task node        : <task folder>
experiments      : 2 recorded on it
  <experiment id>  nested_cv (inner holdout), auroc at person: overall choice hgb_steps 0.672 on each outer round's select part (4 rungs)
  <experiment id>  single_split, auroc at person: overall choice logreg_steps 0.611 on task_select (3 rungs)
task view        : each learner's best selection score across them, per protocol and target
  nested_cv, inner holdout, auroc at person:
    learner-hgb-…  learner    auroc 0.672  setting … (its own auroc 0.672)  settings tried 1  in <experiment id> (rung hgb_steps, its overall choice; 1 experiment(s))
    learner-logreg-…  learner    auroc 0.650  setting … (its own auroc 0.650)  settings tried 1  in <experiment id> (rung logreg_steps_hr; 1 experiment(s))
    learner-logreg-…  learner    auroc 0.639  setting … (its own auroc 0.639)  settings tried 1  in <experiment id> (rung logreg_steps; 1 experiment(s))
    learner-dummy_prior-…  reference  auroc 0.500  setting … (its own auroc 0.500)  settings tried 1  in <experiment id> (rung baseline; 1 experiment(s))
  single_split, auroc at person:
    learner-logreg-…  learner    auroc 0.611  setting …  settings tried 1  in <experiment id> (rung logreg_steps, its overall choice; 1 experiment(s))
    learner-dummy_prior-…  reference  auroc 0.500  setting …  settings tried 1  in <experiment id> (rung baseline; 1 experiment(s))
    permutation controls, shown and never ranked among the learners:
    learner-logreg-…  control    auroc 0.571  setting …  settings tried 1  in <experiment id> (rung logreg_steps_shuffled; 1 experiment(s))
```

The first block lists the experiments recorded on the question, each with its protocol, its
selection score and the level it was read at, the model it chose, that model's score on the people
the choice was made on, and how many models its spec holds, a permutation control included (a
*rung* is the spec's word for an entry of its `rungs`, a model). The
task view follows, one group for each protocol and selection score, since scores of two protocols
or two selection scores are never compared. Each row is one
model, a learner with its inputs, under the name of its folder (`learner-…`), with its role:
`learner` for a model, `reference` for a trivial baseline, `control` for a permutation control,
listed after the others and never ranked among them. Its score is its best on the model-selection
set across the experiments: under a single split, its score on the model-selection set; under
nested cross-validation, the mean over the rounds of the score of each round's own chosen setting,
followed by the score of the setting kept in the final round (*its own*), which differs where the
rounds chose other settings. *Settings tried* counts the distinct settings the model has tried on
the question in total, across every experiment: every one adds to the optimism of the best. The
last part of a row names the experiment and the model, as its spec names it, that the score comes
from.

Every number in the task view is a score on a model-selection set, so it ranks the models tried
but does not say how well any of them does: that is each experiment's leaderboard (b), which
`python -m riseup.run.experiment` prints when it finishes and the dashboard's Results tab shows.
A question asked by a clustering of everyone lists its experiment as `descriptive: nothing: the
descriptive mode chooses nothing`, and its models under `descriptive (nothing chosen, nothing held
out)`, with no score.

## What the folder must hold

The task folder under `runs/`, and the experiment records under `analysis/` that name it. An
experiment record without its `record.json` has not finished, and is not read.

## What it writes

Nothing in the dataset folder: the command only reads, and it keeps no marker there. With
`--out <directory>` it also writes the two views as tables into that directory, creating it:

| File, under `--out` | What it is |
|---|---|
| `task_view.parquet` | the task view, one row per model, protocol and selection score |
| `experiments.parquet` | the experiments recorded on the question, each with its choice |

Every number in them is exact.
[`riseup.experiments.task_view`](../api/task_view.md) and
[`riseup.experiments.experiments_view`](../api/experiments_view.md) return the same two tables in
Python.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--task NODE` | required | The task folder's name under `runs/`: `task-<label file>-<16 hex>`; for a clustering, `task-<label file>.clustering-<16 hex>`, or `task-clustering-<16 hex>` if it reads no label file. |
| `--out DIR` | none: the views are printed only | Also write the two views as tables into this local directory, created if absent. |
| `--overwrite` | off | Replace view files already under `--out`. Given without `--out`, it is refused. |

## When it stops or refuses

| Situation | What happens |
|---|---|
| `--task` is not a task folder's name | `bad argument: 'not-a-node' is not a task node's name (task-<labelling>-<16 hex>, a directory under runs/)`, exit 2 |
| `--data-root` names a folder that does not exist | `error: no such dataset folder: <folder>`, exit 2, before anything is read |
| No such task folder under `runs/` | `REFUSED: no task node '<task folder>' under <folder>/runs`, exit 1 |
| `--overwrite` without `--out` | `error: --overwrite replaces the files --out writes: give --out with it`, exit 2 |
| `--out` names an address such as `gs://…` rather than a local directory | refused before anything is read, exit 2 |
| `--out` already holds either view file | `<directory> already holds [...]; --overwrite replaces them`, exit 3; nothing is read or written |

## Exit codes

| Code | Means |
|---|---|
| 0 | The views were printed, and written where `--out` was given. |
| 1 | No such task folder under `runs/`. |
| 2 | Bad options: an option missing, a name that is not a task folder's, `--overwrite` without `--out`, `--out` not a local directory, or a dataset folder that does not exist or cannot be reached. |
| 3 | A view file is already under `--out`. Nothing was written. |
| 6 | The computer ran out of memory. |
| 130 | Interrupted with Ctrl-C. |
| 143 | Stopped by a termination signal. |
