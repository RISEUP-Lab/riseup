# `python -m riseup.run.compare_clusters`

Compare a finished clustering with a label file chosen afterwards, and keep the result. A
clustering of everyone reads no label file when it runs, so it never says how anyone was chosen;
this command reads its clusters as the experiment recorded them against any label file of
categories in the dataset folder, refitting nothing, and asks how that file's people were chosen.
[Reading the results](../../user-guide/results.md#clusters-and-comparing-them-with-a-label)
describes the two scores it reads and why they depend on how people were chosen.

```bash
python -m riseup.run.compare_clusters --data-root <folder> --experiment-id <experiment id> --labelling <label file> --sampling <answer> [options]
```

The comparison is a record of its own. It chooses nothing, and changes nothing in the clustering
experiment's record or under `runs/`. The command prints no score: the scores are read on the
dashboard's Results tab, under *Comparisons kept for this experiment*, or in Python with
[`riseup.experiments.read_cluster_comparison`](../api/read_cluster_comparison.md).

## An example

The models demo's clustering experiment puts its 60 people in two clusters by their steps, without
reading any label; [Reading the results](../../user-guide/results.md#an-example) makes it. The
label file `lifestyle` holds a category for each person, and the demo's people were drawn from the
population, so the comparison may read the agreement scores. With the clustering experiment's id in
place of `<experiment id>`:

```bash
python -m riseup.run.compare_clusters --data-root riseup-demo-models --experiment-id <experiment id> --labelling lifestyle --sampling population
```

It prints, with the ids shortened here:

```text
root             : riseup-demo-models
clustering       : <experiment id> (descriptive; read on descriptive)
label file       : lifestyle (session mode, sha256:…)
sampling         : population
people           : 60 in the file, 60 assigned on the side read, 60 of the file's among them
comparison       : cc-… (absent) under riseup-demo-models/analysis/cc-…
read             : ~0.0 MiB (the label file and the rounds' predictions)

readings         : 2 (every model, 1 fold(s))
written to       : riseup-demo-models/analysis/cc-…
```

The plan names the clustering and which of its people are read (here everyone, since the
clustering was fitted and read on everyone), the label file with the fingerprint of its contents,
and the sampling answer. The `people` line counts the label file's people, those the clustering
assigned on the side read, and the file's people among them. The last two lines say how many
readings were recorded, one for each model of the experiment, its random clusters included, and
where. The record holds, for the k-means clusters, an AMI of 0.66 (interval 0.50 to 0.89) and an
ARI of 0.69 (0.48 to 0.93) on the 60 people, and 0.01 for both for the random clusters.

## How the label file's people were chosen

`--sampling` is asked of the label file being compared, whatever the clustering's own question
said, since that answer was about the people holding its own label file, not this one.

| Answer | What is read |
|---|---|
| `case-control` | The people were chosen by category, as in a case-control study. AMI and ARI depend on how common each category is, so they are not read. Instead: each category's spread over the clusters, and each cluster's odds ratio of every category against a reference category (`--reference-category`), (a × d) / (b × c), where a and b count the category's people in the cluster and in the other clusters and c and d the reference category's, each with an interval computed from the four counts on the logarithm of the odds ratio, log OR ± 1.96 × √(1/a + 1/b + 1/c + 1/d) at the default 95 % (SciPy's `odds_ratio` with `kind="sample"`), not by drawing people again. No odds ratio is given where one of the counts is 0. |
| `population` | The people were drawn from the population the question is about. AMI and ARI are read on everyone read, each with its interval over people. |
| `column` | Only the people a column of the clustering's split marks were drawn from the population (`--sampling-column`, and `--sampling-value` once for each value that marks a person, read as the column's type). AMI and ARI are read on them. |

Each person is read once, in the cluster most of their sessions or occasions fall in (where the
question scores people, their one cluster), and with the one category their windows carry. A
person whose windows carry two categories is counted as `mixed`, one with a window that carries
none as `unlabelled`, and one whose sessions or occasions fall as often in two clusters as
`split across clusters`; none of them is read.

## Which clusters are read

The clusters the experiment's record scored: under a single split, those of the evaluation set;
under nested cross-validation, each round's evaluation fold, by the model of that round; for a
clustering of everyone (protocol `descriptive`), everyone. Never the model-selection rounds, where
the choice was made, nor the final round of nested cross-validation. Every model of the experiment
is read, its trivial baseline included; a permutation control is not.

## What the folder must hold

- the clustering experiment's record, under `analysis/`, and the rounds it was scored on, under
  `runs/`; the folder must still give the windows the record was scored on;
- the label file named, under `labels/`, holding categories, not numbers, and not the clustering's
  own label file;
- for `--sampling column`, the clustering's split with the column named.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `analysis/cc-<16 hex>/record.json` | the comparison: the clustering, the label file and the fingerprint of its contents, the sampling answer, the people counted on the way, and every model's reading (its table of people by cluster and category, and its scores with their intervals, or its spread over the clusters and odds ratios) |

The record holds exact counts of people. The comparison's name is a fingerprint of what it
compares, the clustering, the label file and the version of its contents, the sampling answer and
the reference category: the same comparison asked again is refused with exit 3 (`--overwrite`
writes it again), and a label file rewritten since makes another comparison.

## Options

### What is compared

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder the clustering was recorded on, which holds the label file. |
| `--experiment-id ID` | required | The clustering experiment, by the id its record bears (`ex-<16 hex>`). |
| `--labelling NAME` | required | The label file of categories to compare its clusters with, `labels/<NAME>.parquet`; not the clustering's own label file. |

### How the label file's people were chosen

| Option | Default | Meaning |
|---|---|---|
| `--sampling {case-control,population,column}` | required | How the label file's people were chosen (the table above). |
| `--sampling-column COLUMN` | none | With `--sampling column`: the column of the clustering's split file that marks the people drawn from the population. |
| `--sampling-value VALUE` | none | With `--sampling column`: a value of that column marking a person; give it once for each value. |
| `--reference-category CATEGORY` | the first category in the file's order that someone read | With `--sampling case-control`: the category every other is compared with in the odds ratios. |

### The run

| Option | Default | Meaning |
|---|---|---|
| `--overwrite` | off | Write a comparison already recorded again instead of refusing. |
| `--dry-run` | off | Check everything, count the people and price the reads; write nothing. |
| `--debug` | off | Print the traceback of an error beside its message. |

### Large reads

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

| Situation | What happens |
|---|---|
| `--data-root` names a folder that does not exist | `error: no such dataset folder: <folder>`, exit 2, before anything is read |
| The experiment is not a clustering | `REFUSED: experiment ex-… is not a clustering: only a clustering's clusters are compared with a label file`, exit 1 |
| The label file holds a number, not categories | `REFUSED: label file '<name>' holds a number per session, not categories: clusters are compared with categories, so cut it into ranges first (python -m riseup.run.labels ... --bands), and compare with that file`, exit 1 |
| The label file is the clustering's own, or none of its people on the side read holds a category | refused, with the counts where there are any, exit 1 |
| The folder no longer gives the windows the record was scored on | refused, exit 1 |
| `--sampling column` on a clustering run with no split, a column the split does not hold, or a value no one in it holds | refused, naming the split's columns or the values it holds, exit 1 |
| `--sampling column` without `--sampling-column` or a `--sampling-value`, or either given with another answer | `--sampling column needs --sampling-column and at least one non-empty --sampling-value`, or its counterpart, exit 2 |
| `--reference-category` with an answer other than `case-control`, or a category the label file does not hold | exit 2 for the first, since the odds ratios it anchors are read only under `case-control`; exit 1 for the second |
| The reads would pass the byte budget | refused before reading, exit 2 |
| The same comparison is recorded already | the plan is printed, then `cluster comparison cc-… is already recorded under <folder>/analysis/cc-…. Refusing rather than silently redoing it; --overwrite writes it again.`, exit 3 |
| Another launch recorded the same comparison while this one ran | `cluster comparison cc-… was recorded under <folder>/analysis/cc-… while this one ran; --overwrite writes it again.`, exit 3 |

## Exit codes

| Code | Means |
|---|---|
| 0 | The comparison was written, or the dry run finished, a dry run of a comparison already recorded included. |
| 1 | Refused, with one line on the error output beginning `REFUSED: `. Nothing was written. |
| 2 | Bad options: an option missing, an experiment id that is not `ex-<16 hex>`, a sampling answer's options missing or misplaced, `--reference-category` without `case-control`, a dataset folder that does not exist or cannot be reached, or the reads over the byte budget. |
| 3 | The comparison is recorded already. Nothing was written. |
| 6 | The computer ran out of memory. |
| 130 | Interrupted with Ctrl-C. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. |
