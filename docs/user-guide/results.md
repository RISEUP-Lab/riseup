# Reading the results

An experiment fits several models on the same people, chooses one and scores every one, and its
results say which model was chosen, how well each does on people it was not trained on, whether
that is more than a model reading no data would manage, and how far each number could move with
other people like these. This page shows where those results are kept and what each number means,
from the two leaderboards to the trained models an experiment keeps and that can be applied to a
dataset folder. The dashboard shows them on its **Results** tab, and from a terminal or Python they
are read from the experiment's files; the page ends with an example on the models demo.

## Why a score needs reading

A score is measured on a study's people, and other people like them would have given another
score. The models demo's evaluation set holds 12 people, 6 in each group, so its AUROC counts the
36 pairs of one person from each group that a model ranks the right way round; one person ranked
differently can move it by up to 6 of those pairs, 0.17. An interval says how far a score could
plausibly move, and a small study's intervals are wide.

Choosing adds luck. When several models are compared on the model-selection set, the one with the
highest score there is partly the luckiest, so its score on that set flatters it. Only people on
whom nothing was chosen can say how the chosen model does, which is why an experiment keeps an
evaluation set apart, or under nested cross-validation an evaluation fold in each round.
[Study design](study-design.md) shows how the sets are drawn.

A score can also come from the wrong place. Accuracy is high for a model that calls everyone
healthy where most people are healthy, and a model can beat chance because something about the
labels reached it by a route other than its inputs, such as one person on both sides of a split.
The trivial baseline and the permutation control, below, look for each.

## The big picture

```mermaid
flowchart LR
    Q["The question:<br/>a task folder"] --> X["An experiment"]
    X --> R["Its record:<br/>analysis/ex-…/"]
    X --> K["A kept model<br/>for each model"]
    R --> A["Leaderboard (a):<br/>every setting tried"]
    A --> C["The choice"]
    R --> B["Leaderboard (b):<br/>each model on each set"]
    C --> B
    R --> P["Paired differences<br/>and permutation controls"]
    K --> Y["apply: a kept model<br/>scores a dataset folder"]
```

An experiment answers one question, its task asked of one split's people, and every experiment
asking the same question is gathered under one folder. Each experiment writes a record, the tables
of what it found, and keeps a trained copy of each model. In the record, leaderboard (a) lists every
setting each model tried on the model-selection set, and the choice is made from it; leaderboard (b)
scores every model on each set of people, with its interval. Beside them are the paired differences
between models and the permutation controls. A kept model can then be applied to a dataset folder,
its own or another.

## Where the results are

An experiment writes its record into the dataset folder at `analysis/ex-<16 hex>/`. The name is the
experiment's id, which `python -m riseup.run.experiment` prints when it finishes. The record holds
these files:

| File | What it holds |
|---|---|
| `record.json` | what the experiment did and found: its spec, its people and rounds, the choice, the permutation controls' readings and p-values, and where each kept model is |
| `results.parquet` | leaderboard (b): each model's score on each set of people, with its interval and the number of people scored |
| `paired.parquet` | the paired differences between every two models, with their intervals |
| `balance.parquet` | for a question with two groups, how far apart the two groups' people sit on the calendar (the month, the year and the days since each person's first day), as standardised differences: what a model reading only the date could tell them apart by |
| `trials.parquet` | leaderboard (a), written where a model searched, and for every model under nested cross-validation with an inner cross-validation |

`record.json` is written last, so a folder without it is an experiment that has not finished, and
[`riseup.experiments.read_experiment`](../reference/api/read_experiment.md) refuses it. None of the
four tables holds a row per person: their rows are models, folds, sets of people, settings and
calendar inputs, and the results tables give the number of people behind each score. `record.json` names people only where some hold more than one label (its
`several_states`), so that you can see who they are. What is kept person by person lies under
`runs/`: each round's predictions, window by window, and the predictions of each application of a
kept model (below).

## The question and its experiments

The Results tab opens on the *Question* picker. A question is one task asked of one split's
people: the label file and its groups (its numbers, for a regression; a clustering of everyone
may read none), the windows, the level and the split. Its folder, `runs/task-<label file>-<16 hex>/`
(`task-clustering-<16 hex>` for a clustering that reads no label file), is called a task folder, and every experiment asking that question trains its models below it, so
the question gathers them. The models demo holds three questions: `group`, asked by two experiments,
`symptom_score` and a clustering with no label file. Below the picker, *Every model tried on this
question* lists each model's best score across those experiments (see reading across experiments,
below), and the *Experiment* picker opens one experiment.

## Which model was chosen

Every choice an experiment makes from data (a search's setting, when a network stops training, a
tuned cut-off, which model is chosen) is made on the model-selection set: people the models being
compared were not trained on, and never the evaluation set. Under nested cross-validation each
round has its own (one fold, or the inner folds). A cut-off may instead be stated in the spec, or
set to the positive group's share among the training people.

Where a model searched, trying several settings, leaderboard (a) lists every setting it tried with
its score on the model-selection set, the chosen one marked; under nested cross-validation with an
inner cross-validation, every model has its rows there. It is `trials.parquet`, and the
Results tab's expander *Every setting each model tried, on the model-selection set*. Its scores are
on the people the choice was made on, so the best of them flatters the setting that won. The demo's
models search nothing, so its experiments write none.

The experiment then chooses one model among those competing, by the spec's selection score on the
model-selection set: under a single split (*Hold-out* on the dashboard), the best score on that
set; under nested cross-validation, the best mean over the rounds' model-selection folds. A model
fitted under several seeds competes by the mean of its seeds, and a tie is drawn with the
experiment's seed. The trivial baseline competes too: where no model beats it, the baseline is the
one chosen, and the experiment says so. A permutation control never competes, and the spec's
`choose_among` can leave other models out of the competition.

## How each model did: leaderboard (b)

Leaderboard (b), `results.parquet`, scores every model on every set of people it can be scored on,
for every score the spec reports, each with its interval where it is computed from the people's
predictions. Under a single split each model has a row
on the model-selection set (`task_select`), where it was scored before its refit, and one on the
evaluation set (`task_evaluate`). Under nested cross-validation each model is scored on each round's
evaluation fold, and its headline is the mean of the folds' scores (the rows whose `fold` is `all`).
The column `choice` marks each row:

- `chosen`: the overall choice's row, the chosen model's own under a single split and the
  procedure row (below) under nested cross-validation;
- `chosen_on_its_evaluation_parts`: under nested cross-validation, the chosen model's own row,
  which the dashboard calls *chosen on the rounds' average*;
- `not_chosen` for a model that competed and lost, `not_competing` for a permutation control or a
  model left out of the competition, and `no_choice` where the experiment chooses nothing (a
  clustering read on everyone, or kept models applied).

The evaluation set chooses nothing. Under a single split, the chosen model's score on it estimates
how that model does on people like these it has not seen; under nested cross-validation that
estimate is the procedure's row (each round's choice scored on that round's evaluation fold), since
every fold helps choose in another round. That row is `overall_choice@rounds`, which the dashboard
calls *the procedure: choose, then test*. The chosen model's own row is scored on the people who
chose it (each evaluation fold is the model-selection fold of another round), so it flatters the
choice in expectation, though on a given split it can also read lower. The model an experiment
keeps under nested cross-validation is trained once more on every fold and has no untouched people
of its own. The experiment's estimate for it is that of the procedure that made it: for the model chosen
overall, the procedure row; for any other model, that model's own row, provided you did not pick
it because that row read well.

In the demo's nested experiment, `hgb_steps` was chosen with a mean AUROC of 0.67 over the rounds'
model-selection folds. On the evaluation folds it scored 0.62, the lowest of the three models, and
the procedure row 0.63: rounds 0 and 4 chose `logreg_steps_hr`, rounds 1 and 2 `hgb_steps`, and
round 3 `logreg_steps`. Reporting `logreg_steps` instead because its row reads higher, 0.65, would
be a choice made on the evaluation folds, and its 0.65 would then be flattered. In the single-split
experiment, `logreg_steps` was chosen with 0.61 on the model-selection set and scored 0.64 on the
evaluation set.

## The trivial baseline, and the differences between models

**A trivial baseline reads no input and predicts from the training labels alone** (each group's
share, the mean or median value) or at random; a model that does not clearly beat it has not shown
that its inputs say anything about the label. For a clustering, random clusters are a check that the scores
behave, not a level to beat. A model reading age and sex alone is not a trivial baseline but a model
like any other, which asks whether the wearable data add anything beyond those two
([study design](study-design.md#keeping-the-evaluation-honest)). The demo's baseline, `dummy_prior`,
gives everyone the training people's share of each group, so its AUROC is 0.50 whoever is drawn,
and its interval is a single point.

How a model compares with the baseline, or with another model, is read from their difference
measured on the same people. `paired.parquet` holds, for every two models of an experiment and
every score, the second model's score minus the first's on the people both score, with an interval
in which both are scored on the same re-drawn people
([Experiment protocols](models/protocols.md#paired-differences) says how). A permutation control
has no paired rows. The Results tab does not show them: they are read from the file, or in Python
as `read_experiment(...).paired`. In the demo's nested experiment, `logreg_steps` scored 0.15 above
the baseline (interval −0.01 to 0.29), `logreg_steps_hr` 0.14 above it (−0.01 to 0.30) and
`hgb_steps` 0.12 (−0.05 to 0.27).

An interval of a difference that excludes zero shows a difference on people like these, with the two
trained models as they are. It is not a test of one way of learning against another, which would
also need the variation between training runs, and under nested cross-validation it is narrower
than it should be, for the reason the next section gives. RISE UP marks no difference as
significant.

## The two intervals

Each score in leaderboard (b) that is computed from the people's predictions has an interval
(`ci_low` and `ci_high`; the Results tab's columns *interval from* and *to*). A criterion a model
reports itself, such as a clustering's silhouette, has none, and neither has a summary over several
seeds. Under nested cross-validation the Results tab shows a second interval beside the first, the
corrected interval across the rounds (its columns *across the parts from* and *across the parts
to*). They answer different questions.

The interval is the range a score would plausibly take with other people like these: RISE UP draws
the people of each fold again, with replacement, as many times as the spec's `bootstrap.n` says
(1,000 in a spec the dashboard writes), scores each draw, and keeps the middle 95 %; the trained
models stay as they are. So it leaves out how the score would move with another training run, and under nested
cross-validation, where each fold also trained the other rounds' models, it is narrower than it
should be, most of all near chance.

Under nested cross-validation the rounds are trained on overlapping people, so their scores are
not independent; the corrected interval across the rounds is a t interval over the rounds' scores
widened for that overlap (Nadeau and Bengio's correction, in Bouckaert and Frank's form for K-fold
cross-validation, with one repetition). It counts the variation between training runs, so it is
usually the wider; resting on the K scores alone (five, usually), it is an approximation and can
come out narrower. It is computed when the Results tab draws an experiment, from the folds' rows
the record holds, and no file stores it; `python -m riseup.run.experiment` and
`python -m riseup.run.leaderboard` print the scores of an experiment under nested
cross-validation without either interval. It is drawn for each model's score,
a clustering's AMI, ARI and cluster AUROC among them (and the AMI and ARI of a comparison with a
label file read part by part), not for a paired difference, and not for a criterion a model reports
itself. Experiment protocols describes
[how the people are drawn](models/protocols.md#the-interval-over-people) for the first interval,
and gives [the corrected interval's formula](models/protocols.md#the-corrected-interval-across-the-rounds)
and what its sources warrant.

<figure markdown="span">
  ![Each model of the demo's nested experiment, and the procedure's row, with its AUROC on the held-out folds and its two intervals.](img/results-intervals.svg)
  <figcaption>Each model of the models demo's nested cross-validation experiment, and the
  procedure's row, with its AUROC on the held-out folds (the mean of the five folds' scores, also
  printed on the right), its interval over people (blue) and its corrected interval across the
  rounds (red), as the Results tab computes them. The dashed line is chance.</figcaption>
</figure>

In the figure, `logreg_steps` scored 0.65, between 0.49 and 0.79 over people and between 0.51 and
0.79 across the rounds. The five folds' scores of `hgb_steps` lie close together, from 0.58 to
0.67, so its corrected interval, 0.55 to 0.68, came out narrower than its interval over people,
0.45 to 0.77. Neither interval says whether a model beats chance. The permutation control does,
for the one model it copies (read for the model that won the overall choice, its p-value is too
small); the procedure's row has none
([Experiment protocols](models/protocols.md#the-permutation-control)).

## The permutation control

The permutation control is the same model trained and scored again with the labels shuffled among
the people of each fold (under a single split, of each set), as many times as its draws. Its draws
should centre on chance: if they sit clearly above it, information about the labels is reaching
the model by a route other than its inputs, such as a person on both sides of a split; clearly
below points at a defect. It does not show whether a real model's score comes from the wearable
data rather than something they carry. Comparing the real model's score with the draws gives its
permutation p-value, which is how to read whether the model beats chance (with at least 99 draws
before one is reported).

RISE UP reads the draws in two ways, both kept in `record.json` and shown on the Results tab under
*Permutation controls*: whether their mean sits clearly off chance, which flags the control above
chance or below it, and the permutation p-value, the share of the trainings (the draws and the real
model's) that scored at least as well as the real model. With 20 draws the p-value cannot fall
below 0.048. [Experiment protocols](models/protocols.md#the-permutation-control) gives how each
reading is computed, and which parts of it are RISE UP's own.

The demo's single-split experiment has a control of 20 draws. Their mean AUROC was 0.57 on the
model-selection set and 0.51 on the evaluation set, and neither was flagged. Single draws ran from
0.11 to 0.81 on the evaluation set: on 12 people, chance alone moves an AUROC that far. Seven of the
20 draws reached the model's 0.64 on the evaluation set, so its p-value is (7 + 1) / (20 + 1),
0.38.

## The curves

*Each model in detail* draws one model's curves, on the people its scores are honest for: under a
single split the evaluation set, and under nested cross-validation each held-out fold, scored by
the model that never saw it, the five folds pooled.

- The ROC curve shows how well the scores rank the people of the group a high score points to
  above the others; the higher above the diagonal, the better.
- The calibration curve shows whether the predicted probabilities come true as often as they say:
  on the diagonal, a predicted 30 % happens 30 % of the time. People are put in bins of equal size,
  10 by default (the *Bins* slider goes from 3 to 20). A model that gives scores rather than
  probabilities has none. Like the Brier score, calibration depends on how common each group is,
  so the curve is drawn on the people the Brier score is computed on: everyone where they were all
  drawn from the population, the marked part where only that part was (the caption names it).
  Under a case-control answer it is not drawn, and the tab says why.
- For a regression, the plot of predicted against observed puts each scored person, or session, at
  their prediction and their observed value; on the diagonal the two agree.

Under nested cross-validation both curves pool the five folds, each scored by its own round's
model, so they mix five models' predictions. The AUROC in the table is the mean of the five folds'
AUROCs, so the area under the ROC curve can differ a little from the table's number: for the demo's
`hgb_steps`, 0.60 under the pooled curve against 0.62 in the table.

## Scores that depend on how the people were recruited

For a classification, some scores move with the share of each group among the people scored: the
log loss, the Brier score, accuracy, precision, F1 and the AUPRC. For a regression, R² and the
skill move instead with the spread of the observed values. The Sampling step of
[study design](study-design.md#sampling) asks how the people were recruited. A classification's are
computed only on people drawn from the population, and under a case-control answer not at all: a
spec that names one is refused before anything is trained. A regression's are computed on the
people drawn from the population where the study names some, and otherwise on everyone, with a
note that they describe this dataset's spread.

## Clusters, and comparing them with a label

A clustering puts people in clusters without reading any label. A clustering of everyone, the
demo's (protocol `descriptive`), is fitted and read on the same people, so its clusters describe
these people and say nothing yet about new ones. The Results tab shows, under *The clusters*:

- *How many people each model put in each cluster*: exact counts, where a cluster's number is only a
  name, so cluster 0 of one model is not cluster 0 of another;
- *How well separated the clusters are*: each model's own label-free criteria, among them the
  silhouette. A clustering puts each person (or session, or occasion, as the question's level says)
  in a cluster, their windows' inputs averaged into one row; the silhouette compares each one's
  average distance to the others of its own cluster with that to the nearest other cluster, from −1
  to 1, and averages over them, higher for tighter and better separated clusters (Rousseeuw 1987,
  pp. 55–56 and 59). The demo's k-means scored 0.61;
- *The clusters compared with a label*: how far a label file's categories and the clusters divide
  the same people alike, for any label file of categories on the dataset.

Agreement with a label is read by two scores corrected for chance, each read once per person, in the
cluster most of their sessions or occasions fall in (where the question scores people, their one
cluster), so that one person's sessions agreeing with each other is not taken for agreement with
the label. The adjusted mutual information (AMI) is the mutual
information between clusters and categories, less what chance would give, over an upper bound of it
less the same (Vinh, Epps and Bailey 2010, eq. 3, p. 2845). RISE UP uses scikit-learn's default form
(`average_method="arithmetic"` in scikit-learn 1.9.0), whose upper bound is the mean of the two
entropies: one of the four normalisations Vinh, Epps and Bailey
list, none of which they recommend over the others for the AMI. The adjusted Rand index (ARI) counts
the pairs of people both divisions put together or keep apart, corrected so that its expected value
is 0 when the two divisions are drawn at random with their numbers and sizes of groups fixed; it is
at most 1 and can be negative (Hubert and Arabie 1985, pp. 197–198, eq. 5, who call it "the
corrected Rand index"). Both depend on how common each category is, so they are read only where the
label file's people were drawn from the population. Where they were chosen by category, as in a
case-control study, the comparison reads instead what sampling by category leaves unchanged: each
category's spread over the clusters, and each cluster's odds ratio of every category against a
reference category, (a × d) / (b × c), where a and b count the category's people in the cluster
and in the other clusters, and c and d the reference category's. Its interval is not drawn from
the people again: it is computed from the four counts on the logarithm of the odds ratio,
log OR ± 1.96 × √(1/a + 1/b + 1/c + 1/d) at the default 95 % (SciPy's `odds_ratio` with
`kind="sample"`), and no odds ratio is given where one of the counts is 0.

A clustering of everyone reads no label file when it runs, so it never says how anyone was chosen.
`python -m riseup.run.compare_clusters`, and the Results tab's *Compare these clusters with this
label file, and keep the result*, read a finished clustering against a label file chosen afterwards
and ask how that file's people were chosen. The comparison is its own record,
`analysis/cc-<16 hex>/record.json`. It chooses nothing, refits nothing and changes nothing in the
experiment's record; the command prints no score, so its scores are read on the Results tab, under
*Comparisons kept for this experiment*, or in Python with
[`riseup.experiments.read_cluster_comparison`](../reference/api/read_cluster_comparison.md). On the
demo, the k-means clusters compared with `lifestyle` gave an AMI of 0.66 (0.50 to 0.89) and an ARI
of 0.69 (0.48 to 0.93) on its 60 people, and the random clusters 0.01 for both.

## The kept model, and applying it

Each experiment keeps a trained copy of each model: under a single split the model refitted on the
training and model-selection sets (or, where the spec turns the refit off, the model trained on the
training set), and under nested cross-validation the final round, trained on every fold. A model
fitted under several seeds keeps the copy of the first seed listed, never the best one. A
permutation control keeps none, nor does a Ward clustering, which can assign only the people it was
fitted on. The copy is a folder under `runs/` holding the model's weights and
its record of purpose, `kept.json`: the question it answers, the inputs it reads, its learner and
setting, how it decides (the cut-off, where one was kept, and how its windows make one score), the
normalisation a network learned, a checksum of each weights file, and where it came from (the
experiment's protocol, the split, the dataset's `Acronym` and the code's version). The Results tab
shows it under *The kept model*, with the file itself in *Its record of purpose (kept.json)*.

`python -m riseup.run.apply` applies a kept model to a dataset folder, naming it as
`<experiment id>/<model>`. It builds the model's windows from the folder's own coverage table,
without a label file or a split, and writes the model's predictions; where the folder holds the
question's label file, it also writes each labelled window's prediction beside its label. It
refuses what would make the model's numbers mean something else: other windows or another level, a
feature set that is missing or was computed with other settings or columns, a group the folder's
labels lack. The model decides at the cut-off it was kept with, never chosen again on the folder it
is applied to.

Whom the model may be scored on depends on whose folder it is, and RISE UP tells a model's own
cohort by the `Acronym` in the folder's `dataset_description.json` alone: a folder with the kept
record's `Acronym` is the model's own cohort. RISE UP does not compare the people: a folder holding
people the model was trained on under another `Acronym` is scored as another cohort, and its scores
are then flattered. Whether a folder really holds other people is yours to check.

- On its own cohort, a model kept by a single split is scored only on that experiment's evaluation
  set, since everyone else helped choose or train it. A model kept under nested cross-validation
  scores nobody, since its final round was trained on every fold: the experiment's estimate for
  it is that of the procedure that made it (the procedure row for the model chosen overall, and for
  any other model its own row, provided you did not pick it because that row read well). A model
  kept by a clustering of everyone scores nobody either.
- On another cohort everyone labelled is scored, as an external check. `--representative` then says
  how that folder's people were recruited (`none`, a number chosen for each group; `all`, drawn from
  the population), which decides whether the scores depending on how common a group is are read.
- Without the question's label file, the folder gets predictions only, which nothing checks.

When it finishes, the command prints the model's scores over the people the rules above allow,
each with its interval over people, or why nobody is scored. It writes `runs/apply-<16 hex>/` in
the folder it applies to: `predictions.parquet`, `scored_rows.parquet` where there are labels, and
`manifest.json`, which records the kept model, the rule it decides by and the counts; the scores
are computed from those files, and
[`riseup.experiments.read_application`](../reference/api/read_application.md) reads them in Python.
To have kept models scored in an experiment record, with paired differences between them, apply
them in an experiment whose protocol is `apply` ([Experiment protocols](models/protocols.md)): each
of its models names a kept model, as in `{"kept": "<experiment id>/logreg_steps"}`, and its record
holds leaderboard (b) on the people the rules above allow. The dashboard applies no model.

On its own cohort a kept model adds no new evidence. Applied to the models demo, the single-split
experiment's `logreg_steps` is scored on that experiment's 12 evaluation people, and its AUROC is
the experiment's own, 0.64, as coarse as any score on 12 people. A score on another cohort is the
new evidence an application can give.

## Reading across experiments

Every experiment asking one question is gathered in its task folder, and the task view reads them
together: one row per model (a learner with its inputs), per protocol and selection score, with its best
score on the model-selection set across the experiments, the setting and experiment it came from,
and how many distinct settings the model has tried on the question in total. That count is shown
because every setting tried adds to the optimism of the best: a model that tried 50 settings has had
50 chances to look good on the model-selection set. Scores of two protocols or two selection scores
are never compared, and permutation controls are listed after the models, never ranked among them.
The Results tab shows the task view under *Every model tried on this question*;
`python -m riseup.run.leaderboard` prints it with each experiment's choice, and
[`riseup.experiments.task_view`](../reference/api/task_view.md) and
[`riseup.experiments.experiments_view`](../reference/api/experiments_view.md) return the two tables.
The task view's scores are all on model-selection sets, so they rank the models tried; how well a
model does is read in its experiment's leaderboard (b). Running several experiments on one split
and keeping the one whose leaderboard (b) reads best is choosing on the evaluation set
([study design](study-design.md#keeping-the-evaluation-honest)).

## The Results tab

The tab reads what experiments recorded; it runs no experiment and applies no model, and from a
clustering it can start a comparison with a label file. Its sections, in order:

- *Question* and *Every model tried on this question*: the task folder and its task view;
- *Experiment* and *What this experiment found*: the choice and the procedure row, the cut-off
  each model was scored at where one was used, every score the spec reports with its interval (and,
  under nested cross-validation, the corrected interval beside it) and the trivial baseline's row
  shaded, then *Permutation controls* (or the line *No permutation control was run in this
  experiment*), and leaderboard (a) in *Every setting each model tried, on the model-selection
  set*;
- *People with more than one label* (or *number*), where some hold more than one;
- *Each model in detail*: a model's curves and *The kept model*; for a clustering, *The clusters*
  in its place, with the comparisons;
- *Where this experiment's files are*.

The [dashboard guide](dashboard.md) walks through the tabs.

## From a terminal or Python

`python -m riseup.run.experiment` prints leaderboard (b), the choice, the controls' readings and the
p-values when it finishes. Three commands read what experiments recorded:

- [`python -m riseup.run.leaderboard`](../reference/commands/leaderboard.md) prints a question's task
  view and its experiments' choices;
- [`python -m riseup.run.compare_clusters`](../reference/commands/compare_clusters.md) compares a
  clustering with a label file and records the comparison;
- [`python -m riseup.run.apply`](../reference/commands/apply.md) applies a kept model to a dataset
  folder, and prints its scores.

In Python, the functions of `riseup.experiments` read the records:
[`list_experiments`](../reference/api/list_experiments.md) and
[`read_experiment`](../reference/api/read_experiment.md) (the record's tables, among them `results`,
`paired` and `trials`), [`headline`](../reference/api/headline.md) (leaderboard (b)'s rows for one
score), [`recorded_task_nodes`](../reference/api/recorded_task_nodes.md) (the task folders), and
[`list_cluster_comparisons`](../reference/api/list_cluster_comparisons.md) with
[`read_cluster_comparison`](../reference/api/read_cluster_comparison.md);
[`apply`](../reference/api/apply.md) applies a kept model, and
[`read_application`](../reference/api/read_application.md) reads an application's scores back.
The corrected interval across the rounds
is not among them: for an experiment's scores, only the Results tab computes it.

## An example

The models demo is a dataset of 60 invented people in two groups, with four experiments on it. These
commands make it and run the experiments, from a folder holding the four example specs
[group-nested.json](examples/group-nested.json),
[group-single-split.json](examples/group-single-split.json),
[lifestyle-clusters.json](examples/lifestyle-clusters.json) and
[symptom-regression.json](examples/symptom-regression.json). On an Apple M4 Pro the two
experiments on `group` take about 45 and 40 seconds, and the other two a few seconds each:

```bash
python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
python -m riseup.run.labels --data-root riseup-demo-models --labelling lifestyle --column lifestyle --mode session
python -m riseup.run.labels --data-root riseup-demo-models --labelling symptom_score --column symptom_score --mode session --kind value
python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
python -m riseup.run.experiment --data-root riseup-demo-models --experiment symptom-regression.json
```

Then read what they found. An experiment's id differs on every new build, so the code finds each
experiment by what it is rather than by its id. The question of `group` has two experiments, one
under each protocol:

```python
>>> from riseup import experiments
>>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
>>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
>>> view = experiments.experiments_view("riseup-demo-models", node)
>>> print(view[["protocol", "chosen", "score"]].sort_values("protocol").round(2).to_string(index=False))
    protocol       chosen  score
   nested_cv    hgb_steps   0.67
single_split logreg_steps   0.61
```

The scores are each choice's on the model-selection sets. Leaderboard (b) of the nested experiment
gives each model's AUROC on the evaluation folds, with its interval over people, and the procedure
row last; the column `rung` names each model as the spec's `rungs` name it:

```python
>>> nested = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
>>> found = experiments.read_experiment("riseup-demo-models", nested)
>>> stratum, rows = experiments.headline(found.results, metric="auroc")
>>> print(rows[["rung", "choice", "value", "ci_low", "ci_high"]].round(2).to_string(index=False))
                 rung                         choice  value  ci_low  ci_high
             baseline                     not_chosen   0.50    0.50     0.50
         logreg_steps                     not_chosen   0.65    0.49     0.79
      logreg_steps_hr                     not_chosen   0.64    0.49     0.80
            hgb_steps chosen_on_its_evaluation_parts   0.62    0.45     0.77
overall_choice@rounds                         chosen   0.63    0.47     0.78
```

The paired differences against the trivial baseline, each model's AUROC (`rung_b`) minus the
baseline's (`rung_a`) on the same people:

```python
>>> paired = found.paired
>>> pooled = paired[(paired["fold"] == "all") & (paired["metric"] == "auroc") & (paired["rung_a"] == "baseline")]
>>> print(pooled[["rung_b", "value", "ci_low", "ci_high"]].round(2).to_string(index=False))
         rung_b  value  ci_low  ci_high
   logreg_steps   0.15   -0.01     0.29
logreg_steps_hr   0.14   -0.01     0.30
      hgb_steps   0.12   -0.05     0.27
```

Each interval reaches below zero (−0.01, −0.01 and −0.05), and under nested cross-validation these
intervals are too narrow besides. Next, compare the
clusters with the label file `lifestyle`, whose people were drawn from the population, and apply
the single-split experiment's kept model to the demo itself; the cards of
[`compare_clusters`](../reference/commands/compare_clusters.md) and
[`apply`](../reference/commands/apply.md) show each command's output:

```bash
python -m riseup.run.compare_clusters --data-root riseup-demo-models --experiment-id <experiment id> --labelling lifestyle --sampling population
python -m riseup.run.apply --data-root riseup-demo-models --kept <experiment id>/logreg_steps
```

The comparison's scores are in its record, found by the label file it read:

```python
>>> import pandas as pd
>>> kept = experiments.list_cluster_comparisons("riseup-demo-models")
>>> records = [experiments.read_cluster_comparison("riseup-demo-models", c) for c in kept]
>>> record = next(r for r in records if r["labelling"] == "lifestyle")
>>> scores = pd.DataFrame(record["scores"])
>>> print(scores.loc[scores["fold"] == "all", ["rung", "metric", "value", "ci_low", "ci_high"]].round(2).to_string(index=False))
        rung metric  value  ci_low  ci_high
kmeans_steps    ami   0.66    0.50     0.89
kmeans_steps    ari   0.69    0.48     0.93
      random    ami   0.01   -0.01     0.11
      random    ari   0.01   -0.02     0.15
```

Open `riseup-demo-models` on the dashboard and the Results tab offers the same three questions, with
both intervals for each model of the nested experiment, as in the figure above.

## Where to go next

[Experiment protocols](models/protocols.md) describes who trains, chooses and is scored under each
protocol, and how both intervals and the permutation p-value are computed. The command cards of
[`leaderboard`](../reference/commands/leaderboard.md),
[`compare_clusters`](../reference/commands/compare_clusters.md) and
[`apply`](../reference/commands/apply.md) describe every option. The
[experiment spec](../reference/experiment-spec.md) lists every field an experiment reads.

## References

Bouckaert RR, Frank E (2004). Evaluating the replicability of significance tests for comparing
learning algorithms. In *Advances in Knowledge Discovery and Data Mining*, Lecture Notes in
Computer Science, Springer, pp. 3–12.
[doi:10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3)

Hubert L, Arabie P (1985). Comparing partitions. *Journal of Classification* 2:193–218.

Nadeau C, Bengio Y (2003). Inference for the generalization error. *Machine Learning*
52(3):239–281. [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)

Rousseeuw PJ (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster
analysis. *Journal of Computational and Applied Mathematics* 20:53–65.

Vinh NX, Epps J, Bailey J (2010). Information theoretic measures for clusterings comparison:
variants, properties, normalization and correction for chance. *Journal of Machine Learning
Research* 11:2837–2854.
