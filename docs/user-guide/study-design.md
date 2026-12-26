# Study design

Study design is the step between the [features](features.md) and the models: before any model is
chosen, a study states its question. It says what is to be predicted or grouped, from which windows
of the recordings, whether a result describes a person or a recording session, which people are
used for what, and how they were recruited. In the dashboard these are the six steps of the
**Study design** tab; from a terminal or Python they are written into an experiment's *spec*, the
file that says what an experiment does. This page explains why each choice is made before any model
is fitted, what each one means and which files hold the answers, and ends with an example you can
run.

## Why the question comes first

A score can be trusted to describe new people only if nothing about the study was chosen by looking
at it. Suppose a study tries several ways of grouping its participants, three window lengths and a
dozen models, and reports the combination that scored best. Part of that best score is luck that the
choosing picked up, and the next study will not find it again. Fixing the question first, and
choosing between models on people kept apart for that purpose, keeps the luck of the choice out of
the score that is reported.

The second danger is *leakage*: information reaching a model that it could not have in real use.
Kaufman et al. (2012) define leakage as "the introduction of information about the data mining
target that should not be legitimately available to mine from" (abstract, p. 15:1), note that it
leads to overestimating how well a model performs (p. 15:2), and count among its routes design
decisions such as choosing a model and tuning its settings (section 3.4). With repeated recordings
of the same people, one leak is easy to make: one person on both sides of the evaluation. A model
fitted on some of a person's weeks and evaluated on their other weeks can recognise the person,
whose daily rhythm it has already seen, rather than the condition it was meant to detect. Saeb et
al. (2017) compared splitting records at random with splitting them by person. On a public
smartphone dataset of 30 people performing six activities, the random split gave an error of about
2 % however many people it used, while the split by person gave 27 % with 2 people, falling to 9 %
with all 30 (section "Human activity recognition"). On simulated data, where the true error was
computed by testing each trained model on a new dataset, the split by person came close to it and
the random split "massively underestimated" it (section "Simulated clinical prediction"). Of the 62
published studies they reviewed, 28 had split at random (section "Systematic review").

The third reason is a fair comparison. Every model of a study is fitted on the same windows of the
same people, chosen once on this tab, so a difference between their results comes from the models
and not from how the recordings were cut.

## The big picture

The Study design tab asks six questions in the order a study is designed, one step on screen at a
time, each named on the tab's step bar: Analysis, Labels, Windows, Level, Split and Sampling. The
answers together are the study's question, which the experiment's spec records and the **Models**
tab then answers with the models you choose. In the diagram the six steps run from left to right.
Three kinds of file feed the steps that read them, each explained in its step below: a label file
(what is known about each person), a feature set (the features computed for one setting of the
windows) and a split (which people are used for what).

```mermaid
flowchart LR
    LF["Label files"] --> L
    FS["Feature sets"] --> W
    SP["Splits"] --> S
    A["Analysis"] --> L["Labels"] --> W["Windows"] --> V["Level"] --> S["Split"] --> R["Sampling"]
    R --> Q["The question<br/>in the experiment's spec"]
    Q --> M["Models tab:<br/>the experiments"]
```

A label file and a split can be made on the tab itself, in the step that reads them, or by a
command; a feature set is made on the Preprocess tab, under Features, or by its own command. Once
every step is answered, the tab shows the study as a summary, a line per step, which you can check
against your plan and adapt for a methods section.

## The six choices

### Analysis

The kind of answer a study is after decides the rest of its design: whether it needs labels, what
one result is, and how results are judged. So the first step asks which analysis you want to run.
The tab lists the analyses in two groups, by whether their models learn from labels:

| Analysis | What it does | Why it matters | Learns from labels |
|---|---|---|---|
| Classification | tells apart groups of people or recording sessions, such as clinical cases and healthy controls; the model learns from people whose group is known and is judged on people it has never seen | it tests whether rest-activity patterns carry a signature of a diagnosis or a clinical condition | yes |
| Regression | gives a number for each recording session, such as a depression rating-scale total | it estimates severity on a continuous scale, so a model can tell mild from severe | yes |
| Clustering | finds clusters of people or recording sessions whose wearable data are alike, such as distinct rest-activity profiles; the clusters can then be compared with labels | it can suggest subgroups that diagnoses do not capture | no, but a label file can judge its clusters and choose between models |

Beneath each analysis the tab says whether it is ready on this dataset and, if it is not, what it
still needs, such as a label file of categories, a label file of numbers or a split, each made in a
later step. The tab also lists online novelty detection, which is under development.

### Labels

A model can only be taught, or judged, against something known about each person from outside the
wearable data. That is a *label*: a diagnosis, how their mood was while they wore the device, a
score on a rating scale. A label is either a *category*, one of a fixed set of values such as
`case` and `control`, or a *number*. Labels are kept in *label files*, one per label, under
`labels/` in the dataset folder. A label file gives a label either to each recording session (a
session-mode file) or to periods of dates (a span-mode file, for a label that starts and ends on
known dates, such as an illness episode). The file calls a category a *state*, in its column
`label_state`. The tab makes a label file from a column of the participants file, or takes a file
of your own; from a terminal, [`python -m riseup.run.labels`](../reference/commands/labels.md) does
the same. [The outcome tables](tables/outcome-tables.md) page describes every column of a label
file.

A classification tells apart *groups*. Each category you pick is a group of its own, unless you put
it together with others under one name: *patients* for bipolar disorder and depression, say.
A category you do not pick is left out of the question: the windows it labels are not in the
analysis, and they are not counted in another group. With two groups, you also say which one a high
score points to, since the model gives each person, or each session, a score that is read that way.
Where a result must be placed in one group, a *cut-off* on that score does it; where the cut-off
comes from is chosen on the Models tab.

A regression reads a label file of numbers, one per recording session. A clustering first asks
whose recordings are put into clusters: everyone's, or only those of the people holding categories
you pick from a label file. A clustering model is never told anyone's label while it learns. With a
label file, though, its categories also judge the clusters, and the score that chooses between
clustering models, which you pick on the Models tab, can be one that reads them. Comparing the
clusters with other label files afterwards chooses nothing.

### Windows

Models compare like with like: each reads stretches of the same length from every recording, so a
person recorded for a month and one recorded for a year are read the same way. These stretches are
*windows*: whole days cut from each person's recording, seven days long, say, with a new one
starting every day. This step asks where the windows' settings come from. You can take the windows
of a *feature set*, the folder of features RISE UP computed for one setting of the windows (the
[Features](features.md) page explains them), or set the windows yourself: the resolution (how often
the signal has a value, every hour for instance), the window's length in days, the number of days
between the starts of two windows, and the longest run of missing days a window may bridge.

Inside a window, a model reads either the signals themselves or the features of a feature set;
which one is chosen for each model on the Models tab. A model can read a feature set only if the
study's windows are that set's: taken from it, or set by hand to the same settings, in which case
the tab names the feature sets that match. The tab also says how many windows the settings give on
the dataset, and that a person with no window stays in the split but gets no result.

### Level

Models score windows, but a study's question is about people or recording sessions. So what a
model finds in a person's or a session's windows is combined into one *result*: in a
classification, an average of the probabilities the model gives each group; in a regression, the
mean of its numbers; in a clustering, the cluster in which the model puts the mean of each feature
over the windows. It is the result that is judged against the label (or, in a clustering, compared
with it), not the single window. In a classification or a regression designed on the tab, each
person also counts the same in fitting, however many windows they have. The level says what a
result describes, and the tab offers the levels the label file allows:

- **Per person**: all of a person's windows give one result. Each person must then hold one label
  throughout. Where someone's sessions fall in two groups, the tab refuses the level at once and
  offers ways out: results per recording session instead, where the label file allows them;
  putting their categories together in one group; or a label file of your own with one category per
  person, chosen by a rule you can state in your methods.
- **Per recording session**: each session gives its own result, judged against its own label.
  It is offered where the label file is in session mode. A person with several sessions counts once
  per session in the results. On the Results tab each score comes with an *interval*, a range that
  shows how sure the score is, found by resampling the people scored with each person's sessions
  kept together, so it allows for that.
- **One level, stated**: a regression's results are per recording session, since a number in its
  label file describes one session, and a span-mode label file's results are per person; the tab
  then states the level rather than asking.

A third level, per *occasion*, scores together the recording sessions that one row of the
participants file describes, where a label file groups them so (in its column `occasion_id`). It is
written in the experiment's spec; the tab does not offer it.

### Split

A model is developed on some people and evaluated on others, so that its results describe people it
has never seen. A *split* fixes which people are used for what, in three sets: models learn from the
*training set*, the best model is chosen on the *model-selection set* (often called the validation
set), and it is evaluated on the *evaluation set* (the test set). Usually the split deals people
into *folds* of about equal size and makes the sets from whole folds; split by shares instead, it
makes the three sets directly and has no folds, so it serves Hold-out only. A split file holds one
row per person, so all of a person's recordings sit in one set, and under Hold-out and Nested
cross-validation no model is evaluated on someone it learnt from. This is the split by person that
Saeb et al. (2017) require of a model meant to be used on new people (section "Introduction").

The step then asks how the dataset is used, by one of three designs:

- **Hold-out**: people are split once into the three sets. Models learn from the training set, the
  best is chosen on the model-selection set and learns again from both (unless its cut-off is
  chosen on the model-selection set too), and it is evaluated once on the evaluation set. Simple,
  but on a small dataset the evaluation set is small and its results uncertain.
- **Nested cross-validation**: in each round one fold is the evaluation set, models are chosen on
  another fold (or by cross-validation over the remaining folds) and learn from the rest, and the
  best learns again from every fold but the evaluation set. The rounds rotate until everyone has
  been evaluated once. A final model then learns from everyone and is kept. The rounds measure the
  whole procedure, the search and the fit, on people it has not seen, each time with fewer people
  than the final model learns from; they are the estimate of how well that procedure does. Each
  round repeats the whole search for the best model, so it costs a search per fold, but everyone is
  evaluated.
- **Describe**, for a clustering only: everyone is put in clusters at once and nobody is held out,
  so the clusters describe these people only. The number of clusters is the one you give on the
  Models tab, and comparing the clusters with labels shows how well they match on these same people
  without testing them.

Plain cross-validation, which chooses a model's settings and estimates its error on the same folds,
is not offered. Varma and Simon (2006) showed why. On simulated data of 40 samples by 6,000
features, with no real difference between the two groups and so a true error of 50 %, they tuned
two classifiers (shrunken centroids and a support vector machine) by cross-validation; the
cross-validated error of the tuned classifiers averaged 37.8 % and 41.7 % (section "Results",
Table 1). They concluded that every step, tuning included, must be repeated inside each loop, and
that nested cross-validation, which does so, "provides an almost unbiased estimate" of the true
error (abstract). Under Hold-out and Nested cross-validation the split is drawn once, so how much a
result depends on who fell in which set or fold is not measured.
[Experiment protocols](models/protocols.md) gives the method behind each design.

The tab lists the dataset's splits that suit the design, draws a new one, or saves a split of your
own from a file (a split by site or by period is made that way); from a terminal,
[`python -m riseup.run.split`](../reference/commands/split.md) does both. A split you draw can be
balanced on a label file, which spreads each category's people evenly over the folds and keeps
every group in every fold where its numbers allow, or on a participants column such as sex. Once a
split is chosen, the tab shows how your groups spread over it, warns where a group has fewer than
10 people in a set or fold, and says when a group missing from a set or fold would make the study
refused when it is planned. The 10 is RISE UP's own rule of thumb for drawing your attention to a
small group, not a published threshold, and the warning refuses nothing.

A split is *frozen* when it is saved: RISE UP records fingerprints of who is in which fold and set
beside the file, and refuses a split file that no longer matches them. A saved split is meant to
stay as it is, so that a result made with it can say exactly which people it used: a different
split takes a new name, unless you replace the saved one under the same name (the command's
`--overwrite`), which keeps the old record beside it. A split can also set people aside for
*pre-training*, in which a model first learns the patterns of recordings without labels, before it
is adapted to a question. People set aside so are in none of the three sets: the questions designed
here read only the people held out from pre-training, which, in a split drawn with RISE UP's default
settings, is everyone.

### Sampling

Some scores depend on how common each group is among the people evaluated. A study that recruited
50 patients and 50 controls has half its people ill, whatever the share in a clinic, and a score
that moves with that share describes the recruited mix, not the clinic. So the last step asks how
the people in the dataset were recruited; it is asked only of a study that reads a label file. Two
answers are always offered: a number chosen for each group, as in a case-control study (patients
and healthy controls, say), or drawn from the population the question is about (everyone attending
a clinic, say). Where the split has a column that can mark some people, a third answer says that
only the people it marks were drawn that way.

For a classification, the scores that depend on how common each group is are computed only for the
people drawn from the population, and so not at all for a case-control study. They are:

- the log loss and, with two groups, the Brier score, which measure how far the predicted
  probabilities are from what happened;
- accuracy, precision and F1, which score the groups the results are placed in;
- with two groups, the area under the precision-recall curve (AUPRC), which measures how well high
  scores pick out the people of the group a high score points to.

The area under the ROC curve (AUROC), which measures how well the scores rank the people of one
group above the others, does not depend on how common each group is, and is computed whatever the
answer. A clustering's agreement with its label file (the adjusted mutual information and the
adjusted Rand index, which measure how well the clusters match the categories beyond chance)
depends on how common each category is too, and follows the same rule. A regression's R² and skill
(the share of a trivial baseline's error that the model removes) depend instead on how widely the
numbers spread. They are computed on the people drawn from the population: everyone, with the
second answer, or the people the split marks, with the third. With the first answer, or where the
split marks none of the people scored, they are computed on everyone, with a note that they
describe this dataset's spread, not a population's. For each analysis, the tab says what each
answer changes, and
[Reading the results](results.md#scores-that-depend-on-how-the-people-were-recruited) says what an
experiment does with these scores.

## Keeping the evaluation honest

RISE UP guards against the mistakes its files let it see. A split file holds one row per person, so
a person cannot sit in two sets. Hold-out and Nested cross-validation choose between models, and
each model's settings, on people the model did not learn from and is not evaluated on, and plain
cross-validation is refused. A frozen split whose file has changed is refused. A *covariate*, a
dated fact from outside the recording such as a weight, is read as it stood strictly before the
first day of the window it is paired with, and an experiment refuses a covariate made of the same
records that decide who belongs to each group, unless the covariate is exempted with a stated reason
([the outcome tables](tables/outcome-tables.md#the-covariates-table) give both rules). And results
per person, where someone holds two groups, are refused rather than one of the groups being taken
silently.

What the files do not say, RISE UP cannot see. If the cases were recruited in winter and the
controls in summer, wore another model of device, or took the device off more often when unwell, a
model can tell the groups apart by the season, the device or the gaps, and score well for a reason
that has nothing to do with the condition. Nor can RISE UP know whether a label is right, or how
many designs, such as other groupings or window lengths, were read against the same evaluation set
before one was kept: each is a separate experiment to it, and keeping the design whose evaluation
scores looked best brings back the luck described at the top of this page. The tab
helps you look: it shows how a participants column such as age or sex spreads over the split, lets
you balance a split on such a column, and suggests adding, on the Models tab, a model that reads age
and sex alone. If the models reading the wearable data do no better than that model, they have not
shown that the wearable data add anything beyond age and sex.

The study demo below was made to hold none of these traps. Its two groups have the same mean age, the
same mix of sexes and the same share of each value of `lifestyle`, a column of its participants
file. Its gaps in the data (charging the band every few days, showers, the odd night off the wrist)
are drawn the same way for everyone, and each of its four kinds of data problem (a band with no
pulse sensor, low adherence, a lost device, an early dropout) is given to one person of each group,
so missing data do not track the group. Only the effects it plants tell the groups apart. A real
study's data come with no such assurance.

## From a terminal or Python

The tab writes your answers into the experiment's spec as its question, and the Models tab adds
the models. From a terminal, you write the same spec yourself, as a JSON file, and run it with
[`python -m riseup.run.experiment`](../reference/commands/experiment.md).
[Experiments and models](experiments.md#from-a-terminal-or-python) shows how, and
[The experiment spec](../reference/experiment-spec.md#the-task) gives the fields of the question.

The files the question reads are made by commands: `python -m riseup.run.labels` writes a label
file, `python -m riseup.run.split` draws and freezes a split, and `python -m riseup.run.windowing`
computes a feature set. In Python,
[`riseup.preprocessing.write_label_file`](../reference/api/write_label_file.md) writes a label file
from a table you made, and [`riseup.preprocessing.freeze_split`](../reference/api/freeze_split.md)
freezes a split you drew yourself;
[`riseup.preprocessing.read_labelling`](../reference/api/read_labelling.md) and
[`riseup.preprocessing.read_frozen_split`](../reference/api/read_frozen_split.md) read them back,
checking each file as they read it.

## An example

The study demo holds 20 invented people who wore a wristband in daily life for up to 24 weeks, ten
in the group `case` and ten in `control`, their recordings cut into four-week sessions, 112 in all.
Its participants file has a column for each label: `group`, `mood_state` (`episode` or `well`, at
the end of each session) and `symptom_score` (a number). Make the demo, write a label file from
each of the three columns, and draw a split balanced on `group`:

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score --mode session --kind value
python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 --stratify-labelling group
```

Each command takes a few seconds on an Apple M4 Pro: about 3.5 seconds to make the demo, and 2 for
each of the others. The first label command prints:

```text
…
labelling      : labels/group.parquet, session mode
state          : group
…
participants   : 112 row(s) of 20 participant(s) read
label file     : 112 label row(s), 2 state(s)
  case                                         56 row(s),    10 participant(s)  (Case (synthetic))
  control                                      56 row(s),    10 participant(s)  (Control (synthetic))

wrote labels/group.parquet (sha256:…) and its entry in labels/_CATALOGUE.json
```

`group` gives each of the 112 sessions its person's group, and the file's fingerprint follows
`sha256:`. Nobody's group changes, so a classification of `group` can give results per person or
per recording session. `mood_state` is different: the second command reports 13 sessions in
`episode`, held by 5 people who also have sessions in `well`. A classification of `mood_state` per
person is refused at once on the tab, with its ways out. The split command prints:

```text
…
participants   : 20
draw           : seed 0 (default), held-out fraction 1 (default), pre-training selection fraction 0 (default)
  pretrain_fit     : 0
  pretrain_select  : 0
  pretrain_held_out: 20
outer folds    : 5 over the held-out participants, dealt (default) (fold 0: 4, fold 1: 4, fold 2: 4, fold 3: 4, fold 4: 4)
task sets      : fit=2-4,select=1,evaluate=0 (the default mapping) (default)
balancing      : labels/group.parquet, label_source_version sha256:…
balance on labels/group.parquet (held-out participants per fold):
  case                                : 2, 2, 2, 2, 2
  control                             : 2, 2, 2, 2, 2

split 'by_group_5folds': assignment …, folds …, task sets …
record         : splits/by_group_5folds.frozen.json
```

Nobody is reserved for pre-training: all 20 people are held out from it. They are dealt into five
folds of four, two of each group in every fold, since the split is balanced on `group`. Fold 0 is
the evaluation set, fold 1 the model-selection set and folds 2 to 4 the training set (the `task
sets` line), so the same split serves Hold-out, with 12, 4 and 4 people, and Nested
cross-validation, in five rounds. The last two lines are the freeze record, its fingerprints
shortened here.

Open `riseup-demo-study` on the dashboard's Dataset tab, and the Study design tab offers a
classification of `group` or `mood_state`, a regression of `symptom_score` and a clustering, each
ready on this dataset, with `by_group_5folds` for Hold-out and for Nested cross-validation. The
split is balanced on `group`, not on `mood_state`, and the difference shows. A classification of
`mood_state` per recording session can run under Hold-out, with one person in `episode` in each of
the model-selection and evaluation sets, which the tab warns is few; under Nested cross-validation
it would be refused, because fold 3 holds nobody in `episode`. That is why a split is usually
balanced on the label file the study uses. The demo's
last command computes two feature sets, which the [Features](features.md) page shows; with
`E3600_L7_S1_steps`, the windows are 7 days long, a new one every day, at 1-hour resolution,
bridging gaps of up to a day.

## Where to go next

[The outcome tables](tables/outcome-tables.md) page describes every column of a label file and a
split, and the freeze record. The [`python -m riseup.run.labels`](../reference/commands/labels.md)
and [`python -m riseup.run.split`](../reference/commands/split.md) pages describe every option of
the two commands. The [dashboard guide](dashboard.md) walks through the tabs.
[Experiments and models](experiments.md) takes the next step: choosing the models that answer the
question.

## References

Kaufman S, Rosset S, Perlich C, Stitelman O (2012). Leakage in data mining: formulation, detection,
and avoidance. *ACM Transactions on Knowledge Discovery from Data* 6(4):15.
[doi:10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)

Saeb S, Lonini L, Jayaraman A, Mohr DC, Kording KP (2017). The need to approximate the use-case in
clinical machine learning. *GigaScience* 6(5):1–9.
[doi:10.1093/gigascience/gix019](https://doi.org/10.1093/gigascience/gix019)

Varma S, Simon R (2006). Bias in error estimation when using cross-validation for model selection.
*BMC Bioinformatics* 7:91. [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91)
