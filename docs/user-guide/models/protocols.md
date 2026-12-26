# Experiment protocols

An *experiment protocol* is the rule that fixes which people a model learns from, which people
choose between models, which people the result is scored on, and how many times this is repeated.
RISE UP has four: a single split, nested cross-validation, a descriptive protocol for clusterings,
and one that applies a model an earlier experiment kept. This page gives the method behind each of
them, and behind the numbers an experiment reports beside its scores: how scores are pooled, the
two intervals, the differences between models, and the permutation control (a model trained again
on shuffled labels, to check a result against chance). You choose a protocol on the dashboard's
Study design tab ([Study design](../study-design.md#split) says what each is for) or as the
`protocol` field of an [experiment spec](../../reference/experiment-spec.md); [Reading the
results](../results.md) says what the numbers mean.

## Why a protocol is needed

A score describes people the model has never seen only if those people were not used to build it,
and a model is built from data in two ways. It is *trained*: its weights are learnt from people's
recordings and labels. And it is *chosen*: of several settings of its hyperparameters (the values
fixed before a model learns, such as the depth of its trees), of several moments at which training
could stop, of several cut-offs (the score at or above which a person is placed in a group) and of
several models, one is kept because it scored best. A score computed on the people who trained a
model is too good, and so is a score computed on the people who chose it. Cawley and Talbot (2010)
measured the second: where hyperparameters were chosen once on all the data, the test data
included, the estimate showed "a consistent optimistic bias, potentially of a very substantial
magnitude even when the number of hyper-parameters is small" (section 5.3). They conclude that
"model selection should be viewed as an integral part of the model fitting procedure, and should
be conducted independently in each trial" (section 6).

Five words are used throughout. A *model* is one learner with its settings and its inputs: an
entry of the spec's `rungs`, the code's word for the models of an experiment, which printed output
uses too. A *setting* is one value for each hyperparameter, and a *search* tries several settings
of a model and keeps the one that scores best; RISE UP has three kinds, a grid, a random and a
Bayesian search ([What chooses](#what-chooses)). A *fold* is one of the portions of about equal
size that a split deals the people into. A *round* is one pass of a protocol: train, choose,
score.

A protocol therefore keeps three sets of people apart, the three sets of a
[split](../study-design.md#split): the *training set* (`task_fit` in printed output), the
*model-selection set* (`task_select`) and the *evaluation set* (`task_evaluate`). Two rules hold
under every protocol that trains.

Every choice an experiment makes from data (a search's setting, when a network stops training, a
tuned cut-off, which model is chosen) is made on the model-selection set: people the models being
compared were not trained on, and never the evaluation set. Under nested cross-validation each
round has its own (one fold, or the inner folds). A cut-off may instead be stated in the spec, or
set to the positive group's share among the training people.

The evaluation set chooses nothing. Under a single split, the chosen model's score on it estimates
how that model does on people like these it has not seen; under nested cross-validation that
estimate is the procedure's row (each round's choice scored on that round's evaluation fold),
since every fold helps choose in another round.

## The big picture

| Protocol (`protocol`) | On the Study design tab | Trained on | Chosen on | Scored on | Rounds | The model it keeps |
|---|---|---|---|---|---|---|
| `single_split` | Hold-out | the training set | the model-selection set | the evaluation set, once | 1 | the chosen setting, trained again on the training and model-selection sets (with `"refit": false`, as it was chosen) |
| `nested_cv` with `"inner": "holdout"` | Nested cross-validation | K − 2 folds | one more fold | the remaining fold | K, then a final round | the final round's, trained on every fold |
| `nested_cv` with `"inner": "cv"` | Nested cross-validation | K − 2 folds, in each inner round | each of K − 1 folds in turn | the remaining fold | K, then a final round | the final round's, trained on every fold |
| `descriptive` | Describe | everyone | nothing is chosen | the same people | 1 | the one it trained |
| `apply` | not offered there | nothing is trained | nothing is chosen | see [Apply](#apply) | none | none |

A classification or a regression runs under `single_split`, `nested_cv` or `apply`; a clustering
under any of the four. Every protocol is run by
[`python -m riseup.run.experiment`](../../reference/commands/experiment.md), or from Python by
[`riseup.experiments.run`](../../reference/api/run.md); the dashboard offers the first three, on
its Study design tab. An experiment is planned before anything is trained, and everything this
page calls *refused* is refused then, with the reason: the command's `--dry-run` prints the plan,
or the refusal, and trains nothing.

## Single split

One round, read from the three sets of the split.

```mermaid
flowchart LR
    T["Training set<br/>train every setting<br/>of every model"] --> S["Model-selection set<br/>score each setting,<br/>choose"]
    S --> R["Training and<br/>model-selection sets<br/>train the chosen setting again"]
    R --> E["Evaluation set<br/>score once"]
```

*The four steps of a single split. The evaluation set is read only at the last one.*

1. Every setting of every model is trained on the training set.
2. Each is scored on the model-selection set, and each model keeps its best setting
   ([What chooses](#what-chooses) gives the rules).
3. The chosen setting is trained again on the training and model-selection sets together, so the
   model that is scored and kept has learnt from the people of both. A learner that stopped early
   at step 2 runs here for the number of iterations it reached there, since no people are left to
   stop it on.
4. That model scores the evaluation set, once.

The model-selection set is scored too: every model has a row for it in the results table, made at
step 2, before the model was trained again. Those scores flatter a model wherever something was
chosen on those people (its setting, when it stopped, the model itself); they are there to be
compared with the evaluation set's.

The spec's `refit` field, `true` by default, is step 3. With `"refit": false` the model chosen at
step 2 scores the evaluation set as it is. That is also the default, and the only form allowed,
when the cut-off is tuned (below): a cut-off chosen for the model of step 2 need not suit a model
trained again on more people, so `"refit": true` is refused beside a tuned cut-off.

A single split is refused when the split has no training, model-selection and evaluation sets, or
when one of the three holds nobody of one of the groups (for a regression, nobody at all). A split
drawn [by shares](../study-design.md#split), which has no folds, cannot run under nested
cross-validation.

## Nested cross-validation

Under `nested_cv` every fold is the evaluation set of one round, and the spec's `inner` field says
how each round chooses: with `"inner": "holdout"` on one further fold, with `"inner": "cv"` by a
cross-validation over all the folds that are not the round's evaluation fold. Both are called
nested cross-validation in RISE UP. The second is the scheme Varma and Simon (2006) studied, in
which "an inner CV loop is used to perform the tuning of the parameters while an outer CV is used
to compute an estimate of the error" (abstract); they do not discuss choosing on a single fold.
[Study design](../study-design.md#split) gives their figures. `inner` has no default, because it
changes the result, and the split needs at least three folds.

### Choosing on one fold

```mermaid
flowchart LR
    T["Folds 2, 3, 4<br/>train every setting<br/>of every model"] --> S["Fold 1<br/>score each setting,<br/>choose"]
    S --> R["Folds 1, 2, 3, 4<br/>train the chosen setting again"]
    R --> E["Fold 0<br/>score"]
```

*Round 0 of five, with `"inner": "holdout"`. A round is a single split whose three sets are made
of folds.*

With K folds numbered from 0, round k scores fold k, chooses on the next fold (fold k + 1, and
fold 0 in the last round) and trains on the other K − 2. Then it does what a single split does:
each model's chosen setting is trained again on the K − 1 folds that are not the evaluation fold,
and scores the evaluation fold. With five folds:

| Round | Trained on | Chosen on | Trained again on | Scored on |
|---|---|---|---|---|
| 0 | folds 2, 3, 4 | fold 1 | folds 1, 2, 3, 4 | fold 0 |
| 1 | folds 0, 3, 4 | fold 2 | folds 0, 2, 3, 4 | fold 1 |
| 2 | folds 0, 1, 4 | fold 3 | folds 0, 1, 3, 4 | fold 2 |
| 3 | folds 0, 1, 2 | fold 4 | folds 0, 1, 2, 4 | fold 3 |
| 4 | folds 1, 2, 3 | fold 0 | folds 0, 1, 2, 3 | fold 4 |
| final | | [see below](#the-final-round-and-the-kept-model) | every fold | nobody |

A round always trains its chosen setting again: `"refit": false` is refused under `nested_cv`.

### Choosing by an inner cross-validation

```mermaid
flowchart LR
    I["Folds 1, 2, 3, 4<br/>four inner rounds: each fold in turn<br/>scores the settings, the other three train"] --> C["Choose the setting<br/>with the best mean score"]
    C --> R["Folds 1, 2, 3, 4<br/>train the chosen setting again"]
    R --> E["Fold 0<br/>score"]
```

*Round 0 of five, with `"inner": "cv"`.*

With `"inner": "cv"`, round k again scores fold k. The other K − 1 folds are used in *inner
rounds*: each of them in turn is the model-selection fold, and the remaining K − 2 train. A
setting's score is its mean over those K − 1 inner rounds, the best mean is chosen, and the chosen
setting is trained again on all K − 1 folds and scores fold k. A learner that stops early runs,
when trained again, for the median of the numbers of iterations its inner rounds reached (a half
is rounded up).

Every setting is then chosen on K − 1 folds instead of one, at the cost of K − 1 trainings of
each setting in a round where the single fold needs one. Networks are refused under `"inner": "cv"`,
where their inner rounds are not built. Under `"inner": "holdout"` a network runs unless it has a
Bayesian search, or a learning-rate schedule that follows its score on the model-selection people
(`plateau`): those two are refused under nested cross-validation and run under a single split.

### The final round and the kept model

When every round is done, a *final round* trains each model once more, on every fold, and scores
nobody: nobody is left. Its model is the *kept model*, the trained copy the experiment keeps for
that model, which [`python -m riseup.run.apply`](../../reference/commands/apply.md) can later
apply. Which setting the final round trains depends on how the rounds chose:

| The rounds chose | The final round's setting |
|---|---|
| on one fold, with a grid or random search, or with no search | the setting with the best mean model-selection score over the K rounds, among the settings scored in every round; a learner that stops early runs for the median of the numbers of iterations the rounds reached, a half rounded up |
| on one fold, with a Bayesian search (never a network's, which is refused) | one more search, in which each setting tried is trained and scored on each of the K rounds' pairs of training folds and model-selection fold |
| by an inner cross-validation | the inner cross-validation run once more, over all K folds |

The first row needs settings that every round scored, and a model with no search has its one
setting. A Bayesian search proposes its settings from the scores it has seen, so its rounds need
not try the same ones: hence the second row. A model none of whose settings was scored in every
round keeps no model, and its rounds' scores stand.

The kept model has no people of its own to be scored on, so no number in the experiment is its
score. What the experiment estimates is the procedure that made it. For one model's kept model,
that is the model's own row in the results table: the mean over the K rounds, each round with its
own choice of setting. For the experiment's choice among its models (the *overall choice*,
[below](#what-chooses)), it is the row named `overall_choice@rounds`, in which each fold is scored
by the model its own round chose. The row of
the model chosen overall is not that estimate: under nested cross-validation the folds that chose
it are also the folds that score it. Under `"inner": "holdout"` one difference between the rounds
and the final round remains: the final setting is chosen on all K model-selection folds at once
and each round's on one, so the rounds measure a choice made on fewer people than the kept
model's.

A tuned cut-off is refused under `"inner": "holdout"`. Each round would have to keep the model
its cut-off was chosen for, without training it again, while the final round's model is trained
again on every fold: the rounds would measure another procedure than the one kept.
`"inner": "cv"` takes a tuned cut-off.

## Descriptive

For a clustering only. Each model is trained once, on everyone the study reads, and puts those
same people in clusters. Nothing is chosen and nobody is held out, so the scores describe these
people and say nothing about others. A spec under `descriptive` therefore carries no `selection`,
no `refit`, no search and no [permutation control](#the-permutation-control), each of which is
refused, and its
`threshold_policy` is `null`. Learners that can only place the people they were trained on (the
learner `ward`) run under this protocol alone, and it is the only protocol that runs without a
split (`"split": null` in the study's definition). A clustering that is to be checked on people
it has not seen runs under a single split or nested cross-validation instead.

## Apply

`apply` trains nothing and chooses nothing. Each entry of the spec names a kept model,
`{"kept": "<experiment id>/<model>"}`, and that model predicts the windows of the dataset folder
as it was kept. In the TRIPOD statement's words, "external validation requires that for each
individual in the new data set, outcome predictions are made using the original model (that is,
the published regression formula) and compared with the observed outcomes" (Collins et al., 2015,
section "Prediction model studies"). The same application is made, without a spec, by
[`python -m riseup.run.apply`](../../reference/commands/apply.md) and by
[`riseup.experiments.apply`](../../reference/api/apply.md), whose pages give what is checked and
refused.

Who is scored depends on whether the dataset is the study the model was kept on, which RISE UP
decides from the `Acronym` in the dataset folder's `dataset_description.json` alone. It does not
compare the people: a folder that holds people the model was trained on, under another `Acronym`,
is scored as another study, and its scores are then flattered. Whether a folder really holds other
people is yours to check.

Who is scored, then:

- On **another study**, everyone with a label is scored. How those people were recruited must be
  said ([Sampling](#sampling)): an `apply` spec says it in its study's definition, as
  `representative`, and `python -m riseup.run.apply` takes it as `--representative`.
- On **its own study**, a model kept under a single split is scored on that experiment's
  evaluation set only, since everyone else trained or chose it. If the split has changed since,
  nobody is scored.
- On its own study, a model kept under nested cross-validation or `descriptive` is scored on
  nobody: it was trained on everyone. Its predictions are written all the same.

No cut-off is chosen on the new people. An `apply` spec takes no `selection`, no `refit` and no
`threshold_policy`, and reports only scores that read the model's outputs (the AUROC, say): a score
computed at a cut-off is refused in it. The cut-off a model was kept with is recorded with the
model, and it is the one RISE UP's readers of an application score it at. TRIPOD does not say
which cut-off a validation should use (it asks only that the way risk groups were made be
reported); keeping the kept one is RISE UP's rule.

## What chooses

Four things can be chosen from data, each on the round's model-selection people (the
model-selection set under a single split, a fold or the inner folds under nested
cross-validation). A setting and a model are chosen by the score the spec names in `selection`;
when training stops and the cut-off have rules of their own, below. The `selection` score must
read the model's outputs (the AUROC, say) and not the groups people are placed in, so it never
depends on a cut-off. With `"level": "person"` it is computed after each person's windows have
been pooled into one score, with `"level": "unit"` on the windows themselves.

- **A setting, by a search.** A model with a `search` tries several settings: every combination of
  the values listed (`grid`), a number of settings drawn at random (`random`), or settings that
  Optuna's TPE sampler proposes one after the other from the scores of the earlier ones (`bayes`,
  which needs the extra `riseup[search]`). Each is trained on the round's training people and
  scored on its model-selection people. [Model families](families.md) gives the search's syntax.
- **When training stops.** A network stops when its score on the model-selection people has not
  improved for `patience` epochs; it watches the `selection` score by default, and its loss on the
  same people with `"early_stopping_on": "loss"`. A gradient-boosting learner that stops early
  watches its loss on those people.
- **The cut-off**, the value at or above which a person's score places them in the positive group,
  for a study with two groups. The spec's `threshold_policy` is `fixed` (the value written in the
  spec; no data choose it), `train_prevalence` (the positive group's share among the people the
  model was trained on, or among their sessions where a study scores sessions) or `tuned`. A tuned
  cut-off is the one, among the scores observed on the model-selection people, that makes an
  objective largest: Youden's index, which is sensitivity + specificity − 1, or the accuracy, the
  balanced accuracy or F1. Youden (1950) defined the index to rate diagnostic tests whose results
  are already positive or negative, and does not discuss choosing a cut-off. Where several
  cut-offs tie, the highest is taken. Under `"inner": "cv"` the cut-off is chosen on the inner
  rounds' predictions pooled together, which come from models trained on fewer folds than the
  model the cut-off is then used with, so it is approximate.
- **The model**, the *overall choice*. In each round the model with the best `selection` score
  is that round's choice. Under a single split that is the choice; under nested cross-validation
  the overall choice is the model with the best mean over the rounds. Every model competes, the
  *trivial baseline* (a model that reads no input) included, unless `choose_among` names fewer; a
  permutation control never does. The overall choice decides which rows the results table marks
  as chosen and what `overall_choice@rounds` holds, and nothing else: every model is scored,
  chosen or not.

A model with several `seeds` is trained once per seed. It competes on the mean of its seeds'
scores, never on its best seed, and its kept model is the first seed listed. Settings or models
whose scores are equal, to within 10⁻¹² (or within 10⁻¹² of their size for a score above one) so
that one score rounded two ways is a tie, are drawn between at random with the seed, and the
experiment record lists the tie.

## How scores are pooled

A model predicts every window, and a result is about people. Three steps lie between.

1. **One score per person.** A person's score is the mean of the model's outputs over their
   windows: of the predicted probabilities for a classification, of the predicted values for a
   regression. A sequence model, which scores an unbroken stretch of a person's windows at once,
   gives the mean over the person's stretches, each weighted by its number of windows, or each
   counted once where the spec's `level_aggregation` says `"blocks": "mean"`. Where it says
   `"units": "majority_vote"`, a person's score is instead the share of their windows whose
   probability reaches the cut-off the spec states, and the person is placed in the positive group
   when at least half do ([Cut-offs](../../reference/experiment-spec.md#cut-offs)). Where a study
   scores sessions, it is one score per recording session instead. A person none of whose
   windows could be predicted is not scored, and is counted.
2. **One score per fold.** Each score (the AUROC, say) is computed on the people of one evaluation
   fold, who were all predicted by the same trained model. In the results table, folds are never
   pooled before scoring:
   each round's model puts its outputs on its own scale, and ranking the people of two rounds
   together would compare numbers that do not share one.
3. **The mean over folds.** The result reported for a model is the mean of its K per-fold scores.
   In the results table it is the row whose `fold` is `all`; the per-fold rows are beside it,
   `fold` `0` to `K − 1`.

Under a single split there is one round: the per-fold row is `fold` `0`, the row `all` repeats
it, and the `task_set` column says whether it is the model-selection or the evaluation set's. A
score that cannot be computed in some fold (precision when nobody was placed in the positive
group, say) is not averaged over the folds that are left: the table holds the number of such
folds in its place. A model with several seeds has a row per seed and a summary row, their mean.
How to read the table's rows is on [Reading the results](../results.md).

## The interval over people

Every score computed from people's predictions comes with an interval, the columns `ci_low` and
`ci_high`.

The interval is the range a score would plausibly take with other people like these: RISE UP
draws the people of each fold again, with replacement, as many times as the spec's `bootstrap.n`
says (the dashboard writes 1,000), scores each draw, and keeps the middle 95 %; the trained models
stay as they are. So it leaves out how the score would move with another training run, and under
nested cross-validation, where each fold also trained the other rounds' models, it is narrower
than it should be, most of all near chance.

How RISE UP computes it:

- **Whole people are drawn.** A person drawn twice counts twice, with all their windows; windows
  are never drawn on their own. A person's windows resemble each other, and drawing them
  separately would treat them as so many independent people. Cameron and Miller (2015,
  section II.F) state the rule for a bootstrap of clustered data: "It is important that the
  resampling be done over entire clusters, rather than over individual observations."
- **Within folds, and within groups.** Each fold is drawn on its own, and within it people are
  drawn among those who hold the same set of groups: with one group per person, the people of
  each group; where a study scores sessions, a person whose sessions fall in two groups counts
  with the others like them. So every draw holds, in each fold, as many people of each kind as
  the data. Where a study has no groups, as a regression, the people of a fold are drawn
  together.
- **Each draw is scored as the data were**: a score per fold, then the mean over folds.
- **The interval is the 2.5th and 97.5th percentiles of the draws**: the percentile interval
  (Efron and Hastie, 2016, section 11.2). Draws on which the score cannot be computed are left
  out, and the experiment record counts them.
- **Nothing is trained or chosen again.** The models and their cut-offs are those of the
  experiment in every draw.

`bootstrap.seed` fixes the draws, so the same experiment gives the same interval. The bounds are
empty where no draw can differ from the data, as in a fold with one person in each group.

## The corrected interval across the rounds

Under nested cross-validation the rounds are trained on overlapping people, so their scores are
not independent; the corrected interval across the rounds is a t interval over the rounds' scores
widened for that overlap (Nadeau and Bengio's correction, in Bouckaert and Frank's form for
K-fold cross-validation, with one repetition). It counts the variation between training runs, so
it is usually the wider; resting on the K scores alone (five, usually), it is an approximation and
can come out narrower. The Results tab shows it. Neither interval says whether a model beats
chance: that is read from [the permutation control](#the-permutation-control).

$$
\bar{x} \;\pm\; t_{1-\alpha/2,\,K-1}\,\sqrt{\left(\frac{1}{K} + \frac{1}{K-1}\right) s^{2}}
$$

| Symbol | Meaning |
|---|---|
| $K$ | the number of rounds, which is the number of folds |
| $x_1, \dots, x_K$ | one model's score in each round, on that round's evaluation fold |
| $\bar{x}$ | their mean, which is the score the results table reports for the model |
| $s^2$ | their sample variance, $\sum_k (x_k - \bar{x})^2 / (K - 1)$ |
| $\alpha$ | 0.05, for a 95 % interval |
| $t_{1-\alpha/2,\,K-1}$ | the value that Student's t distribution with $K - 1$ degrees of freedom exceeds with probability $\alpha/2$: 2.78 for five rounds |

In words: the mean of the K scores, plus or minus a multiple of their standard deviation $s$. An
ordinary t interval for the mean of K independent numbers has $1/K$ alone under the square root.
The added $1/(K-1)$ is the number of people a round scores divided by the number its model was
trained on (one fold against $K - 1$, for folds of equal size). It is what a correlation $\rho$
between the rounds' scores adds, $\rho/(1-\rho)$, when $\rho$ is guessed as the share of the
people that one round scores, $1/K$. With five folds it makes the interval one and a half times
as wide as the ordinary one: 1.86 times $s$ on either side of the mean, against 1.24.

How RISE UP computes it:

- **For an experiment's scores, only the dashboard computes it.** The Results tab computes it when
  it shows an experiment run under nested cross-validation, for the score its table shows, and
  prints it beside the interval over people. It is stored in no file and no documented function
  returns it; `python -m riseup.run.experiment` and `python -m riseup.run.leaderboard` print the
  scores of such an experiment without either interval. Elsewhere, compute it from the per-fold
  rows of the results table, as in the example below.
- **From the per-fold rows of one row of the table**: a model's score, or the score of
  `overall_choice@rounds`. A clustering's AMI, ARI and cluster AUROC get one too. None is computed
  for a summary over seeds or for a paired difference, and none is shown beside a row that has no
  interval over people, such as a criterion a model reports itself.
- **Not with fewer than two rounds**, so never under a single split, **nor where a round's score
  is missing.**
- **It is not clipped** to the range the score can take: the upper bound of an AUROC can pass 1.
- **Nor where every round's score is the same**: a trivial baseline whose AUROC is 0.5 on every
  fold has no corrected interval, since the scores' variance is zero and an interval of no width
  would read as certainty.

Where the formula comes from, and what the sources do and do not warrant. Nadeau and Bengio (2003)
derived the correction for a learner trained and tested on $J$ random splits of the data into
$n_1$ training and $n_2$ test examples: the variance of the mean of the $J$ test errors is
estimated by $(1/J + n_2/n_1)$ times their sample variance, and the mean is compared with
Student's t at $J - 1$ degrees of freedom. Bouckaert and Frank (2004, section 3.3) apply the same
correction to $r$ repetitions of k-fold cross-validation, with $1/(k \cdot r) + n_2/n_1$, on the
ground that "cross-validation is a special case of random subsampling where we ensure that the
test sets in one run do not overlap". They write it as a test of the difference in accuracy
between two algorithms, and give no interval. RISE UP takes their variance with one repetition,
where $n_2/n_1 = 1/(K-1)$, and uses it for the interval of one model's score, which Nadeau and
Bengio's framework covers: their error is one learner's or the difference between two, and they
give the interval. Bouckaert and Frank state no degrees of freedom for the corrected test, and
$K - 1$ follows Nadeau and Bengio's $J - 1$. Three limits follow from the sources:

- The correction was derived for random splits, and for an error that is an average over the test
  examples. RISE UP applies it to the folds of a cross-validation, as Bouckaert and Frank do, and
  to whichever score the results table holds. The AUROC is not such an average, and neither paper
  discusses a score of that kind.
- It replaces the unknown correlation between the rounds by a guess, $n_2/(n_1 + n_2)$, which is
  $1/K$ here. Nadeau and Bengio show that the variance is then underestimated, and the interval
  too narrow, where the true correlation is larger than the guess, and overestimated where it is
  smaller.
- Bouckaert and Frank measure how replicable the test's verdict is, recommend ten repetitions of
  10-fold cross-validation, and report no error rate of their own for the corrected test. RISE
  UP's nested cross-validation is one repetition, usually of five folds, so the interval rests on
  five numbers.

On the models demo (`riseup-demo-models`), whose experiments
[Experiments and models](../experiments.md) walks through, for the logistic regression on step
features in the nested cross-validation of the example spec
[`group-nested.json`](../examples/group-nested.json):

```python
>>> import numpy as np
>>> from scipy import stats
>>> from riseup import experiments
>>> root = "riseup-demo-models"
>>> nodes = experiments.recorded_task_nodes(root)
>>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
>>> view = experiments.experiments_view(root, node)
>>> nested = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
>>> rows = experiments.read_experiment(root, nested).results
>>> rows = rows[(rows["rung"] == "logreg_steps") & (rows["metric"] == "auroc")
...             & (rows["analysis"] == "unmatched") & (rows["stratum"] == "all")]
>>> x = rows[rows["fold"] != "all"].sort_values("fold")["value"].to_numpy()
>>> x.round(2)
array([0.64, 0.61, 0.75, 0.56, 0.69])
>>> K = len(x)
>>> half = stats.t.ppf(1 - 0.05 / 2, K - 1) * np.sqrt((1 / K + 1 / (K - 1)) * x.var(ddof=1))
>>> print(f"{x.mean():.2f}, from {x.mean() - half:.2f} to {x.mean() + half:.2f}")
0.65, from 0.51 to 0.79
>>> pooled = rows[rows["fold"] == "all"].iloc[0]
>>> print(f"{pooled['value']:.2f}, from {pooled['ci_low']:.2f} to {pooled['ci_high']:.2f}")
0.65, from 0.49 to 0.79
```

The five scores are the model's AUROC on each evaluation fold of 12 people, and the last line is
the interval over people that the record stores. Here the two intervals nearly coincide. They need
not: for the gradient-boosting model of the same experiment, whose five scores happen to lie
between 0.58 and 0.67, the corrected interval runs from 0.55 to 0.68 and the interval over people
from 0.45 to 0.77. Five scores can agree by luck, which is why the corrected interval is an
approximation and not the wider of the two by rule: on this small demo it is the narrower for
most of the experiment's scores.

## Paired differences

Two models scored on the same people can be compared directly, because whatever makes a fold easy
or hard is shared by both. For every pair of models the experiment stores the *paired difference*
of each score: the second model's score minus the first's (`rung_b` minus `rung_a` in the table
`paired.parquet`, which
[`riseup.experiments.read_experiment`](../../reference/api/read_experiment.md) returns as
`paired`), computed on the people both models score, per fold and then as the mean over folds.
Its interval is the interval over people of the difference: every draw takes the same people for
both models, so each draw's difference is between two scores of the very same people.

An interval that excludes zero shows a difference on people like these, between the two trained
models as they are. It does not test the learners, since another training run could move either
score; and under nested cross-validation it is narrower than it should be, as every interval over
people is there. No corrected interval is computed for a difference. This holds for the comparison
with the trivial baseline too, which reads no input and predicts from the training labels alone
(each group's share, the mean or median value) or at random. A permutation control and the row
`overall_choice@rounds` enter no paired difference. A pair is not reported for a score where, in
some fold, the people both models score lack one of the groups; the table counts those folds
instead.

## The permutation control

A *permutation control* is the same model trained and scored again with the labels shuffled among
the people of each fold, as many times as its draws. Its draws should centre on chance: if they
sit clearly above it, information about the labels is reaching the model by a route other than
its inputs, such as a person on both sides of a split; clearly below points at a defect. It does
not show whether a real model's score comes from the wearable data rather than something they
carry. Comparing the real model's score with the draws gives its permutation p-value, which is
how to read whether the model beats chance (with at least 99 draws before one is reported).

How RISE UP computes it:

- **The spec.** A control is an entry of `rungs` that copies a model and adds
  `"permute_targets": "persons"` and a list of `seeds`. Each seed is one *draw*: one shuffle, and
  one run of the whole protocol on the shuffled labels. On the Models tab a control is added by
  choice, with 20 draws unless you change the number.
- **The shuffle.** The labels are shuffled among the people of the same fold (under a single
  split, of the same set), once per draw and for every round alike: each person takes the labels
  of one person among them, who may be the same person. Where everyone has one group, a person
  keeps one label across all their windows and every fold keeps its number of people in each
  group. Where a study scores sessions and someone's group changes between sessions, the shuffle
  is not an exact permutation, and a fold's numbers can change a little.
- **The score.** A control is read on one score, fixed by the kind of study, which the spec must
  report: the AUROC for two groups, the one-against-the-rest AUROC averaged over the groups for
  more, the concordance for a regression (the share of pairs of people that the predictions order
  as their values do), each 0.5 under chance; and for a clustering the adjusted mutual
  information with the label file, 0 under chance. It is the mean over folds, on everyone scored;
  a clustering whose study marks the people drawn from the population by a column of the split
  is read on those people.
- **What it cannot see.** A label that is already inside the inputs, such as a feature computed
  from it, is not shuffled with the labels: the control stays at chance while the real model
  scores well, and nothing is flagged.
- **No kept model.** A control keeps no model and has no final round, competes in no choice, and
  is refused under `descriptive`.

RISE UP reads the draws in two ways.

**Do the draws centre on chance?** The mean of the draws, less the chance value, is divided by its
standard error (the draws' standard deviation over the square root of their number) and compared
with Student's t distribution at one fewer degrees of freedom than there are draws. The test is
two-sided at 5 %, shared equally among the readings of the experiment (Bonferroni's correction):
with one control, a single split reads it twice, on the model-selection set and on the evaluation
set, each at 2.5 %. A mean clearly off chance is *flagged* in the experiment record and in printed
output, above (a leak) or below (a defect), and stops nothing. Fewer than 20 draws are marked
weak, and one draw is not read at all: its own interval over people is no substitute, because
under chance it is too narrow.

**Does the real model beat its control?** The permutation p-value:

$$
p = \frac{k + 1}{B + 1}
$$

| Symbol | Meaning |
|---|---|
| $B$ | the number of draws of the control |
| $k$ | the number of draws whose score is at least the real model's, a draw within 10⁻¹² of it included (one score can be stored as two numbers a rounding apart) |

In words: among the $B + 1$ trainings (the $B$ on shuffled labels and the one on the true labels),
the share that score at least as well as the true one. The real model is the one the control
copies: same learner, settings, inputs and search; where that model has several seeds, each seed
has its p-value. Both scores are the ones above: the mean over folds, or the one set's score
under a single split, which gives a p-value for each set.

A control repeats its model's search, so every draw goes through the same choice of setting as
the real model. No draw goes through the choice among models, in which a control never competes.
The p-value is therefore that of a model named before the run. Read for the model that won the
overall choice, it is too small: under nested cross-validation that model's own row is scored on
folds that helped choose it, and under a single split its score on the model-selection set is
read on the people who chose it. Under a single split the chosen model's p-value on the
evaluation set is not affected, since the evaluation set chose nothing. No control exists for
`overall_choice@rounds`.

The smallest value $p$ can take is
$1/(B + 1)$: 0.048 with 20 draws, 0.010 with 99. Twenty draws therefore cannot show much: beside
every p-value from fewer than 99 draws the command prints that smallest value and advises at
least 99 draws before one is reported. It refuses nothing.

What is whose. The p-value has the form of Ojala and Garriga's (2010, Definition 1), written there
for an error, where smaller is better: the number of randomised data sets on which the
classifier's error is at most its error on the original data, plus one, over the number of
randomised data sets plus one. The one is added because the original data are a randomised version
of themselves. Their test permutes the labels over the whole data set; they found 100 randomised
data sets usually enough, and used 1,000 for small data sets. Shuffling among the people of one
fold, and moving a person's label as a whole where a person has many windows, are RISE UP's own:
the paper discusses neither. So is the first reading: the paper gives no t test of the draws
against chance.

On the models demo, the single split of
[`group-single-split.json`](../examples/group-single-split.json) carries a control of 20 draws for
its logistic regression. Among the lines the command printed:

```text
control          : logreg_steps_shuffled on task_evaluate: mean unmatched AUROC 0.510 over 20 draws (sd 0.224), t = 0.19 against ±2.433 (two-sided, 2.5 %: 5 % over the experiment's 2 readings): not flagged
permutation p    : rung logreg_steps on task_evaluate: unmatched AUROC 0.639, reached by 7 of 20 draws of logreg_steps_shuffled: p = 0.381 (with 20 draws p cannot fall below 0.048; a p-value to report comes from at least 99 draws)
```

The mean of the draws, 0.51, is not flagged as off chance. And 7 of the 20 shuffled models did at
least as well as the real one on the 12 people of the evaluation set, so $p = 8/21 = 0.38$: on
this split the model has not been shown to beat chance. The record holds both readings, under
`control_readings` and `permutation_p_values`.

## Sampling

Some scores move with how common each group is among the people scored, and so describe the
recruited mix where a study chose how many people of each group to recruit.
[Study design](../study-design.md#sampling) lists them and says why. The study's definition says
how its people were recruited in its `representative` field, and the experiment computes those
scores accordingly:

| How the people were recruited | `representative` | Scores that depend on how common each group is | R² and skill of a regression |
|---|---|---|---|
| a number chosen for each group, as in a case-control study | absent | not computed; a spec that reports one is refused | computed on everyone, with a note in the record that they describe this dataset's spread |
| drawn from the population the question is about | `"all"` | computed on everyone scored | computed on everyone |
| only the people a column of the split marks | `{"column": …, "values": […]}` | computed on the marked people, as the rows whose `stratum` is `representative` | computed on the marked people; on everyone, with the note, where none of the people scored is marked |

The scores that do not depend on it (the AUROC, sensitivity, specificity, the balanced accuracy)
are computed on everyone, whatever the answer. A tuned cut-off whose objective is the accuracy or
F1 is refused where the study names no people drawn from the population, since both move with how
common each group is.

Where the split supplies [matched sets](../tables/outcome-tables.md#matched-sets), each case with
its chosen controls, every score is computed a second time on the members of the sets only: each
member once per set it belongs to, over that set's dates. The results table tells the two apart
in its `analysis` column, `unmatched` and `matched`. The matched rows add the matched-pairs
concordance: within each set, the share of pairs of a case and a control in which the case has the
higher score (a tie counts one half), averaged over the sets of a fold and then over folds. Its
interval draws whole sets again, where every other interval draws people. Where the spec asks for
it, a third value of `analysis`, `matched_common`, repeats the matched rows with each set trimmed
to the dates all its members cover. The scores that depend on how common each group is are not
computed on the sets, where the design fixes the share of cases, and a permutation control has no
matched rows.

## Where to go next

- [Model families](families.md): the learners, their settings and the searches.
- [Reading the results](../results.md): what each score means, and how to read the tables.
- [The experiment spec](../../reference/experiment-spec.md): every field named on this page.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in the experiment record,
which [`riseup.experiments.read_experiment`](../../reference/api/read_experiment.md) returns as
`record` and the experiment's folder holds as `record.json`. Keep each bracketed phrase only where
it applies.

| Placeholder | Key in the record |
|---|---|
| `{version}` | `packages`, then `riseup` |
| `{K}` | `units`, then `n_folds` |
| `{selection score}` | `spec`, then `selection`, then `metric`: name the score, such as "the AUROC" for `auroc` |
| `{n}` | the number of models in `overall_choice`, then `among` |
| `{resamples}` | `spec`, then `bootstrap`, then `n` |
| `{permutations}` | `n_draws`, in each entry of `permutation_p_values` |
| `{p}` | `p_value`, in the entry of `permutation_p_values` for your model and set |

Keep the first of the two bracketed sentences on the protocol where `spec.protocol` is
`single_split`, and the second where it is `nested_cv`; of the second's two alternatives, the
first where `spec.inner` is `holdout` and the second where it is `cv`. Where `spec.refit` is
`false`, say that the chosen model was evaluated as trained on the training set, not trained
again. Drop "and group" for a regression.

Under `nested_cv`, where several models competed, report the row `overall_choice@rounds` and keep
the bracketed sentence on the choice among models. The chosen model's own row was chosen on the
folds that score it, so the clause "no choice used the participants a model was evaluated on" does
not hold for it; it holds for `overall_choice@rounds`, and for one model named before the run,
where you drop the bracketed sentence. Under `nested_cv` always keep the phrase on training runs,
since the interval over people is too narrow there.

Keep the sentence on the corrected interval only if you report one, and the sentence on the
permutation control only if the experiment ran one, with "fold" under `nested_cv` and "set" under
`single_split`, where you also name the set the p-value was computed on. Give the p-value of a
model named before the run or, under a single split, the chosen model's on the evaluation set: for
a model chosen on the people that score it, it is too small
([The permutation control](#the-permutation-control)). Report a p-value from at least 99
permutations, as the command advises. "Per participant" and "within participant" hold where
`spec.selection.level` is `person` and the study scores people; where it scores sessions, say so.

> Models were trained and evaluated with RISE UP {version}, with participants, never windows,
> assigned to sets. [Participants were split once into a training, a model-selection and an
> evaluation set; each model's hyperparameters were chosen on the model-selection set, the chosen
> model was trained again on the training and model-selection sets, and it was evaluated once on
> the evaluation set.] [Models were evaluated by nested cross-validation over {K} folds of
> participants: in each round one fold was held out for evaluation, hyperparameters were chosen
> [on one further fold] [by cross-validation over the remaining folds (Varma and Simon, 2006)],
> and the chosen model was trained again on all folds but the evaluation fold, so that every
> choice was repeated within each round (Cawley and Talbot, 2010). [Among {n} models, each round's
> model was the one with the best {selection score} on the participants that round chose
> hyperparameters on, and the performance reported is that of each round's choice on its
> evaluation fold.] Performance is the mean of the {K} per-fold scores.] Choices were made by
> {selection score} computed per participant, and no choice used the participants a model was
> evaluated on. Window-level predictions were averaged within participant before scoring. 95 %
> confidence intervals are percentile bootstrap intervals (Efron and Hastie, 2016) from
> {resamples} resamples of whole participants, stratified by fold [and group], with the trained
> models held fixed[; they do not include the variation between training runs]. [Because the
> rounds of a cross-validation share training participants, we also report the corrected resampled
> t interval over the {K} per-fold scores (Nadeau and Bengio, 2003; Bouckaert and Frank, 2004).]
> [The model was compared with {permutations} copies of itself trained on labels permuted among
> the participants of each [fold] [set]; the permutation p-value is (k + 1)/({permutations} + 1),
> with k the number of copies scoring at least as well as the model (after Ojala and Garriga,
> 2010), p = {p}.]

## References

The methods:

- Bouckaert RR, Frank E (2004) Evaluating the replicability of significance tests for comparing
  learning algorithms. In: *Advances in Knowledge Discovery and Data Mining*, Lecture Notes in
  Computer Science, Springer, pp. 3–12.
  [doi:10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3)
- Cameron AC, Miller DL (2015) A practitioner's guide to cluster-robust inference. *J Hum Resour*
  50(2):317–372. [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317)
- Cawley GC, Talbot NLC (2010) On over-fitting in model selection and subsequent selection bias in
  performance evaluation. *J Mach Learn Res* 11:2079–2107.
- Collins GS, Reitsma JB, Altman DG, Moons KGM (2015) Transparent reporting of a multivariable
  prediction model for individual prognosis or diagnosis (TRIPOD): the TRIPOD statement.
  *BMC Med* 13:1. [doi:10.1186/s12916-014-0241-z](https://doi.org/10.1186/s12916-014-0241-z)
- Efron B, Hastie T (2016) *Computer Age Statistical Inference*. Cambridge University Press.
  Section 11.2, "The percentile method".
- Nadeau C, Bengio Y (2003) Inference for the generalization error. *Mach Learn* 52(3):239–281.
  [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)
- Ojala M, Garriga GC (2010) Permutation tests for studying classifier performance. *J Mach Learn
  Res* 11:1833–1863.
- Varma S, Simon R (2006) Bias in error estimation when using cross-validation for model
  selection. *BMC Bioinformatics* 7:91.
  [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91)
- Youden WJ (1950) Index for rating diagnostic tests. *Cancer* 3(1):32–35.

The library that implements them:

The protocols, the pooling of scores, both intervals, the permutation control and the concordance
are RISE UP's own code. It takes the quantiles of Student's t distribution and the count of
concordant pairs (`kendalltau`) from [SciPy](https://scipy.org), and the percentiles
(`numpy.quantile`, with its default method) and the random draws from
[NumPy](https://numpy.org). From [scikit-learn](https://scikit-learn.org) come the AUROC
(`roc_auc_score`), the cut-offs that Youden's index is computed at (`roc_curve`; the other
objectives are computed at each score observed) and the settings of a grid or random search
(`ParameterGrid`, `ParameterSampler`): Pedregosa F et al. (2011) Scikit-learn: machine learning in
Python. *J Mach Learn Res* 12:2825–2830. The Bayesian search is [Optuna](https://optuna.org)'s
TPE sampler, with its default settings and the search's seed: Akiba T, Sano S, Yanase T, Ohta T,
Koyama M (2019) Optuna: a next-generation hyperparameter optimization framework. *Proc 25th ACM
SIGKDD Int Conf Knowledge Discovery & Data Mining*, pp. 2623–2631.
[doi:10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701). RISE UP is developed
with SciPy 1.18.0, NumPy 2.5.2, scikit-learn 1.9.0 and Optuna 5.0.0; an experiment's record
gives, under `packages`, the versions of RISE UP, NumPy, scikit-learn and Optuna it ran with.
