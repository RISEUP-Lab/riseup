# Foundation models

A *foundation model* is a network that someone else has trained on a large collection of time
series. RISE UP uses it *frozen*, its weights never changed: it reads one window of a participant's
recording and returns a list of numbers for that window, a vector called an *embedding*. RISE UP
then trains only a small model on those vectors, the *readout*, as it trains a model on a
table of features. This page compares the six foundation models RISE UP offers (Chronos-2,
Chronos-3, TimesFM 2.5, MOMENT, MantisV2 and the Pretrained Actigraphy Transformer, PAT), says what
each was trained on, and explains how an experiment declares, computes and reads their vectors.

## Why use a network trained on other data

A study rarely holds enough people to teach a network what matters in a week of recording. The
models demo, the demo dataset of 60 invented people this page's examples use (made by
[`python -m riseup.run.demo`](../../reference/commands/demo.md)), trains on 36 of them under a
single split, and a network with millions of parameters fitted to those 36 risks learning the
people rather than their label. The [features](../features.md) are one answer: measures chosen by people, such as the cosinor's
amplitude, that summarise a window in a few numbers. A foundation model is another: a way of
summarising a series that its makers' network learned from far more series than one study holds,
millions of them for MOMENT and MantisV2. Because the network is frozen, the study's own labels
train only the readout, a model far smaller than the network. Far smaller is not small: a readout on
Chronos-2's 768 numbers per measure still has more inputs than a small study has people, so its
regularisation, how strongly the learner is held back from fitting every input, matters too; the
Models tab searches it, and the example keeps the learner's default
([below](#embedding-sets-in-a-spec)).

The limit is the other side of the same fact: **none of the six was trained on your study's own
people**, unless your study uses public recordings a model learned from: the national survey's, for
PAT ([below](#pat)), or one of the public datasets in MOMENT's training collection. Chronos-2
learned from public series of energy, traffic and the like, and its paper lists no health recording
among them; Chronos-3 learned from public series of the same kinds, and the list of its sources holds
no wearable recording, its health series being statistics about whole populations; the model card of
TimesFM 2.5's original weights names no wearable or body recording among its sources; MantisV2 learned
from computer-generated series only;
MOMENT's series include health recordings such as electrocardiograms and gait; PAT's are a week of
movement from a national health survey. What each was trained on is therefore the first thing to
read in the table below. RISE UP makes no claim that any of them suits wearable data or a
population: a readout that does not clearly beat a [trivial baseline](../experiments.md), a model
that reads no input at all, has not shown that the vectors say anything about your label.

## The big picture

An experiment that uses a foundation model takes two commands, in this order. The first,
[`python -m riseup.run.embed`](../../reference/commands/embed.md), lets the model read every window
of the experiment's [question](../study-design.md) and saves one vector per window. The second,
[`python -m riseup.run.experiment`](../../reference/commands/experiment.md), trains the readout on
those vectors, beside the experiment's other models, and scores it like any of them. In the
diagram, the dotted arrow is the one step that reaches the internet, and only when you ask.

```mermaid
flowchart LR
    S["Embedding set<br/>in the experiment's spec"] --> E["embed: the model<br/>reads every window"]
    H["The model's weights<br/>on Hugging Face"] -.->|"only with<br/>--download-weights"| E
    E --> V["One vector per window<br/>runs/predict-&lt;id&gt;/"]
    V --> X["experiment: the readout<br/>is trained like any<br/>table model"]
    X --> R["Leaderboards<br/>and kept models"]
```

The vectors are computed once, before the experiment, because a large network reading thousands of
windows is the slow step: once saved, they are read by every model and every rerun that names the
same set. The experiment refuses to train until they are there, and names the
command that computes them. In the dashboard both steps are on the **Models** tab
([below](#in-the-dashboard)).

## The six models compared

Each column is one model. RISE UP offers Chronos-3 in two sizes, and MOMENT and PAT in three, which
differ only where the table gives two or three values.

| | Chronos-2 | Chronos-3 (small, tiny) | TimesFM 2.5 | MOMENT-1 (small, base, large) | MantisV2 | PAT (small, medium, large) |
|---|---|---|---|---|---|---|
| Maker | Amazon | Amazon | Google Research | Auton Lab, Carnegie Mellon University | Huawei Noah's Ark Lab | Dartmouth College |
| Paper | Ansari et al. (2025) | none yet; its makers' model card (Amazon, 2026) | none of its own; the first TimesFM's, Das et al. (2024) | Goswami et al. (2024) | Feofanov et al. (2026) | Ruan et al. (2026) |
| Parameters | 120 million | 156 and 25 million | 200 million | 40, 125 and 385 million | 4.2 million | 274,720, 993,440 and 1,984,192 in the encoder RISE UP runs; 287 thousand, 1.00 million and 1.99 million in the paper, for the networks it tests on its tasks |
| Trained on | 23 public datasets from energy, nature, transport, the web, cloud operations and the M4 forecasting competition, and generated series; the paper lists no health or wearable recording | public series of electricity grids, wind and solar farms, transport, weather, computer clusters, retail, the web and official statistics, and generated series; its health series are statistics about whole populations, and none is a wearable recording | a public collection of series gathered for a forecasting benchmark (GIFT-Eval), page views of Wikipedia and its sister sites, Google Trends' top searches, and generated and altered series; its model card names no wearable or body recording | about 13 million public series from 13 fields, among them electrocardiograms, electroencephalograms and gait | 2 million computer-generated series; no real recording | a week of movement, one value a minute, from 29,307 people of the US National Health and Nutrition Examination Survey (NHANES): the makers' 29k weights, which RISE UP offers and the makers' accepted paper does not evaluate (it evaluates their 21k weights) |
| Trained to | forecast the next values | forecast the next values | forecast the next values | fill in hidden parts of a series | tell series apart | fill in hidden parts of a series |
| Licence of the weights; of the code | Apache-2.0; Apache-2.0 | Apache-2.0; Apache-2.0 | Apache-2.0; Apache-2.0 | MIT; MIT | Apache-2.0; Apache-2.0 | the repository's licence, CC BY 4.0; it states no separate licence for the weights |
| Measures | any, read together | any, read together | any, one at a time | any, one at a time | any, one at a time | `enmo`, `mad` or `steps` only, one at a time |
| Resolution | any | any | any | any | any | one value a minute only |
| Longest window | 8,192 values per measure | 32,768 values per measure | 16,384 values per measure | 512 values per measure | any length, resampled to 512 values | 10,080 minutes (one week) |
| Missing values | told to the model | told to the model | filled first by its makers' rule: a straight line, the values before the first one left out | told to the model, in whole blocks of 8 | filled first: a straight line, the first and last values held flat at the edges | left out by RISE UP in whole patches of 18 minutes (9 for large) |
| Numbers per measure | 768 | 768 and 384 | 1,280 | 512, 768 and 1,024 | 256 | 96 |
| `pooling` | `reg` or `mean` | `reg` or `mean` | `last` or `mean` | `mean` | `cls` or `mean` | `mean` |
| Weights to download | 455.8 MiB | 296.9 MiB and 47.2 MiB | 882.3 MiB | 144.6 MiB, 432.9 MiB and 1.29 GiB | 16.0 MiB | 1.0, 3.8 and 7.6 MiB |
| Library | chronos-forecasting, in `riseup[foundation]` | chronos-forecasting, in `riseup[foundation]` | transformers, in `riseup[foundation]` | momentfm, installed by hand | mantis-tsfm, in `riseup[foundation]` | RISE UP's own code; install `riseup[foundation]` |
| Name in a spec (`embedder`) | `chronos2` | `chronos3_small`, `chronos3_tiny` | `timesfm_2p5` | `moment_small`, `moment_base`, `moment_large` | `mantis_v2` | `pat_small`, `pat_medium`, `pat_large` |

A few rows need a word. A *measure* is one column of the
[`epochs` table](../tables/canonical-tables.md#the-epochs-table), such as `steps` or `hr_avg`, and a
*value* is one epoch of it: a week of hourly epochs is 168 values per measure, a week of one-minute
epochs 10,080. *Told to the model* means the model is given a mask saying which values are missing,
so it does not read them as values; a model that cannot be told has its gaps filled first, so a filled stretch
looks like data to it. The vector has as many numbers per measure as the table says, and a model
reading two measures returns both lists end to end: Chronos-2 on `steps` and `hr_avg` gives 1,536
numbers per window. `pooling` says how the model's output over a whole window becomes one list,
and each model's section explains its choices. The sizes are those of the files RISE UP downloads;
each model is pinned to one revision of its weights, which the run it writes records.

## Chronos-2

Chronos-2 is Amazon's model for forecasting, trained to predict the next values of a series as 21
quantiles (Ansari et al., 2025). It reads all the measures of a window together, as one series with
several channels, so that steps and pulse rate inform each other inside the model. RISE UP passes a
missing value as missing; as chronos-forecasting 3.0.0 runs it, the model reads a mask of the
missing values in every patch and leaves out a patch holding no value at all. It scales each
measure by its own mean and spread, so the unit a measure is recorded in changes nothing; a transform such as a logarithm does
change what it reads. It cuts each series into patches of 16 values, and reads at most 8,192 values
per measure: about 5.7 days at one value a minute, or 341 days of hourly values.

The two poolings are the vector of the model's REG token for each measure (`reg`), an extra
position the model adds to each series, which its paper describes as serving "both as a separator
token and an attention sink" (Ansari et al., 2025, section 3.1) and which RISE UP reads as one
vector for the whole series; or the mean of its patch vectors over the patches holding at least
one value (`mean`). **It was built to forecast, not to tell series apart.** The MantisV2 report
compared foundation models layer by layer on 128 classification datasets, training a random forest
on each layer's vectors, and found that Chronos-2 and another forecasting model "exhibit strong
discriminative power in early layers, while their final layers appear to be more specialized for
forecasting" (Feofanov et al., 2026, section 3.3 and Figure 8), an advantage of earlier layers they
note is specific to using a model frozen, as RISE UP does. RISE UP reads the final layer.

## Chronos-3

Chronos-3 is the successor of Chronos-2, from the same makers and in the same library, trained like
it to forecast the next values of a series, here as 103 quantiles. **No paper describes it yet**:
this section rests on its makers' model card and on the code of chronos-forecasting 3.0.0, and no
published result yet reads its vectors with the model unchanged, as RISE UP does. Its makers list
the sources of its real series, public series of the kinds Chronos-2 learned from and more, and none
of them is a wearable recording. RISE UP offers two of its five sizes: `chronos3_small`, with 156
million parameters, the size closest to Chronos-2, and `chronos3_tiny`, with 25 million, for a
quick first run on a laptop. The makers advise a graphics card for the larger sizes.

It reads a window as Chronos-2 does: all the measures together, a missing value told to the model,
patches of 16 values, and the same two poolings, `reg` and `mean`, with 768 numbers per measure for
the small model and 384 for the tiny one. Two things differ. It reads up to 32,768 values per
measure, so a week at one value a minute (10,080 values), which Chronos-2 refuses, is read whole.
And while it scales each measure by its own mean and spread, as Chronos-2 does, it is also given
that mean and spread, as one extra position before the series, so the unit a measure is recorded in
changes its vector, as it does MantisV2's.

The model can also be steered with text, a description of coming events that a language model on
Amazon's cloud translates and a second network, which the library downloads on first use, reads.
RISE UP never uses this: an embedding reads no text, the model then fills the places meant for text
with the token it learned for "no text", as in any forecast made without words, and RISE UP installs
chronos-forecasting without its text extras and never starts the second network. Chronos-3 runs on
a computer's processor or on an NVIDIA graphics card, but not on the graphics processor of an Apple
computer (MPS), because part of its code needs a number format that MPS lacks: on a Mac, the `embed`
command's default `--device auto` runs it on the processor, and `--device mps` is refused. A long
window takes far more memory than a short one, since the memory grows with the square of the
window's length: if the `embed` command runs out of memory on a minute week, run it again with a
smaller `--batch-size`, and it resumes where it stopped. Like Chronos-2, it was built to forecast,
not to tell series apart, and RISE UP reads its final layer.

## TimesFM 2.5

TimesFM 2.5 is a model from Google Research, trained to forecast the next values of a series. **It
has no paper of its own**: its model cards cite the paper of the first TimesFM (Das et al., 2024),
an earlier version of the same design, describe it as a model for forecasting, and report no result
of their own. RISE UP runs it through its version in the transformers library, which
`riseup[foundation]` installs; that version converts the makers' original weights, and the model
card of the original weights lists what it learned from: a collection of public series gathered for
a forecasting benchmark (GIFT-Eval), page views of Wikipedia and its sister sites, Google Trends' top
searches, and generated and altered series; it names no wearable or body recording. It reads one
measure at a time, in patches of 32 values, up to 16,384 values per measure, so a week at one value
a minute (10,080 values) is read whole.

Each patch is read with only the patches before it, as a forecaster reads a series, so only the last
patch has read the whole window. The two poolings are the model's output at that last patch (`last`)
and the mean of its outputs over the patches it reads (`mean`); the vector has 1,280 numbers per
measure. The model scales each patch by the mean and spread of the values up to it, so the unit a
measure is recorded in does not change its vector, with one exception, the model's own: a measure
whose spread is below a millionth of its unit is not scaled, and so is read in its unit.

That scaling needs one step from RISE UP. A measure that stays at one value from the start of the
window, such as a heart rate recorded only once in it, should have a spread of zero there. In the
32-bit numbers the model computes with, the spread of a value such as 63.28 comes out as a tiny
rounding error instead, and the model would divide by it and read the error as signal: a constant
63.28 and a constant 63.29 would give quite different vectors. (A constant 0, such as no steps, does
come out as exactly zero.) Its makers' code meets the same error, but it forecasts, and multiplies
its forecast back by the same spread, which shrinks the error away; RISE UP reads the model's final
layer instead, where nothing does. So before the model reads a measure, RISE UP subtracts the
measure's first recorded value in the window from all its values. A measure that holds one value
from the start then becomes exactly 0, and is read as constant whatever the value was. Because the
model takes away the mean of the values itself, the subtraction would change nothing else if the
arithmetic were exact. In the 32-bit numbers it is not, and the vector of a measure that varies moves
by rounding, which comes from the version without the subtraction: there the model takes away a mean
that is large against the measure's spread and loses digits doing so. So the move grows with a
measure's level over its spread, and the vector with the subtraction is the more exact one. Measured
on weeks of hourly values, the largest change to a vector's numbers, which reach about 8 to 20, was
about 0.00003 for a heart rate around 65 ± 12 beats per minute, and up to 0.0013 for a measure around
33.1 ± 0.05.

The model can be told about missing values only at the start of a series, where a shorter series is
padded, and not about gaps inside it. Its settings therefore include `gap_fill`, and the one rule
offered, `linear`, is its makers' own: the values before the first one recorded are left out, as if
the series started there, each later gap is filled with a straight line between the nearest values
on either side, and the last value recorded is held flat to the end. A filled stretch looks like data
to the model, as with MantisV2. Like the Chronos models, TimesFM was built to forecast, not to tell
series apart, and RISE UP reads its final layer.

## MOMENT

MOMENT is a family of three models from the Auton Lab at Carnegie Mellon University, trained to
fill in parts of a series hidden at random (Goswami et al., 2024). Its training series, the
makers' *Time Series Pile*, come from 13 fields, among them electrocardiograms,
electroencephalograms and the gait of people walking; the makers used only the training part of each
dataset. It reads one measure at a time and rescales each series by its own mean and spread.

Every series MOMENT reads is exactly 512 values long. RISE UP pads a shorter window on the left,
as the makers do, and marks the padding as missing; a longer window, which the makers sub-sample,
RISE UP refuses rather than cut short. 512 values hold 21
days of hourly values, 10 days at 30 minutes and one day at 5 minutes, but not one whole day at one
minute. **It reads each measure in blocks of 8 values and leaves out any block with a missing
value**, so a window needs at least one whole block in every measure: a window whose gaps are
spread all through it may get no vector at all, and the readout cannot score it. Its one pooling,
`mean`, is the mean of the block vectors over the blocks it read; the vector has 512, 768 or 1,024
numbers per measure for the small, base and large models.

**MOMENT's library is installed by hand.** Every release of momentfm on PyPI, up to 0.1.4, requires
version 4.33.3 of the transformers library exactly, which Chronos-2's library cannot use, so no
extra of RISE UP can bring both; and a package on PyPI cannot depend on code fetched from GitHub.
RISE UP therefore names one commit of MOMENT's repository, whose library works beside Chronos-2's,
and you install it after RISE UP:

```bash
pip install "momentfm @ git+https://github.com/moment-timeseries-foundation-model/moment.git@38f7310ad594100747ca2a8357e9c7ca7d323e0e"
```

The double-clickable launcher cannot run this command, so for MOMENT install RISE UP from a
terminal, as [Getting started](../../getting-started.md) explains. Without the library, the
`embed` command says it is missing and prints this command.

## MantisV2

MantisV2 is a small model from Huawei Noah's Ark Lab, trained to give series vectors that a
classifier can tell apart (Feofanov et al., 2026). **It learned from computer-generated series
only**: 2 million series made by a generator called CauKer, which combines random patterns through
random cause-and-effect links, and no real recording. It reads one measure at a time.

MantisV2 was pre-trained on series of 512 values (its library accepts any length that is a multiple
of 32), so RISE UP resamples every series to 512 points by linear interpolation, as the
documentation of mantis-tsfm 1.1.0 suggests: a week of hourly values (168) is stretched, a
day of one-minute values (1,440) shrunk, and shrinking skips values rather than averaging them. The
model cannot be told which values are missing, so its settings include `gap_fill`, and the one rule
offered, `linear`, fills each gap with a straight line between the nearest values on either side,
holding the first or last value flat at an edge. A filled stretch looks like data to the model,
which is the price of this one. Part of the model reads each series rescaled, but each patch's own
mean and spread are read too, so the unit a measure is recorded in changes its vector.

The two poolings are the classification token (`cls`), the default output of mantis-tsfm 1.1.0,
or the mean of the other tokens (`mean`); the vector has 256 numbers per measure. **RISE UP reads
the output of the model's last layer, with one of the two tokens.** Its makers report that the
frozen model works best from an intermediate layer with the two tokens combined: the documentation
of mantis-tsfm 1.1.0 gives the third layer for MantisV2 on the makers' benchmark of 128
classification datasets (UCR; `layer_idx` 2,
counted from 0, with `output_token='combined'`), and the paper adopts the combined token as its
default while noting that it "does not help to strengthen representations from the last
transformer layer" (Feofanov et al., 2026, sections 3.3 and 3.4). RISE UP offers neither the
intermediate layer nor the combined token.

## PAT

The Pretrained Actigraphy Transformer is a small model from the Jacobson lab at Dartmouth College,
trained to fill in a week of movement from which 90 % of its patches were hidden at random (Ruan
et al., 2026). Its training data are one value a minute from people of NHANES, the US National
Health and Nutrition Examination Survey. In 2003–2006 they wore an ActiGraph AM-7164 on the hip,
which records activity counts per minute; in 2011–2014 an ActiGraph GT3X+ on the wrist, whose
"triaxial measurements were summed into a single count per minute" (Ruan et al., 2026). The paper
calls these values counts; the survey's minute file for 2011–2012 gives each axis in MIMS units
(Monitor-Independent Movement Summary) and their sum over the three axes (National Center for Health
Statistics, 2011–2012 documentation).

**The weights RISE UP offers.** The makers' repository offers two sets of weights for each size,
named 29k and 21k after the number of people they learned from. RISE UP offers PAT through its 29k
weights, pre-trained on 29,307 people from the four NHANES cycles of the
paper (2003–2004, 2005–2006, 2011–2012 and 2013–2014), which the makers' accepted paper does not
evaluate. The paper evaluates the 21k weights, pre-trained on 21,538 people from the first three
cycles, and uses the 2013–2014 recordings for fine-tuning and testing its tasks. The repository
describes the 21k set as good for a study of the 2013–2014 recordings. RISE UP claims no
performance for either set. One consequence of the choice: the 29k weights have already seen the
2013–2014 recordings the paper tests on, so a study of NHANES recordings from 2003 to 2014 includes
people the model has seen.

**The licence.** The makers' repository holds one licence, CC BY 4.0, and it states no separate
licence for the weights, which it links for download. RISE UP's copies on Hugging Face
(`RISEUP-Lab/pat-small-29k`, `RISEUP-Lab/pat-medium-29k` and `RISEUP-Lab/pat-large-29k`) are a
format conversion of the makers' 29k encoder weights, from Keras's files to safetensors, and each
carries the makers' attribution, the licence and a link to their repository. RISE UP runs the
encoder with its own PyTorch version of the makers' code, distributed under CC BY 4.0 like the rest
of RISE UP.

**What it reads.** PAT reads one value a minute only, so the canonical tables must hold epochs of
60 seconds, and a window of at most one week (10,080 minutes), the length it was trained on. It
learned from the ActiGraph devices' own per-minute summaries, and its makers tested PAT (their 21k
weights) on those alone; none of the canonical tables' columns is that measure. RISE UP lets it read `enmo`, `mad` or
`steps`, the movement columns, one at a time. It reads each measure in patches of 18 minutes (9 for
the large model). PAT's published encoder takes no mask, and its paper describes no handling of gaps
in what it reads (it excluded people with substantial missing data from its tasks). RISE UP leaves
out any patch with a missing minute, as pre-training left out hidden patches, so a window needs at
least one whole patch in every measure. Its one pooling, `mean`, is the mean of the encoder's output
over the patches it read: 96 numbers per measure.

**Standardised on the training people.** In the paper, the makers standardised each of the three
survey cycles they pre-trained on separately with scikit-learn's `StandardScaler`, and note that
this "does not fully eliminate domain differences" between the devices (Ruan et al., 2026); of the
29k set, the paper says nothing. PAT does not rescale what it reads. RISE UP therefore standardises each minute of the window (minute 0 to 10,079 of a week) with a mean
and a standard deviation fitted on people, each person counting once. Which people depends on the
[protocol](protocols.md). Under the protocols that choose a model and score it, they are people
that no choice and no score of the same round is made on: the training set under a single split;
under nested cross-validation each round's training folds, and every fold for the final round,
which chooses nothing and scores nothing, so the vectors are computed once for each round. The
descriptive protocol, which describes everyone, fits them on everyone. Two designs are refused, because a choice would be made on people the
statistics were fitted on: nested cross-validation with an inner cross-validation
(`inner: "cv"`), and a `bayes` search under nested cross-validation.

## Embedding sets in a spec

An experiment declares what a foundation model reads in its spec, under `embedding_sets`: each set
has a name and four fields, all required. This example, the one the `embed` command's page runs,
declares one set, `chronos`, read by one model. Save it as `chronos-readout.json` in the folder you
run commands from:

```json
--8<-- "docs/user-guide/examples/chronos-readout.json"
```

| Field | Holds |
|---|---|
| `embedder` | the model's name in a spec, from the last row of the table above |
| `params` | the model's settings: `pooling` for every model, and `gap_fill` for MantisV2 and TimesFM 2.5. None has a default, because each decides what a vector means |
| `channels` | the measures the model reads, columns of the `epochs` table |
| `transforms` | one transform per measure: `raw` (the values as recorded), `log1p` for `steps` or `log_mg_plus_1` for `enmo`, the transforms [the circadian features](../features/circadian-and-descriptive.md#the-transform-before-the-cosinor) use |

A model reads a set by naming it among its inputs as `embeddings:<set>`, here
`"sources": ["embeddings:chronos"]`; `embeddings:<id>`, with the id of a computed run, pins that
run. The spec is refused if a set is read by no model, if a model reads a set the spec does not
declare, or if the model cannot read the experiment's windows ([below](#what-cannot-be-embedded)).
The windows are the question's: their resolution and length come from the spec's `unit`, here
7-day windows of hourly epochs.

The readout is the model reading the set, and any learner that reads a table can be one: each
window's vector becomes its row, one column per number. The example trains a logistic regression,
`logreg`, with its default settings, beside a [trivial baseline](../experiments.md). The Models tab
uses a logistic regression for groups and a ridge regression for a number, and searches its
regularisation over six values on the model-selection set (`C` from 0.0001 to 10, or `alpha` from
0.1 to 10,000). A spec you write yourself may use any table learner of
[the model families](families.md), with or without a search, and a model may read a set beside other inputs, such as a feature set.
[The experiment spec](../../reference/experiment-spec.md) gives every field.

One field of the example's task needs a word. `representative`, set to `"all"`, declares that the
demo's people were drawn from the population the question is about, and it is set here only so that
the example can report the Brier score, which depends on how common each group is. A study that
recruited a chosen number of cases and controls, as the demo's 30 and 30 would be in real life,
leaves it out, and its spec is then refused if it asks for the Brier score
([Sampling](../study-design.md#sampling)).

## Computing the vectors

The experiment refuses to train until each set it reads is computed, and says how. On a copy of
the demo folder:

```python
>>> import shutil
>>> _ = shutil.copytree("riseup-demo-models", "my-foundation", dirs_exist_ok=True)
```

```bash
python -m riseup.run.experiment --data-root my-foundation --experiment chronos-readout.json
```

```text
…
  embeddings chronos     : chronos2 {'pooling': 'reg'} on steps (raw); run predict-c2b2e59ec75b3986 (absent, 0/2 parts), 7,700 windows, ~22.9 MiB
  not computed yet: chronos; fitting is refused until they are: python -m riseup.run.embed --data-root my-foundation --experiment …/chronos-readout.json --sets chronos
…
REFUSED: embedding set(s) chronos (absent) are not computed yet: a frozen model must first read the task's windows. Run python -m riseup.run.embed --data-root my-foundation --experiment …/chronos-readout.json --sets chronos (with the same --set overrides, if any), then this command again
```

[`python -m riseup.run.embed`](../../reference/commands/embed.md) computes them. Its page shows the
plan it prints, its options and what it writes; three points belong here.

**Nothing downloads unless you ask.** A model's weights are fetched from Hugging Face only when the
command is given `--download-weights`, and only the files of the one revision RISE UP names; they
are kept in the Hugging Face cache on your computer and found there the next time. Without them the
command refuses, saying how large the download is. On a computer without internet access,
`--weights-dir` takes a copy of the files made by hand; RISE UP cannot check that it is the
revision it names, so the run's `manifest.json` records the weights as unverified (under `weights`,
`"verified": false`). When the dataset folder is a bucket on a
cloud platform (an address starting `gs://`), the refusal adds that whether a model's weights may
be fetched there is the data owner's decision.

**A set is computed once.** The vectors are saved in a *run* (here, one computation of one set's
vectors, kept under `runs/predict-<id>/` in the dataset folder) whose id is worked out from
everything that decides the numbers: the model, its settings and the steps by which RISE UP feeds it
each measure (MantisV2's resampling to 512 points, TimesFM 2.5's subtraction of the first value),
the weights' revision, the measures and their transforms, the windows, and the build of the canonical tables. Another
experiment declaring the same set on the same windows, under any name, reads the same run, and a
new build of the tables gives a new one. The device it runs on and the batch sizes do not enter the
id: they change how fast it runs, and the numbers may differ between devices in their last digits,
from rounding.

**The vectors are a table you can read.** The run's `embeddings/` folder holds one row per window,
with `participant_id`, `window_start`, `window_end` and the numbers as `emb_0`, `emb_1` and so on,
which pandas reads in one call:

```python
import pandas as pd

vectors = pd.read_parquet("my-study/runs/predict-<id>/embeddings")
```

## What cannot be embedded

Some windows a model cannot read, and RISE UP leaves them out rather than fill them in (the
`gap_fill` of MantisV2 and TimesFM 2.5 fills only the gaps of a measure that holds values). Some are refused when
the spec is loaded, before anything is read, with a message naming the model and the rule:

- a window longer than the model reads: more than 512 values per measure for MOMENT, 8,192 for
  Chronos-2, 16,384 for TimesFM 2.5, 32,768 for Chronos-3, or a week for PAT;
- another resolution than one value a minute, for PAT;
- a measure the model does not read: anything but `enmo`, `mad` and `steps`, for PAT.

Others are refused when the `embed` command, or the experiment, reads the dataset folder: windows
at a resolution the folder holds no `epochs` table for, and a measure the table does not hold,
holds no value of in any row, or that the folder's `dataset_description.json` declares unusable
(`UnusableColumns`). A PAT run also stops, with a message counting them, when some minute of the
window holds a value for none of the people its statistics are fitted on, since that minute could
not be standardised. The rest are single windows. **A window with no value in one of its measures,
or, for MOMENT and PAT, no whole block or patch, gets no vector**: it is left out of the table and
counted in the run's `manifest.json` (`n_not_embeddable`, and for each measure
`n_channel_unobserved`). A readout cannot score a window with no vector: the window is left out of
that model's training and predictions and kept in its scored rows as unscored, while the
experiment's other models score it as usual.

So a readout's score can rest on fewer windows, and fewer people, than the other models' scores in
the same experiment, and which windows are left out depends on how complete each recording is,
which may differ between the groups. Before comparing them, read how many were left out: the run's
`n_not_embeddable` counts the windows, and in the experiment's results table each score gives the
number of people behind it (`n_participants`), while the rows whose `metric` is `n_unscored` count
the people a model scored none of, with `n_positive` and `n_negative` splitting them between the
groups of a two-group label. A paired difference between two models is computed only on the people
both score.

## Limits

A kept readout cannot be applied: [`python -m riseup.run.apply`](../../reference/commands/apply.md)
refuses a kept model that reads an embedding set, on any dataset folder, its own included, saying
that such a model "cannot be applied yet". The foundation models themselves are
never trained further on a study's data: the readout is the only part an experiment trains. An
experiment reads computed vectors without loading any foundation model's library, so only the
`embed` command needs `riseup[foundation]`.

## In the dashboard

On the Models tab, step 2 offers **Foundation models for time series**: "Networks already trained
by others on many series, used unchanged. RISE UP trains only a small model, the *readout*, on what
they produce for each window." You choose the model and the measures it reads; the tab sets the
pooling (`reg` for Chronos-2 and Chronos-3, `last` with `gap_fill` `linear` for TimesFM 2.5, `cls`
with `gap_fill` `linear` for MantisV2, `mean` for MOMENT and PAT), reads every measure as recorded (`raw`) and uses the readout described above. A model that
cannot read the study's windows says why. In step 5, *Check and launch*, the button **Let {model}
read the windows** runs the `embed` command for its set, or, where the weights are not on your
computer, **Download {model} ({size})** fetches them first. Reading the windows is not launching
the experiment: press **Launch** afterwards. On a bucket the tab runs nothing and shows both
commands to run from a terminal, and fetching the weights is the data owner's decision.
[The dashboard guide](../dashboard.md) walks through the tab.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in the run's `manifest.json`
(`runs/predict-<id>/manifest.json`) and keeping each bracketed phrase only where it applies. Report
the readout as [the model families](families.md) page describes its learner, and the experiment as
[the protocols](protocols.md) page does.

| Placeholder | Key in `manifest.json` |
|---|---|
| `{version}` | `riseup`, under `packages` |
| `{model}` | `key`, under `embedder`: name the model and cite its paper, such as "Chronos-2 (Ansari et al., 2025)" for `chronos2`; Chronos-3 has no paper yet, so cite its model card, as "Chronos-3-small (Amazon, 2026)" for `chronos3_small`; for TimesFM 2.5, cite its model card and the first TimesFM's paper, as "TimesFM 2.5 (Google Research, 2026; Das et al., 2024)"; for PAT, keep the phrase on its weights |
| `{repository}`, `{revision}` | `model_id` and `revision`, under `embedder` |
| `{measures}` | `channels`, under `spec` then `data`: name each measurement, such as "step counts" for `steps` |
| `{epoch length}`, `{window length}` | `epoch_length_s` and `window_len`, under `spec` then `data` |
| `{pooling}` | `pooling`, under `spec` then `model`: "the vector of the model's REG token" for `reg`, "the vector of the model's classification token" for `cls`, "the vector of the model's last patch" for `last`, "the mean of the model's patch vectors" for `mean` |
| `{numbers}` | `d` |
| `{embedded}`, `{windows}` | `n_embedded` and `n_windows` |

Keep the phrase on the logarithm where a measure's transform, under `spec`, `normalisation` and
`transforms`, is not `raw`; the phrase on missing values that fits the model (masking for Chronos-2 and Chronos-3,
blocks of 8 values for MOMENT, patches for PAT, with 9 minutes for its large model); the phrase
on gaps for MantisV2 or the one for TimesFM 2.5; and, for PAT, the phrase on its weights and the phrase on standardisation,
adding, under nested cross-validation, that the statistics were fitted again in each round, and writing "on all participants" in place of
"on the training participants alone" under the descriptive protocol.

> Each {window length}-day window of {measures} in {epoch length}-s epochs was summarised by the
> foundation model {model}, used without further training (weights {repository}, revision
> {revision}), with RISE UP {version}[; values were log-transformed first]. \[The weights were the
> makers' set pre-trained on 29,307 participants of four NHANES cycles, from 2003 to 2014, which
> their paper does not evaluate.] \[Missing values were masked.] \[Each shorter series was padded
> on the left to 512 values, and blocks of 8 values holding a missing value or padding were left out.]
> \[Patches of 18 minutes holding a missing value were left out.] \[Gaps were filled by
> linear interpolation and each series was resampled to 512 values.] \[Missing values before the
> first recorded value were left out, later gaps were filled by linear interpolation, and the last
> value was carried forward to the end.] \[Each minute was
> standardised with a mean and standard deviation fitted on the training participants alone.] For
> each measure, {pooling} was taken, and the measures'
> vectors were concatenated, giving {numbers} numbers per window; {embedded} of {windows} windows
> could be summarised, and the rest were excluded.

## References

The models:

- Amazon (2026) Chronos-3 model cards, on Hugging Face:
  [amazon/chronos-3-small](https://huggingface.co/amazon/chronos-3-small/blob/807c03969daac1d7048aa2af2b7dadcee11d4747/README.md)
  and [amazon/chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny/blob/2e83f1493447bff4ff28c9e810298afca3d52273/README.md),
  at the revisions RISE UP loads.
- Das A, Kong W, Sen R, Zhou Y (2024) A decoder-only foundation model for time-series forecasting.
  *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235.
  [arXiv:2310.10688](https://arxiv.org/abs/2310.10688)
- Google Research (2026) TimesFM 2.5 model card, on Hugging Face:
  [google/timesfm-2.5-200m-transformers](https://huggingface.co/google/timesfm-2.5-200m-transformers/blob/5a9806b9b291fad9233b5249d88263f1846304d3/README.md),
  at the revision RISE UP loads; and the card of the original weights it converts, which lists the
  training data,
  [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch/blob/1d952420fba87f3c6dee4f240de0f1a0fbc790e3/README.md).
- Ansari AF, Shchur O, Küken J, et al. (2025) Chronos-2: from univariate to universal forecasting.
  arXiv:2510.15821. [doi:10.48550/arXiv.2510.15821](https://doi.org/10.48550/arXiv.2510.15821)
- Feofanov V, Wen S, Zhang J, Pan L, Redko I (2026) MantisV2: closing the zero-shot gap in time
  series classification with synthetic data and test-time strategies. arXiv:2602.17868.
  [doi:10.48550/arXiv.2602.17868](https://doi.org/10.48550/arXiv.2602.17868)
- Goswami M, Szafer K, Choudhry A, Cai Y, Li S, Dubrawski A (2024) MOMENT: a family of open
  time-series foundation models. *Proceedings of the 41st International Conference on Machine
  Learning*, PMLR 235. [arXiv:2402.03885](https://arxiv.org/abs/2402.03885)
- National Center for Health Statistics. NHANES 2011–2012 data documentation: Physical Activity
  Monitor, minute (PAXMIN_G).
  [wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXMIN_G.htm](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXMIN_G.htm)
- Ruan FY, Zhang A, Oh JY, Jin S, Jacobson NC (2026) A foundation model for wearable movement data
  in mental health research. *IEEE Journal of Biomedical and Health Informatics*, 1–11.
  [doi:10.1109/JBHI.2026.3694809](https://doi.org/10.1109/JBHI.2026.3694809). Code and weights:
  [github.com/njacobsonlab/Pretrained-Actigraphy-Transformer](https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer)

The libraries that implement them, each with the citation its makers ask for:

- [chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), version 3.0.0, for Chronos-2 and Chronos-3:
  Ansari AF, et al. (2024) Chronos: learning the language of time series. *Transactions on Machine
  Learning Research*; and Ansari et al. (2025), above.
- [transformers](https://github.com/huggingface/transformers), version 5.19.0, for TimesFM 2.5:
  Wolf T, Debut L, Sanh V, et al. (2020) Transformers: state-of-the-art natural language processing.
  *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System
  Demonstrations*, 38–45. [doi:10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6);
  and Das et al. (2024), above.
- [momentfm](https://github.com/moment-timeseries-foundation-model/moment), at the commit above:
  Goswami et al. (2024), above.
- [mantis-tsfm](https://github.com/vfeofanov/mantis), version 1.1.0: Feofanov V, et al. (2026)
  Mantis: lightweight foundation model for time series classification. *Forty-third International
  Conference on Machine Learning*; Feofanov et al. (2026), above; and Feofanov V, et al. (2025)
  Mantis: lightweight calibrated foundation model for user-friendly time series classification.
  arXiv:2502.15637.
- [PyTorch](https://pytorch.org/), which runs every model, version 2.13.0: Ansel J, Yang E, He H,
  et al. (2024) PyTorch 2: faster machine learning through dynamic Python bytecode transformation
  and graph compilation. *ASPLOS '24*.
  [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)
- [huggingface_hub](https://github.com/huggingface/huggingface_hub), version 1.33.0, which fetches
  the weights.

## Where to go next

[`python -m riseup.run.embed`](../../reference/commands/embed.md) gives every option of the command
that computes the vectors, what it prints and when it refuses. [The model families](families.md)
describes the learners a readout can be, and [Experiments and models](../experiments.md) how a
foundation model's readout competes with the other models of an experiment.
[Reading the results](../results.md) explains its scores.
