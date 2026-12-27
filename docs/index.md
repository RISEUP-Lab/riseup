# What RISE UP is

RISE UP is an open-source research tool for researchers who work with data from wearable
devices: the movement, sleep, temperature, pulse and skin conductance that wrist-worn devices
record day and night. It takes a study's recordings from the device's own files to an analysis,
such as telling people with a condition from people without it, or finding groups in a cohort, by
one path that works whatever device the study used. It is built for researchers in health, and in
mental health first of all.

RISE UP is available to use in two forms. The **dashboard** is a graphical application, for working without
writing code. The **Python package**, `riseup`, is the same software as a library and as commands
you run in a terminal or an IDE; the dashboard is built on it. This site documents the package. For the
dashboard, read the [dashboard guide](user-guide/dashboard.md).

The figure shows what it does at a glance, read from left to right: whatever a study brings, it is
first brought to one common format, the canonical tables, and every analysis starts from there.

<figure markdown="span">
  ![What RISE UP does: raw recordings, or tables from any other device, become the canonical tables; with what is known about each person they lead to classification, regression, clustering and, under development, online novelty detection; every model is compared with the others and with chance, and the chosen one is kept.](user-guide/img/overview.svg)
  <figcaption>What RISE UP does, from a study's data to its results. What is dashed is not in this
  release (a reader for consumer devices, such as Fitbit) or is under development (online novelty
  detection).</figcaption>
</figure>

!!! warning "Research software, not a medical device"
    RISE UP is provided for scientific research only. It is not certified or intended for clinical
    use, and must not be used to support decisions about a person's diagnosis, monitoring or
    treatment.

## The problem: every wearable study is different

Wearable studies differ along two axes. The first is how the device is deployed. Some studies
record people in *sessions*: a participant wears a device for a week, or for two days around a
clinic visit, and the study may repeat this months later. Others record *continuously*: people
wear their own smartwatch for months or years as part of their everyday life. The second axis is
the device. Research-grade devices, such as the [Axivity AX6](user-guide/devices/axivity.md) or
the [Empatica E4](user-guide/devices/e4.md), store the raw signal, many samples a second, and make
no judgement about what it means. [Consumer devices](user-guide/devices/consumer.md), such as a
Fitbit or an Apple Watch, generally keep only the summaries their manufacturer's software computes:
steps per minute, heart rate, a sleep score. Consumer devices tend to be preferred for continuous,
everyday monitoring at scale, because so many people already wear them.

Each pairing of deployment and device arrives in its own shape. A week of an Axivity on the wrist,
sampled 100 times a second on three axes, is about 180 million numbers in the device's binary
format. Three years of a Fitbit is a table of step counts per minute. Before any analysis can
start, someone has to write code that reads the files, finds when the device was worn and when
the person slept, and summarises the signal into something a statistician can use. In practice
each study writes that code again, and the analysis built on top of it rarely runs on the next
study without being rewritten.

## The idea: bring every study to the same meeting point

RISE UP fixes one meeting point, the same few tables for every study, and brings each dataset to
it. Everything that comes afterwards is written once, against those tables, and so works on any
study:

```mermaid
flowchart LR
    R["Research-grade device<br/>(raw signal)"] --> RA["Adapter"]
    RA --> SP["Sensor pipelines<br/>(shared by every device)"]
    C["Consumer device<br/>(manufacturer's summaries)"] --> CA["Adapter"]
    O["Tables you made yourself"] --> CH["Checks"]
    SP --> T
    CA --> T
    CH --> T
    T["Canonical tables<br/>(what the device recorded)"] --> F["Features"]
    L["Outcome tables<br/>(what is known about each person)"] --> M
    F --> M["Experiments and models"]
    M --> RS["Results"]
    T --> D["Dashboard"]
    RS --> D
```

An **adapter** is the piece of RISE UP that knows one device's file format. There are two kinds,
because devices give two kinds of data. A research-grade device gives the raw signal, so its adapter
reads the files and hands the signal to processing steps that every device shares: the
[accelerometer](user-guide/sensors/accelerometer.md) of an Axivity and the accelerometer of an E4 go
through the same code. A consumer device gives summaries its manufacturer has already computed, so
its adapter has no raw signal to process: it only maps those summaries onto the tables.

What comes out are the **[canonical tables](user-guide/tables/canonical-tables.md)**: one row per
minute (or per second, or per hour) with the movement, the
[temperature](user-guide/sensors/temperature.md) and the other signals of that minute, whether the
device was worn, and whether the person was asleep; one row per night with that night's sleep; one
row per day with its totals. Beside them sit the **outcome tables**, which hold what the study knows
about each person: who has a diagnosis and since when, their age, which people a model is trained on
and which it is tested on. Every later step of RISE UP works from these two kinds of table.

In this release, RISE UP reads three research-grade devices: the Axivity AX3 and AX6, the Empatica
E4 and the [Empatica EmbracePlus](user-guide/devices/eplus.md). An adapter for the consumer data of
the All of Us Research Program (Fitbit) is built and will be released later. If your device is not
one RISE UP reads yet, you can
[write the canonical tables yourself](user-guide/devices/own-tables.md), and RISE UP checks them and
takes over from there.

The practical consequence is that the analysis does not change when the device does. A study that
moves from the E4 to the Axivity runs a different command to make its tables, and the same
analysis afterwards.

The meeting point is a common format, not a common scale. RISE UP does not *harmonise*
measurements across devices: an E4 and an Axivity on the same wrist do not report the same
movement for the same minute, because they sample at different rates and through different
sensors. Every row records which study and which device it came from (the `source` column), so
values from different devices can always be told apart and compared with care.

## The approach: established methods, not new ones

A researcher who has worked with wearable data will ask what each step was validated against.
RISE UP's answer is that it adds no new method where an established one exists. Each processing
step is a published method, run through a maintained library that implements it: the
accelerometer through [scikit-digital-health](https://github.com/pfizer-opensource/scikit-digital-health),
[skin conductance](user-guide/sensors/skin-conductance.md) and [pulse](user-guide/sensors/pulse.md)
through [NeuroKit2](https://github.com/neuropsychology/NeuroKit),
models through [scikit-learn](https://scikit-learn.org), [XGBoost](https://xgboost.readthedocs.io)
and [PyTorch](https://pytorch.org). The pages on each step name the method, its publication, the
library and the settings used, and where RISE UP's settings differ from the library's defaults,
they say why. Where RISE UP does compute something itself, such as deciding whether a day had
enough wear to count, it follows the rule of the field's reference implementations and says so.

What RISE UP adds is the path between those pieces: one route from a device's files to a result,
the same for every study. Every table on that route has a declared format, and is checked against
it wherever it enters, whether RISE UP made it or you did: a table that does not conform is
refused, with the reason, and never silently repaired, so a problem in the data reaches the person
who has to understand it. Three things follow from having one route. You can run every step from
the dashboard without programming, and the dashboard shows the command behind each step, so you
can re-run it, script it or cite it. The range of models is wide, from simple linear models and
tree ensembles to neural networks and pre-trained foundation models, all compared in the same way.
And the evaluation is fair by design: every choice in building a model is made on people kept
apart from those it is finally scored on.

## From the tables to an answer

Once a study has its canonical tables, the rest of the work follows the order in which a study is
designed and reported, which is also the order of the dashboard's tabs.

**Features.** Many questions are about patterns over days rather than single minutes: how regular
a person's daily rhythm is, how active they are, how much that varies. RISE UP computes such
features over windows of days, sliding along each person's recording, with the established
measures of rest-activity rhythm (the cosinor fit, interdaily stability, intradaily variability,
the most and least active hours) and simple summaries (the mean, the spread). Every window also
records whether it had enough valid days to be trusted. See [Features](user-guide/features.md).

**Study design.** Before a model is fitted, the study states its question: what is being
predicted or grouped, from which people, and which of them are used for what. That is where the
outcome tables come in: the labels saying, for example, who is a case and who a control, the dated facts that
may enter a model, and a frozen split of the participants into a training set, a model-selection
set and an evaluation set. See [Study design](user-guide/study-design.md) and
[The outcome tables](user-guide/tables/outcome-tables.md).

**Experiments and models.** An experiment answers one question with several candidate models and
compares them fairly. RISE UP covers three kinds of question: telling two or more groups apart
(classification), predicting a number such as a symptom score (regression), and finding groups
without labels (clustering). The candidates range from linear models and tree ensembles to neural
networks, and include pre-trained foundation models for wearable and time-series data, used as
they were published: each turns a window of a person's recording into a vector, and a small model
learns from those vectors. Every choice, of a model's settings or between models, is made on the
model-selection set; the evaluation set is used for scoring, never for choosing. See
[Experiments and models](user-guide/experiments.md), and for the detail,
[Experiment protocols](user-guide/models/protocols.md), [Model families](user-guide/models/families.md)
and [Foundation models](user-guide/models/foundation-models.md).

**Reading the results.** An experiment ends with a leaderboard: each candidate's score on the
evaluation set, with an interval that reflects how much it would vary over other people, and its
difference from the others. The chosen model can be kept and applied to another study's tables.
Groups found by clustering can afterwards be compared with labels that played no part in finding
them. See [Reading the results](user-guide/results.md).

Your data stay on your computer throughout. RISE UP runs locally, sends nothing anywhere unless
you ask an experiment or a training run to report its metrics to an outside tracking service, and
works offline once installed; the only download it ever makes is a foundation model's published
weights, and only when you ask for them.

## Using the package

The package needs Python 3.14. Install it from PyPI into a virtual environment, with the extras
for the work you plan (here, the models):

```bash
pip install "riseup[models]"
```

The [README](https://github.com/RISEUP-Lab/riseup/blob/main/README.md) lists the extras (the E4
and EmbracePlus readers, the foundation models, the dashboard) and how much memory processing raw
recordings needs.

Most work is done by **commands**, each a step of the path above run on a dataset folder:
[`python -m riseup.run.e4`](reference/commands/e4.md) makes the canonical tables of an E4 study, for
example. The dashboard runs these same commands. In Python, you read the tables a command wrote with
[`read_canonical_tables`](reference/api/read_canonical_tables.md) and work with them as pandas
DataFrames:

```python
from riseup.preprocessing import read_canonical_tables

tables = read_canonical_tables("my-study", epoch_length_s=60)
tables["epochs"].head()
```

To try RISE UP before you have data, [`python -m riseup.run.demo`](reference/commands/demo.md) makes
a demo dataset of invented people, which every example on this site uses. The dashboard's Dataset
tab makes the same demo datasets with a button.

## About this release

This is RISE UP 0.1.0a6, an alpha release: it works, it is tested, and it will change. RISE UP is
developed at Imperial College London, funded by Wellcome through the Mental Health Data Prize, and
released under the [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/).

## Where to go next

[Getting started](getting-started.md) takes you from installing RISE UP to a first look at the
canonical tables of a demo dataset. [Preprocessing](user-guide/preprocessing.md) explains how a
study's recordings become the canonical tables: what you bring, what the tables hold, how each kind
of device reaches them, and which methods do the work. The
[dashboard guide](user-guide/dashboard.md) walks through the dashboard tab by tab.
