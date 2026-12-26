# Getting started

This page takes you from nothing installed to a first look at the
[*canonical tables*](user-guide/tables/canonical-tables.md): the few tables, in the same format
whatever the device, that every later step of RISE UP reads. You need no data of your own. You
install the package, make a *demo dataset* (a practice study of invented people, generated on your
own computer), open it in the dashboard, and read it in Python. The page follows
[What RISE UP is](index.md), which explains the idea behind the software; the pages after it explain
each step of the work, beginning with [Preprocessing](user-guide/preprocessing.md).

## Install RISE UP

RISE UP is a Python package, `riseup`. Before you install it you need two things: a computer it
installs on, which the README's
[Requirements](https://github.com/RISEUP-Lab/riseup/blob/main/README.md#requirements) list, and
**Python 3.14**. RISE UP supports one version of Python at a time, the one that the libraries it is
tested with are published for, so neither an earlier version nor a later one will do. If you do not
have Python 3.14, [python.org](https://www.python.org/downloads/) distributes it.

Everything on this page is typed into a *terminal*, the window that takes typed commands: the
Terminal application on a Mac or on Linux, Command Prompt on Windows.

Install RISE UP into a fresh *virtual environment*, a folder that keeps one project's packages
apart from every other project's. The reason is that RISE UP pins the releases of the two
signal-processing libraries it was checked against, scikit-digital-health and NeuroKit2, because a
new release of either could change the values in your tables without raising any error. Installed
beside the packages of another project, RISE UP may therefore move their versions. On a Mac or on
Linux, these three lines make an environment in a new folder named `riseup-env`, make it the
active one, and install RISE UP into it with its dashboard and its models:

```bash
python3.14 -m venv riseup-env
source riseup-env/bin/activate
pip install "riseup[dashboard,models]"
```

On Windows, in Command Prompt, the same three steps are written with Python's launcher, `py`, and
the environment's own activation file;
[Python's guide to virtual environments](https://docs.python.org/3/library/venv.html) has the
details:

```text
py -3.14 -m venv riseup-env
riseup-env\Scripts\activate.bat
pip install "riseup[dashboard,models]"
```

If the terminal does not know the command in the first line, Python 3.14 is not installed where
the terminal can find it. Once the environment is active, `python` and `pip` are the environment's
own, and `python --version` answers `Python 3.14` followed by a third number. The environment
stays active only in the terminal window where you activated it: in every new window, repeat the
second line before you use RISE UP.

The error a newcomer is most likely to meet comes from `pip`:

```text
ERROR: Could not find a version that satisfies the requirement riseup[dashboard,models] (from versions: none)
ERROR: No matching distribution found for riseup[dashboard,models]
…
```

It means that the environment was made with another version of Python, for which there is no
RISE UP to install; a recent `pip` says so itself, in one more line, which begins
`ERROR: Ignored the following versions that require a different python version`. Delete the folder
`riseup-env` and make the environment again with Python 3.14, as in the first line above.

The names in square brackets are *extras*: optional parts of RISE UP, each bringing the libraries
that one kind of work needs, so that nobody has to install what they will not use.
`pip install riseup`, with no extra, installs the core. The core is enough to make a demo dataset,
to process the [accelerometer](user-guide/sensors/accelerometer.md) of an
[Axivity](user-guide/devices/axivity.md) or an [Empatica E4](user-guide/devices/e4.md), to compute
*features* (the summaries over several days, such as how active a person is or how regular their
daily rhythm, that models read), and to check and read the canonical tables. Each extra adds one
thing:

| Extra | Installs | You need it for |
|---|---|---|
| `dashboard` | Streamlit, and the `viz` extra | the dashboard |
| `viz` | Plotly and Datashader | interactive figures, from Python |
| `e4` | NeuroKit2 | [skin conductance](user-guide/sensors/skin-conductance.md) and [pulse](user-guide/sensors/pulse.md), on the Empatica E4 and the [EmbracePlus](user-guide/devices/eplus.md) |
| `eplus` | fastavro | reading the files of an Empatica EmbracePlus |
| `models` | PyTorch, scikit-learn and the libraries around them | training and applying models, in Python and in the dashboard |
| `xgboost` | XGBoost | gradient-boosted trees |
| `search` | Optuna | Bayesian search of a model's settings |
| `explain` | SHAP and Captum, and the `models` extra | explaining a model you have kept |
| `foundation` | Chronos-2, Chronos-3, TimesFM 2.5, MantisV2 and the Hugging Face client, and the `models` extra | pre-trained [foundation models](user-guide/models/foundation-models.md) for time series |

Name several at once, separated by commas, as in `pip install "riseup[dashboard,models,e4]"`. The
`models` extra is the heaviest, because it brings PyTorch: leave it out if you only mean to process
recordings and read the tables.

How much memory RISE UP needs depends on what you ask of it. Making a demo dataset takes about
1 GB. Processing raw recordings can take much more, and how much depends on the recordings: the
longer a participant's recording and the higher the device's sampling rate, the more memory its
processing needs. The README's
[Requirements](https://github.com/RISEUP-Lab/riseup/blob/main/README.md#requirements) give figures
for Axivity recordings.

The README's [Install](https://github.com/RISEUP-Lab/riseup/blob/main/README.md#install) section
gives two other ways to install, for someone who wants the dashboard alone: a file to download and
double-click, with no terminal, and an install with [uv](https://docs.astral.sh/uv/), a tool that
fetches Python 3.14 itself. Both give you the dashboard and nothing else: the commands this site
describes, `python -m riseup.run.<name>`, run where the package is installed with pip, as above, or
through uv as the README shows.

## Make a demo dataset

You could learn RISE UP on your own study, but it is a slow way to learn. The recordings first have
to be laid out in a folder and processed, and when a result surprises you, you cannot tell a mistake
from a finding, because you do not know what the data hold. A demo dataset removes both obstacles.
It is a complete [*dataset folder*](user-guide/tables/dataset-folder.md), the folder a study's files
and tables live in, filled with invented people and invented data and made in seconds; and every
difference between its groups was planted on purpose, so you know what there is to find. Nothing in
it is anyone's data, and its effects have no clinical meaning. Every example on this site runs on a
demo dataset.

There are three kinds, because learning RISE UP has two halves: processing a device's files into
the canonical tables, and everything that comes after. The `sessions` kind is for the first half:
it holds a device's own files, not yet processed. It is named after RISE UP's word for one stretch
of recording: a *session* is one deployment of a device on a participant, from the day they put it
on to the day they hand it back. The other two kinds are for the second half, and hold canonical
tables already made ([What RISE UP is](index.md) introduces the tables). The `episodic` kind is a
study recorded in short sessions, one at each of several visits, with nothing recorded in between;
the `longitudinal` kind is a study of continuous, everyday wear over months.

| Kind | The invented study | What the folder holds | On disk, at full size |
|---|---|---|---|
| `sessions` | 8 people each wear an Empatica E4 for one 41-hour session | the E4's own files (acceleration, skin temperature, skin conductance, pulse), not yet processed | about 0.9 GB |
| `episodic` | 80 people each wear an E4-like wristband for a 41-hour session at each of four visits, four weeks apart; two people miss the last visit | canonical tables with one row per minute, and per hour: movement, pulse rate, skin temperature, skin conductance, each night's sleep | about 16 MB |
| `longitudinal` | 120 people wear a [consumer wristband](user-guide/devices/consumer.md) every day for 24 weeks, with a visit every four weeks | canonical tables with one row per hour: steps, heart rate, each night's sleep | about 3 MB |

In each kind, half the people are cases and half controls, and the
[*participants file*](user-guide/tables/dataset-folder.md#the-participants-file), the table that
lists a study's people and their sessions, records a symptom score for each session. The two kinds
that hold tables are therefore ready for the three analyses RISE UP runs: telling cases from
controls (classification), predicting the symptom score (regression), and finding groups in the data
without being told of any (clustering). For the last, the data hold two groups that differ in how
active they are, and the `lifestyle` column of the participants file lets you check what a
clustering found. The `sessions` kind is for processing, not for modelling: eight people with one
session each are too few.

```mermaid
flowchart LR
    S["sessions demo<br/>the device's own files"] -->|"python -m riseup.run.e4"| T["Canonical tables"]
    E["episodic demo"] -->|"already made"| T
    L["longitudinal demo"] -->|"already made"| T
    T --> D["Dashboard"]
    T --> P["Python"]
```

The diagram shows what separates each kind from an analysis. The `sessions` demo has to be
processed first, by the same command as a real E4 study; the other two can be opened in the
dashboard, or read in Python, as soon as they are made.

In the dashboard, the Dataset tab makes any of the three, at its full size, in its section "Make a
demo dataset". From a terminal, the command is
[`python -m riseup.run.demo`](reference/commands/demo.md), which takes the folder to write
(`--data-root`) and the kind (`--kind`). The examples on this site use small versions, four people
of each kind, so that they are quick to make and what you see matches the page. Make them in the
folder you will work in:

```bash
python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
```

The first three commands make the datasets, each in a new folder. The fourth processes the
`sessions` one into canonical tables, from its accelerometer alone, which needs no extra; its
output is explained on the [`python -m riseup.run.e4` page](reference/commands/e4.md). Together the
four take about half a minute on a recent laptop (an Apple M4 Pro) and write a little under half a
gigabyte, nearly all of it the raw signal of the `sessions` demo. Each demo command ends by saying
what it made and what to do next. This is the `longitudinal` one:

```text
demo dataset : longitudinal
folder       : riseup-demo-longitudinal
seed         : 0
participants : 4 people, 24 sessions in the participants file
size         : about 0.2 MiB in 8 files (an estimate)
time to make : about 5 s on a recent laptop (an estimate)

making the demo dataset ...
…
wrote        : riseup-demo-longitudinal
participants : 4 people, 24 sessions in the participants file; 8 files, 0.2 MiB
…
next:
  check it: python -m riseup.run.check_tables --data-root riseup-demo-longitudinal
  explore and model it: start the dashboard (riseup-dashboard) and open riseup-demo-longitudinal on the Dataset tab
```

The 24 sessions are the rows of the participants file: each of the four people has six, one for
each four-week stretch of the recording, closed by a visit. Sizes are printed in MiB, a unit about
5% larger than the MB. The lines left out here name the data problems planted in the dataset, such
as a wristband with no heart-rate sensor, which the [command's page](reference/commands/demo.md)
explains.

For modelling you need more than four people. Leave out `--participants 4` and a kind is made at
its full size, the one in the table above; each takes under 15 seconds to make on the same laptop.
A demo dataset is only ever written into a new or an empty folder, so that it can never overwrite
files of yours: to make a kind again, at another size for instance, name another folder or delete
the first one. The [command's page](reference/commands/demo.md) describes what each kind holds in
detail and every option, among them `--dry-run`, which says what would be made, and how large,
before anything is written.

## Start the dashboard

The dashboard is RISE UP's graphical application: the steps this site describes as commands can be
run there without writing code. It comes with the `dashboard` extra, and starts from a terminal:

```bash
riseup-dashboard
```

It prints the address it is running at, then lines from the web server it runs on, and opens
that address in your browser:

```text
RISE UP is running at http://127.0.0.1:8501
…
```

`127.0.0.1` is the address of your own computer, and the only one the dashboard listens on.
Although it opens in a browser it is not a website: the page is served by your machine, and no
other computer can open it. The number after the colon is the *port*, 8501 unless another program
is using it, in which case the dashboard takes the next free one. It runs until you stop it, with
Ctrl-C in the terminal it was started from.

On the Dataset tab, type the path to a dataset folder, or pick it with the Browse… button, and
press Open; the same tab makes the demo datasets. The [dashboard guide](user-guide/dashboard.md)
walks through every tab. The command has three options:

| Option | Default | Meaning |
|---|---|---|
| `--port PORT` | the first free port from 8501 | The port to listen on. |
| `--headless` | off | Do not open a browser: for a remote machine, where there is none to open. |
| `--print-command` | off | Print the equivalent `python -m streamlit run` command and stop, without starting anything. |

`python -m riseup.dashboard` starts the dashboard too. Where the `dashboard` extra is not
installed, either command says so, and gives the line that installs it, instead of starting.

## Read the tables in Python

Everything the dashboard shows comes from the canonical tables in the dataset folder. In Python
you read them with
[`riseup.preprocessing.read_canonical_tables`](reference/api/read_canonical_tables.md), which
returns them as pandas DataFrames. Start Python in the folder where you made the demo datasets, and
read the `longitudinal` one:

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables("riseup-demo-longitudinal")
>>> {name: frame.shape for name, frame in tables.items()}
{'epochs': (16051, 18), 'coverage': (672, 7), 'intervals': (601, 25), 'daily': (672, 11)}
```

Four tables come back, each shown here with its numbers of rows and columns. `epochs` has one row
per person per *epoch*, the fixed slice of time that one row summarises, which in this dataset is
an hour. Four people over 168 days would make 16,128 hours; the 77 that are absent are evening
hours in which the wristband was on its charger and recorded nothing. `coverage` and `daily` each
have one row per person per day (4 × 168 = 672), and `intervals` has one row per night of sleep.
Now look at three hours of one person's first morning:

```python
>>> epochs = tables["epochs"]
>>> one = epochs[epochs["participant_id"] == "demo-002"]
>>> one[["timestamp", "steps", "hr_avg", "wear_flag"]].iloc[7:10]
               timestamp  steps  hr_avg  wear_flag
4022 2025-01-31 07:00:00  236.0   72.01       True
4023 2025-01-31 08:00:00    0.0   72.11       True
4024 2025-01-31 09:00:00    0.0   71.41       True
```

Each row is one hour: the steps counted in it, the mean heart rate, and whether the wristband
counts as worn. The times are local, as the person's own clock showed them. The table has other
columns too, and in this dataset they are empty:

```python
>>> epochs[["enmo", "temp_avg", "sleep_stage"]].isna().all().tolist()
[True, True, True]
```

In `epochs`, this invented wristband fills steps and heart rate only, so the columns for movement,
temperature and sleep stage hold missing values, never zeros; its nights of sleep are in
`intervals`. That is the rule in every study: the columns are the same whatever the device, and a
device fills only those it measures.

A folder may hold `epochs` at more than one epoch length, as the `episodic` demo and the processed
`sessions` demo do, with minutes and hours. Read without saying which, such a folder makes the
function raise a `ValueError`, whose message names the lengths found, in seconds (`[60, 3600]`),
and asks for `epoch_length_s`. Pass it to choose, here the minutes:

```python
>>> minutes = read_canonical_tables("riseup-demo-episodic", epoch_length_s=60)
>>> minutes["epochs"].shape
(34440, 18)
```

## Where to go next

[Preprocessing](user-guide/preprocessing.md) explains how a study's recordings become the canonical
tables: what you bring, what the tables hold, and which methods do the work. It processes the
`sessions` demo you have just made, and the [Empatica E4 page](user-guide/devices/e4.md) describes
that device's route in full. The [`python -m riseup.run.demo` page](reference/commands/demo.md)
has every detail of the demo datasets, and the [dashboard guide](user-guide/dashboard.md) walks
through the dashboard tab by tab.
