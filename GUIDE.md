# A guide to the RISE UP dashboard

This guide to RISE UP 0.1.0a6, an alpha release, walks through the dashboard tab by tab: what each
step does, in a few lines, and which library does the work. It is a short introduction; the pages
named at its end go into more detail.

## What is RISE UP

RISE UP is an open-source research tool for clinical researchers who work with data from wearable
devices. It turns the recordings into tables that every analysis can read, then helps you ask
clinical questions of them with machine learning, from telling groups apart to spotting when a
person's pattern changes (under development).

It comes in two forms: a Python package, and a dashboard built on top of it, which you can use
without writing any code. RISE UP is free to use and adapt under the CC BY 4.0 licence.

What it offers:

- **No code needed, and nothing hidden.** Each job the dashboard runs is one of the package's
  commands (`python -m riseup.run.<name>`), shown on the page with the settings you chose, so you
  can re-run it, share it or quote it in a methods section. If you code, you can call the same
  functions yourself and adapt them to your study: the README's "From a terminal" shows how to read
  the canonical tables in Python and names the package's two entry points.
- **Your data stay on your computer.** The page is served by your own machine, none of your data
  is sent anywhere, and once installed it works offline.
- **One format, whatever the device.** RISE UP reads recordings from Axivity, Empatica E4 and
  Empatica EmbracePlus devices, and tables you have already made from other devices. All of them
  become the same **canonical tables**: `epochs`, measures at regular, fixed intervals (from every
  second to every hour), with whether the device was worn; `intervals`, one row per night, measured
  over the main sleep episode; and `daily`, one row per calendar day, with its totals, its wear time
  and whether it counts as a valid day. Everything after the canonical tables works the same
  whatever the device.
- **Three analyses in the dashboard**: classification (two groups or more), regression (a number,
  such as a symptom score) and clustering (groups found without labels). Each offers several
  models, from simple linear ones and tree ensembles to neural networks and pre-trained foundation
  models for wearable data and for time series in general.
- **Established methods, not new ones.** Wherever a standard method and a validated library exist,
  RISE UP uses them, and each tab below names the library that does the work.
- **Honest evaluation by design.** Every choice in building a model is made on data kept apart from
  the people it is finally scored on. **Check** shows what a step would do before anything is
  written, and every model's score is set against chance.

The dashboard's tabs follow the order in which a study is done and reported:

| Tab | What you do there |
|---|---|
| **Home** | read what RISE UP is for and how to begin |
| **Dataset** | open a dataset folder and see what it lets you do |
| **Preprocess** | turn the recordings into tables, and compute features |
| **Explore** | look at the cohort, and at one person's recording |
| **Study design** | decide the question: the analysis, the labels, the windows, who is used for what |
| **Models** | choose the models that can answer it, and train them |
| **Results** | read what they found |
| **Contact** | write to the team |

> **RISE UP is research software, provided strictly for scientific research. It is not a clinical
> decision support tool and not a medical device:** it is not certified or intended for clinical use,
> and may not be used to support decisions about a person's diagnosis, monitoring or treatment.

## Installing and starting it

**Download and double-click**, on a Mac with Apple Silicon (M1 or later) and macOS 26 or later, or a
Windows PC with an Intel or AMD processor: download `RISE-UP-macOS.zip` or `RISE-UP-Windows.zip`
from the [latest release](https://github.com/RISEUP-Lab/riseup/releases/latest), open it, and
double-click the file inside. Your computer asks whether to trust it (the
[README](https://github.com/RISEUP-Lab/riseup/blob/main/README.md#download-and-double-click) shows
what to click). The first time, the file installs everything RISE UP needs, every optional extra
below included: a few minutes, once. Then the dashboard opens. Keep the window the file opens while you use RISE UP;
closing it stops RISE UP. It cannot install MOMENT, one of the foundation models, whose library is
installed by hand: for MOMENT, install RISE UP from a terminal, as the README's "Extras" says.

**From a terminal**, on any computer, RISE UP needs Python 3.14. The simplest route is
[uv](https://docs.astral.sh/uv/), which also fetches Python 3.14 if you do not have it:

```bash
uv tool install --python 3.14 "riseup[dashboard,models]"
riseup-dashboard
```

`riseup-dashboard` starts the app and opens it in your browser. With pip, install it into a fresh
virtual environment on Python 3.14. The page follows your computer's light or dark setting; to fix
one, pick **Light** or **Dark** in the ⋮ menu at the top right.

The command names the `models` extra because the dashboard's analyses need it. Some work needs
another optional extra added inside the square brackets: `e4` or `eplus` to process Empatica
recordings, as in `uv tool install --python 3.14 "riseup[dashboard,models,e4]"`. The
[README](https://github.com/RISEUP-Lab/riseup/blob/main/README.md) lists the other extras and how much
memory your computer needs to process raw recordings. On Windows, keep your dataset folder at a
short path, such as `C:\data\my-study`. To see the options for starting the app,
such as using another port, type `riseup-dashboard --help`.

## What happens to your data

RISE UP runs entirely on your computer. Although it opens in your web browser, it is not a website:
the page is served by your own machine, no other computer can open it, and once installed it works
without an internet connection. (On a cloud virtual machine you reach it through the platform's port
forwarding.) Nothing is sent anywhere: Streamlit's
usage statistics are off, the page loads nothing from the internet, and jobs report to no tracking
service. The one exception is a foundation model's published weights, downloaded from Hugging Face
when you ask and cached on your computer. Apart from those and a small record of the jobs the app
started (`~/.riseup/runs/`), everything is written into your dataset folder.

Every number is shown exactly, small counts included, so keeping to your data's policy on what may
leave your computer or be published is up to you. For a dataset in cloud storage (such as
`gs://my-bucket/my-study`), a banner reminds you of that policy, Study design and Models show each
command for you to run in a terminal, and Explore ▸ Cohort saves its tables into the dataset folder
instead of downloading them.

## The dataset folder

RISE UP works on one **dataset folder** per study:

```text
my-study/
├── dataset_description.json   the dataset's name, and how its tables are saved
├── participants.tsv           one row per participant, or per session (or .csv, or .parquet)
├── participants.json          what each column of the participants file means (optional)
├── sourcedata/                the recordings, as the devices saved them
└── wearables/                 the canonical tables
```

You supply the description, the participants file (RISE UP reads it and never writes it), and
either `sourcedata/` or `wearables/`; the README's "Use your own data" says what each file holds.

The **canonical tables** are the one format every part of RISE UP reads, whatever the device.
`epochs` cuts the recording into fixed time slots (**epochs**, from one second to one hour), with
one row per person per slot saying what was measured and whether the device was worn. `intervals`
has one row per night of sleep, and `daily` one row per day, with wear time and whether the day
counts as valid. `coverage`, which RISE UP derives itself, records which days hold data. The
documentation's page on the canonical tables describes every column.

As you work, RISE UP adds `features/`, `labels/`, `splits/`, `specs/`, `runs/`, `analysis/` and
`figures/` to the folder. Experiments share some of these, so moving or deleting them by hand can
break one.

## Home

Home introduces RISE UP. Its **Getting started** points you to the Dataset tab, where you open your
dataset folder, and to this guide. The notice on research use, quoted above, is here too.

## Dataset

Type the path to your dataset folder, or pick it with **Browse…**, and press **Open**; to close it,
empty the box and press **Open** again. The page works out what the folder holds by measuring it,
without asking which study or device the data come from (sizes are in decimal megabytes and
gigabytes).

It lists what you can do, such as viewing recordings or building the canonical tables, each with
the tab where it is done, and what you cannot do yet, grouped by the one thing that would unlock it
(adding a participants file, for instance). For the participants file it shows the people and
columns, the columns that could group the cohort, such as sex, and any identifier that cannot
become a file name, since only letters, digits, `.`, `_` and `-` can. For each canonical table it
says whether the table is finished and safe to read, which signals carry values and which feature
sets exist, and it counts the original recordings by file type. Further down, **Explore the
participants file** shows the file itself, every column, and one column's counts and figure;
free-text columns stay hidden until you ask, since prose can identify people.

You can use RISE UP with your own data from the start. If you have no data at hand, **Make a demo
dataset** writes a practice dataset of invented people into an empty folder you choose. *A long study, for modelling* follows 120 people for 24 weeks. *Short
visits, for modelling* has 80 people, each recorded for 41 hours by an Empatica E4-like wristband at
four visits a month apart. Both come ready as canonical tables, with a classification, a regression
and a clustering to try. *A short study, for processing* has 8 people with 41 hours of Empatica E4
files each, for the Preprocess tab. None of them holds anyone's real data. The README's "Try it with
demo data" makes the same from a terminal (`python -m riseup.run.demo`).

## Preprocess

Preprocess has two parts, shown as tabs at the top. The first, **Canonical tables**, turns the
device's own files in `sourcedata/` into the canonical tables, in four steps. First
you say where the data come from: Axivity (`.cwa` files), Empatica E4 (its CSV exports), Empatica
EmbracePlus (its Avro files), or **My own canonical tables**; the page suggests the format your
folder matches and lists what passed and what is missing. The **Settings** come next, the common
ones first (the epoch length, the signals, an optional coarser second table) and the advanced ones
by topic, each at RISE UP's default until you change it. A setting with no default, because it
changes what the tables contain, is marked **needs your decision**; so is the **Source label** where
the folder's `dataset_description.json` gives no `Acronym`, since every row needs one. The page then
shows the **Command** exactly as it will run, says under it any setting the command would refuse
(a range whose lower end is above its upper, say), and **Run** starts it once nothing is refused,
with an estimate of the time it will take.
The **Effort level** sets how many participants are processed at once: one on Low, up to two on
Medium and up to four on High, fewer when the computer's free memory would not hold them. The
tables come out the same at every level; only the time changes.

A build runs as its own process, so you can close the page. When you come back it shows the
progress, **Stop** ends it, and starting it again carries on where it stopped. A build that left
every participant out makes no tables: the page lists the reasons, and **Build again** starts over
with the settings you change. A finished build
shows when it was built, and **Settings used** lists every setting, for a methods section.
**Check my tables** checks a sample of tables you supply against the standard RISE UP's own tables
meet. Movement, wear and sleep are computed with
[scikit-digital-health](https://pypi.org/project/scikit-digital-health/), pulse and skin
conductance with [NeuroKit2](https://github.com/neuropsychology/NeuroKit).

The second part, **Features**, cuts the tables into **windows** of whole days and computes, for each window, circadian
rhythm features describing the signal's 24-hour pattern (the cosinor fit; IS, IV, RA, L5 and M10)
and the signal's mean and variability, with the field's standard formulas. Circadian features need
several whole days, so a shorter recording gets only the simpler ones. You choose the signal and the
windows, then five settings that have no default because each changes what a feature means, such as
the longest gap of missing days a window may bridge. Each combination is saved as its own **feature
set**.

Take care over this step: the windows are what every model reads. Study design (step 3) takes a feature
set's windows or lets you set them by hand, and in Models a model reading features can only use a
feature set whose windows match the study's. Compute one feature set for each signal you want to
model, with the same window choices each time, and pick windows that suit the study: 7 days for
recordings of weeks or months, 1 day for short recording sessions.

## Explore

**Cohort** says who is in the dataset and lets you keep only the people you want to look at, by
what the participants file records about them (such as sex, age, group or diagnosis) and by what
their label files say (such as who had an episode; label files are made in Study design).
**Measure** summarises their recordings (days recorded, valid days, nights with a sleep window, time
worn) and draws any of these across people, split by a column if you wish. Select people in the
table to open one in **Recording**, or to compare two to four. **The tables behind this page** come
as one zip file with a dictionary of every column, a starting point for a Table 1.

**Recording** shows one person, one recording session at a time, in seven views: **Signal** (one to
fourteen days, with sleep and valid days drawn over it), **Actigram** (one row per day, clock time
across), **Coverage** (which days hold data, all sessions together), **Sleep** (night by night),
**Features** (with each window's quality checks), **Raw signal** (the device's own files, where they
are on this computer) and **Quality checks** (how the recording was processed). The **Compare**
switch puts two to four people side by side on shared scales in every view except Raw signal and
Quality checks, and **Compare these sessions** does the same for one person's sessions. Any figure
can be saved into the dataset's `figures/` folder as PNG, SVG or PDF, with a small file saying how
it was made.

## Study design

Study design sets the question before any model is chosen, in six steps. What you choose here (the
label file, the split and the design) is your study's **question**: every experiment you run on it
is grouped under that question in Results, so their models can be compared. A **step bar** names them
in a word each (Analysis, Labels, Windows, Level, Split, Sampling), with each one's state and
answer, such as *Classification*, *7-day windows* or *nested CV · demo_v1*. One step is on screen
at a time, with **Back** and **Next**, and a step opens once the ones before it are done.

**Step 1. Which analysis do you want to run?** The page says whether each analysis is ready on this
dataset or what it still needs. Three are built:

- **Classification** asks which group a person, or a recording session, belongs to: a case or a
  healthy control, say, or a session during an episode or not. You choose the groups in step 2,
  and results come per person or per recording session (step 4). It is scored with measures such
  as the AUROC, where 0.5 is chance. On the long demo study, try case against control.
- **Regression** asks what number goes with a recording session, such as a rating-scale total. Its
  label file holds numbers, and its results come per recording session, since a person has a
  number at each study visit. It is scored by how far its guesses fall from the true numbers,
  compared with a baseline that always guesses the average (R² and the RMSE, for instance).
- **Clustering** looks for groups of people whose data look alike, with no label guiding it, and
  gives one result per person or per recording session (step 4). You choose how many clusters to
  look for; afterwards, Results can compare them with any label file of categories, such as how
  active people say they are.

The page also lists online novelty detection, which is under development and runs from a terminal.

**Step 2. Which labels do you want to use?** A **label** is what is known about a person apart from the
wearable data, such as a diagnosis or a score, and it is either a **category** or a **number**. Each
label is kept in its own **label file**. You can make one from a column of the participants file
(its categories, its numbers, or its numbers cut into ranges you set) or add one you wrote, and
**Check** shows how many people each category would get before anything is written. Give the file a
name that says what it holds, such as `mood_state`, since Results names its questions after it. For
a classification you then pick the categories the models should tell apart; each becomes a
**group**, and several can be merged into one (*patients*, say). A clustering's clusters can be
compared with a label file afterwards.

**Step 3. Segmentation and windowing.** Models read recordings in **windows** of whole days, cut from the
stretches of recording continuous enough to use. Every model in a study reads the same windows, so
differences in results come from the models. Take a feature set's windows or set them by hand; the
page counts what they give and sketches them on a made-up recording.

**Step 4. The level of the results.** A model scores each window, and a person's window scores are
combined into one **result** per person or per recording session. Results, never single windows,
are compared with the labels.

**Step 5. How this dataset is used.** A **split** fixes which people are used for what, always keeping a
person's recordings together. People can be dealt into **folds** of about equal size, and three
**sets** do three jobs: models learn from the **training set**, the best is chosen on the
**model-selection set**, and it is evaluated once on the **evaluation set**. **Hold-out** uses the
three sets once. **Nested cross-validation** makes each fold the evaluation set in turn, so everyone
is evaluated once. **Describe**, for a clustering, holds nobody out. You can use one of the
dataset's splits, draw a new one (balanced on a label file or a column if you wish) or bring your
own file, for a split by site, say; a table shows how your groups spread over it. Naming the split
after how it was drawn, such as `by_group_5folds`, helps you tell splits apart later.

**Step 6. How the people were recruited.** Either a number was chosen for each group, as in a
case-control study, or people were drawn from the population. Scores that depend on how common each
group is, such as the Brier score, are reported only in the second case. A clustering that reads no
label file is asked this later, on Results, for each label file its clusters are compared with.

**Keeping the evaluation honest.** **Leakage** is information about the answer reaching a model by a
route the design does not allow, which makes the model look better than it is. RISE UP keeps each
person's recordings in one set, makes every choice on the model-selection set and never on the
evaluation set, and fits any standardisation on each round's training set only; the permutation
control (Models, step 4) checks that this held. What it cannot see is a label that can be guessed from
something else, such as when a visit took place. The long demo study plants one on purpose
(episodes begin only after the second visit), and looking for such confounds stays your job.

Last comes **Your study**: how many results the study gives, anyone holding more than one label,
and the study summed up in a line per step. **Open a saved experiment** loads one here to change it.

## Models

Models trains models for the study you designed, in five steps on a step bar like Study design's
(Selection, Models, Score, Controls, Launch), with **Your study** summed up above them.

**Step 1. Model selection** says how the best model is chosen: on the model-selection set, in one of two
ways you pick under nested cross-validation, or not at all under Describe. Under nested cross-validation
it also says how many people one fold holds (of each group, where the study has groups) and how many
candidate settings each round compares, and, for a study with labels or values, gives one line of advice
on the two ways; neither is marked as recommended.

**Step 2. The models.** A **trivial baseline** is added for you. It reads neither the wearable
data nor any other table, and guesses from the labels of the training set alone, for
example from how often each group occurs, or at random. A model that does not clearly beat it has
not shown that the wearable data say anything about the label. **Add a model**
offers four families:

- **Classical machine learning** from [scikit-learn](https://scikit-learn.org/): logistic
  regression, random forest, gradient boosting, ridge regression for a number,
  [XGBoost](https://xgboost.readthedocs.io/), or any scikit-learn model. These read a table per
  window built from one feature set, the person's age and sex, a summary of their nights, or any of
  these together.
- **Deep learning**: [PyTorch](https://pytorch.org/) networks that read the recording itself, namely
  a multilayer perceptron, a convolutional network, an LSTM and a Transformer, plus, for a
  classification, an LSTM or Transformer over a person's consecutive windows.
- **Foundation models for time series**: published networks used unchanged,
  [Chronos-2 and Chronos-3](https://github.com/amazon-science/chronos-forecasting),
  [TimesFM 2.5](https://github.com/google-research/timesfm),
  [MOMENT](https://github.com/moment-timeseries-foundation-model/moment),
  [MantisV2](https://pypi.org/project/mantis-tsfm/) and the
  [Pretrained Actigraphy Transformer](https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer).
  RISE UP trains only a small model on what they give for each window, and one that cannot read the
  study's windows says why.
- **Trivial baselines** other than the one already added.

Each model you choose appears as a card. A model the chosen score cannot rank is still trained, and
its card says **Won't compete**. For a clustering the choice is k-means, a Gaussian mixture and,
under Describe, Ward's hierarchical clustering (all from scikit-learn), beside clusters drawn at
random. The random clusters are only a sanity check, since the scores of agreement with a label
(Results) already put chance at 0. Under Describe nothing chooses the number of clusters, so to
compare several, add one model per number.

Each model's **hyperparameters**, the settings fixed before it learns, can be given one value,
searched for (over a grid, at random, or with a Bayesian search in [Optuna](https://optuna.org/)) or
written as YAML; the command line's own checks run on every change.

**Step 3. Criterion for model selection, and the cut-off.** Choose the score that picks the best model.
It has no default, because it decides what "best" means. With two groups, the page also asks where
the **cut-off** comes from, the threshold that turns a score into a group, which scores such as
sensitivity need.

**Step 4. Controls.** A **permutation control** trains and scores a model again with the labels shuffled
among the people, twenty times by default. It should do no better than chance; if it clearly does,
the model is learning something other than the wearable data, such as a leak between the sets.

**Step 5. Check and launch.** As you choose, RISE UP checks the experiment, lists anything still to
choose, and counts the windows, people and trainings it would run. Give the experiment a name that
says what it compares, such as `mood-steps-vs-heart-rate`, and a sentence saying what it asks.
**Save without launching** keeps the recipe in `specs/`, to reopen or run from a terminal;
**Launch** saves it and runs it in the background, with **Stop**, and launching again resumes it. A
model that turns out not to be scorable in some round is left out of that round, and Results says
why. The check refuses an experiment whose kept models would take more than 5 GiB, and says how to
keep less.

Below, **Experiments on this dataset** lists the experiments already run, and any of them can be
reopened and changed.

## Results

Start by picking a **question**, the experiments that share a label file, a split and a design from
Study design, named after them. Then pick one of its experiments.

The page first lists **every model tried on this question**, with its best score on the
model-selection set. **What this experiment found** comes next: the model chosen and, for a model
that tried several settings, what it tried and which won. A table for each score then gives each
model's score on each set of people, with its **interval** where it has one: the range the score
would plausibly take with other people like these. A tick marks the best model on each set, and the
trivial baseline's row is shaded. A model worth having beats the baseline on the evaluation set,
where nothing was chosen (for a clustering, the random clusters are only a check). Under nested
cross-validation, the row *the procedure: choose, then test* is the honest score of the whole
procedure. A line under each table says whether the score has a published rule of thumb or only
ranks the models, a warning names any model that could not be scored in some round and why, and the
permutation controls follow.

**Each model in detail** shows ROC and calibration curves for a classification, or predicted
against observed values for a number, and the **kept model**: the trained copy the experiment kept,
with what it was trained on.

For a clustering, the page shows how many people each cluster holds, how well separated the
clusters are, and who falls in which cluster compared with any label file of categories. Where the
people were drawn from the population, **AMI** and **ARI** score how far the clusters agree with the
categories, from 0 (chance) to 1 (the same division); otherwise the page shows how each category's
people spread over the clusters. **Compare and keep the result** runs such a comparison with another
label file later, without refitting, and keeps it, dated. None of these comparisons changes the
experiment's own choice, which was made without any label.

Last, **Where this experiment's files are** lists its files and says which hold rows about
individual people. Testing a kept model on another dataset is done from a terminal, with
`python -m riseup.run.apply`.

## Contact

Contact opens by asking what you think of RISE UP: what works, what does not, and what you would
need to use it in your own research, and gives the team's shared mailbox,
riseup-lab@googlegroups.com. Below it, **Useful links** lists four places: the code and
this guide; the [issues](https://github.com/RISEUP-Lab/riseup/issues) page, to report a problem or
ask for a feature; the package on PyPI, to install or update; and how to cite RISE UP
(`CITATION.cff`). When you report a problem, say which version you run (it is shown at the foot of
every page), and never include data about participants.

## Where to go next

This guide is one page of the [RISE UP documentation](https://riseup-lab.github.io/riseup/), whose
other pages go into more detail.
*Getting started* takes you from installing RISE UP to a first look at the canonical tables of a
demo dataset. *Preprocessing* explains how a study's recordings become the canonical tables and
which methods do the work, and *Devices* and *Sensors* give a page to each device and each sensor.
*Tables* describes the dataset folder and every column of the canonical tables, and *Reference*
documents the functions and commands that make, read and check a dataset folder's tables, and the
one that makes a demo dataset. From a terminal, `python -m riseup.run.<name> --help` lists a
command's settings.

Where this guide and the dashboard disagree, or something does not work as described, please tell
us in an [issue](https://github.com/RISEUP-Lab/riseup/issues).
