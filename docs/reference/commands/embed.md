# `python -m riseup.run.embed`

Let a frozen foundation model read every window of an experiment's
[question](../../user-guide/study-design.md) and save one vector per window, for the small model an
experiment trains on the vectors, the *readout*. Run it before
[`python -m riseup.run.experiment`](experiment.md) for any experiment whose spec declares embedding
sets: the experiment refuses to train until each set it reads is computed, and names this command.
[Foundation models](../../user-guide/models/foundation-models.md) explains the five models, what
each was trained on, how a spec declares an embedding set and where the weights come from; this
page gives the command's options, what it prints and writes, and when it refuses.

```bash
python -m riseup.run.embed --data-root <folder> --experiment <spec.json> [options]
```

The folder and the spec are required; every other option has a default. **Nothing is downloaded
unless you add `--download-weights`.**

## An example

The models demo holds 60 invented people, half of them in the group `case` and half in `control`,
who wear a wristband with their steps and pulse rate in hourly rows. These commands make it, write
the label file and the split the example spec's question reads, and plan the computation of its
one embedding set. The spec, `chronos-readout.json`, is shown on
[Foundation models](../../user-guide/models/foundation-models.md#embedding-sets-in-a-spec): save
it in the folder you run the commands from.

```bash
python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
python -m riseup.run.embed --data-root riseup-demo-models --experiment chronos-readout.json --dry-run
```

The last command prints its plan and stops, before it reads any epoch, loads a model or writes
anything. On a computer where Chronos-2's weights have never been downloaded, the case a new user
meets, it prints:

```text
dataset folder   : riseup-demo-models
experiment       : chronos-readout.json
windows          : 7,700 (7-day windows at 3600 s, 60 participants)

set chronos
  embedder       : chronos2 {'pooling': 'reg'}
  channels       : steps (raw)
  run            : predict-c2b2e59ec75b3986  (absent, 0/2 parts)
  table          : ~22.9 MiB (768 numbers per window)
  library        : installed
  weights        : not on this machine

to compute       : chronos
epochs read      : ~1.0 MiB (1 pass(es): one per run, and one more per run fitted on people; an estimate)
tables written   : ~22.9 MiB
would be refused : set chronos: chronos2's weights (455.8 MiB, on Hugging Face as amazon/chronos-2 at 29ec3766d36d) are not on this machine. Pass --download-weights to fetch them, or --weights-dir with a copy made by hand.

--dry-run: no epoch read, no weights loaded, nothing written. Each set above would be computed into its run directory under riseup-demo-models/runs/.
```

It takes a few seconds on an Apple M4 Pro. Each line says this:

| Line | Says |
|---|---|
| `dataset folder` | the dataset folder the command reads |
| `experiment` | the spec, followed by any `--set` changes to it |
| `windows` | the question's windows: how many, their length and resolution (3,600-second epochs, so hourly), and how many people they come from |
| `set chronos` | the start of one embedding set's lines, one block for each set the command names |
| `embedder` | the model, by its name in a spec, and its settings; for MantisV2, also the number of points each measure is resampled to |
| `shift` | printed only for a model whose measures RISE UP shifts before the model reads them (TimesFM 2.5): each measure's first recorded value in the window is subtracted, so a measure that holds one value from the start is read as constant |
| `channels` | the measures it reads, each with its transform |
| `run` | the id of the run that will hold the vectors, its state (`absent`, `resumable` for a run stopped part-way, `running` or `complete`) and how many of its parts are written; a part holds up to 4,096 windows (`--part-units`) |
| `table` | the size of the table the run will write, and the numbers in each window's vector |
| `library` | whether the model's library is installed |
| `weights` | whether the model's weights are on this computer |
| `to compute` | the sets a real run would compute |
| `epochs read` | how much of the `epochs` table a real run would read, worked out before reading: one pass for each run, and one more for each run whose model is standardised on people (PAT) |
| `tables written` | the size of every table a real run would write |
| `would be refused` | why a real run would refuse a set on this computer: here, the weights are not on it |

The `run` id is worked out from everything that decides the vectors, the build of the canonical
tables included, so it differs on every new build of the demo. **Three lines differ from one
computer to another.** `library` says `installed`, or which library is missing; the `weights` line
then says `not looked for (the library is not installed)`, and `would be refused` names what to
install. `weights` says `on this machine` where the weights are already downloaded, `not on this
machine` where they are not, and `fetched when computed, where not on this machine
(--download-weights)` when the command has `--download-weights`. `would be refused` is printed only
for a set that would be refused, so on a computer holding the weights it is absent. It gives the
weights' size and where they are on Hugging Face (the repository and the pinned revision), and ends
with the options that fetch them or point to a copy. A dry run that finds a set would be refused
still exits with 0, because the plan is what it was asked for.

A copy of the folder is a safe place to compute the vectors:

```python
>>> import shutil
>>> _ = shutil.copytree("riseup-demo-models", "my-embed", dirs_exist_ok=True)
```

```bash
python -m riseup.run.embed --data-root my-embed --experiment chronos-readout.json --download-weights
```

```text
…
  library        : installed
  weights        : fetched when computed, where not on this machine (--download-weights)

to compute       : chronos
epochs read      : ~1.0 MiB (1 pass(es): one per run, and one more per run fitted on people; an estimate)
tables written   : ~22.9 MiB

computing set chronos (chronos2) into predict-c2b2e59ec75b3986
  complete: 7,700 of 7,700 windows embedded (my-embed/runs/predict-c2b2e59ec75b3986)
```

With the weights already on the computer, this took about 45 seconds on an Apple M4 Pro, which
`--device auto` ran on its GPU; the first run also downloads 455.8 MiB. While it works it shows a
progress bar for each set, one step per part. Run again, the command finds the set complete,
refuses rather than compute it again, and exits with 3:

```text
…
  run            : predict-c2b2e59ec75b3986  (complete, 2/2 parts)  -- complete, left as it is
…
every named set is complete: chronos. Refusing rather than computing them again; --overwrite computes them again.
```

The experiment can now train its readout: `python -m riseup.run.experiment --data-root my-embed
--experiment chronos-readout.json` finds the run complete and reads it.

## What the folder must hold

The command builds the experiment's question before anything else, so the folder holds what the
experiment would read:

- a `dataset_description.json` that declares the study's `Acronym`, since every run records the
  study it read ([The dataset folder](../../user-guide/tables/dataset-folder.md));
- the canonical `coverage` table, and an `epochs` table at the resolution of the spec's windows
  (`unit.epoch_length_s`) holding every measure the sets read
  ([The canonical tables](../../user-guide/tables/canonical-tables.md));
- the label file and the split the spec's question names, made by
  [`python -m riseup.run.labels`](labels.md) and [`python -m riseup.run.split`](split.md).

The spec itself can be anywhere: `--experiment` takes its path. To compute a set, the computer also
needs the model's library (`riseup[foundation]`, or by hand for MOMENT) and its weights, either
already downloaded or fetched with `--download-weights`.

## Which sets are computed

By default every embedding set the spec declares, since the spec is refused if any set is read by
no model; `--sets` names some of them. A set already complete is left as it is, and only the
others are computed; when every set named is complete, the command refuses and exits with 3, and
`--overwrite` computes them again. Two sets of the same content under two names are one run,
computed once and reported under both names, the second with `-- the same run as set <name>`.

A set whose model is standardised with statistics fitted on people (PAT) is one run for each round
of the experiment, each fitted on the people that round trains on: one under a single split, one
for each round and one for the final round under nested cross-validation. Its block then has an
`input step` line and one `run (round …)` line for each round, with the number of people its
statistics are fitted on, and the rounds' runs are computed one after another.

## What it writes

Each set's run, in the dataset folder under `runs/predict-<id>/`, and nothing else:

| File | Holds |
|---|---|
| `manifest.json` | what the run is: the model, its weights' repository and revision, and where the weights came from (`weights`: `"verified": false` for a copy given with `--weights-dir`), the measures and transforms, the windows, the device, the versions of RISE UP and of its main libraries, PyTorch among them, and of the libraries that compute the model's numbers (such as chronos-forecasting, momentfm or mantis-tsfm, with transformers and huggingface-hub; under `packages`), and the counts of windows (`n_windows`), of windows embedded (`n_embedded`) and of windows left out (`n_not_embeddable`, and for each measure `n_channel_unobserved`) |
| `embeddings/part-00000.parquet`, … | one row per window embedded: `participant_id`, `window_start`, `window_end` and the vector's numbers, `emb_0` to `emb_767` for Chronos-2 on one measure |
| `standardisation.parquet` | for PAT only: the mean and standard deviation of each minute of the window, fitted on the round's training people |

The parts are written one at a time, so a run stopped part-way keeps the parts it finished and the
same command resumes at the next. While it writes, the command marks the run's folder as in use,
so two commands never write one run at once. A window the model cannot read gets no row
([Foundation models](../../user-guide/models/foundation-models.md#what-cannot-be-embedded)).

## Options

### The folder and the experiment

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder: a path, or a `gs://` address of a bucket. |
| `--experiment SPEC` | required | The experiment's spec, a JSON file declaring the embedding sets. |
| `--sets NAME,NAME` | every set the spec declares | Compute only these sets, by name. |
| `--set PATH=VALUE` | none | Change one field of the spec for this run, as [`python -m riseup.run.experiment`](experiment.md) does; repeat it for several. Give the experiment the same changes, so it finds the same runs. |

### The computer

These change how fast the command runs and do not enter the run's id.

| Option | Default | Meaning |
|---|---|---|
| `--device {auto,cpu,mps,cuda}` | `auto` | Where the model runs: `auto` takes an NVIDIA GPU (`cuda`), then an Apple GPU (`mps`), then the CPU, except that Chronos-3, whose code cannot run on an Apple GPU, takes the CPU there. A device asked for and not present stops the run, and so does `mps` for Chronos-3. |
| `--batch-size N` | `64` | How many windows the model reads at once. Lower it if the computer runs out of memory. |
| `--part-units N` | `4096` | How many windows each part of the table holds. A run stopped part-way must be resumed with the same value. |

### The weights

| Option | Default | Meaning |
|---|---|---|
| `--download-weights` | off | Fetch a model's weights from Hugging Face where they are not on this computer: only the files of the revision RISE UP names, kept in the Hugging Face cache. |
| `--weights-dir DIR` | the Hugging Face cache | Read the weights from this folder instead, a copy made by hand of the files of the revision RISE UP names: `config.json` and a `.safetensors` file. RISE UP checks only that these files are there, not that they are that revision: the run is named by that revision all the same, and its `manifest.json` records the weights as unverified (`"verified": false`, `"from": "a folder given by hand"`). One model at a time: name its sets with `--sets`. |
| `--hf-cache-dir DIR` | Hugging Face's own | The Hugging Face cache to look in and download into, in place of the one Hugging Face uses by default. |

### Running

| Option | Default | Meaning |
|---|---|---|
| `--overwrite` | off | Compute the named sets again from the start, complete or not. While a complete set is replaced, no experiment starts reading it and no other command writes the folder (below). |
| `--dry-run` | off | Print the plan and stop: read no epoch, load no weights, write nothing. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident. This command applies the limit to the tables it would
write as well as to the epochs it would read.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read, or to write, more than this many GiB. |
| `--force-full-read` | off | Go ahead whatever the size. |

## When it stops or refuses

**The folder does not exist.** A mistyped path is refused before anything else, the spec included,
with one line naming it and an exit code of 2, as every command that reads a dataset folder answers
it: `error: no such dataset folder: my-folder`.

**The weights are not on this computer.** Refused with a line naming the set, the size of the
download and the two ways to get them, and an exit code of 1, before any epoch is read. Add
`--download-weights`, or give `--weights-dir` a copy made by hand. On a dataset folder that is a
bucket, the line adds that whether a model's weights may be fetched there is the data owner's
decision.

**The model's library is not installed.** Refused with a line saying which library is missing and
what to install, and an exit code of 1: `riseup[foundation]`, and for MOMENT the `pip install`
command shown on [Foundation models](../../user-guide/models/foundation-models.md#moment).

**Every set named is complete.** The command says so and exits with 3. Add `--overwrite` to compute
them again.

**An experiment is reading a set `--overwrite` would replace.** Replacing a complete set clears it
first, so an experiment reading it would read half of the old vectors and half of the new. The
command refuses to start, names the experiment and exits with 4, leaving the set as it was; run it
again when the experiment has finished. While it replaces a complete set, the command marks the
folder as being written, naming the set: an experiment started meanwhile that reads the set refuses
with `REFUSING TO START` and the exit code 4, and, as while any command writes the folder, no other
command writing it (a label file, a split, a feature set) starts until this one ends. Computing a set
not yet complete, or resuming one, marks nothing, since no experiment reads an unfinished set. On a
folder this account cannot write, the mark cannot be made, so replacing a complete set is refused
with `REFUSED: --overwrite cannot replace a complete set here: …` and the exit code 1.

**The spec cannot be used.** A spec file that does not exist, or one the experiment's checks
refuse (a field missing, a window the model cannot read, a design refused for PAT), stops the
command with one line saying why and an exit code of 2. So does a spec with no embedding set read
by a model, a `--sets` naming a set the spec does not declare, a `--batch-size` or `--part-units`
below 1, and `--weights-dir` with sets of more than one model to compute.

**The question or a set cannot be built on this folder.** A label file or a split the spec names
and the folder does not hold, an `epochs` table missing at the windows' resolution, a measure the
table does not hold, holds no value of, or the folder declares unusable, and a folder declaring no
`Acronym`, or an empty one, are refused with a line beginning `REFUSED:` that names the problem,
and an exit code of 1.

**The read, or the write, is over the limit.** The command says how much it would read, or write,
and what would make it smaller (fewer sets, or fewer measures), and exits with 2 before reading. Raise
`--byte-budget-gib`, or add `--force-full-read`.

**Another command is writing the same run.** The second refuses to start and exits with 4.

**Another run is writing what it reads.** From its first set to its last, the command marks the
dataset folder as being read, naming what it reads: the tables, and the question's label file and
split. No command rewrites one of them meanwhile: such a command refuses to start, names this one
and exits with 4. Started while such a command is writing one of them, this one refuses before it
reads any epoch, with `REFUSING TO START` and the exit code 4.

**The folder cannot be written by this account.** Marking the folder as being read writes a small
file in it, so on a folder this account may read but not write, such as one shared read-only, the
command cannot mark it. Where it can still write `runs/`, where the vectors go, it runs all the
same, after `Warning: this run is not registered as reading the dataset: …`: whoever can write the
folder should not rebuild it until the command has finished. Where it cannot write `runs/` either,
it refuses before it reads any epoch, with `REFUSED: this run cannot register as reading the
dataset: …` and the exit code 1. Only a folder this account is seen not to write is read so: where
the folder can be written but the mark still cannot (a `_READING` folder another account made, a
full disk), or where this computer cannot tell (Windows, a cloud bucket), the command refuses with
`REFUSED: this run cannot register as reading the dataset: …` and the exit code 1. On a folder it
can write, a `runs/` it cannot (one another account made) refuses it the same way before it reads
any epoch, with `REFUSED: this run cannot write its results: …` and the exit code 1.

**It was stopped part-way.** Ctrl-C, the dashboard's Stop button, a computer out of memory or a
failure while computing stop the run, and the parts already written are kept. Run the same
command again, with the same `--part-units`, and it resumes at the next part; with another value it
stops with a message naming the value the run was started with. After a failure the command prints
a line beginning `FAILED:`, with the error, and exits with 1.

## Exit codes

| Code | Means |
|---|---|
| 0 | Every set named was computed, or was complete and left as it is while the others were computed; or the dry run finished, including one that says a set would be refused. |
| 1 | Refused or failed: the question or a set cannot be built on this folder, a model's library or weights are not on this computer, `--device mps` for a model that cannot run there (Chronos-3), its `runs/` folder cannot be written by this account, the folder cannot be marked as being read although it can be written, `--overwrite` of a complete set on a folder this account cannot write, or the computation failed. The parts already written are kept. |
| 2 | Bad options or spec: a dataset folder that does not exist (`error: no such dataset folder: <folder>`), the spec missing or refused, no embedding set to compute, a set not declared, a batch or part size below 1, `--weights-dir` with more than one model, or the read over the limit. No epoch was read. |
| 3 | Every set named is complete already. Nothing was done. |
| 4 | Another run is writing what this run reads in the dataset folder, or another command is writing the same run; with `--overwrite`, an experiment is reading a complete set it would replace, or another command is writing the folder. Nothing was replaced. |
| 6 | The computer ran out of memory. The parts already written are kept: run the same command again, with a smaller `--batch-size` if needed. |
| 130 | Interrupted with Ctrl-C. The parts already written are kept. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. The parts already written are kept. |
