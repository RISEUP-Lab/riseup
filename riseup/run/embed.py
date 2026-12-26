"""Let a foundation model read each window of an experiment's question.

A foundation model is a network trained beforehand on a great deal of other
data. It reads every window of the experiment's question and gives one vector
for each; the experiment then trains a small model on the vectors. The
experiment's spec says which foundation models to use and what each reads, as
embedding sets.

Run this before python -m riseup.run.experiment whenever the spec declares an
embedding set: the experiment does not train until each set it reads is
computed. The vectors are saved under runs/. A stopped run resumes when the
same command is run again, without --overwrite.

Nothing is downloaded unless you add --download-weights. Start with --dry-run:
it says what would be computed, read and written.
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Compute an experiment's embedding sets: a frozen foundation model reads every window of the task, once.
#
#     python -m riseup.run.embed --data-root data/my_study --experiment specs/experiments/chronos.json
#
# An experiment spec may declare **embedding sets** (``embedding_sets``,
# ``models.experiment.EmbeddingSet``): a frozen pre-trained network
# (``models/foundation/catalogue``) with its settings, the channels it reads and
# their transforms. A rung reads one as ``embeddings:<set>``, a small model (the
# *readout*) trained on the vectors the network gives each window. The vectors are
# computed here, before the experiment runs, by the same resolution the
# experiment uses (``models.experiment.embedding_plans``): each set becomes one
# run, ``runs/predict-<h16>/``, whose id hashes the embedder, its weights, the
# channels and transforms, the task's windows and the canonical build. A set whose
# embedder standardises its input with statistics fitted on people (PAT) becomes
# one run per job of the experiment instead, each fitted on that job's fit people
# (``models/foundation/standardise.py``), computed one after another. The
# experiment then reads the runs; it refuses to fit while one is not complete,
# and names this command.
#
# What it reads and writes
# ------------------------
#
# It reads the spec, the task's coverage, labels and split (``tasks.support.build_task``,
# priced), and each set's epochs (``models.data.arrays.assemble``, part by part,
# inside ``models/foundation/cache.compute``). It writes only each set's run
# directory, through ``models/foundation/cache`` and ``models/io/runs``, holding the
# run marker on that directory while it writes. Two sets of the same content under two
# names resolve to one run, computed once and reported under both names. Every read is priced first: the
# table each set writes and the epochs it reads (an estimate: a shard on a part's
# boundary may be read twice; a run fitted on people reads its fit people's epochs once more, for its statistics,
# priced as a second pass); both are refused above the byte budget
# (``--byte-budget-gib``) unless ``--force-full-read``.
#
# **Nothing downloads unless asked**: an embedder whose weights are not on this
# machine is refused (exit 1) naming ``--download-weights`` and the size. On a
# bucket (``gs://``) root, whether a model's weights may be fetched there is the
# data owner's decision. ``--device`` (``auto``: CUDA, then MPS, then the CPU;
# the CPU in place of MPS for a model whose code cannot run there, for which
# ``--device mps`` is refused before anything is read), ``--batch-size`` and
# ``--part-units`` change how fast it runs, never a value; the device is
# recorded in the run's manifest and hashed into nothing.
#
# Exit codes: 0 done (a dry run included; with several sets, the missing ones
# computed and the complete ones left as they are); 1 the task cannot run here, a
# channel the root cannot give, the embedder's library or weights absent, a set
# fitted on people on a split without the task sets or parts it reads, or the
# computation failed; 2 bad arguments, a spec the loader refuses (a set fitted on
# people under ``inner: "cv"``, or read with a ``bayes`` search under
# ``nested_cv``, among them), or a read over the budget; 3 (``_entry.EXIT_ALREADY_COMPLETE``) every named set already
# complete, without ``--overwrite``; 4 another run is writing what it reads in the
# dataset folder, or the same run directory, or, where ``--overwrite`` replaces a
# complete set, an experiment is reading that set or another command is writing
# the folder; 6 (``_entry.EXIT_OUT_OF_MEMORY``) the computer ran out of memory
# computing a set, said plainly and recorded as ``"out_of_memory": true`` in the
# outcome; 143 stopped. An interrupted run resumes at the part it stopped on;
# ``--overwrite`` computes the named sets again from the start. While it replaces
# a set that was complete, the folder is marked as being written, naming the set:
# no experiment starts reading that set, and no other command writes the folder,
# until it ends.

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import sys
import typing as t

from riseup.models import openmp

# Nothing from riseup.preprocessing (skdh), nor riseup.run._entry, which imports it, is imported at load: on macOS
# torch must load before skdh (models/openmp.py), and torch is loaded by main(), the command, never by importing
# this module, which the dashboard does to build the parser (its process has loaded skdh, and must not load torch).


def human(n_bytes: int | None) -> str:
    """``io.budget.human``: a byte count in words."""
    from riseup.preprocessing.io import budget

    return budget.human(n_bytes)


def _sets_named(text: str | None, declared: list[str]) -> tuple[list[str] | None, str | None]:
    """The sets ``--sets`` names, in the spec's order, or why they are refused; every declared set without it."""
    if text is None:
        return list(declared), None
    named = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in named if name not in declared]
    if not named or unknown:
        return None, (f"--sets names {unknown or named}, which the experiment does not declare; it declares "
                      f"{declared}")
    return [name for name in declared if name in named], None


def _weights_problem(key: str, args: argparse.Namespace, *, remote: bool) -> str | None:
    """Why the embedder's weights cannot be had here without downloading, or ``None`` when they can."""
    from riseup.models.foundation import catalogue, weights

    if args.download_weights:
        return None
    pinned = catalogue.weights_for(key)
    where = ("This root is a bucket: whether a model's weights may be fetched here is the data owner's decision. "
             if remote else "")
    fetch = f"{where}Pass --download-weights to fetch them, or --weights-dir with a copy made by hand."
    try:
        weights.resolve(key, cache_dir=args.hf_cache_dir, weights_dir=args.weights_dir, download=False)
    except weights.WeightsNotCached:
        # Not the function's own advice, which names a Python call: the command's option fetches them.
        return (f"{key}'s weights ({human(pinned.size_bytes)}, on Hugging Face as {pinned.repo_id} at "
                f"{pinned.revision[:12]}) are not on this machine. {fetch}")
    except weights.WeightsUnavailable as error:
        return (f"{key}'s weights ({human(pinned.size_bytes)}, on Hugging Face) are not on this machine ({error}). "
                f"{fetch}")
    return None


def run(args: argparse.Namespace) -> int:
    from riseup.preprocessing.io import budget, workbench
    from riseup.run import _entry

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing

    from riseup.models import experiment as ex
    from riseup.models.foundation import base, catalogue
    from riseup.models.io import runs
    from riseup.models.tasks import support
    from riseup.preprocessing.io import paths, run_marker

    try:
        spec = ex.load_experiment(args.experiment, overrides=args.set)
    except FileNotFoundError as error:
        print(f"bad configuration: {error}", file=sys.stderr)
        return 2
    except ex.ExperimentError as error:
        print(f"bad experiment spec: {error}", file=sys.stderr)
        return 2
    declared = list(spec.embedding_sets)
    if not declared:
        print(f"bad experiment spec: {args.experiment} declares no embedding set that a rung reads "
              "(embedding_sets); there is nothing to compute", file=sys.stderr)
        return 2
    names, refused = _sets_named(args.sets, declared)
    if refused:
        print(f"bad arguments: {refused}", file=sys.stderr)
        return 2
    if args.part_units < 1 or args.batch_size < 1:
        print("bad arguments: --part-units and --batch-size are positive whole numbers", file=sys.stderr)
        return 2

    byte_budget = budget.budget_from_args(args)
    try:
        task = support.build_task(root, dataclasses.replace(spec.task, matched=False), filesystem=filesystem,
                                  byte_budget=byte_budget, force_full_read=args.force_full_read)
        plans = ex.embedding_plans(root, dataclasses.replace(
            spec, embedding_sets={name: spec.embedding_sets[name] for name in names}), task=task,
            filesystem=filesystem, byte_budget=byte_budget, force_full_read=args.force_full_read,
            part_units=args.part_units)
    except budget.OverBudget as error:
        print(f"\n{error}", file=sys.stderr)
        return 2
    except support.NotSupported as error:
        print(f"\nREFUSED: the task cannot run on this root: {error}", file=sys.stderr)
        return 1
    except ex.ExperimentError as error:
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1

    # Each set's runs: one, or, for an embedder that fits its input on people, one per job (models.experiment).
    items = [(name, key, plan) for name in names for key, plan in plans[name].items()]
    states = {plan.run_id: runs.run_state(runs.run_dir(plan.root, plan.run_id), filesystem=plan.filesystem)
              for _, _, plan in items}
    # Two sets of the same content under two names resolve to the same runs: computed once, under the first name,
    # and reported under every name.
    first_of: dict[str, str] = {}
    for name, _, plan in items:
        first_of.setdefault(plan.run_id, name)
    to_compute = [(name, key, plan) for name, key, plan in items
                  if first_of[plan.run_id] == name and (args.overwrite or states[plan.run_id] != "complete")]
    computing = list(dict.fromkeys(name for name, _, _ in to_compute))

    def n_parts(plan) -> int:
        """The run's own part count once it has a manifest; the plan's for a run not started."""
        manifest = runs.read_manifest(runs.run_dir(plan.root, plan.run_id), filesystem=plan.filesystem)
        return int(manifest["n_parts"]) if manifest and manifest.get("n_parts") is not None else plan.n_parts

    def set_state(name: str) -> str:
        return min((states[plan.run_id] for plan in plans[name].values()), key=ex._STATE_RANK.__getitem__)

    def note_of(name: str, plan) -> str:
        if first_of[plan.run_id] != name:
            return f"  -- the same run as set {first_of[plan.run_id]}"
        if args.overwrite and states[plan.run_id] == "complete":
            return "  -- computed again (--overwrite)"
        return "" if plan.run_id in {p.run_id for _, _, p in to_compute} else "  -- complete, left as it is"

    unit = spec.task.unit
    some = next(iter(plans[names[0]].values()))
    print(f"dataset folder   : {root}")
    print(f"experiment       : {args.experiment}" + (f"  (--set {', '.join(args.set)})" if args.set else ""))
    print(f"windows          : {len(some.grid):,} ({unit.length}-day windows at {unit.epoch_length_s} s, "
          f"{int(task.units['participant_id'].nunique()):,} participants)")
    remote = paths.is_remote(root)
    blockers: dict[str, str] = {}  # set -> why computing it would be refused here (its library, its weights, MPS)
    machine: dict[str, dict] = {}
    for name in names:
        model = next(iter(plans[name].values())).embedder
        available, why = catalogue.EMBEDDERS.availability(model.key)
        problem = _weights_problem(model.key, args, remote=remote) if available else None
        if name in computing and not available:
            blockers[name] = f"{catalogue.unavailable_words(model.key, why)}; then run this again"
        elif name in computing and problem is not None:
            blockers[name] = problem
        elif name in computing and args.device == "mps" and model.MPS_PROBLEM is not None:
            blockers[name] = base.mps_problem(model.key, model.MPS_PROBLEM)
        machine[name] = {"library": available, "weights": None if not available else problem is None}
        resampled = getattr(model, "RESAMPLES_TO", None)
        shift = getattr(model, "SHIFTS_BY", None)
        some = next(iter(plans[name].values()))
        print(f"\nset {name}")
        print(f"  embedder       : {model.key} {model.params()}" + (f", each series resampled to {resampled}"
                                                                    if resampled is not None else ""))
        if shift is not None:
            # The step the run's spec records as `shift` (foundation/cache.py), in words.
            print(f"  shift          : {base.SHIFTS[shift]}")
        print("  channels       : " + ", ".join(f"{c} ({some.transforms[c]})" for c in some.channels))
        if None in plans[name]:
            plan = plans[name][None]
            done = len(runs.list_embedding_parts(plan.root, plan.run_id, filesystem=plan.filesystem))
            print(f"  run            : {plan.run_id}  ({states[plan.run_id]}, {done}/{n_parts(plan)} parts)"
                  + note_of(name, plan))
            print(f"  table          : ~{human(plan.estimated_bytes)} ({model.d:,} numbers per window)")
        else:
            print(f"  input step     : {model.FITTED_INPUT}, fitted for each job on the people it is fitted on: "
                  f"{len(plans[name])} runs")
            for key, plan in plans[name].items():
                done = len(runs.list_embedding_parts(plan.root, plan.run_id, filesystem=plan.filesystem))
                print(f"  run (round {key}) : {plan.run_id}  ({states[plan.run_id]}, {done}/{n_parts(plan)} parts; "
                      f"statistics on {len(plan.fit_ids):,} people)" + note_of(name, plan))
            total = sum(plan.estimated_bytes for plan in plans[name].values())
            print(f"  tables         : ~{human(total)} ({model.d:,} numbers per window, in each run)")
        print(f"  library        : {'installed' if available else why}")
        if not available:
            weights_line = "not looked for (the library is not installed)"
        elif args.download_weights:
            weights_line = "fetched when computed, where not on this machine (--download-weights)"
        else:
            weights_line = "on this machine" if problem is None else "not on this machine"
        print(f"  weights        : {weights_line}")

    def reported(name: str, outcome: t.Callable[[t.Any], dict] | None = None) -> dict:
        """A set as the outcome record says it: its run, or, for a fitted set, each of its runs."""
        def one(plan) -> dict:
            return {"run_id": plan.run_id, "state_before": states[plan.run_id],
                    **(outcome(plan) if outcome is not None else {})}
        if None in plans[name]:
            return {**one(plans[name][None]), **machine.get(name, {})}
        listed = [{"outer": key, **one(plan)} for key, plan in plans[name].items()]
        return {"run_id": None, "state_before": set_state(name), "runs": listed, **machine.get(name, {})}

    if not to_compute:
        if args.dry_run:
            print("\n--dry-run: every named set is complete; nothing would be computed.")
            _entry.report(sets={name: reported(name) for name in names})
            return 0
        print(f"\nevery named set is complete: {', '.join(names)}. Refusing rather than computing them again; "
              "--overwrite computes them again.", file=sys.stderr)
        _entry.report(sets={name: reported(name, lambda plan: {"status": "complete"}) for name in names})
        return _entry.EXIT_ALREADY_COMPLETE
    # A run reads every window's epochs once to embed them; a run fitted on people reads its fit people's once more,
    # first, for the statistics (priced here as a pass over every person's: an upper bound).
    passes = sum(2 if plan.fitted else 1 for _, _, plan in to_compute)
    try:
        epochs = ex.array_bytes(root, task, unit.epoch_length_s, passes, filesystem)
    except (FileNotFoundError, ValueError) as error:
        print(f"\nREFUSED: the epochs cannot be priced: {error}", file=sys.stderr)
        return 1
    table = sum(plan.estimated_bytes for _, _, plan in to_compute)
    print(f"\nto compute       : {', '.join(computing)}"
          + (f" ({len(to_compute)} runs)" if len(to_compute) != len(computing) else ""))
    print(f"epochs read      : {'unpriced' if epochs is None else '~' + human(epochs)} ({passes} pass(es): one per "
          "run, and one more per run fitted on people; an estimate)")
    print(f"tables written   : ~{human(table)}")
    for priced, what, writes in ((epochs, "the epochs these sets read", False),
                                 (table, "the tables these sets write", True)):
        message = budget.refusal(priced, force=args.force_full_read, budget=byte_budget,
                                 hint=f"compute fewer sets (--sets), or fewer channels; {what} are priced here",
                                 root=root, writes=writes)
        if message is not None:
            print(f"\n{message}", file=sys.stderr)
            return 2
    if args.weights_dir is not None and len({plan.embedder.key for _, _, plan in to_compute}) != 1:
        print("bad arguments: --weights-dir is one embedder's checkpoint, and these sets use "
              f"{sorted({plan.embedder.key for _, _, plan in to_compute})}: compute one embedder at a time "
              "(--sets)", file=sys.stderr)
        return 2
    if args.dry_run:
        # The plan is the product: what is missing on this machine is said, not refused, so a reader (the dashboard)
        # can show it beside the cost.
        for name, why in blockers.items():
            print(f"would be refused : set {name}: {why}")
        print("\n--dry-run: no epoch read, no weights loaded, nothing written. Each set above would be computed into "
              f"its run directory under {root}/runs/.")
        _entry.report(sets={name: reported(name) for name in names})
        return 0
    if blockers:
        for name, why in blockers.items():
            print(f"\nREFUSED: set {name}: {why}", file=sys.stderr)
        return 1

    # --overwrite of a complete run replaces a set an experiment may be reading, so the dataset's marker is held for
    # the whole run, saying it writes those runs (io/run_marker): it refuses while an experiment reads one of them,
    # and refuses an experiment starting to meanwhile. A resume or a set not yet computed holds nothing, since no
    # experiment reads an unfinished set. As every holder of the marker, it also keeps any other writer off the
    # dataset until it ends.
    replaced = [plan.run_id for _, _, plan in to_compute if states[plan.run_id] == "complete"]
    # Registered as reading the dataset for the whole run, every set and round of it (io/run_marker): exit 4 while a
    # run writes what it reads (the tables, the task's label files and split), and no such run starts meanwhile.
    reads = ex.dataset_reads(spec.task)
    with contextlib.ExitStack() as held:
        if replaced:
            try:
                held.enter_context(run_marker.hold(root, command=_entry.command_line("embed"),
                                                   writes=run_marker.parts(embeddings=replaced),
                                                   filesystem=filesystem))
            except OSError as error:  # a folder this account cannot write: the set cannot be replaced safely
                print(f"\nREFUSED: --overwrite cannot replace a complete set here: the dataset folder {root} cannot "
                      f"be marked as being written ({error.strerror or error}), so an experiment could start reading "
                      "the set while it is replaced. Run it with write access to the dataset folder.", file=sys.stderr)
                return 1
        held.enter_context(run_marker.reading(root, command=_entry.command_line("embed"),
                                              run_directory=paths.join(root, paths.RUNS_DIRNAME), reads=reads,
                                              filesystem=filesystem))
        by_run, code = _compute(to_compute, args, byte_budget)
    # Every name, each with its runs' outcome: a run left complete says so; one not reached keeps its state.
    _entry.report(sets={name: reported(name, lambda plan: by_run.get(plan.run_id, {"status": states[plan.run_id]}))
                        for name in names})
    return code


def _compute(to_compute: list, args: argparse.Namespace, byte_budget: int | None) -> tuple[dict[str, dict], int]:
    """Compute each ``(set, round, plan)`` in turn, printing each outcome: what each run gave, by run id, and the exit
    code. The first failure stops the rest; the parts written are kept."""
    from riseup.models.foundation import base, cache
    from riseup.preprocessing.io import budget, processes, run_marker
    from riseup.run import _entry

    by_run: dict[str, dict] = {}  # run id -> what computing it gave
    code = 0
    for name, key, plan in to_compute:
        where = "" if key is None else f", round {key}"
        print(f"\ncomputing set {name} ({plan.embedder.key}{where}) into {plan.run_id}")
        try:
            manifest = cache.compute(
                plan, batch_size=args.batch_size, device=args.device, weights_dir=args.weights_dir,
                cache_dir=args.hf_cache_dir, download=args.download_weights, byte_budget=byte_budget,
                force=args.force_full_read, overwrite=args.overwrite, command=_entry.command_line("embed"))
        except cache.EmbeddingsOverBudget as error:
            print(f"\n{error}", file=sys.stderr)
            code = 2
            break
        except budget.OverBudget as error:  # a part's epochs, priced by arrays.assemble
            print(f"\n{error}", file=sys.stderr)
            code = 2
            break
        except run_marker.RunInProgress:
            raise  # exit 4, by _entry.run_main
        except Exception as error:  # noqa: BLE001 -- recorded in the run's manifest; the message is the product
            # The computer running out (a MemoryError, not a ceiling the run was given) is said plainly and recorded
            # for whoever launched the run (_entry.OUT_OF_MEMORY_KEY), as _entry.run_main says it for every runner.
            if isinstance(error, MemoryError) and not isinstance(error, processes.MemoryCeiling):
                print(f"\nOUT OF MEMORY: set {name}{where}: {_entry.out_of_memory_words(args, str(error))} The parts "
                      "written are kept; the same command resumes at the part it stopped on.", file=sys.stderr)
                _entry.report(**{_entry.OUT_OF_MEMORY_KEY: True})
                code = _entry.EXIT_OUT_OF_MEMORY
            else:
                print(f"\nFAILED: set {name}{where}: {error}\nThe parts written are kept; the same command resumes "
                      "at the part it stopped on.", file=sys.stderr)
                code = 1
            by_run[plan.run_id] = {"status": "failed"}
            break
        by_run[plan.run_id] = {"status": manifest["status"], "n_windows": manifest["n_windows"],
                               "n_embedded": manifest["n_embedded"], "n_not_embeddable": manifest["n_not_embeddable"]}
        print(f"  {manifest['status']}: {manifest['n_embedded']:,} of {manifest['n_windows']:,} windows embedded"
              + (f"; {manifest['n_not_embeddable']:,} given no vector and counted: {base.NOT_EMBEDDABLE_WORDS}"
                 if manifest["n_not_embeddable"] else "")
              + f" ({manifest['run_dir']})")
    return by_run, code


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be computed, read and written; reads no epoch, loads no weights.
  python -m riseup.run.embed --data-root my-study --experiment chronos.json --dry-run

  # One set of several, downloading its weights the first time.
  python -m riseup.run.embed --data-root my-study --experiment chronos.json --sets chronos2 --download-weights"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models.foundation import cache
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "embed"),
        epilog=HELP_EXAMPLES,
        formatter_class=_entry.ExamplesHelpFormatter,
    )
    store = parser.add_argument_group("the dataset folder")
    store.add_argument("--data-root", required=True, type=_entry.dataset_root,
                       help="The dataset folder: a local path or a gs:// address.")

    spec = parser.add_argument_group("the experiment")
    spec.add_argument("--experiment", required=True, metavar="SPEC",
                      help="The experiment's spec, a JSON file that declares the embedding sets.")
    spec.add_argument("--sets", default=None, metavar="NAME,NAME",
                      help="Compute only these sets, by name (default: every set a model of the experiment reads).")
    spec.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                      help="Change one field of the spec for this run, as python -m riseup.run.experiment does; give "
                           "it again for more. Give the experiment the same changes, so that it finds these vectors.")

    machine = parser.add_argument_group("the computer", "These change how fast the command runs, never a value.")
    machine.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                         help="Where the model runs: cuda (an NVIDIA GPU), mps (an Apple GPU) or cpu; auto takes the "
                              "first of these that this computer has and the model can use.")
    machine.add_argument("--batch-size", type=int, default=64, metavar="N",
                         help="How many windows the model reads at once. Lower it if the computer runs out of memory.")
    machine.add_argument("--part-units", type=int, default=cache.PART_UNITS, metavar="N",
                         help="How many windows each saved part holds. A stopped run must be resumed with the same "
                              "number.")

    weights = parser.add_argument_group("the model's weights")
    weights.add_argument("--download-weights", action="store_true",
                         help="Fetch a model's weights from Hugging Face when they are not on this computer.")
    weights.add_argument("--weights-dir", default=None, metavar="DIR",
                         help="Read the weights from this folder, a copy made by hand of one model's config.json and "
                              ".safetensors file.")
    weights.add_argument("--hf-cache-dir", default=None, metavar="DIR",
                         help="The Hugging Face cache to look in and download into, in place of Hugging Face's own.")

    run_group = parser.add_argument_group("running")
    run_group.add_argument("--overwrite", action="store_true",
                           help="Compute the named sets again from the start, complete or not. Refused while an "
                                "experiment reads a complete one.")
    run_group.add_argument("--dry-run", action="store_true",
                           help="Print the plan and stop: read no epoch, load no weights, write nothing.")
    budget.add_budget_arguments(run_group)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    openmp.load_torch_first()  # before riseup.preprocessing, which loads skdh
    from riseup.run import _entry

    return _entry.run_main("embed", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
