"""Make a demo dataset: invented people and invented data, to try RISE UP on.

There are three kinds:

  longitudinal  a wristband worn in daily life for months, as canonical
                tables: to try features, study design, models and results
  episodic      four short recordings a month apart, as canonical tables: to
                try the same on a study of separate sessions
  sessions      Empatica E4 recordings, as the device exports them: to try
                processing

Nothing in a demo is anyone's data, and every effect in it was put there: none
has a clinical meaning. It is written only into a folder that does not exist
yet or an empty folder, on this computer, if the disk has room for it (a
quarter more than its estimated size, and 1 GiB left free). To make a demo
again, delete its folder.

examples:
  # What would be made, its size and the time it takes; makes nothing.
  python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --dry-run

  # Make it.
  python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Make a demo dataset: invented people and invented data, written into an empty folder on this machine.
#
# Three kinds, each a whole dataset folder RISE UP can open (``riseup.demo``):
#
# - ``longitudinal``: a wristband cohort followed for months in daily life,
#   already as canonical tables (hourly steps and heart rate, nights, days):
#   the modelling demo, ready for Explore, Study design, Models and Results;
# - ``episodic``: a wrist-sensor study with four short recording sessions a
#   month apart, already as the canonical tables its processing writes
#   (minute and hourly epochs, nights, days): modelling an episodic study;
# - ``sessions``: short wrist-sensor recordings in the device's own export
#   format: the processing demo, processed with its adapter.
#
# Nothing in a demo dataset is anyone's data, and every effect in it is planted
# and has no clinical meaning. The data carry the package's licence, CC BY 4.0
# (``dataset_description.json`` says so and how to acknowledge it).
#
# **An empty folder only.** A demo dataset includes the files a dataset's owner
# supplies (the participants file, ``participants.json``,
# ``dataset_description.json``), so it is written only into a folder that is
# absent or empty (a ``.DS_Store``, ``Thumbs.db`` or ``desktop.ini`` alone counts
# as empty), never beside anyone's own files. There is no ``--overwrite``: to make
# a demo again, delete its folder. A run that stops part-way (Ctrl-C, a stop from
# the dashboard, a crash) leaves its folder marked unfinished, and such a folder
# is refused as an interrupted demo until it is deleted. A demo of the same kind,
# seed and size already there is complete (exit 3).
#
# **On this machine only, and within bounds.** A folder in cloud storage
# (``gs://``) is refused as bad arguments. ``--participants``
# is at most each kind's ceiling (``riseup.demo.MAX_PARTICIPANTS``), and a demo
# whose estimated size does not fit on the folder's disk, with room to spare
# (a quarter more than its estimated size, and 1 GiB left free), is refused
# before anything is made. A ``~`` at the start of ``--data-root`` is the home
# folder.
#
# ``--dry-run`` makes the same checks in the same order as a run, the disk's room
# included, then prints what would be made and an estimate of its size and of the
# time to make it; it makes nothing, not even the folder.
#
# Exit codes: 0 written (or the dry run printed); 1 refused (the folder is not
# empty: a different demo, an interrupted demo, other files, or a link to
# nothing; or the disk has not the room); 2 bad arguments (a missing or unknown
# flag, an empty or remote folder, a negative ``--seed``, ``--participants`` not a
# positive multiple of 4 or above the kind's ceiling); 3 a complete demo of this
# kind, seed and size is already there; 4 another run is writing this folder; 6
# out of memory; 130 interrupted (Ctrl-C); 143 stopped (the dashboard's Stop, or a
# termination signal). After 6, 130 or 143, a folder it had begun to write is
# marked unfinished: delete it and run the same command again.

from __future__ import annotations

import argparse
import json
import shutil
import sys
import typing as t
from pathlib import Path

import riseup.demo
from riseup.preprocessing.io import budget, canonical, paths, run_marker
from riseup.run import _entry

#: The runner's name, as ``python -m riseup.run.<name>``.
NAME: str = "demo"

#: The room a demo needs on its disk: its estimated size times this, and :data:`DISK_RESERVE_BYTES` left free.
DISK_HEADROOM: float = 1.25
DISK_RESERVE_BYTES: int = 1024**3

#: What a stopped run leaves, said after ``Stopped: …`` (``_entry.run_main``'s ``stopped``): a run stopped while it
#: wrote marks its folder unfinished (``riseup.demo.write``), and the same command refuses such a folder, so the
#: shared "run the same command again" would be refused.
STOPPED_WORDS: str = ("If it had begun to write, the folder is marked unfinished: delete the folder and run the same "
                      "command again.")

#: What to do when the computer ran out of memory (``_entry.run_main``'s ``out_of_memory``), for the same reason;
#: ``--participants`` is the demo's size here, not how many are processed at a time.
OUT_OF_MEMORY_WORDS: str = ("If it had begun to write, the folder is marked unfinished: delete the folder. Then close "
                            "other programs and run the command again, or make a smaller demo (--participants), or "
                            "make it on a computer with more memory.")


def _description(root: Path) -> dict | None:
    """The folder's ``dataset_description.json``, or ``None`` when it has none or it cannot be read."""
    path = root / canonical.DESCRIPTION_NAME
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def wanted(kind: str, seed: int, participants: int) -> dict[str, t.Any]:
    """The ``riseup.demo.DEMO_KEY`` entry a demo of this kind, seed and size carries."""
    return {"kind": kind, "seed": int(seed), "participants": int(participants)}


def free_bytes(root: Path) -> int:
    """The free space of the disk ``root`` is (or will be) on: that of its nearest folder that exists."""
    probe = Path(root).absolute()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def room_refusal(root: Path, n_bytes: int, *, free: int | None = None) -> str | None:
    """Why a demo of about ``n_bytes`` does not fit on ``root``'s disk, or ``None`` when it fits with room to spare."""
    need = int(n_bytes * DISK_HEADROOM) + DISK_RESERVE_BYTES
    free = free_bytes(root) if free is None else free
    if free >= need:
        return None
    return (f"the disk {root} is on has {budget.human(free)} free; this demo needs about {budget.human(n_bytes)}, and "
            f"{budget.human(need)} with room to spare. Free some space, make it on another disk, or make a smaller "
            "demo (--participants).")


def refusal(root: Path, description: dict | None, marker: dict | None, demo: dict[str, t.Any]) -> str:
    """Why a folder that is not empty is refused, in words: a link to nothing, a file, an interrupted demo, a
    different demo, or other files."""
    from riseup.demo import write

    if root.is_symlink() and not root.exists():
        return (f"{root} is a link to {root.readlink()}, which does not exist. Name a folder that is absent or "
                "empty.")
    if not root.is_dir():
        return f"{root} is a file, not a folder. Name a folder that is absent or empty."
    found = (description or {}).get(riseup.demo.DEMO_KEY)
    started_a_demo = (canonical.read_build_record(root) or {}).get("runner") == write.RUNNER
    if marker is not None or write.is_unfinished(root) or (started_a_demo and found is None):
        return (f"{root} holds an interrupted demo dataset (a run that stopped before it finished). Delete the "
                "folder and run again.")
    if isinstance(found, dict):
        return (f"{root} holds a different demo dataset ({_words(found)}; asked for {_words(demo)}). Delete the "
                "folder, or name another one.")
    return (f"{root} is not empty. A demo dataset is written into an empty folder only, never beside other "
            "files: name a new folder (it is created) or an empty one.")


def _words(entry: dict) -> str:
    return f"kind {entry.get('kind')!r}, seed {entry.get('seed')}, {entry.get('participants')} participants"


def run(args: argparse.Namespace) -> int:
    """Check the folder, then make the demo (or, with ``--dry-run``, say what would be made)."""
    from riseup.demo import write

    root: Path = args.data_root
    write.refuse_a_live_run(root)
    marker = run_marker.read_marker(root) if root.is_dir() else None  # stale, if any: refused below

    module = riseup.demo.builder(args.kind)
    n = args.participants if args.participants is not None else int(module.N_PARTICIPANTS)
    demo = wanted(args.kind, args.seed, n)
    description = _description(root) if root.is_dir() else None
    if (marker is None and not write.is_unfinished(root) and description is not None
            and description.get(riseup.demo.DEMO_KEY) == demo):
        print(f"already complete: {root} holds the {args.kind} demo dataset with seed {args.seed} and {n} "
              "participants. Nothing to do; to make it again, delete the folder.")
        return _entry.EXIT_ALREADY_COMPLETE
    if not write.is_empty(root):
        print(f"REFUSED: {refusal(root, description, marker, demo)}", file=sys.stderr)
        return 1

    estimate = module.estimate(n)
    print(f"demo dataset : {args.kind}")
    print(f"folder       : {root}")
    print(f"seed         : {args.seed}")
    print(f"participants : {estimate['participants']} people, {estimate['sessions']} sessions in the "
          "participants file")
    print(f"size         : about {budget.human(estimate['bytes'])} in {estimate['files']} files (an estimate)")
    print(f"time to make : {riseup.demo.duration_words(estimate['seconds'])} on a recent laptop (an estimate)")
    no_room = room_refusal(root, int(estimate["bytes"]))
    if no_room:
        print(f"\nREFUSED: {no_room}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\nDRY RUN: nothing made. Run again without --dry-run to make it.")
        return 0

    print("\nmaking the demo dataset ...")
    made = module.build(args.seed, n_participants=n)
    try:
        write.write_root(root, made, command=_entry.command_line(NAME))
    except (write.FolderNotEmpty, FileExistsError):
        print(f"REFUSED: something was put in {root} while the demo was being made, so nothing more was written. "
              "Name an empty folder and run again.", file=sys.stderr)
        return 1
    summary = made.summary
    _entry.report(**{k: summary[k] for k in ("participants", "sessions", "files", "bytes") if k in summary})
    print(f"\nwrote        : {root}")
    print(f"participants : {summary.get('participants')} people, {summary.get('sessions')} sessions in the "
          f"participants file; {summary.get('files')} files, {budget.human(summary.get('bytes', 0))}")
    if summary.get("onsets") is not None:
        when = getattr(module, "EPISODES_WHEN", "during the recording")
        print(f"episodes     : {len(summary['onsets'])} participant(s) have an episode {when}")
    for case, ids in (summary.get("quality_cases") or {}).items():
        print(f"data problem : {case.replace('_', ' ')}: {', '.join(ids) or 'nobody'}")
    steps = module.next_steps(root) if hasattr(module, "next_steps") else [
        f"open it in the dashboard (riseup-dashboard), on the Dataset tab: {root}"]
    print("\nnext:")
    for line in steps:
        print(f"  {line}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "demo"),
                                     formatter_class=_entry.CommandHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="The folder to write: absent (it is created) or empty. On this machine; never a bucket.")
    parser.add_argument("--kind", required=True, choices=riseup.demo.KINDS,
                        help="Which demo: longitudinal (modelling), episodic (modelling an episodic study) or "
                             "sessions (processing).")
    ceilings = ", ".join(f"{n} {kind}" for kind, n in sorted(riseup.demo.MAX_PARTICIPANTS.items()))
    parser.add_argument("--participants", type=int, default=None, metavar="N",
                        help=f"How many invented people: a positive multiple of 4, at most {ceilings}. Default: the "
                             "kind's own size, which --dry-run prints.")
    parser.add_argument("--seed", type=int, default=0,
                        help="The random seed, 0 or more: the same seed gives the same data. Recorded in the "
                             "dataset's description.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check the folder and say what would be made, with an estimate of its size and time; "
                             "make nothing.")
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv``; refuse as bad arguments (exit 2) a bucket, a negative seed, and a size that is not a positive
    multiple of 4 or is above the kind's ceiling. A leading ``~`` in the root is the home folder."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if paths.is_remote(args.data_root):
        parser.error(f"argument --data-root: {args.data_root} is a bucket. A demo dataset is made on this machine "
                     "only: synthetic data never enter a governed bucket.")
    if args.seed < 0:
        parser.error(f"argument --seed: {args.seed} is negative; a seed is 0 or more.")
    if args.participants is not None:
        if args.participants <= 0 or args.participants % 4:
            parser.error(f"argument --participants: {args.participants} is not a positive multiple of 4 (a quarter "
                         "of the people in each group and subtype).")
        ceiling = riseup.demo.MAX_PARTICIPANTS[args.kind]
        if args.participants > ceiling:
            parser.error(f"argument --participants: {args.participants} is above the {args.kind} demo's ceiling of "
                         f"{ceiling}, which keeps it within a laptop's memory and disk.")
    args.data_root = Path(args.data_root).expanduser()
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main(NAME, run, get_args, argv, stopped=STOPPED_WORDS, out_of_memory=OUT_OF_MEMORY_WORDS)


if __name__ == "__main__":
    raise SystemExit(main())
