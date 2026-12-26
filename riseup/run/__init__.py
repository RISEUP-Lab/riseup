"""The runners: every long preprocessing or training job, as an installed module.

Each module is one command, run as ``python -m riseup.run.<name>`` (or through
its old path under ``scripts/``, which is now a thin wrapper around it). They
ship with the package so that an installed RISE UP -- the dashboard included --
can launch them; ``scripts/`` is not installed by ``pip``.

=====================  ==========================================================
``axivity``            Axivity ``.cwa`` recordings -> the canonical tables
``e4``                 Empatica E4 exports -> the canonical tables
``eplus_materialize``  Empatica EmbracePlus -> the segment index under ``cache/``
``eplus``              the EmbracePlus segment index -> the canonical tables
``windowing``          any canonical store -> a feature store under ``features/``
``check_tables``       a store someone brought -> is it finished and conformant?
``coverage``           a store whose tables were written without it -> its coverage table
``labels``             participants columns -> one label file under ``labels/``, catalogued
``split``              a store's participants -> a frozen split under ``splits/`` (drawn or supplied)
``pretrain``           any canonical store -> a pre-trained model under ``runs/``
``predict``            a pre-trained run's artifact, applied to one split -> its predictions under ``runs/``
``embed``              an experiment spec's embedding sets -> a frozen model's vectors per window, under ``runs/``
``experiment``         an experiment spec -> a fit run per (rung, round) under ``runs/``, scored by ``analysis``
``apply``              a kept model and a dataset root -> its predictions, scored where it has labels, under ``runs/``
``explain``            a kept model -> what it relies on, over everyone and per unit, under ``runs/``, with figures
``compare_clusters``   a recorded clustering and a label file chosen afterwards -> a cluster comparison under ``analysis/``
``leaderboard``        a task node under ``runs/`` -> every learner's best across its experiments (prints; ``--out`` tables)
``learners``           every model and what it reads, how it is fitted, whether it searches (prints only)
``demo``               invented people -> a demo dataset in an empty folder (canonical tables, or recordings)
=====================  ==========================================================

A cohort whose package is not part of an installation has no runner in it.
Where All of Us's is installed (``datasets.pathway_available("aou")``; the
public package ships without it), two more join the list: ``aou``, the All of
Us vendor cache -> the canonical tables, and ``aou_materialize``, BigQuery ->
the All of Us vendor cache (hours; run deliberately).

``status`` is not a runner: it reports what is running on a dataset (its run
marker, then this machine's processes), for the dashboard to show.

The raw-sensor builds can also be run from Python, each command's options
given as keyword arguments: ``axivity.build``, ``e4.build``, ``eplus.build``
and ``eplus_materialize.build`` (``_entry.call``). A run that does not
finish raises :class:`CommandError`.

Every module exposes the same four names: ``build_parser()`` (the one
definition of its command line, which the dashboard composes commands from),
``get_args(argv)``, ``run(args) -> int`` and ``main(argv) -> int``. Exit codes:
0 done, 1 refused, 2 bad arguments; see each module for any others.

A cohort's optional dependencies are imported inside the functions that need
them, never at module level, so importing a runner never requires an extra it
does not use.
"""


def __getattr__(name: str):
    # Imported when asked for, so ``import riseup.run`` stays as light as it was.
    if name == "CommandError":
        from riseup.run._entry import CommandError

        return CommandError
    raise AttributeError(f"module 'riseup.run' has no attribute {name!r}")
