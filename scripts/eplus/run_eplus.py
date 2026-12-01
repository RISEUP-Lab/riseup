"""Thin wrapper, kept so that this documented path keeps working.

The runner lives in :mod:`riseup.run.eplus`, which ships with the package; run it as
``python -m riseup.run.eplus``.
"""

from riseup.run.eplus import build_parser, get_args, main, run  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
