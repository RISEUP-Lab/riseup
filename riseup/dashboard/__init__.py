"""The RISE UP dashboard -- the no-code half of what this project delivers.

An **orchestrator**. It composes ``riseup.preprocessing``, ``riseup.viz``,
``riseup.analysis`` and ``riseup.models``, and holds no analysis of its
own. The moment a statistic is computed in a tab, it exists somewhere with no
tests, no gate and no reuse from the package.

Two rules, both pinned by tests rather than stated in prose:

1. **This is the only package that may import from all the others, and nothing
   may import from it.**
2. **Only this package may import ``streamlit`` at module level.** Everything
   under ``riseup/viz/`` stays importable and testable with neither streamlit
   nor this extra installed, so the framework remains swappable and a view
   model can be unit-tested with no browser.

Always local, always loopback. There is no hosted deployment serving a cohort,
which makes *"the data never leaves the user's device"* the whole governance
rule -- and on a governed analysis platform "the device" is the VM inside the
perimeter, so the two readings coincide.

Shipped as the optional extra ``riseup[dashboard]``; ``riseup-dashboard`` is
the entry point.
"""

#: Nothing is exported here. ``cli.main`` is the entry point and the tabs are
#: reached through ``app.py``, which is the script streamlit runs. Importing
#: streamlit from this module would make ``import riseup.dashboard`` fail for
#: anyone without the extra, including the console script trying to explain
#: itself.
