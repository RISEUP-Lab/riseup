"""RISE UP visualisation library -- view models and renderers.

Two halves, and the rule between them is the whole design:

``views/``
    Pure. ``(root, selection) -> tidy frame or report``. Reads the stores
    through ``riseup.preprocessing.io`` and **renders nothing**.
``render/``
    ``view model -> figure``. **Opens no file.**

That split is the direct analogue of ``adapt()`` never doing I/O, and it buys
the same thing: the entire scientific content of a chart becomes unit-testable
with no display, no browser and no data access. It also means one view model
feeds both a paper figure and a dashboard pane, so the two cannot drift.

Nothing here imports ``streamlit``. Caching decorators belong to the
application, so that this library stays importable and testable with neither
streamlit nor the dashboard extra installed, and so a different front end
could reuse every view model unchanged.

``riseup.viz`` also must not import ``riseup.analysis`` or ``riseup.models``:
analysis and model outputs arrive as **frames** produced by their own modules
and are handed straight to ``render/``, so rendering one needs no new
dependency here.
"""
