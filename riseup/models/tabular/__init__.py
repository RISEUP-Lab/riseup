"""Table models: classifiers, regressors and clustering models that read one row of named columns per unit.

The second family of model beside the torch ones.
Each is registered in ``registry.MODELS`` with ``input_kind="table"`` and
built from there; ``models.py`` holds the builders and :class:`TableModel`, the
one interface ``models/fit.py`` calls. Nothing here imports torch, and
scikit-learn is imported inside the builders, so listing the registry stays free.
"""
