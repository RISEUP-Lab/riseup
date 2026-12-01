"""The task layer: from a root's X, y and split to the units a model is fitted and scored on.

``spec`` reads a task spec (which question), ``presets`` names settings of its
axes, ``targets`` holds the named target rules and the task kind, ``units``
builds the units table from data in memory, ``analyses`` declares the kinds of
question the dashboard offers, each made of a preset and its target kinds, and
``support`` reads a root and says whether a task, or an analysis, can run
there. Nothing here fits a model or computes a metric, and nothing imports
torch.
"""
