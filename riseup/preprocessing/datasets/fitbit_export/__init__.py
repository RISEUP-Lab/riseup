"""A user-uploaded Fitbit export (not the AoU-in-Workbench path).

A **vendor / pre-epoched** source: it carries no raw signal, so it has no
pipeline. When built it becomes an adapter like any other -- ``fetch.py`` to
read the export, a pure ``adapt.py`` emitting the canonical tables directly,
and ``synthetic.py`` for a fixture.

AoU/Fitbit data accessed via the All of Us Research Program goes through
its own pathway instead, under the All of Us data governance rules.

Status: not started.
"""
