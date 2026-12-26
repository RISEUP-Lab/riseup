"""A Fitbit export: the files a person downloads from their own account.

A **consumer-device, already epoched** source: it carries no raw signal, so it has no
pipeline. When built it becomes an adapter like any other -- ``fetch.py`` to
read the export, a pure ``adapt.py`` emitting the canonical tables directly,
and ``synthetic.py`` for a fixture.

Fitbit data that a research programme holds and serves through its own platform
is another source, with an adapter of its own.

Status: not started.
"""
