"""Axivity pathway: raw triaxial ``.cwa`` recordings from Axivity devices (AX3, AX6).

A **raw-sensor** pathway, so its adapter stops at the raw signal table and the
``sensors/accelerometer/`` pipeline takes it from there. It is the reference
pathway for that pipeline.

Three modules, the standard adapter split::

    fetch.py      locate + read sourcedata/  -> {"data", "info", "sidecar"}
    adapt.py      that -> the raw signal table              (PURE, no I/O)
    synthetic.py  the same shape fetch returns, fabricated  (no .cwa needed)

The pathway has no ``materialize()`` step -- the ``.cwa`` files are already on
disk and cheap to re-read. That verb is for sources too expensive to read
repeatedly, such as a database queried over the network.
"""
