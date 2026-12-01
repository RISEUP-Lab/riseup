"""Novelty detection's evaluation: alarm policies, calibration and the readings.

A detector's stream round writes each person's daily scores (``models.novelty``); this package turns
them into claims. :mod:`.alarms` holds the alarm policies, decision rules read off stored scores;
:mod:`.layout` lays a set of people's scores, cold days and hit stretches on one grid;
:mod:`.calibrate` calibrates each configuration's threshold on the selection data to the false-alarm
budget and scores a round; :mod:`.readings` reads the chosen detector on every scored subset.
The episode metrics are ``analysis.metrics.episodes``. Imports nothing of ``models`` but
its contract and its run store.
"""
