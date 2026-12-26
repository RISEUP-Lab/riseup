"""Byte identity: a tiny demo root's content digest, pinned, so two machines are seen to make the same data.

The generators round every stored float to stated decimals and never let an
unrounded transcendental result decide a discrete outcome, so the same seed
gives the same bytes on any machine running the same locked dependencies (a
last-bit difference between two maths libraries, x86-64 and arm64, can only
show on an exact tie). These digests hold it: a SHA-256 over a canonical
serialisation of a tiny root, pinned as a literal. It runs in CI (Linux,
x86-64) and locally (macOS, arm64), and the same digest is compared by hand on a
Windows PC (x86-64).

**Re-pinned only with a stated reason** (a planted effect changed, a column
added): a digest that moves when nothing was meant to change is a stop, to be
traced to the unrounded value behind it. Re-pin by running this module with
``-s`` and reading the digest it prints on failure.

The versions in ``dataset_description.json`` (``RISEUPVersion``,
``GeneratedBy[].Version``) are blanked, so a release does not move the digest.
"""

from __future__ import annotations

import copy
import hashlib
import json

from riseup.demo import episodic
from riseup.demo import longitudinal
from riseup.demo import sessions

#: ``longitudinal.build(0, n_participants=8, n_days=56)``'s digest (:func:`longitudinal_digest`). Last re-pinned
#: because every person now has an age of their own (``cohort.ages``, dealt by ``cohort.AGE_DEAL``) where every
#: age was shared by four: the ages moved, and with them ``steps_base`` above 40 and what follows from it. An early
#: dropout's record now ends at their second visit, where a 56-day build ends anyway, so that moved nothing here.
LONGITUDINAL_DIGEST: str = "b1ddc9f15a0722eb4160287790c72b430760a890bd1757b4ce6084380e7620de"

#: ``sessions.build(0, n_participants=4, session_hours=7)``'s digest (:func:`sessions_digest`). Last re-pinned
#: because every person now has an age of their own (as the longitudinal digest's).
SESSIONS_DIGEST: str = "d6298337672f6360d3767427f71516cf157e3de1085098ae9360d821263ba4e8"

#: ``episodic.build(0, n_participants=4)``'s digest (:func:`episodic_digest`). Last re-pinned because every person
#: now has an age of their own (as the longitudinal digest's).
EPISODIC_DIGEST: str = "68bba0d8264717178c5e70558899f1bcf99d2053d8eec92c1f98800901675436"


def _csv(frame) -> bytes:
    # The frames' content as six-decimal CSV, not the parquet files' bytes: a parquet file carries its writer's
    # version and encodes alike content differently across pyarrow releases, so its bytes would move with a
    # dependency and say nothing about the data. Python's own float formatting is the same on every platform.
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.6f").encode("utf-8")


def _json(payload) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def blank_versions(description: dict) -> dict:
    """``description`` with its version fields blanked."""
    out = copy.deepcopy(description)
    out["RISEUPVersion"] = ""
    for entry in out.get("GeneratedBy", []):
        entry["Version"] = ""
    return out


def longitudinal_digest() -> str:
    """SHA-256 over a tiny longitudinal root: each canonical frame and the participants frame as CSV (floats to six
    decimals), then the dictionary and the description (versions blanked) as JSON, each part named."""
    demo = longitudinal.build(0, n_participants=8, n_days=56, progress=False)
    digest = hashlib.sha256()
    parts = [(name, _csv(demo.canonical[name])) for name in ("epochs", "intervals", "daily")]
    parts += [("participants", _csv(demo.participants)), ("participants.json", _json(demo.dictionary)),
              ("dataset_description.json", _json(blank_versions(demo.description)))]
    for name, data in parts:
        digest.update(name.encode("utf-8") + b"\x00" + data + b"\x00")
    return digest.hexdigest()


def test_the_longitudinal_digest_is_pinned():
    found = longitudinal_digest()
    assert found == LONGITUDINAL_DIGEST, f"the longitudinal demo's digest moved: now {found}"


def sessions_digest() -> str:
    """SHA-256 over a tiny sessions root: every recording's file by its path, sorted, then the participants
    frame as CSV, the dictionary and the description (versions blanked) as JSON, each part named."""
    demo = sessions.build(0, n_participants=4, session_hours=7)
    digest = hashlib.sha256()
    parts = sorted(demo.sourcedata())
    parts += [("participants", _csv(demo.participants)), ("participants.json", _json(demo.dictionary)),
              ("dataset_description.json", _json(blank_versions(demo.description)))]
    for name, data in parts:
        digest.update(name.encode("utf-8") + b"\x00" + data + b"\x00")
    return digest.hexdigest()


def test_the_sessions_digest_is_pinned():
    found = sessions_digest()
    assert found == SESSIONS_DIGEST, f"the sessions demo's digest moved: now {found}"


def episodic_digest() -> str:
    """SHA-256 over a tiny episodic root: each canonical frame, the hourly epochs and the participants frame as CSV
    (floats to six decimals), then the dictionary and the description (versions blanked) as JSON, each part named."""
    demo = episodic.build(0, n_participants=4, progress=False)
    digest = hashlib.sha256()
    parts = [(name, _csv(demo.canonical[name])) for name in ("epochs", "intervals", "daily")]
    parts += [("epochs_aggregated", _csv(demo.epochs_aggregated)), ("participants", _csv(demo.participants)),
              ("participants.json", _json(demo.dictionary)),
              ("dataset_description.json", _json(blank_versions(demo.description)))]
    for name, data in parts:
        digest.update(name.encode("utf-8") + b"\x00" + data + b"\x00")
    return digest.hexdigest()


def test_the_episodic_digest_is_pinned():
    found = episodic_digest()
    assert found == EPISODIC_DIGEST, f"the episodic demo's digest moved: now {found}"
