"""A kept model's domain: where it was developed, and how the root it is applied to differs.

A **kept model** (``models.kept``) may be applied to another root (``models.apply``). Two
kinds of difference matter there, and they are treated differently:

- **a definition difference** -- the same name for another variable (a feature store swept
  with other settings, another resolution, a night set with other settings) -- is
  refused, as it always was, by ``models.apply``: a model fitted on log steps would read
  raw steps silently;
- **a domain difference** -- the same variable measured on another device, in another
  deployment regime, or in another population -- is **said, never refused**: no domain
  adaptation is applied, and the user should know.

This module records the domain at keep time and compares it at apply time. The **domain**
of a set of participants on a root is its cohort (the root's ``Acronym``), its
``DeploymentRegime`` (``continuous`` or ``episodic``) and the **device models** on the
``daily`` rows of those participants: a row's ``source`` (``"<Acronym>_<model>"``,
``provenance.compose_source``) without the root's ``Acronym``
(``provenance.device_model``), so one device in two cohorts is one device. Rows whose
device is contested (the sidecars disagreed) or unknown (not recorded) are counted and
never listed as devices. A model that reads no wearable input (demographics, calendar,
covariates only) records no devices: the columns it reads mean the same on any device.

:func:`compare_domains` turns two domains into **warnings** (device models the model never
saw; another regime) and **notices** (another cohort: population shift is possible), all
printed by ``riseup.run.apply`` and the ``apply`` protocol and written into the
application's manifest, outside every id. Foundation embedders compare nothing: they are
generic, not pre-trained on wearable data. Measuring a shift (the target's channel
statistics against the kept normalisation) is a later item, whose threshold is a
scientific choice.
"""

from __future__ import annotations

import typing as t

from riseup.models.io import runs
from riseup.preprocessing import provenance
from riseup.preprocessing.io import budget, canonical, paths

__all__ = [
    "DEVICES_NOT_COMPARED",
    "DEVICES_WARNING",
    "NO_DOMAIN",
    "OTHER_COHORT",
    "REGIME_WARNING",
    "WEARABLE_SOURCE_KINDS",
    "compare_domains",
    "daily_source_bytes",
    "read_domain",
    "reads_wearables",
]

#: Said when the target's rows come from a device model the kept model never saw.
DEVICES_WARNING: str = ("the target's rows come from device model(s) {new} this model never saw (it was developed on "
                        "{seen}): the same channels may measure differently; no domain adaptation is applied")
#: Said when the two roots declare different deployment regimes.
REGIME_WARNING: str = ("the model was developed on a {kept} deployment and is applied to a {target} one: gaps and "
                       "recording spans mean different things")
#: Said when the target is another cohort.
OTHER_COHORT: str = ("the model was developed on cohort {kept} and is applied to cohort {target}: population shift is "
                     "possible; no domain adaptation is applied")
#: Said for a kept record written before domains were recorded.
NO_DOMAIN: str = "this kept model records no domain; nothing was compared"
#: Said when a model reading wearable input could not have its device models compared: a root holds no daily table.
DEVICES_NOT_COMPARED: str = "device models were not compared: there is no complete daily table to read them from in {roots}"

#: The table-source kinds (``data/tabular.SOURCE_KINDS``) whose columns come from the wearable record.
WEARABLE_SOURCE_KINDS: tuple[str, ...] = ("features", "window_qc", "nights", "embeddings")


def reads_wearables(inputs: t.Mapping[str, t.Any]) -> bool:
    """Whether a model's inputs come from the wearable record: every array model and stream model (a novelty
    detector reads the streamed day), and a table model with a ``features``, ``window_qc``, ``nights`` or
    ``embeddings`` source.

    ``inputs`` is a kept record's ``inputs`` (``kept.json``) or the same shape.
    """
    from riseup.models.data import tabular

    if inputs.get("kind") in ("array", "stream"):
        return True
    return any(tabular.parse_source(text).kind in WEARABLE_SOURCE_KINDS for text in inputs.get("sources") or ())


def daily_source_bytes(root: paths.StorePath, *, filesystem=None) -> int | None:
    """What :func:`read_domain`'s read of the ``daily`` table moves: its ``participant_id`` and ``source``
    columns (``canonical.column_bytes``), or ``None`` when the root holds no complete ``daily`` table, which
    :func:`read_domain` then does not read."""
    if canonical.canonical_table_state(root, "daily", filesystem=filesystem) != canonical.STATE_COMPLETE:
        return None
    files = canonical.table_files(root, "daily", filesystem=filesystem)
    fmt = canonical.resolve_format(paths.location(root, filesystem), None, filesystem)
    return canonical.column_bytes(files, ["participant_id", "source"], tabular_format=fmt, filesystem=filesystem)


def read_domain(root: paths.StorePath, participant_ids: t.Iterable[str], *, reads_wearables: bool, filesystem=None,
                byte_budget: int | None = None, force_full_read: bool = False) -> dict[str, t.Any]:
    """The domain of ``participant_ids`` on ``root`` (module docstring).

    Parameters
    ----------
    root : Path or str
    participant_ids : iterable of str
        The people whose rows count: a kept round's fit roles, or an application's units' participants.
    reads_wearables : bool
        :func:`reads_wearables` of the model; ``False`` records no devices and reads nothing.
    filesystem : pyarrow.fs.FileSystem, optional
    byte_budget, force_full_read
        The ``daily`` read is priced and refused above the budget when a budget
        is given; ``None`` reads unchecked, for a caller that priced it already
        (an experiment prices it at planning).

    Returns
    -------
    dict
        ``cohort`` (``runs.require_cohort``), ``deployment_regime`` (or
        ``None``), ``reads_wearables`` (as given), ``devices`` (the sorted
        device models on the ``daily`` rows of ``participant_ids``, or ``None``
        when the model reads no wearable input or the root holds no complete
        ``daily`` table: ``reads_wearables`` tells the two apart),
        ``contested_rows`` and ``unknown_rows`` (counted, never compared).

    Raises
    ------
    runs.NoCohort
        A root declaring no ``Acronym``, or a blank one.
    ValueError
        The read over the byte budget.
    """
    out: dict[str, t.Any] = {"cohort": runs.require_cohort(root, filesystem=filesystem),
                             "deployment_regime": canonical.dataset_deployment_regime(root, filesystem=filesystem),
                             "reads_wearables": bool(reads_wearables), "devices": None, "contested_rows": 0,
                             "unknown_rows": 0}
    if not reads_wearables:
        return out
    if canonical.canonical_table_state(root, "daily", filesystem=filesystem) != canonical.STATE_COMPLETE:
        return out
    if byte_budget is not None or force_full_read:
        message = budget.refusal(daily_source_bytes(root, filesystem=filesystem),
                                 force=force_full_read, budget=byte_budget, hint="apply to fewer participants",
                                 force_flag="force_full_read=True", budget_flag="byte_budget", root=root)
        if message is not None:
            raise ValueError(message)
    ids = sorted({str(p) for p in participant_ids})
    daily = canonical.read_canonical_tables(root, tables=["daily"], participant_ids=ids, columns=["source"],
                                            filesystem=filesystem, progress=False)["daily"]
    acronym = canonical.dataset_acronym(root, filesystem=filesystem)
    # One split per distinct source, not per row: a cohort's daily table is millions of rows of a few sources.
    counted = daily["source"].astype("string").value_counts(dropna=True)
    models = {source: provenance.device_model(str(source), acronym) for source in counted.index}
    devices = sorted({m for m in models.values()
                      if m is not None and m not in (provenance.MODEL_CONTESTED, provenance.MODEL_UNKNOWN)})
    out["devices"] = devices
    out["contested_rows"] = int(sum(n for s, n in counted.items() if models[s] == provenance.MODEL_CONTESTED))
    out["unknown_rows"] = int(sum(n for s, n in counted.items() if models[s] == provenance.MODEL_UNKNOWN))
    return out


def compare_domains(kept: t.Mapping[str, t.Any] | None, target: t.Mapping[str, t.Any]) -> dict[str, list[str]]:
    """What differs between the domain a model was developed in and the one it is applied to. **Pure.**

    Parameters
    ----------
    kept : mapping or None
        ``kept.json``'s ``provenance.domain``; ``None`` for a record written before domains were.
    target : mapping
        :func:`read_domain` of the application's participants on the target root.

    Returns
    -------
    dict
        ``{"warnings": [...], "notices": [...]}``: :data:`DEVICES_WARNING` when the
        target has a device model the kept domain lacks (both sides listing
        devices); the :data:`DEVICES_NOT_COMPARED` notice when the model reads
        wearable input and a side lists none for want of a daily table, so an
        uncompared device never reads as no difference; :data:`REGIME_WARNING`
        when both regimes are declared and differ; the :data:`OTHER_COHORT`
        notice when the cohorts differ (``models.apply.SAME_COHORT`` remains
        apply's own); :data:`NO_DOMAIN` when ``kept`` is ``None``.
    """
    if kept is None:
        return {"warnings": [], "notices": [NO_DOMAIN]}
    warnings, notices = [], []
    seen, here = kept.get("devices"), target.get("devices")
    if seen is not None and here is not None:
        new = sorted(set(here) - set(seen))
        if new:
            warnings.append(DEVICES_WARNING.format(new=new, seen=sorted(seen)))
    elif kept.get("reads_wearables") or target.get("reads_wearables"):
        roots = [name for name, devices in (("the dataset folder the model was developed on", seen),
                                            ("the dataset folder it is applied to", here)) if devices is None]
        notices.append(DEVICES_NOT_COMPARED.format(roots=" and ".join(roots)))
    regimes = kept.get("deployment_regime"), target.get("deployment_regime")
    if all(r is not None for r in regimes) and regimes[0] != regimes[1]:
        warnings.append(REGIME_WARNING.format(kept=regimes[0], target=regimes[1]))
    if str(kept.get("cohort")) != str(target.get("cohort")):
        notices.append(OTHER_COHORT.format(kept=kept.get("cohort"), target=target.get("cohort")))
    return {"warnings": warnings, "notices": notices}
