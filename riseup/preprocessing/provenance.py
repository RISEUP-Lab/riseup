"""The ``source`` string: which study, and which device.

Every produced canonical table carries a non-null ``source``
(``schema.py``'s ``_assert_populated``), because feature values are comparable
only within one ``(source, epoch_length_s, signal, transform)`` combination. It is pure provenance -- nothing in this package
branches on its value -- but it is what makes a row interpretable on its own.

Cohort-neutral by design. This began life inside the Axivity adapter, which was
fine while it was the only adapter composing one; AoU needs the identical string
built from a different source of device model, and a second copy would be a
second set of rules. ``datasets/axivity/adapt.py`` re-exports
:func:`compose_source` so existing callers are unaffected.

Format
------
``<Acronym>_<ManufacturersModelName>`` -- ``mystudy_AX6``, ``aou_Charge-4``. The
study half comes from the dataset root's ``dataset_description.json``, the
device half from whatever the cohort records as its device model, so the string
is a fact about the dataset rather than something a caller restates and can get
wrong.

Three degradations, and the distinction between the last two is the point
--------------------------------------------------------------------------
1. **No acronym** -> ``None``, and ``extract_epochs`` raises. Provenance that
   cannot be traced must not pass as provenance that can.
2. **The device model is contested** -- a subject's sessions disagree, i.e. the
   recording spans two devices, so no single model describes it -> the model
   half drops and ``source`` is the acronym alone. This follows the
   :func:`agreed_value` convention: ``None`` means *the sessions disagree*.
3. **The device model is absent** -- there is no device record at all ->
   ``<acronym>_unknown``.

Cases 2 and 3 were one case until All of Us made the difference material: some
of its participants with heart-rate data have **no row in the ``device``
table** -- not a disagreement between records, an absence of records.
Collapsing that into case 2 would assert a contested device model for every
participant whose device is simply unrecorded -- the conflation the package
forbids: ``None`` means "the sessions disagree", never "zero".

The token is the bare word ``unknown``, not a bracketed placeholder. ``source``
lands in filename-shaped positions downstream, which is also why internal
whitespace in a model name is collapsed to ``-``; ``<`` and ``>`` are illegal in
Windows filenames and need escaping in shells and URLs. ``aou_unknown`` is a
populated, filename-safe string, so it satisfies the schema gate that rejects
both nulls and empty strings.

.. note::
   ``source`` must resolve **once per person**, not per row. ``epochs.py``,
   ``daily.py`` and ``windowing/classical.py`` all raise on a table holding more
   than one source, so deriving it per row -- for instance by joining AoU's
   dated ``device`` records onto each epoch -- would give one participant
   ``aou_unknown`` early and ``aou_Charge-4`` later and crash the gate.
"""

#: The model half when no device record exists at all -- distinct from a
#: contested model, which drops the half entirely. See the module docstring.
MODEL_UNKNOWN: str = "unknown"

#: What :func:`device_model` gives for a row whose ``source`` is the acronym alone: the
#: sidecars or records disagreed, so no single model describes the recording.
MODEL_CONTESTED: str = "contested"


class ParticipantRefused(ValueError):
    """An adapter declined a participant **by design**, not because something broke.

    Raised where the adapter recognises its input and deliberately will not
    turn it into rows -- a local clock that repeats an hour it has no rule for,
    every deployment of a participant refused for a recorded reason. The
    message names the reason, and a runner records it.

    The distinction is what a batched run acts on. A refusal is an answer: it
    will be the same answer next time, so it must not hold a store unfinished
    for ever. Any other exception is a crash: the store stays pending and a
    re-run retries that batch. A ``ValueError`` subclass, so a caller already
    catching ``ValueError`` still does.

    Lives here because this is the one module every pure ``adapt()`` may import,
    and it imports nothing itself.
    """


def agreed_value(records: list[dict], key: str):
    """The one value every record agrees on under ``key``, else ``None``.

    The sidecar form of ``tables/reduce.single_or_none``: the same rule -- *the
    one value every row agrees on, else null* -- over a list of per-session
    metadata dicts rather than a pandas column. Lives here because this is the
    one module every pure ``adapt()`` may import (it imports nothing itself),
    and because ``source`` is what the reduction most often feeds. One
    definition rather than the two the Axivity and E4 adapters each carried -- and they differed: the Axivity copy raised
    ``TypeError`` on an unhashable value, which E4's per-session dicts
    (``StreamEndOffsetsS``, ``TemperatureResampling``) contain.

    Values are compared by ``repr``, so an unhashable value compares by
    content. ``None`` means *the records disagree* (or none carries the key),
    never zero -- for ``RecordingTimezone`` that is load-bearing, since
    disagreement is exactly the mid-recording timezone change ``timebase.py``
    does not model.

    Parameters
    ----------
    records : list of dict
        One dict per session.
    key : str
        The field to reduce.

    Returns
    -------
    object or None
        The agreed value, or ``None``.

    Examples
    --------
    >>> agreed_value([{"fs": 100.0}, {"fs": 100.0}], "fs")
    100.0
    >>> agreed_value([{"fs": 100.0}, {"fs": 12.5}], "fs") is None
    True
    >>> agreed_value([{"a": [1, 2]}, {"a": [1, 2]}], "a")
    [1, 2]
    """
    values = {repr(record.get(key)): record.get(key) for record in records}
    return next(iter(values.values())) if len(values) == 1 else None


def value_by_session(session_ids: list, records: list[dict], key: str) -> dict:
    """Each session's own value under ``key``, keyed by its ``session_id``.

    The per-session counterpart of :func:`agreed_value`, for a fact the pipeline
    must apply **per session** rather than per subject -- the nominal sampling
    rate first of all, which can differ between two deployments of one person
    (an Axivity configured at 100 Hz in one session and 12.5 Hz in the next).
    Reducing such a fact to one agreed value leaves ``None`` exactly where it is
    needed.

    Keyed by id rather than returned as a list, because the sidecars themselves
    do not all carry a session id (an Axivity sidecar carries none), so matching by position
    would silently depend on read order.

    Parameters
    ----------
    session_ids : list
        One id per record. ``None`` for a dataset with no session concept;
        any other id is stored as ``str``, as the raw signal table's
        ``session_id`` column carries it.
    records : list of dict
        One sidecar per session, aligned with ``session_ids``.
    key : str
        The field to read. A record without it maps to ``None``.

    Returns
    -------
    dict
        ``{session_id: value}``. Records sharing an id are one session to the
        pipeline (``extract_epochs`` groups on the id), so they reduce by
        :func:`agreed_value`: one value if they agree, ``None`` if not.

    Raises
    ------
    ValueError
        If the two lists differ in length.

    Examples
    --------
    >>> value_by_session(["ses-001", "ses-002"], [{"fs": 100.0}, {"fs": 12.5}], "fs")
    {'ses-001': 100.0, 'ses-002': 12.5}
    >>> value_by_session([None, None], [{"fs": 100.0}, {"fs": 12.5}], "fs")
    {None: None}
    """
    if len(session_ids) != len(records):
        raise ValueError(
            f"{len(session_ids)} session id(s) for {len(records)} record(s); they must align"
        )
    grouped: dict = {}
    for sid, record in zip(session_ids, records):
        # Stringified exactly as the raw signal table's `session_id` column
        # stores them (nullable string), so a lookup by that column's value
        # cannot miss on an id an adapter happened to hold as an int.
        grouped.setdefault(None if sid is None else str(sid), []).append(record)
    return {sid: agreed_value(group, key) for sid, group in grouped.items()}


def compose_source(
    dataset_acronym: str | None,
    device_model: str | None,
    *,
    model_absent: bool = False,
) -> str | None:
    """Build a canonical ``source`` string from the study and the device.

    Parameters
    ----------
    dataset_acronym : str or None
        The root's declared ``Acronym``, e.g. from
        ``datasets/axivity/fetch.read_dataset_acronym``. ``None`` or blank yields
        ``None``.
    device_model : str or None
        The device model. ``None`` means **contested** -- the sidecars or
        records disagree, so no single model describes the recording -- and
        drops the model half. Internal whitespace is collapsed to ``-``.
    model_absent : bool, optional
        Set when the model is not contested but simply **not recorded**: there
        is no device row for this participant at all. Yields
        ``<acronym>_unknown``. Ignored when ``device_model`` is given, since a
        known model is not an absent one.

    Returns
    -------
    str or None
        ``"<acronym>_<model>"`` (``"mystudy_AX6"``); the acronym alone when the
        model is contested; ``"<acronym>_unknown"`` when it is absent; ``None``
        when the acronym itself is unknown.

    Notes
    -----
    Returning ``None`` for a missing *acronym* is deliberate and unchanged: the
    schema requires a populated ``source`` on every produced table, so an
    untraceable provenance must surface as a caller-facing error rather than as
    a plausible-looking string nobody can follow back. That is different from
    an unrecorded *device*, which is a real and reportable fact about a
    participant and therefore gets a name.

    Examples
    --------
    >>> compose_source("mystudy", "AX6")
    'mystudy_AX6'
    >>> compose_source("mystudy", "Axivity AX6")
    'mystudy_Axivity-AX6'
    >>> compose_source("mystudy", None)
    'mystudy'
    >>> compose_source("aou", None, model_absent=True)
    'aou_unknown'
    >>> compose_source(None, "AX6") is None
    True
    """
    if dataset_acronym is None:
        return None
    acronym = str(dataset_acronym).strip()
    if not acronym:
        return None
    if device_model is None:
        return f"{acronym}_{MODEL_UNKNOWN}" if model_absent else acronym
    model = "-".join(str(device_model).split())
    return f"{acronym}_{model}" if model else acronym


def device_model(source: str | None, acronym: str | None) -> str | None:
    """The device model of a canonical row's ``source``, given its root's ``Acronym``: :func:`compose_source`
    read back.

    An acronym may itself contain ``_`` (``my_study``), so the split needs the
    root's acronym and is never guessed from the string. One device in two cohorts
    is then one device (``mystudy_AX6`` and ``otherstudy_AX6`` are both ``AX6``).

    Parameters
    ----------
    source : str or None
        A row's ``source``.
    acronym : str or None
        The root's ``Acronym`` (``io/canonical.dataset_acronym``).

    Returns
    -------
    str or None
        ``None`` for a missing source or acronym; :data:`MODEL_CONTESTED` when
        the source is the acronym alone; the part after ``"<acronym>_"`` when the
        source starts with it (:data:`MODEL_UNKNOWN` passes through); otherwise
        the source unchanged (a row another root's acronym composed).

    Examples
    --------
    >>> device_model("mystudy_AX6", "mystudy")
    'AX6'
    >>> device_model("my_study_E4", "my_study")
    'E4'
    >>> device_model("mystudy", "mystudy")
    'contested'
    >>> device_model("aou_unknown", "aou")
    'unknown'
    """
    if source is None or acronym is None:
        return None
    source, acronym = str(source), str(acronym).strip()
    if not source or not acronym:
        return None
    if source == acronym:
        return MODEL_CONTESTED
    prefix = f"{acronym}_"
    if source.startswith(prefix) and len(source) > len(prefix):
        return source[len(prefix):]
    return source
