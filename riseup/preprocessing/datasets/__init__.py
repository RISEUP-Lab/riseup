"""Dataset adapters -- one module per dataset.

Each adapter knows one dataset's native format and nothing else. It is thin
and free-form inside; its **only** obligation is that its output passes the
conformance gate in ``schema.py``. Anything an adapter
does beyond format translation, unit conversion and provenance stamping is a
candidate for promotion into the shared base.

Adapter output is two-tier:

- **Raw-sensor adapters** emit the raw signal table (``rawsignal.py``'s
  contract: ``time``, ``session_id``, ``x``/``y``/``z``, optionally
  ``temperature``) plus a metadata dict, which a ``sensors/`` pipeline
  consumes. A device whose streams do not share one clock returns a
  ``{modality: frame}`` mapping instead, each frame on its own axis at its own
  rate -- E4's EDA and BVP beside its accelerometer.
- **Vendor / pre-epoched adapters** emit the canonical tables directly, via the
  shared normalisation utilities (wear flag, re-epoching, plausibility QC).

Rules every adapter follows:

- ``fetch`` and ``adapt`` are separate functions, and ``adapt`` never does I/O
  -- it must be callable with no credentials, no network, no workbench.
- Every adapter is tested locally regardless of data access: Axivity ships a
  synthetic fixture generator; E4 and EmbracePlus are tested from fixtures in
  ``tests/``.
- Per-cohort dependencies are optional extras, imported lazily inside
  functions, so importing this subpackage never requires them.
"""


import importlib
import importlib.util
from types import SimpleNamespace

#: Datasets whose ``fetch``/``adapt`` pair feeds a **sensor pipeline**, and can
#: therefore be driven by ``sensors_extraction.extract_epochs(dataset=...)``.
#:
#: This is the raw-signal registry, not a list of every adapter. ``adapt()``
#: here means "raw frame -> the raw signal table", which ``_read_subject``
#: hands to ``sensors/accelerometer/``; a dataset appears once it has both
#: halves in that shape. A declared placeholder (``fitbit_export``) does not yet.
#:
#: **``aou`` is deliberately absent, and is not an omission.** It is a *vendor* dataset: there is no raw signal, so no pipeline,
#: and its adapter emits the canonical tables **directly**. It does not fit this contract and forcing it in would
#: mean either a second meaning for ``adapt`` or a sentinel pipeline that does
#: nothing. Its runner imports its ``fetch`` and ``adapt`` directly
#: instead -- the smallest honest answer, and reversible if a second
#: vendor cohort ever makes a registry of its own worth having.
#: ``e4`` is registered and is the contrast that makes the rule legible:
#: an Empatica E4 emits raw tri-axial signal, so it has a pipeline, so it
#: belongs here -- even though its ``sourcedata/`` layout, its identifiers and
#: its reconstructed time axis all differ from Axivity's. Membership is about
#: the *shape of adapt()'s output*, not about resembling another pathway.
#: ``eplus`` (Empatica EmbracePlus) joins for the same reason: raw Avro
#: streams through the same three pipelines, its ``fetch`` reading the segment
#: index its ``materialize`` built rather than the root's listing.
DATASET_ADAPTERS: tuple[str, ...] = ("axivity", "e4", "eplus")


def pathway_available(name: str) -> bool:
    """Whether the pathway ``name``'s package is installed here, found without importing it.

    A pathway's package may be absent from an installation: the public
    package ships without All of Us's (``aou``), whose code stays where its
    data is governed. Generic code that names such a pathway (the dashboard's
    list of pathways, a runner's defaults) asks this first, so on an
    installation without the package the pathway is simply not offered and
    nothing tries to import it. The answer comes from
    ``importlib.util.find_spec``, which locates
    ``riseup.preprocessing.datasets.<name>`` without executing it: asking loads
    no cohort module (``tests/test_dependency_direction.py``).

    Parameters
    ----------
    name : str
        A package name under ``riseup.preprocessing.datasets`` (``"aou"``,
        ``"axivity"``, ...).

    Returns
    -------
    bool
        ``True`` when the package can be imported here.

    Raises
    ------
    ValueError
        If ``name`` is not a single identifier, which no pathway is.

    Examples
    --------
    >>> pathway_available("axivity")
    True
    """
    if not name.isidentifier():
        raise ValueError(f"a pathway is named by one identifier, not {name!r}")
    return importlib.util.find_spec(f"{__name__}.{name}") is not None


def get_adapter(name: str) -> SimpleNamespace:
    """Resolve one dataset's ``fetch``/``adapt`` modules, imported lazily.

    Lazy by design: a dataset's heavyweight or
    cohort-specific dependencies must not load merely because someone
    imported ``riseup.preprocessing.datasets``. Importing this package pulls
    in nothing but the standard library; the cost of a cohort is paid only by
    a caller that asks for that cohort.

    Parameters
    ----------
    name : str
        Dataset name, one of :data:`DATASET_ADAPTERS`.

    Returns
    -------
    SimpleNamespace
        ``name``, ``fetch`` and ``adapt`` -- the two modules, not instances.

    Raises
    ------
    ValueError
        If the dataset has no ``fetch``/``adapt`` pair, naming those that do.

    Examples
    --------
    >>> adapter = get_adapter("axivity")                    # doctest: +SKIP
    >>> sessions = adapter.fetch.fetch_subject(root, "sub-001")   # doctest: +SKIP
    >>> signal, metadata = adapter.adapt.adapt_subject(sessions)  # doctest: +SKIP
    """
    if name not in DATASET_ADAPTERS:
        raise ValueError(
            f"no fetch/adapt adapter registered for dataset {name!r}; "
            f"available: {DATASET_ADAPTERS}"
        )
    package = f"riseup.preprocessing.datasets.{name}"
    return SimpleNamespace(
        name=name,
        fetch=importlib.import_module(f"{package}.fetch"),
        adapt=importlib.import_module(f"{package}.adapt"),
    )


def get_root_check(name: str):
    """Resolve one pathway's ``check_root``, imported lazily.

    The input gate: ``check_root(root)`` answers, from listings, file headers
    and the participants file alone, whether a root is what that pathway needs,
    and returns a ``datasets.compliance.ComplianceReport`` naming every problem.
    Runners call it before reading any signal; the dashboard shows it.

    Parameters
    ----------
    name : str
        Dataset name, one of :data:`DATASET_ADAPTERS`. AoU has none: it is a
        named data source on its own platform, not a device format.

    Returns
    -------
    callable
        ``check_root(root, *, source=None, source_needed=True) -> ComplianceReport``.
        ``source`` is the command's ``--source``: given, the root's
        ``dataset_description.json`` need not declare an ``Acronym``;
        ``source_needed=False``, for a command that writes no rows, makes a
        missing ``Acronym`` a warning.

    Raises
    ------
    ValueError
        If the dataset is not a registered raw-sensor pathway.
    """
    if name not in DATASET_ADAPTERS:
        raise ValueError(
            f"no input check registered for dataset {name!r}; available: {DATASET_ADAPTERS}"
        )
    return importlib.import_module(f"riseup.preprocessing.datasets.{name}.compliance").check_root
