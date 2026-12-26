"""The embeddings cache: each window embedded once, kept in a run directory, read as a table.

Embedding a cohort's windows with a 120 M-parameter network takes minutes to
hours, and every probe, every fold and every rerun of an experiment reads the
same vectors. So they are computed **once per what decides them** and stored
as a run of the ``predict`` verb (a frozen model applied to data, nothing
fitted) with ``output_kind = "embedding"``:

```
<root>/runs/predict-<hash>/
    manifest.json               the spec (hashed), counts, timings, device
    embeddings/part-00000.parquet ...   participant_id, window_start, window_end,
                                        emb_0 ... emb_{d-1}   (models/schema.py)
```

``models/io/runs.py`` is the one writer of the directory; this module decides
what goes in it.

What decides an embedding -- the hashed spec
---------------------------------------------
The run id is a content hash (``runs.compute_run_id``) of:

- the **embedder** and its settings (``model``: key, ``pooling``, and
  ``gap_fill`` where the model needs one);
- the **weights**: repository and pinned commit (``source``);
- the **unit grid**: a hash of the distinct windows (``participant_id``,
  ``window_start``, ``window_end``) -- the windows only, never their labels,
  so one cache serves every labelling and both readings (matched, unmatched)
  of the same grid;
- the **channels**, in order, the **epoch length**, the window shape, and,
  for a model that resamples every series to one length (Mantis), that
  length and the method (``resampled_to``, ``resample``); for a model whose
  adapter subtracts a value from each series before it (TimesFM 2.5: each
  channel's first observed value in the window), the name of that step
  (``shift``; ``base.Embedder.SHIFTS_BY``);
- the **per-channel transform** applied before embedding (``normalisation``;
  ``cosinor.TRANSFORMS``: ``raw``, ``log1p``, ``log_mg_plus_1``). 🛑 No
  per-channel standardisation. Whether an embedder rescales each series by its
  own mean and spread is declared by its adapter (``base.Embedder.RESCALES_INPUT``,
  from the model's code): Chronos-2, MOMENT and TimesFM do, so a fixed affine
  standardisation would change nothing for them; MantisV2 and Chronos-3 do not
  (they also read the raw level and spread: each patch's for MantisV2, each
  series' for Chronos-3), and raw input is their reference usage. A non-linear transform does change the input, so it is a required
  setting with no default;
- for an embedder that declares a **fitted input step**
  (``base.Embedder.FITTED_INPUT``: PAT's per-minute z-score across people),
  the people its statistics are fitted on (``fitted_on``,
  ``runs.people_fingerprint``), the method and the weighting
  (``foundation/standardise.py``). Such a run is tied to one job's fit people
  (``models.experiment._job_fit_people``); every other run keeps
  ``"standardisation": "none"``, so its id never moved;
- the cohort and the canonical build read (a build that never recorded itself as finished under
  ``unfinished_build_id``: ``runs.read_build``).

Same spec, same directory: :func:`compute` on a complete run returns it
untouched (a cache hit), resumes a crashed one at the part it died on, and
refuses a live one; ``overwrite`` clears a complete or half-finished run and
computes it again.

What is recorded and not hashed
-------------------------------
Beside the code and package versions every run's manifest records
(``runs.start_manifest``), an embedding run records the versions of the
libraries that compute its numbers (``catalogue.LIBRARIES``, by distribution
name, added to ``packages``; one not installed is left out, as every recorded
package is), so a cached run reused under another release of one of them says
so (``runs.version_drift``); and where its checkpoint came from
(``weights``: ``foundation.weights.provenance``), unverified for a folder
given by hand, and kept unverified by a resume of a run that began with one.
Neither is in the id: the same spec is the same run, whichever copy of the
pinned commit computed it.

No torch until a window is embedded
-----------------------------------
:func:`plan` and :func:`build_embedder` build the embedder's class, which
imports no torch and no model package (its weights load on the first
:meth:`base.Embedder.embed`), so an experiment that reads a complete run is
planned and fitted without the ``[foundation]`` extra, and a table-only run
keeps torch out of its process (``models/openmp``). :func:`compute` refuses
an embedder whose package is not installed before it holds the run marker;
the runner that computes, ``riseup.run.embed``, loads torch first, as every
torch runner does.

Size -- price it before you make it
-----------------------------------
A row is ``d`` float32 numbers plus its key: ``n_windows x (4 d + ~40)``
bytes, and float vectors barely compress. Chronos-2 on two channels is
``d = 1,536``, **about 6 KiB per window**: 100,000 windows are ~0.6 GiB, a
million ~5.8 GiB. :func:`price` states it; :func:`compute` refuses above the
byte budget (``io/budget``, 3 GiB unless raised) and records the estimate.
The table is written in **parts** of ``part_units`` windows, so memory holds
one part, never the whole table; reading it back for a fit can keep only a
fold's participants (``runs.read_embeddings(participants=...)``).

A fitted input step
-------------------
For an embedder with :attr:`base.Embedder.FITTED_INPUT`, :func:`compute`
loads the weights first (so weights it cannot have are refused before any
epoch is read), then reads the windows of the people in ``fit_ids`` (part by part, after the
set's transform), fits the statistics (``standardise.PersonMoments``), writes
them into the run (``runs.write_standardisation``, before the first part) and
hands them to the embedder (``use_statistics``), which applies them: nothing
is standardised twice. A resume reads them back. Every window of the grid is
then embedded under them.

What is not embedded
--------------------
A window the embedder rejects (``base.Embedder.embeddable``: a channel with no
observed slot, or the model's own rule) gets **no row** and is counted in the
manifest (``n_not_embeddable``, and per channel ``n_channel_unobserved``). A
probe reading the table then sees that unit with no embedding -- missing, and
counted by its own reader -- rather than a vector computed from nothing.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import pathlib
import time
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema
from riseup.models.foundation import base, catalogue, standardise, weights
from riseup.models.io import runs
from riseup.preprocessing.io import budget, paths, run_marker
from riseup.preprocessing.windowing import dense
from riseup.preprocessing.windowing.features.circadian import cosinor

#: The transforms a channel may be given before embedding: the package's one
#: vocabulary (``cosinor.TRANSFORMS``), bound to columns by
#: ``cosinor.check_transform_applies``.
TRANSFORMS: tuple[str, ...] = cosinor.TRANSFORMS

#: Bytes per row beside the vector: two timestamps and a short identifier, as
#: parquet stores them. An estimate for pricing, not a measurement.
KEY_BYTES_PER_ROW: int = 40

#: Windows per written part, unless a caller gives another: memory and throughput only, never hashed, fixed for
#: the life of a run (a resume with another value is refused).
PART_UNITS: int = 4096

#: What an assembler returns: ``(values, mask)`` aligned with the units it was given.
Assembler = t.Callable[..., t.Any]


class EmbeddingsOverBudget(RuntimeError):
    """The table would be larger than the byte budget allows."""


class EmbedderUnavailable(base.EmbedderError):
    """The embedder's package (or torch) is not installed here, so nothing can be embedded."""


def unit_grid(units: pd.DataFrame) -> pd.DataFrame:
    """The distinct windows of a units table, sorted: the rows to embed.

    A matched units table lists a control once per set it is drawn into; the
    window is the same, so it is embedded once.
    """
    missing = [c for c in schema.EMBEDDING_KEY if c not in units.columns]
    if missing:
        raise base.EmbedderError(f"units lack the window key column(s) {missing}")
    grid = (
        units.loc[:, list(schema.EMBEDDING_KEY)]
        .drop_duplicates()
        .astype(schema.EMBEDDING_KEY_DTYPES)
        .sort_values(list(schema.EMBEDDING_KEY))
        .reset_index(drop=True)
    )
    if grid.isna().any().any():
        raise base.EmbedderError("a unit has a null in its window key")
    return grid


def unit_grid_hash(grid: pd.DataFrame) -> str:
    """A content hash of the windows, independent of row order: 16 hex characters."""
    ordered = grid.loc[:, list(schema.EMBEDDING_KEY)].sort_values(list(schema.EMBEDDING_KEY))
    hashed = pd.util.hash_pandas_object(ordered.reset_index(drop=True), index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def price(n_windows: int, d: int) -> int:
    """Estimated bytes of an embeddings table: ``n_windows x (4 d + KEY_BYTES_PER_ROW)``."""
    return int(n_windows) * (4 * int(d) + KEY_BYTES_PER_ROW)


def _window_days(grid: pd.DataFrame) -> int:
    lengths = (grid["window_end"] - grid["window_start"]).dt.days.unique()
    if len(lengths) != 1:
        raise base.EmbedderError(
            f"units of {len(lengths)} different lengths; one cache embeds one window length"
        )
    return int(lengths[0])


def build_embedder(
    embedder: str,
    params: t.Mapping[str, t.Any],
    *,
    channels: t.Sequence[str],
    transforms: t.Mapping[str, str],
    epoch_length_s: int,
    window_len: int,
) -> tuple[base.Embedder, dict[str, str]]:
    """The embedder at a window's shape, and its transforms in channel order: every check of what it is given.

    The one check an embedding set (``models.experiment``, at load) and
    :func:`plan` share. Builds the class, never its weights, so it imports no
    torch and needs no model package (module docstring).

    Parameters
    ----------
    embedder : str
        A key of ``catalogue.EMBEDDERS``.
    params : mapping
        Exactly the entry's ``params`` (``pooling``, plus ``gap_fill`` for
        Mantis): each decides what a vector means, so none has a default.
    channels : sequence of str
        Epoch columns, in the order they are concatenated; at least one, none twice.
    transforms : mapping
        Channel -> one of :data:`TRANSFORMS`, exactly one per channel, each
        bound to its column by ``cosinor.check_transform_applies``.
    epoch_length_s : int
        The canonical resolution read; it must divide a day.
    window_len : int
        Days per window.

    Raises
    ------
    base.EmbedderError
        An unknown embedder, a missing or extra setting, a bad pooling or gap
        fill, a channel named twice or one the embedder does not read
        (:attr:`base.Embedder.READS`), a missing or misbound transform, or a
        window longer than the embedder reads (``base.series_length_problem``'s
        one wording).
    """
    try:
        entry = catalogue.EMBEDDERS.get(embedder)
    except KeyError as error:
        raise base.EmbedderError(str(error.args[0])) from None
    given = dict(params)
    unknown = sorted(set(given) - set(entry.params))
    missing = [name for name in entry.params if name not in given]
    if unknown or missing:
        raise base.EmbedderError(
            f"{embedder} takes exactly {list(entry.params)}"
            + (f"; not {unknown}" if unknown else "") + (f"; {missing} missing" if missing else "")
            + ": each decides what a vector means, so none has a default"
        )
    channels = tuple(channels)
    if not channels or len(set(channels)) != len(channels):
        raise base.EmbedderError(f"give at least one channel, none twice; got {list(channels)}")
    if set(transforms) != set(channels):
        raise base.EmbedderError(
            f"give exactly one transform per channel: channels {list(channels)}, "
            f"transforms for {sorted(transforms)}"
        )
    for channel in channels:
        cosinor.check_transform_applies(transforms[channel], channel)
    reads = base.embedder_class(embedder).READS
    if reads is not None and not set(channels) <= set(reads):
        raise base.EmbedderError(
            f"{embedder} reads only {list(reads)}; not {[c for c in channels if c not in reads]}")
    if dense.SECONDS_PER_DAY % int(epoch_length_s):
        raise base.EmbedderError(f"epoch_length_s={epoch_length_s} does not divide a day")
    model = base.embedder_class(embedder)(
        n_channels=len(channels), epochs_per_day=dense.epochs_per_day(int(epoch_length_s)),
        window_len=int(window_len), **given,
    )
    return model, {channel: transforms[channel] for channel in channels}


@dataclasses.dataclass(frozen=True)
class EmbeddingPlan:
    """What an embedding run will compute and write, settled before anything is read."""

    root: paths.StorePath
    filesystem: t.Any
    embedder: base.Embedder
    grid: pd.DataFrame
    channels: tuple[str, ...]
    epoch_length_s: int
    transforms: dict[str, str]
    part_units: int
    spec: runs.RunSpec
    run_id: str
    estimated_bytes: int
    #: The people a fitted input step's statistics are fitted on, sorted; ``None`` for an embedder with none.
    fit_ids: tuple[str, ...] | None = None

    @property
    def fitted(self) -> bool:
        """Whether the run fits input statistics on people before it embeds (``base.Embedder.FITTED_INPUT``)."""
        return self.fit_ids is not None

    @property
    def n_parts(self) -> int:
        return -(-len(self.grid) // self.part_units)

    def part(self, index: int) -> pd.DataFrame:
        """The windows of part ``index``: a fixed slice of the sorted grid."""
        return self.grid.iloc[index * self.part_units:(index + 1) * self.part_units].reset_index(drop=True)


def plan(
    root: paths.StorePath,
    units: pd.DataFrame,
    *,
    embedder: str,
    params: t.Mapping[str, t.Any],
    channels: t.Sequence[str],
    epoch_length_s: int,
    transforms: t.Mapping[str, str],
    part_units: int = PART_UNITS,
    fit_ids: t.Iterable[str] | None = None,
) -> EmbeddingPlan:
    """Settle an embedding run: the embedder, the grid, the spec and the run id. Reads no data, loads no torch.

    Parameters
    ----------
    root : Path or str
        The dataset root (local or ``gs://``); the run directory goes under it.
    units : pd.DataFrame
        At least the window key; a units table from ``models/tasks`` is fine.
        Every window must be the same number of days.
    embedder : str
        A key of ``catalogue.EMBEDDERS``.
    params : mapping
        The embedder's settings, exactly ``catalogue.EMBEDDERS.get(key).params``:
        ``pooling``, plus ``gap_fill`` for Mantis. Required, no defaults
        (:func:`build_embedder` checks them).
    channels : sequence of str
        Epoch columns, in the order they are concatenated.
    epoch_length_s : int
        The canonical resolution read (3600 for AoU's hourly grid).
    transforms : mapping
        Channel -> one of :data:`TRANSFORMS`, for every channel. Required.
    part_units : int
        Windows per written part (:data:`PART_UNITS`). Throughput and memory
        only -- not hashed -- but fixed for the life of a run: a resume with
        another value is refused.
    fit_ids : iterable of str, optional
        The people a fitted input step's statistics are fitted on (module
        docstring): required for an embedder declaring one, refused for any
        other. Fingerprinted into the spec (``runs.people_fingerprint``); at
        least one of them must have a window in ``units``.
    """
    root, filesystem = paths.resolve(root)
    # The run records its cohort; a root declaring none is refused before any read.
    cohort = runs.require_cohort(root, filesystem=filesystem)
    if part_units < 1:
        raise base.EmbedderError("part_units must be positive")
    channels = tuple(channels)
    grid = unit_grid(units)
    if grid.empty:
        raise base.EmbedderError("no window to embed")
    window_len = _window_days(grid)
    model, transforms = build_embedder(embedder, params, channels=channels, transforms=transforms,
                                       epoch_length_s=epoch_length_s, window_len=window_len)
    epochs_per_day = model.epochs_per_day
    standardisation: t.Any = "none"
    people = None
    if model.FITTED_INPUT is None:
        if fit_ids is not None:
            raise base.EmbedderError(f"{embedder} fits nothing on people (FITTED_INPUT is None): give it no fit_ids")
    else:
        if fit_ids is None:
            raise base.EmbedderError(f"{embedder} standardises its input with statistics fitted on people "
                                     f"({model.FITTED_INPUT}): give the people they are fitted on (fit_ids)")
        people = tuple(sorted({str(p) for p in fit_ids}))
        if not people or not set(people) & set(grid["participant_id"].astype(str)):
            raise base.EmbedderError(f"none of the {len(people)} people the input statistics of {embedder} are "
                                     "fitted on has a window to embed")
        if model.FITTED_INPUT != standardise.METHOD:
            raise base.EmbedderError(f"{embedder}: no fitter for the input step {model.FITTED_INPUT!r}")
        standardisation = {"method": standardise.METHOD, "weighting": standardise.WEIGHTING,
                           "fitted_on": runs.people_fingerprint(people)}
    build = runs.read_build(root, filesystem=filesystem)
    spec = runs.RunSpec(
        verb="predict",
        model={"key": embedder, **model.params()},
        data={
            "epoch_length_s": int(epoch_length_s),
            "channels": list(channels),
            "window_len": window_len,
            "epochs_per_day": epochs_per_day,
            "unit_grid": unit_grid_hash(grid),
            "n_windows": len(grid),
            # A model reading one fixed length (Mantis): the length and the method, so a change of either moves the id.
            **({"resampled_to": model.RESAMPLES_TO, "resample": model.RESAMPLE_METHOD}
               if model.RESAMPLES_TO is not None else {}),
            # A model whose adapter shifts each series first (TimesFM 2.5): the shift, so a vector made without it is
            # never read as one made with it. Absent for every other model, whose id does not move.
            **({"shift": model.SHIFTS_BY} if model.SHIFTS_BY is not None else {}),
        },
        normalisation={"transforms": transforms, "standardisation": standardisation},
        cohort=cohort,
        # The build read: a finished one's id, or, for one that never recorded itself as finished, its id under a field
        # of its own, so an embedding run on a finished build keeps its id (runs.read_build).
        canonical_build_id=build.canonical_build_id,
        unfinished_build_id=build.unfinished_build_id,
        source={
            "output_kind": "embedding",
            "weights": {"repo_id": model.model_id, "revision": model.revision},
        },
    )
    return EmbeddingPlan(
        root=root,
        filesystem=filesystem,
        embedder=model,
        grid=grid,
        channels=channels,
        epoch_length_s=int(epoch_length_s),
        transforms=transforms,
        part_units=int(part_units),
        spec=spec,
        run_id=runs.compute_run_id(spec),
        estimated_bytes=price(len(grid), model.d),
        fit_ids=people,
    )


def _default_assemble(units: pd.DataFrame, root, *, channels, epoch_length_s, filesystem,
                      byte_budget: int | None = None, force: bool = False):
    from riseup.models.data import arrays  # the array inputs' module

    # Native units (no `normalisation`): the transform is applied here; whether an
    # embedder then rescales each series is its adapter's declaration
    # (`base.Embedder.RESCALES_INPUT`).
    # The epochs a part reads are priced against the run's budget, as the table is.
    return arrays.assemble(units, root, channels=list(channels), epoch_length_s=epoch_length_s,
                           level="unit", filesystem=filesystem, byte_budget=byte_budget,
                           force_full_read=force, progress=False)


def _values_and_mask(assembled: t.Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(assembled, tuple):
        values, mask = assembled
    else:
        values, mask = assembled.values, assembled.mask
    return np.asarray(values, dtype=np.float32), np.asarray(mask, dtype=bool)


def _transform(values: np.ndarray, mask: np.ndarray, plan_: EmbeddingPlan) -> np.ndarray:
    out = values.copy()
    for index, channel in enumerate(plan_.channels):
        transform = plan_.transforms[channel]
        if transform == "raw":
            continue
        column = np.where(mask[..., index], out[..., index], np.float32(0.0))
        out[..., index] = cosinor.apply_transform(column, transform)
    return out


def _fit_statistics(plan_: EmbeddingPlan, assemble: Assembler, *,
                    progress: bool) -> tuple[standardise.PositionStatistics, np.ndarray]:
    """The fitted input statistics of a plan: its fit people's windows, part by part, after the set's transform.

    The grid is sorted by participant, so a person's sums carry across a part
    boundary (``standardise.PersonMoments``)."""
    from tqdm.auto import tqdm

    fit = set(plan_.fit_ids or ())
    rows = plan_.grid.loc[plan_.grid["participant_id"].astype(str).isin(fit)].reset_index(drop=True)
    embedder = plan_.embedder
    moments = standardise.PersonMoments(len(plan_.channels), embedder.series_length)
    for start in tqdm(range(0, len(rows), plan_.part_units), desc=f"statistics {embedder.key}", unit="part",
                      disable=not progress):
        windows = rows.iloc[start:start + plan_.part_units].reset_index(drop=True)
        values, mask = _values_and_mask(
            assemble(windows, plan_.root, channels=plan_.channels, epoch_length_s=plan_.epoch_length_s,
                     filesystem=plan_.filesystem))
        series, observed = embedder.to_series(_transform(values, mask, plan_), mask)
        moments.update(windows["participant_id"].astype(str).to_numpy(), series, observed)
    try:
        return moments.finalise(plan_.channels)
    except base.EmbedderError as error:
        raise base.EmbedderError(f"{embedder.key}: {error}") from None


def _cached(directory: paths.StorePath, filesystem) -> dict:
    """A complete run read back as it is (``"cached"``), with a warning when it was made under other versions."""
    manifest = runs.read_manifest(directory, filesystem=filesystem)
    runs.warn_version_drift(manifest, reused="a cached embedding run")
    return {**manifest, "run_dir": str(directory), "cached": True}


def compute(
    plan_: EmbeddingPlan,
    *,
    batch_size: int,
    device: str = "cpu",
    assemble: Assembler | None = None,
    weights_dir: str | pathlib.Path | None = None,
    cache_dir: str | pathlib.Path | None = None,
    download: bool = False,
    byte_budget: int | None = None,
    force: bool = False,
    overwrite: bool = False,
    progress: bool = True,
    command: str | None = None,
) -> dict:
    """Embed every window of the plan and write the table; or return the cached run.

    Parameters
    ----------
    plan_ : EmbeddingPlan
        From :func:`plan`.
    batch_size : int
        Windows per forward pass. Not hashed; recorded.
    device : str
        ``cpu``, ``mps``, ``cuda`` or ``auto``. Not hashed; recorded.
    assemble : callable, optional
        ``assemble(units, root, *, channels, epoch_length_s, filesystem)`` ->
        ``(values, mask)`` (or an object with those attributes) aligned with
        ``units``. Default: ``riseup.models.data.arrays.assemble``, the array
        input every array model reads, its epochs priced against
        ``byte_budget`` (lifted by ``force``) as the table is.
    weights_dir, cache_dir, download
        Where the weights come from (``foundation/weights.py``). Nothing
        downloads unless ``download`` is True.
    byte_budget : int, optional
        Refuse a table priced above this many bytes; ``None`` reads
        ``budget.BYTE_BUDGET_WARN`` (3 GiB). ``force`` lifts it.
    overwrite : bool
        Delete a complete or half-finished run of the same spec and compute
        it again (a live one is still refused). The run is deleted only once
        this call holds the run marker, after the budget is checked, and
        only as the directory reads then (``runs.recorded_state``, re-read
        under the marker; ``runs.clear_run_dir``): a refusal before that
        point, or another run taking the marker first, leaves it whole.

    Returns
    -------
    dict
        The run's manifest, plus ``"run_dir"`` and ``"cached"`` (True when
        nothing was computed).

    Raises
    ------
    EmbeddingsOverBudget
        The priced table is over the budget and ``force`` is False.
    EmbedderUnavailable
        The embedder's package (or torch) is not installed; refused before
        the run marker is taken.
    run_marker.RunInProgress
        The same run is live elsewhere.
    """
    from tqdm.auto import tqdm

    if assemble is None:
        assemble = functools.partial(_default_assemble, byte_budget=byte_budget, force=force)
    root, filesystem = plan_.root, plan_.filesystem
    directory = runs.run_dir(root, plan_.run_id)
    if runs.run_state(directory, filesystem=filesystem) == "complete" and not overwrite:
        return _cached(directory, filesystem)
    available, reason = catalogue.EMBEDDERS.availability(plan_.embedder.key)
    if not available:
        raise EmbedderUnavailable(catalogue.unavailable_words(plan_.embedder.key, reason))
    refused = budget.refusal(
        plan_.estimated_bytes,
        force=force,
        budget=byte_budget,
        hint="embed fewer windows (a sample of participants), or fewer channels",
        force_flag="force=True",
        budget_flag="byte_budget",
        root=root,
        writes=True,
    )
    if refused:
        raise EmbeddingsOverBudget(refused)
    paths.mkdir(directory, filesystem)
    embedder = plan_.embedder
    with run_marker.hold(directory, command=command or "embed", filesystem=filesystem):
        # Read again under the marker, which no other run can now hold: what the directory holds now decides, so a
        # run is discarded only by the run holding the marker, and one another run completed meanwhile is read back.
        state = runs.recorded_state(directory, filesystem=filesystem)
        if state == "complete" and not overwrite:
            return _cached(directory, filesystem)
        if overwrite or state == "absent":
            # A half-finished run is cleared too: --overwrite starts the run again. With no manifest there is at most
            # what a clear killed midway left, whose statistics would be read back below: the clear is finished.
            runs.clear_run_dir(directory, filesystem=filesystem)
            state = "absent"
        previous = runs.read_manifest(directory, filesystem=filesystem) if state == "resumable" else None
        if previous is not None and previous.get("part_units") != plan_.part_units:
            raise base.EmbedderError(
                f"run {plan_.run_id} was started with part_units={previous.get('part_units')}; "
                f"resume it with the same value, not {plan_.part_units}"
            )
        # Where the checkpoint came from, and the versions of the libraries computing the numbers beside every
        # run's packages: recorded, never hashed (weights.provenance, catalogue.LIBRARIES). Parts embedded before a
        # resume from a folder given by hand keep the run unverified.
        used = weights.provenance(embedder.key, weights_dir=weights_dir)
        earlier = (previous or {}).get("weights") or {}
        if earlier.get("verified") is False:
            used = {**used, "verified": False, "from": earlier.get("from", weights.FROM_FOLDER)}
        manifest = runs.start_manifest(
            spec=plan_.spec,
            command=command,
            packages=runs.package_versions(catalogue.libraries_for(embedder.key)),
            weights=used,
            data_root=str(root),
            output_kind="embedding",
            embedder=embedder.describe(),
            d=embedder.d,
            n_parts=plan_.n_parts,
            part_units=plan_.part_units,
            batch_size=batch_size,
            estimated_bytes=plan_.estimated_bytes,
            byte_budget_bytes=None if force else (byte_budget or budget.BYTE_BUDGET_WARN),
            part_counts=dict(previous.get("part_counts", {})) if previous else {},
        )
        runs.write_manifest(directory, manifest, filesystem=filesystem)
        done = set(runs.list_embedding_parts(root, plan_.run_id, filesystem=filesystem))
        counts = dict(manifest["part_counts"])
        started = time.perf_counter()
        seconds_embedding = 0.0
        n_embedded_now = 0
        status, exit_code = "failed", 1
        try:
            # The weights first, before any epoch is read: a checkpoint not on this machine (download not asked) or a
            # repository this account cannot read is refused before a fitted set's pass over the epochs for its
            # statistics. Loaded once, before the clock that times the embedding starts; nothing downloads unless
            # ``download``. Changes no recorded value: the order of the two steps is not in the run.
            embedder.load(device=device, weights_dir=weights_dir, cache_dir=cache_dir, download=download)
            if plan_.fitted:
                # The statistics next, kept in the run before any part: a resume reads them back.
                stored = runs.read_standardisation(root, plan_.run_id, filesystem=filesystem)
                if stored is None:
                    statistics, n_people = _fit_statistics(plan_, assemble, progress=progress)
                    runs.write_standardisation(root, plan_.run_id,
                                               standardise.to_frame(statistics, n_people, plan_.channels),
                                               filesystem=filesystem)
                else:
                    statistics = standardise.from_frame(stored, plan_.channels, embedder.series_length)
                embedder.use_statistics(statistics)
                manifest = {**manifest, "standardisation": {
                    "method": standardise.METHOD, "weighting": standardise.WEIGHTING,
                    "n_people": len(plan_.fit_ids), "digest": statistics.digest()}}
                runs.write_manifest(directory, manifest, filesystem=filesystem)
            for index in tqdm(range(plan_.n_parts), desc=f"embed {embedder.key}", unit="part",
                              disable=not progress):
                if index in done and str(index) in counts:
                    continue
                windows = plan_.part(index)
                values, mask = _values_and_mask(
                    assemble(windows, root, channels=plan_.channels,
                             epoch_length_s=plan_.epoch_length_s, filesystem=filesystem)
                )
                if values.shape[0] != len(windows):
                    raise RuntimeError(f"assemble returned {values.shape[0]} windows for {len(windows)}")
                tick = time.perf_counter()
                vectors = embedder.embed(
                    _transform(values, mask, plan_), mask, batch_size=batch_size, device=device,
                    weights_dir=weights_dir, cache_dir=cache_dir, download=download,
                )
                seconds_embedding += time.perf_counter() - tick
                kept = ~np.isnan(vectors).any(axis=1)
                n_embedded_now += int(kept.sum())
                table = pd.concat(
                    [windows.loc[kept].reset_index(drop=True),
                     pd.DataFrame(vectors[kept], columns=schema.embedding_columns(embedder.d))],
                    axis=1,
                )
                runs.write_embeddings_part(root, plan_.run_id, index, table, d=embedder.d,
                                           filesystem=filesystem)
                unobserved = ~mask.any(axis=(1, 2))  # (n, C): a channel with no observed slot
                counts[str(index)] = {
                    "n_windows": len(windows),
                    "n_embedded": int(kept.sum()),
                    "n_channel_unobserved": dict(zip(plan_.channels, map(int, unobserved.sum(0)))),
                }
                manifest = {**manifest, "part_counts": counts}
                runs.write_manifest(directory, manifest, filesystem=filesystem)
            status, exit_code = "complete", 0
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            n_windows = sum(c["n_windows"] for c in counts.values())
            n_embedded = sum(c["n_embedded"] for c in counts.values())
            per_channel = {
                channel: sum(c["n_channel_unobserved"][channel] for c in counts.values())
                for channel in plan_.channels
            }
            manifest = runs.finish_manifest(
                manifest,
                status=status,
                exit_code=exit_code,
                part_counts=counts,
                n_windows=n_windows,
                n_embedded=n_embedded,
                n_not_embeddable=n_windows - n_embedded,
                n_channel_unobserved=per_channel,
                wall_seconds=time.perf_counter() - started,
                seconds_per_window=(seconds_embedding / n_embedded_now) if n_embedded_now else None,
                device=embedder.device,
            )
            runs.write_manifest(directory, manifest, filesystem=filesystem)
    return {**manifest, "run_dir": str(directory), "cached": False}


def read(root: paths.StorePath, run_id: str, *, participants: t.Collection[str] | None = None) -> pd.DataFrame:
    """The embeddings table of a complete run: the key plus ``emb_0 ... emb_{d-1}``.

    The ``embeddings:<run_id>`` input source of a probe reads exactly this.
    """
    root, filesystem = paths.resolve(root)
    return runs.read_embeddings(root, run_id, participants=participants, filesystem=filesystem)


__all__ = [
    "Assembler",
    "EmbedderUnavailable",
    "EmbeddingPlan",
    "EmbeddingsOverBudget",
    "KEY_BYTES_PER_ROW",
    "PART_UNITS",
    "TRANSFORMS",
    "build_embedder",
    "compute",
    "plan",
    "price",
    "read",
    "unit_grid",
    "unit_grid_hash",
]
