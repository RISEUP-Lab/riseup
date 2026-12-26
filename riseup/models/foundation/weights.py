"""Where an embedder's checkpoint is on this machine, and getting it there.

🛑 **Nothing downloads unless asked.** :func:`resolve` looks in the local
Hugging Face cache (or a directory the caller names) and raises
:class:`WeightsUnavailable` when the pinned commit is not there; only
:func:`download` -- or ``download=True`` passed down from an embedding run --
fetches it. On a governed platform, fetching a checkpoint is a decision for
the researcher, not a side effect of running a cell.

The checkpoint is the commit pinned in ``catalogue.WEIGHTS``, never the
repository's current head, so the weights an embedding was computed with are
the weights its run spec names.

When downloading, a repository this machine's Hugging Face account cannot
read (private, gated, or not there) is refused as :class:`WeightsUnavailable`
too, saying how to get read access (``hf auth login``) or to hand the
checkpoint over by hand (``weights_dir=``). The Hub does not tell those apart
for an account without access: ``huggingface_hub`` raises a private or missing
repository as ``RepositoryNotFoundError`` (a 401 or 404), a gated one as its
subclass ``GatedRepoError``, and a token it does not accept, or one without the
permission, as a 401 or 403 ``HfHubHTTPError``. A download asked for that still
leaves the checkpoint missing (``LocalEntryNotFoundError``: a file the Hub did
not serve, over a lost connection, a server error or a refusal) is refused as
a failed download, with the same hint. Anything else is raised as
``huggingface_hub`` raised it.

**A folder given by hand is recorded as unverified.** ``weights_dir`` is
taken as given: :func:`resolve` checks only that it holds a configuration and
a ``.safetensors`` file, never which commit they came from. So an embedding
run records where its checkpoint came from (:func:`provenance`, the manifest's
``weights``), outside its identity: ``verified`` is true where the files were
found by ``huggingface_hub`` under the pinned commit (the Hugging Face cache
keeps a repository's files by commit), false for a folder given by hand.
Nothing is hashed against the Hub, which a machine given a folder by hand
cannot reach.

``huggingface_hub`` is imported inside the functions: it arrives with the
``riseup[foundation]`` extra, and this module must import without it.
"""

from __future__ import annotations

import pathlib

from riseup.models.foundation import catalogue


def _human(n_bytes: float) -> str:
    """A checkpoint's size as every size RISE UP prints it (``preprocessing.io.budget.human``: GiB from one GiB,
    MiB below). Not imported from there: this module loads no preprocessing, which brings skdh, before torch."""
    if n_bytes >= 1024**3:
        return f"{n_bytes / 1024**3:,.2f} GiB"
    return f"{n_bytes / 1024**2:,.1f} MiB"


class WeightsUnavailable(RuntimeError):
    """The pinned checkpoint is not on this machine, and downloading it was not asked for, or the repository holding
    it cannot be read from this machine's Hugging Face account."""


class WeightsNotCached(WeightsUnavailable):
    """The pinned checkpoint is not in the local cache, and downloading it was not asked for. Its message names the
    Python call that fetches it; a command names its own option instead (``riseup.run.embed``)."""


#: The HTTP statuses the Hub answers a repository this account may not read with, when not raised as
#: ``RepositoryNotFoundError``: a token it does not accept (401), or one without the permission (403).
_UNREADABLE_STATUSES: tuple[int, ...] = (401, 403)

#: How to get a checkpoint the Hub will not serve this account: the one wording of every refusal that may come of it.
_ACCESS_HINT: str = ("log in with `hf auth login` using an account that can read it, or give a copy made by hand "
                     "(weights_dir=; --weights-dir on riseup.run.embed)")


def resolve(
    key: str,
    *,
    cache_dir: str | pathlib.Path | None = None,
    weights_dir: str | pathlib.Path | None = None,
    download: bool = False,
) -> pathlib.Path:
    """The local directory holding one embedder's pinned checkpoint.

    Parameters
    ----------
    key : str
        A key of ``catalogue.EMBEDDERS``.
    cache_dir : path, optional
        A Hugging Face cache other than the default (``HF_HOME``).
    weights_dir : path, optional
        A directory that *is* the checkpoint (``config.json`` and
        ``model.safetensors``), copied in by hand -- the route for a machine
        with no access to the Hub. Taken as given: the caller vouches that it
        holds the pinned commit, and a run records it as unverified
        (:func:`provenance`).
    download : bool
        Fetch the checkpoint when it is not cached. Default ``False``.

    Raises
    ------
    WeightsUnavailable
        Not cached and ``download`` is False (:class:`WeightsNotCached`, a
        subclass); ``weights_dir`` holds no
        checkpoint; or, downloading, the repository is private, gated or not
        found for this machine's Hugging Face account.
    """
    weights = catalogue.weights_for(key)
    if weights_dir is not None:
        directory = pathlib.Path(weights_dir)
        if not (directory / "config.json").is_file() or not list(directory.glob("*.safetensors")):
            raise WeightsUnavailable(
                f"{directory} holds no checkpoint (config.json and a .safetensors file)"
            )
        return directory
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError
    except ImportError as exc:  # pragma: no cover - the extra brings it
        raise WeightsUnavailable(
            "huggingface_hub is not installed; install the extra: pip install 'riseup[foundation]'"
        ) from exc
    try:
        return pathlib.Path(
            snapshot_download(
                weights.repo_id,
                revision=weights.revision,
                allow_patterns=list(weights.files),
                cache_dir=cache_dir,
                local_files_only=not download,
            )
        )
    except LocalEntryNotFoundError as exc:
        checkpoint = (f"the {key!r} checkpoint ({weights.repo_id} at {weights.revision[:12]}, "
                      f"{_human(weights.size_bytes)})")
        if download:
            # Asked to download and still not here: huggingface_hub says so when a file could not be fetched (a lost
            # connection, a server error, a file this account may not read), so the advice is not to download.
            said = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:300]
            raise WeightsUnavailable(
                f"{checkpoint} could not be downloaded: the Hub could not be reached, or did not serve one of its "
                "files (a lost connection, a server error, or a file this account may not read). Check the "
                f"connection and try again; if the repository is private or gated, {_ACCESS_HINT}. The Hub's "
                f"answer: {said}"
            ) from exc
        raise WeightsNotCached(
            f"{checkpoint} is not in the local cache. Download it with "
            f"riseup.models.foundation.weights.download({key!r}), or pass download=True."
        ) from exc
    except HfHubHTTPError as exc:
        # RepositoryNotFoundError (GatedRepoError among them) is an HfHubHTTPError: one branch, so the order of the
        # two cannot matter. Any other status (the Hub down, a revision not found) is raised as the Hub said it.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if not isinstance(exc, RepositoryNotFoundError) and status not in _UNREADABLE_STATUSES:
            raise
        raise WeightsUnavailable(
            f"the {key!r} checkpoint ({weights.repo_id} at {weights.revision[:12]}) could not be fetched: the "
            f"repository is private, gated or not found for this machine's Hugging Face account. To fetch it, "
            f"{_ACCESS_HINT}."
        ) from exc


#: Where an embedding run's checkpoint came from, as its manifest says it (``weights.from``): found under the pinned
#: commit in the Hugging Face cache (downloaded into it, where asked), or a folder given by hand.
FROM_CACHE: str = "the Hugging Face cache, at the pinned commit"
FROM_FOLDER: str = "a folder given by hand"


def provenance(key: str, *, weights_dir: str | pathlib.Path | None) -> dict:
    """What a run records of the checkpoint it loaded: the pinned repository and commit, where the files came from,
    and whether they were found at that commit (module docstring).

    Parameters
    ----------
    key : str
        A key of ``catalogue.EMBEDDERS``.
    weights_dir : path or None
        The folder given by hand (:func:`resolve`), or ``None`` for the Hugging Face cache.

    Returns
    -------
    dict
        ``{"repo_id", "revision", "verified", "from"}``: ``verified`` false and ``from`` :data:`FROM_FOLDER` for a
        folder given by hand, whose commit nothing checked; true and :data:`FROM_CACHE` otherwise. Recorded, never
        hashed: the run's identity names the pinned commit either way.
    """
    weights = catalogue.weights_for(key)
    by_hand = weights_dir is not None
    return {"repo_id": weights.repo_id, "revision": weights.revision, "verified": not by_hand,
            "from": FROM_FOLDER if by_hand else FROM_CACHE}


def weights_available(key: str, *, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Whether the pinned checkpoint is already on this machine. Downloads nothing."""
    try:
        resolve(key, cache_dir=cache_dir, download=False)
    except WeightsUnavailable:
        return False
    return True


def download(key: str, *, cache_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Fetch one embedder's pinned checkpoint into the cache, and return where it is."""
    return resolve(key, cache_dir=cache_dir, download=True)


__all__ = ["FROM_CACHE", "FROM_FOLDER", "WeightsNotCached", "WeightsUnavailable", "download", "provenance", "resolve",
           "weights_available"]
