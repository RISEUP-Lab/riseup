"""``foundation/weights.py``: where a checkpoint is, and the refusals said when it cannot be had.

``huggingface_hub.snapshot_download`` is replaced by a stand-in raising what the
Hub raises (``huggingface_hub`` 1.33's classes), so nothing here reaches the
network or reads the local cache.
"""

from __future__ import annotations

import pytest

from riseup.models.foundation import catalogue, weights

huggingface_hub = pytest.importorskip("huggingface_hub")
httpx = pytest.importorskip("httpx")

from huggingface_hub import errors  # noqa: E402

#: Every registered embedder: the refusal is generic, never one model's.
KEYS = sorted(catalogue.EMBEDDERS.keys())


def _response(status: int) -> "httpx.Response":
    return httpx.Response(status, request=httpx.Request("GET", "https://huggingface.co/api/models/x/y/tree/abc"))


def _raising(error: Exception, calls: list):
    def snapshot_download(repo_id, *, revision, allow_patterns, cache_dir, local_files_only):
        calls.append({"repo_id": repo_id, "revision": revision, "local_files_only": local_files_only})
        raise error

    return snapshot_download


@pytest.mark.parametrize("error", [
    errors.RepositoryNotFoundError("401 Client Error. Repository Not Found", response=_response(401)),
    errors.RepositoryNotFoundError("404 Client Error. Repository Not Found", response=_response(404)),
    errors.GatedRepoError("403 Client Error. Cannot access gated repo", response=_response(403)),
    errors.HfHubHTTPError("401 Client Error: Invalid credentials in Authorization header", response=_response(401)),
    errors.HfHubHTTPError("403 Forbidden: your token lacks the permission", response=_response(403)),
], ids=["private", "missing", "gated", "bad-token", "token-without-permission"])
@pytest.mark.parametrize("key", KEYS)
def test_a_repository_this_account_cannot_read_is_refused_in_plain_words(monkeypatch, key, error):
    calls: list = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _raising(error, calls))
    pinned = catalogue.weights_for(key)
    with pytest.raises(weights.WeightsUnavailable) as refused:
        weights.download(key)
    said = str(refused.value)
    assert said == (f"the {key!r} checkpoint ({pinned.repo_id} at {pinned.revision[:12]}) could not be fetched: the "
                    "repository is private, gated or not found for this machine's Hugging Face account. To fetch it, "
                    "log in with `hf auth login` using an account that can read it, or give a copy made by hand "
                    "(weights_dir=; --weights-dir on riseup.run.embed).")
    assert refused.value.__cause__ is error
    assert calls == [{"repo_id": pinned.repo_id, "revision": pinned.revision, "local_files_only": False}]


def test_any_other_answer_of_the_hub_is_raised_as_it_said_it(monkeypatch):
    """A Hub down (500) or a pinned commit the repository does not hold is not an access question: raised as is."""
    for error in (errors.HfHubHTTPError("500 Server Error", response=_response(500)),
                  errors.RevisionNotFoundError("404 Client Error. Revision Not Found", response=_response(404))):
        monkeypatch.setattr(huggingface_hub, "snapshot_download", _raising(error, []))
        with pytest.raises(type(error)) as raised:
            weights.download("pat_small")
        assert raised.value is error


@pytest.mark.parametrize("answer", [
    "Got: ConnectError: [Errno 8] nodename nor servname provided\nAn error happened while trying to locate the file "
    "on the Hub and we cannot find the requested files in the local cache.",
    "Got: HfHubHTTPError: 503 Server Error\nAn error happened while trying to locate the file on the Hub.",
    "Got: HfHubHTTPError: 403 Forbidden: Please enable access to public gated repositories in your fine-grained "
    "token settings.",
], ids=["connection", "server", "refused-file"])
def test_a_download_that_leaves_the_checkpoint_missing_says_the_download_failed(monkeypatch, answer):
    """huggingface_hub 1.33 raises ``LocalEntryNotFoundError`` for a file it could not fetch when asked to download:
    the refusal says the download failed and why it may have, with the access advice, never to download."""
    calls: list = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        _raising(errors.LocalEntryNotFoundError(answer), calls))
    pinned = catalogue.weights_for("pat_medium")
    with pytest.raises(weights.WeightsUnavailable) as refused:
        weights.download("pat_medium")
    said = str(refused.value)
    assert said == (f"the 'pat_medium' checkpoint ({pinned.repo_id} at {pinned.revision[:12]}, "
                    f"{weights._human(pinned.size_bytes)}) could not be "
                    "downloaded: the Hub could not be reached, or did not serve one of its files (a lost connection, "
                    "a server error, or a file this account may not read). Check the connection and try again; if the "
                    "repository is private or gated, log in with `hf auth login` using an account that can read it, "
                    "or give a copy made by hand (weights_dir=; --weights-dir on riseup.run.embed). The Hub's answer: "
                    + answer.splitlines()[0])
    assert "download=True" not in said and calls[0]["local_files_only"] is False


def test_not_downloading_a_checkpoint_not_cached_still_names_the_download(monkeypatch):
    """The cache-only route keeps its own refusal; nothing about logging in."""
    calls: list = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        _raising(errors.LocalEntryNotFoundError("not cached"), calls))
    with pytest.raises(weights.WeightsNotCached, match="is not in the local cache") as refused:
        weights.resolve("pat_small")
    # One unit, the one every size RISE UP prints is in.
    pinned = catalogue.weights_for("pat_small")
    assert f", {weights._human(pinned.size_bytes)}) is not in the local cache" in str(refused.value)
    assert " MB)" not in str(refused.value)
    assert str(refused.value).endswith("Download it with riseup.models.foundation.weights.download('pat_small'), or "
                                       "pass download=True.")
    assert "hf auth login" not in str(refused.value) and calls[0]["local_files_only"] is True
    assert weights.weights_available("pat_small") is False


@pytest.mark.parametrize("n_bytes", [0, 1, 1_100_616, 455.8 * 1024**2, 1024**3 - 1, 1024**3, 1.29 * 1024**3])
def test_a_checkpoints_size_is_printed_as_every_other_size(n_bytes):
    """weights._human repeats budget.human's rule, kept apart so that this module loads no preprocessing."""
    from riseup.preprocessing.io import budget

    assert weights._human(n_bytes) == budget.human(n_bytes)
