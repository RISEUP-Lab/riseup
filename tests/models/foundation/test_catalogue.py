"""The embedder catalogue: licences, pinned weights, the torch-free listing, the builder contract."""

from __future__ import annotations

import dataclasses
import datetime
import inspect
import pathlib
import subprocess
import sys
import tomllib

import pytest

from riseup.models import registry
from riseup.models.foundation import base, catalogue
from tests.models.foundation import _fake


def test_the_permitted_licences_are_apache_mit_bsd_and_cc_by():
    """Apache-2.0, MIT, BSD and CC-BY-4.0, for code and weights alike."""
    assert catalogue.PERMITTED_LICENCES == ("Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0")


def test_every_embedder_is_loaded_under_a_permitted_licence():
    """The licence rule (``PERMITTED_LICENCES``), for code and weights alike."""
    assert catalogue.EMBEDDERS.keys()
    for key in catalogue.EMBEDDERS.keys():
        entry = catalogue.EMBEDDERS.get(key)
        weights = catalogue.weights_for(key)
        assert entry.spec.integration == "loaded"
        assert entry.spec.licence == weights.licence
        assert weights.licence in catalogue.PERMITTED_LICENCES
        assert weights.code_licence in catalogue.PERMITTED_LICENCES
        assert registry.check_fit(entry, permit_licences=catalogue.PERMITTED_LICENCES) in (None, "weights")


def test_an_unpermitted_licence_is_refused_at_registration(monkeypatch):
    """A non-commercial licence stays refused, CC-BY-4.0 notwithstanding."""
    bad = catalogue.Weights(repo_id="x/y", revision="a" * 40, licence="CC-BY-NC-4.0",
                            code_licence="Apache-2.0", size_bytes=1)
    with pytest.raises(ValueError, match="not permitted"):
        catalogue._register("nc", builder="m:a", summary="s", requires=(), libraries=(), params=(), weights=bad, notes="",
                            card=_fake.CARD)
    assert "nc" not in catalogue.CARDS and "nc" not in catalogue.WEIGHTS


def test_a_card_is_required_at_registration():
    weights = catalogue.Weights(repo_id="x/y", revision="a" * 40, licence="MIT", code_licence="MIT", size_bytes=1)
    with pytest.raises(TypeError, match="card"):
        catalogue._register("nocard", builder="m:a", summary="s", requires=(), libraries=(), params=(), weights=weights,
                            notes="")
    with pytest.raises(TypeError, match="catalogue.Card"):
        catalogue._register("nocard", builder="m:a", summary="s", requires=(), libraries=(), params=(), weights=weights,
                            notes="", card={"name": "x"})
    assert "nocard" not in catalogue.EMBEDDERS.keys()


def test_every_embedder_has_a_complete_card():
    assert set(catalogue.CARDS) == set(catalogue.EMBEDDERS.keys())
    for key in catalogue.EMBEDDERS.keys():
        card = catalogue.card_for(key)
        texts = [card.name, card.maker, card.reference, card.url, card.trained_on, card.checked]
        assert all(isinstance(text, str) and text.strip() for text in texts), key
        assert card.worth_knowing is None or card.worth_knowing.strip(), key
        assert card.url.startswith("https://"), key
        assert isinstance(card.parameters, int) and card.parameters > 0, key
        assert card.trained_to in catalogue.TRAINED_TO, key
        assert datetime.date.fromisoformat(card.checked).isoformat() == card.checked, key
    with pytest.raises(KeyError, match="unknown embedder"):
        catalogue.card_for("no_such_model")


@pytest.mark.parametrize(
    "change, match",
    [
        ({"maker": " "}, "must not be empty"),
        ({"worth_knowing": ""}, "must not be empty"),
        ({"url": "http://example.org"}, "https"),
        ({"parameters": 0}, "positive whole number"),
        ({"parameters": 1.5e6}, "positive whole number"),
        ({"trained_to": "classify"}, "trained_to must be one of"),
        ({"checked": "9 Nov 2026"}, "ISO date"),
        ({"checked": "2026-11-9"}, "ISO date"),
    ],
)
def test_an_incomplete_card_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(_fake.CARD, **change)


def test_weights_are_pinned_to_a_commit_never_a_branch():
    with pytest.raises(ValueError, match="commit hash"):
        catalogue.Weights(repo_id="x/y", revision="main", licence="MIT", code_licence="MIT", size_bytes=1)


def test_every_embedder_needs_torch_and_its_own_package():
    for key in catalogue.EMBEDDERS.keys():
        requires = catalogue.EMBEDDERS.get(key).requires
        assert "torch" in requires and len(requires) == 2, key


def test_every_embedder_declares_the_distributions_computing_its_numbers():
    """By distribution name, its own package's among them (the import name ``requires`` gives, mapped by the
    installed metadata where installed), with ``huggingface-hub``, which finds its checkpoint; torch is every run's
    already (``runs.RECORDED_PACKAGES``)."""
    import importlib.metadata
    import re

    from riseup.models.io import runs

    distributions = importlib.metadata.packages_distributions()
    assert set(catalogue.LIBRARIES) == set(catalogue.EMBEDDERS.keys())
    for key in catalogue.EMBEDDERS.keys():
        libraries = catalogue.libraries_for(key)
        assert libraries and "huggingface-hub" in libraries, key
        assert not set(libraries) & set(runs.RECORDED_PACKAGES), key
        assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) for name in libraries), (key, libraries)
        (own,) = [name for name in catalogue.EMBEDDERS.get(key).requires if name != "torch"]
        if own in distributions:  # installed: its distribution is declared
            names = {re.sub(r"[-_.]+", "-", d).lower() for d in distributions[own]}
            assert names & set(libraries), (key, own, distributions[own])
    assert catalogue.libraries_for("chronos2") == ("chronos-forecasting", "transformers", "huggingface-hub")


def test_a_cohort_that_permits_only_other_licences_sees_a_licence_reason():
    matrix = registry.capability(catalogue.EMBEDDERS, permit_licences=("BSD-3-Clause",))
    assert set(matrix.values()) == {"licence"}


def test_listing_the_embedders_imports_no_model_package_and_no_torch():
    code = (
        "import sys; from riseup.models.foundation import catalogue, weights; "
        "assert catalogue.EMBEDDERS.keys(); "
        "bad = [m for m in ('torch', 'skdh', 'riseup.preprocessing', 'chronos', 'momentfm', "
        "'mantis', 'transformers', 'huggingface_hub') if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _keywords(key: str) -> set[str]:
    signature = inspect.signature(base.embedder_class(key))
    return {name for name, p in signature.parameters.items() if p.kind is p.KEYWORD_ONLY}


def test_the_declared_params_are_exactly_what_the_builder_accepts():
    """What a run spec hashes is what the builder takes, beside the window's shape."""
    for key in catalogue.EMBEDDERS.keys():
        entry = catalogue.EMBEDDERS.get(key)
        assert _keywords(key) == set(catalogue.INPUT_SHAPE_KWARGS) | set(entry.params), key


def test_the_builder_class_answers_to_its_key():
    for key in catalogue.EMBEDDERS.keys():
        assert base.embedder_class(key).key == key


#: How each model reads a window's channels, from its paper (the adapter modules' docstrings).
CHANNELS_TOGETHER = {"chronos2": True, "chronos3_small": True, "chronos3_tiny": True, "moment_small": False,
                     "moment_base": False, "moment_large": False, "mantis_v2": False, "pat_small": False,
                     "pat_medium": False, "pat_large": False, "timesfm_2p5": False}

#: Whether each model standardises a series by its own mean and spread, from its installed code (the line each adapter
#: cites): Chronos-2's instance norm, MOMENT's RevIN and TimesFM's running RevIN do; MantisV2 also reads each patch's
#: raw level and spread, and Chronos-3 each series' (its frame token); PAT reads its input as given, standardised
#: beforehand across people (its authors' code; ``FITTED_INPUTS`` below).
RESCALES_INPUT = {"chronos2": True, "chronos3_small": False, "chronos3_tiny": False, "moment_small": True,
                  "moment_base": True, "moment_large": True, "mantis_v2": False, "pat_small": False,
                  "pat_medium": False, "pat_large": False, "timesfm_2p5": True}

#: How each model that rescales its input does it, from the same lines: Chronos-2's instance norm and MOMENT's RevIN
#: over each series' observed values; TimesFM's running RevIN patch by patch, over the values up to each patch
#: (``_update_running_stats``). ``None`` for every model that does not rescale.
RESCALES_BY = {key: ("series" if key == "chronos2" or key.startswith("moment_") else
                     "running" if key == "timesfm_2p5" else None) for key in RESCALES_INPUT}

#: What each adapter that fills gaps does at a window's edges, from its fill function: MantisV2's ``fill_linear`` holds
#: both ends flat; TimesFM's ``fill_as_the_makers_do`` leaves the stretch before the first observed value out, as
#: padding, and holds the end flat. ``None`` for every model told where values are missing.
GAP_EDGES = {key: {"mantis_v2": "held", "timesfm_2p5": "start_left_out"}.get(key) for key in RESCALES_INPUT}

#: What each model declares about its input beyond reading a window: (the input step fitted on people, the measures it
#: may read, the values a day it reads), ``None`` for none or any. PAT, from its paper and its authors' code
#: (``pat.py``): each minute z-scored across people, movement only, one value a minute; every other model, none.
DECLARED_INPUT = {key: (None, None, None) for key in ("chronos2", "chronos3_small", "chronos3_tiny", "moment_small",
                                                      "moment_base", "moment_large", "mantis_v2", "timesfm_2p5")}
DECLARED_INPUT.update({key: ("per_position_zscore", ["enmo", "mad", "steps"], 1440)
                       for key in ("pat_small", "pat_medium", "pat_large")})


#: How each model reads a window, from its paper and its adapter module: (gaps, channels, longest, resampled to).
READING = {
    "chronos2": ("told", "together", 8192, None),
    "chronos3_small": ("told", "together", 32768, None),
    "chronos3_tiny": ("told", "together", 32768, None),
    "moment_small": ("told", "one_at_a_time", 512, None),
    "moment_base": ("told", "one_at_a_time", 512, None),
    "moment_large": ("told", "one_at_a_time", 512, None),
    "mantis_v2": ("filled", "one_at_a_time", None, 512),
    "pat_small": ("told", "one_at_a_time", 10080, None),
    "pat_medium": ("told", "one_at_a_time", 10080, None),
    "pat_large": ("told", "one_at_a_time", 10080, None),
    "timesfm_2p5": ("filled", "one_at_a_time", 16384, None),
}


def test_an_embedder_takes_a_gap_fill_setting_exactly_when_its_model_takes_no_mask():
    """``TAKES_MASK`` and the ``gap_fill`` setting say one thing twice; they cannot drift apart."""
    for key in catalogue.EMBEDDERS.keys():
        takes_gap_fill = "gap_fill" in catalogue.EMBEDDERS.get(key).params
        assert takes_gap_fill is not base.embedder_class(key).TAKES_MASK, key


def test_every_embedder_class_declares_its_reading():
    """Width, longest series, resample and channels: declared on the class, never left to a default; the card's
    reading derived from them (``base.facts``)."""
    assert set(CHANNELS_TOGETHER) == set(READING) == set(RESCALES_INPUT) == set(DECLARED_INPUT) == set(
        catalogue.EMBEDDERS.keys())
    for key in catalogue.EMBEDDERS.keys():
        found = base.embedder_class(key)
        assert isinstance(found.WIDTH, int) and found.WIDTH > 0, key
        assert found.CHANNELS_TOGETHER is CHANNELS_TOGETHER[key], key
        assert found.RESCALES_INPUT is RESCALES_INPUT[key] is base.facts(key)["rescales"], key
        assert found.RESCALES_BY == RESCALES_BY[key] == base.facts(key)["rescales_by"], key
        assert found.GAP_EDGES == GAP_EDGES[key] == base.facts(key)["gap_edges"], key
        for length in (found.MAX_SERIES_LENGTH, found.RESAMPLES_TO):
            assert length is None or (isinstance(length, int) and length > 0), key
        assert (found.RESAMPLES_TO is None) == (found.RESAMPLE_METHOD is None), key
        facts = base.facts(key)
        assert set(facts) == {"width", "max_series_length", "resamples_to", "shifts_by", "gaps", "gap_edges",
                              "channels", "rescales", "rescales_by", "fitted_input", "reads", "epochs_per_day",
                              "whole_blocks"}, key
        declared = (found.FITTED_INPUT, None if found.READS is None else list(found.READS), found.EPOCHS_PER_DAY)
        assert declared == DECLARED_INPUT[key] == (facts["fitted_input"], facts["reads"], facts["epochs_per_day"]), key
        assert facts["gaps"] in base.GAPS and facts["channels"] in base.CHANNELS, key
        assert facts["width"] == found.WIDTH, key
        assert (facts["gaps"], facts["channels"], facts["max_series_length"], facts["resamples_to"]) == READING[key]


# --- MOMENT's library, which no extra can carry ---------------------------------------------------------------------

REPO = pathlib.Path(__file__).resolve().parents[3]
MOMENT_MISSING = "the Python package 'momentfm' is not installed"


def test_moment_is_refused_with_the_command_that_installs_its_library_by_hand():
    """Every PyPI release of momentfm pins transformers 4.33, which Chronos-2's excludes, and PyPI refuses a git URL,
    so ``riseup[foundation]`` cannot bring it: MOMENT's refusal names the extra and the install by hand; every other
    embedder's names the extra alone."""
    assert set(catalogue.BY_HAND) == {"moment_small", "moment_base", "moment_large"}
    for key in catalogue.BY_HAND:
        words = catalogue.unavailable_words(key, MOMENT_MISSING)
        assert words.startswith(f"{key} cannot run here: {MOMENT_MISSING}; install riseup[foundation], then "), words
        assert words.endswith(catalogue.MOMENT_INSTALL), words
    for key in set(catalogue.EMBEDDERS.keys()) - set(catalogue.BY_HAND):
        assert catalogue.install_words(key) == "install riseup[foundation]", key


def test_moment_s_own_loader_refuses_a_missing_library_in_the_same_words(monkeypatch, tmp_path):
    """Reached only by a caller that skips the registry's check; still the sentence naming the install by hand."""
    from riseup.models.foundation import moment

    monkeypatch.setitem(sys.modules, "momentfm", None)  # `import momentfm` now raises ImportError
    embedder = moment.MomentSmallEmbedder(n_channels=1, epochs_per_day=24, window_len=7, pooling="mean")
    with pytest.raises(base.EmbedderError) as refused:
        embedder._load(tmp_path, "cpu")
    assert str(refused.value) == catalogue.unavailable_words("moment_small", MOMENT_MISSING)


def test_moment_s_install_by_hand_is_the_development_environment_s_pin_and_no_extra_s():
    """One commit in two places, held equal: the command a user runs and the source the development lock reads."""
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    source = pyproject["tool"]["uv"]["sources"]["momentfm"]
    assert catalogue.MOMENT_INSTALL == f'pip install "momentfm @ git+{source["git"]}@{source["rev"]}"'
    assert pyproject["dependency-groups"]["foundation-git"] == ["momentfm"]
    for extra, requirements in pyproject["project"]["optional-dependencies"].items():
        assert not any(r.startswith("momentfm") for r in requirements), extra


def test_pats_card_follows_its_paper_on_the_wrist_devices_value_and_credits_the_unit_to_nhanes():
    """The paper says the wrist device's three directions were summed into one value a minute and names no unit; the
    MIMS unit is NHANES's documentation's, and the card says so."""
    for key in ("pat_small", "pat_medium", "pat_large"):
        card = catalogue.card_for(key)
        assert "movement units" not in card.trained_on and "movement units" not in card.worth_knowing, key
        assert "three directions summed into one value a minute" in card.trained_on, key
        assert "The makers' paper gives that value no unit" in card.trained_on, key
        assert "NHANES's documentation gives it in Monitor-Independent Movement Summary (MIMS) units" in (
            card.trained_on), key
