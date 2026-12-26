"""Which frozen foundation models exist here, under what terms, and which weights. Pure data.

An **embedder** is a pre-trained time-series network used frozen -- no weight
of it is updated -- to turn one window of a person's data into a vector of
numbers (its *embedding*). This module lists them the way
``models/registry.py`` lists the trained models: one :class:`registry.Entry`
per embedder in :data:`EMBEDDERS`, with a :class:`registry.ModelSpec` saying
``integration="loaded"`` (a released checkpoint behind our adapter) and the
licence **from the model card**, plus a :class:`Weights` record saying which
checkpoint, at which commit, the entry loads.

**Imports no torch and no model package.** A builder is a
``"module:attribute"`` string resolved on :meth:`registry.Registry.build`, so
listing the embedders -- the dashboard's *which models can I run here?* --
costs nothing and works where the models cannot run (the registry's own
no-torch rule; ``tests/models/test_import_purity.py`` holds it).

Each entry also carries a :class:`Card`: who made the model, its paper, its
size, what it was trained on and to do, in plain words for a reader who does
not code (:data:`CARDS`, :func:`card_for`). How the model reads a window is not
on the card: it is derived from the adapter class (``base.facts``).

What a cell of the capability matrix needs is already here:
``registry.check_fit(EMBEDDERS.get(key), permit_licences=PERMITTED_LICENCES)``
says ``"licence"``, ``"input_contract"`` or ``"weights"`` (the package is not
installed), or ``None``. Whether the *checkpoint* has been downloaded is a
separate, local question: :func:`riseup.models.foundation.weights.weights_available`.

Input kind and level
--------------------
Every embedder reads the **array** input -- ``(n, L days, epochs_per_day,
channels)`` values plus a same-shape observed mask, what
``models/data/arrays.assemble`` returns -- one unit at a time:
``ModelSpec(input_kind="array", level="unit")``. It names no objective
(``objectives=()``): nothing is trained.
"""

from __future__ import annotations

import dataclasses
import datetime

from riseup.models import registry

#: The licences permitted for code **and** weights; CC-BY-4.0 among them (it asks for
#: attribution only).
#: An embedder whose card says anything else is not registered; a test holds
#: every entry to this list.
PERMITTED_LICENCES: tuple[str, ...] = ("Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0")

#: What a model was trained to do, one word each: predict the next values
#: (``forecast``), give different series different numbers (``tell_apart``),
#: or reconstruct hidden parts of a series (``fill_in``). The words a reader
#: sees are the visualisation layer's.
TRAINED_TO: tuple[str, ...] = ("forecast", "tell_apart", "fill_in")

#: The layout every embedder is fed, for the spec.
LAYOUT: str = "(n, days, epochs_per_day, channels) float32 values + a same-shape bool observed mask"


@dataclasses.dataclass(frozen=True)
class Weights:
    """One released checkpoint, pinned to a commit.

    Attributes
    ----------
    repo_id : str
        The Hugging Face repository.
    revision : str
        The commit the entry loads. 🛑 A commit hash, never ``"main"``: a
        repository can be re-pointed, and an embedding cached under one set of
        weights must not be read as another's. It is in every embedding run's
        hashed spec.
    licence : str
        Of the weights, from the model card's metadata (checked 2026-10-08,
        again at the pinned commits 2026-11-09; Chronos-3's on 2026-12-14); for weights RISE UP converted
        and keeps on Hugging Face (PAT), from the authors' repository's licence.
    code_licence : str
        Of the package that runs them.
    size_bytes : int
        The one weights file downloaded (``model.safetensors``).
    files : tuple of str
        The patterns downloaded: configuration and safetensors only, never a
        second copy of the same weights as a pickle.
    """

    repo_id: str
    revision: str
    licence: str
    code_licence: str
    size_bytes: int
    files: tuple[str, ...] = ("*.json", "*.safetensors")

    def __post_init__(self) -> None:
        if len(self.revision) != 40 or any(c not in "0123456789abcdef" for c in self.revision):
            raise ValueError(f"{self.repo_id}: revision must be a 40-character commit hash")


@dataclasses.dataclass(frozen=True)
class Card:
    """What a reader is told about one foundation model: who made it, from what, to do what.

    🛑 Every value comes from the model's card on Hugging Face and its paper,
    never from a package README (the rule of ``registry.ModelSpec.licence``),
    with the source of each noted beside the entry; where the card on the Hub
    is RISE UP's own (PAT: the authors' weights, converted by RISE UP), from
    the paper and its makers' own repository instead. ``checked`` is the date
    they were read. Written for a clinical researcher who does not code. What
    the card does not hold is derived, never restated: how the model reads a
    window (``base.facts``), its download size and licence (:class:`Weights`).

    Attributes
    ----------
    name : str
        The model's name as its makers write it.
    maker : str
        Who made it.
    reference : str
        The paper: authors, year, title, where published.
    url : str
        The paper's ``https`` address.
    parameters : int
        The model's size, as its card or paper states it.
    trained_on : str
        What it learned from, in plain words.
    trained_to : str
        One of :data:`TRAINED_TO`.
    checked : str
        The ISO date (``YYYY-MM-DD``) the card and paper were read.
    worth_knowing : str or None
        What a reader should know before relying on it; ``None`` when nothing.
    """

    name: str
    maker: str
    reference: str
    url: str
    parameters: int
    trained_on: str
    trained_to: str
    checked: str
    worth_knowing: str | None = None

    def __post_init__(self) -> None:
        texts = {"name": self.name, "maker": self.maker, "reference": self.reference, "url": self.url,
                 "trained_on": self.trained_on, "checked": self.checked}
        if self.worth_knowing is not None:
            texts["worth_knowing"] = self.worth_knowing
        empty = sorted(field for field, text in texts.items() if not str(text).strip())
        if empty:
            raise ValueError(f"{self.name!r}: the card's {empty} must not be empty")
        if not self.url.startswith("https://"):
            raise ValueError(f"{self.name!r}: the card's url must be an https address, got {self.url!r}")
        if isinstance(self.parameters, bool) or not isinstance(self.parameters, int) or self.parameters < 1:
            raise ValueError(f"{self.name!r}: parameters must be a positive whole number, got {self.parameters!r}")
        if self.trained_to not in TRAINED_TO:
            raise ValueError(f"{self.name!r}: trained_to must be one of {TRAINED_TO}, got {self.trained_to!r}")
        try:
            read = datetime.date.fromisoformat(self.checked)
        except ValueError:
            read = None
        if read is None or read.isoformat() != self.checked:
            raise ValueError(f"{self.name!r}: checked must be an ISO date (YYYY-MM-DD), got {self.checked!r}")


EMBEDDERS = registry.Registry("embedder")

#: The weights each embedder loads, by key.
WEIGHTS: dict[str, Weights] = {}

#: Each embedder's card, by key.
CARDS: dict[str, Card] = {}

#: The libraries that compute each embedder's numbers, by key, as the **distributions** pip installs them
#: (``chronos-forecasting``, not the import name ``chronos``): what an embedding run records the versions of
#: (``foundation.cache.compute``, the manifest's ``packages``) beside the packages every run records
#: (``models.io.runs.RECORDED_PACKAGES``, torch among them), so a cached run reused under another release of one of
#: them says so (``runs.version_drift``). The embedder's own package, the libraries it builds on to compute or load,
#: and ``huggingface-hub``, which finds the checkpoint (``foundation.weights``). One declaration per embedder, given
#: at :func:`_register`.
LIBRARIES: dict[str, tuple[str, ...]] = {}

#: What every embedder's builder takes beside its own parameters: the window's
#: shape, as for a trained model (``registry.INPUT_SHAPE_KWARGS``).
INPUT_SHAPE_KWARGS: tuple[str, ...] = registry.INPUT_SHAPE_KWARGS

#: The extra that installs every embedder's library but MOMENT's (:data:`MOMENT_INSTALL`).
FOUNDATION_EXTRA: str = "riseup[foundation]"

#: The one command installing MOMENT's library, ``momentfm``, which no extra of ``riseup`` can carry: every PyPI
#: release of it pins ``transformers==4.33.3``, which Chronos-2's ``transformers>=4.41`` excludes, and PyPI refuses
#: a dependency given as a git URL. So it is installed by hand, from GitHub at the commit the development
#: environment pins (``pyproject.toml``'s ``[tool.uv.sources]``, the ``foundation-git`` group): change both together.
MOMENT_INSTALL: str = ('pip install "momentfm @ git+https://github.com/moment-timeseries-foundation-model/moment.git'
                       '@38f7310ad594100747ca2a8357e9c7ca7d323e0e"')

#: The command installing an embedder's library by hand, by key, where :data:`FOUNDATION_EXTRA` cannot bring it
#: (MOMENT's three sizes). Said by every refusal of such an embedder (:func:`install_words`).
BY_HAND: dict[str, str] = {}


def _register(key: str, *, builder: str, summary: str, requires: tuple[str, ...], libraries: tuple[str, ...],
              params: tuple[str, ...], weights: Weights, notes: str, card: Card,
              by_hand: str | None = None) -> None:
    if weights.licence not in PERMITTED_LICENCES or weights.code_licence not in PERMITTED_LICENCES:
        raise ValueError(f"{key}: licence {weights.licence}/{weights.code_licence} is not permitted")
    if not isinstance(card, Card):
        raise TypeError(f"{key}: card must be a catalogue.Card, got {type(card).__name__}")
    EMBEDDERS.register(
        registry.Entry(
            key=key,
            builder=builder,
            summary=summary,
            spec=registry.ModelSpec(
                objectives=(),
                integration="loaded",
                input_kind="array",
                level="unit",
                licence=weights.licence,
                licence_notes=notes,
                layout=LAYOUT,
            ),
            requires=requires,
            params=params,
        )
    )
    WEIGHTS[key] = weights
    CARDS[key] = card
    LIBRARIES[key] = tuple(libraries)
    if by_hand is not None:
        BY_HAND[key] = by_hand


#: The date the cards below were read from the model cards (at the pinned
#: commits) and the papers.
_CHECKED = "2026-11-09"

# Chronos-2's card. Sources, read 2026-11-09:
# - name, maker: the model card amazon/chronos-2 at the pinned commit; the paper's affiliations (Amazon Web
#   Services, Amazon).
# - parameters: the model card ("a 120M-parameter, encoder-only time series foundation model") and the paper
#   (§5, "the base Chronos-2 model with 120M parameters").
# - trained_on: the paper §4 and Table 6, the full list of real datasets (energy, transport, nature and weather,
#   web, cloud operations; and M4 Daily, Hourly, Monthly and Weekly, 53,000 series, domain "Various"), with
#   synthetic univariate and multivariate series besides (the paper's §4.1-4.2); the model card's "Training data"
#   says the same. M4's six domains are demographic, micro, macro, industry, finance and other (the Monash Time
#   Series Forecasting Archive, arXiv:2105.06643 §3, describing the M4 competition): business, economic, financial
#   and demographic series. No health or wearable dataset is in Table 6.
# - trained_to: the paper §3.3, trained with a quantile-regression (forecasting) objective.
# - worth_knowing: the objective (the paper's §3.3); the MantisV2 report (arXiv:2602.17868), §3 and Figure 8: a
#   random forest on each layer's embeddings, accuracy averaged over the 128 UCR classification datasets, is about
#   0.80 at Chronos-2's layer 4 and lowest, about 0.735, at its final layer 12 ("their final layers appear to be
#   more specialized for forecasting"); Chronos2Pipeline.embed returns that final layer (after the encoder's last
#   block and final layer norm, chronos-forecasting 2.3.2 and 3.0.0), which the adapter reads; and Table 6 (no health or
#   wearable dataset).
_register(
    "chronos2",
    builder="riseup.models.foundation.chronos2:Chronos2Embedder",
    summary="Amazon Chronos-2 (120 M): multivariate, NaN-masked; 768 numbers per channel.",
    requires=("torch", "chronos"),
    libraries=("chronos-forecasting", "transformers", "huggingface-hub"),
    params=("pooling",),
    weights=Weights(
        repo_id="amazon/chronos-2",
        revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
        licence="Apache-2.0",
        code_licence="Apache-2.0",
        size_bytes=477_930_472,
    ),
    notes="Weights Apache-2.0 (model card amazon/chronos-2); code Apache-2.0 (chronos-forecasting).",
    card=Card(
        name="Chronos-2",
        maker="Amazon",
        reference=("Ansari et al. (2025). Chronos-2: From Univariate to Universal Forecasting. "
                   "arXiv:2510.15821."),
        url="https://arxiv.org/abs/2510.15821",
        parameters=120_000_000,
        trained_on=("Public time series of energy use and production, transport, weather and climate, web "
                    "traffic and computer clusters, the M4 forecasting competition's business, economic, "
                    "financial and demographic series, and many computer-generated series."),
        trained_to="forecast",
        checked=_CHECKED,
        worth_knowing=("Built to forecast the next values, not to tell series apart. In an outside comparison on "
                       "128 classification datasets (the MantisV2 report), its final layer, which RISE UP reads, "
                       "separated series less well than its earlier layers. None of the real series it learned "
                       "from is a health or wearable recording."),
    ),
)

# Chronos-3's cards. There is no paper yet (the model card links a blog post only), so every value is from the model
# cards amazon/chronos-3-{small,tiny} at the pinned commits and the TRAINING_DATA.md beside them. Sources, read
# 2026-12-14:
# - name, maker: the model card's size table ("chronos-3-small", "chronos-3-tiny"); the repositories are Amazon's.
# - reference, url: the model card at the pinned commit, which says what the paper would (no paper exists yet).
# - parameters: the model card's size table, "156M" (small) and "25M" (tiny).
# - trained_on: the model card, "trained on a mix of real-world and synthetic data", and TRAINING_DATA.md's source
#   table (about 75 rows): electricity grids and smart meters, wind farms and solar, transport and traffic, weather,
#   climate and hydrology, computing clusters and cloud services, retail, web and Wikipedia traffic, economic,
#   financial and official statistics, battery cycling and astronomy. Its health rows (NHS England, Public Health
#   Scotland, the US CDC, openFDA) are public statistics about whole populations; no row is a wearable or other
#   recording of a person's body. The amount is not stated.
# - trained_to: the model card, "a family of pretrained time series forecasting models", forecasting quantiles.
# - worth_knowing: the model card (no paper; the blog post its only other source) and its benchmarks (forecasting
#   only); the training table above.
_CHRONOS3_CHECKED = "2026-12-14"
_CHRONOS3_CARD = dict(
    maker="Amazon",
    trained_on=("Public time series of electricity grids and household meters, wind and solar farms, transport and "
                "traffic, weather, climate and rivers, computer clusters and cloud services, retail sales, web and "
                "Wikipedia traffic, economic, financial and official statistics, battery ageing and astronomy, and "
                "many computer-generated series. Its health series are public statistics about whole populations "
                "(NHS England, Public Health Scotland, the US CDC and FDA)."),
    trained_to="forecast",
    checked=_CHRONOS3_CHECKED,
    worth_knowing=("No paper describes it yet: what is said here is from its makers' model card. Built to forecast "
                   "the next values, not to tell series apart, and no published result yet reads its numbers with "
                   "the model unchanged. None of the real series it learned from is a wearable or other recording "
                   "of a person's body."),
)

for _size, _revision, _bytes, _width, _parameters in (
    ("small", "807c03969daac1d7048aa2af2b7dadcee11d4747", 311_325_628, 768, 156_000_000),
    ("tiny", "2e83f1493447bff4ff28c9e810298afca3d52273", 49_500_804, 384, 25_000_000),
):
    _register(
        f"chronos3_{_size}",
        builder=f"riseup.models.foundation.chronos3:Chronos3{_size.capitalize()}Embedder",
        summary=(f"Amazon Chronos-3-{_size} ({_parameters / 1e6:.0f} M): multivariate, NaN-masked, up to 32,768 "
                 f"values; {_width} numbers per channel."),
        requires=("torch", "chronos"),
        libraries=("chronos-forecasting", "transformers", "huggingface-hub"),
        params=("pooling",),
        weights=Weights(
            repo_id=f"amazon/chronos-3-{_size}",
            revision=_revision,
            licence="Apache-2.0",
            code_licence="Apache-2.0",
            size_bytes=_bytes,
        ),
        notes=(f"Weights Apache-2.0 (model card amazon/chronos-3-{_size}); code Apache-2.0 "
               "(chronos-forecasting 3, without its text extras)."),
        card=Card(
            name=f"Chronos-3-{_size}",
            reference=(f"No paper yet. Amazon (2026). The Chronos-3 model card, amazon/chronos-3-{_size} on Hugging "
                       f"Face, at commit {_revision[:12]}."),
            url=f"https://huggingface.co/amazon/chronos-3-{_size}/blob/{_revision}/README.md",
            parameters=_parameters,
            **_CHRONOS3_CARD,
        ),
    )

# MOMENT-1's cards. Sources, read 2026-11-09:
# - name, maker: the model cards AutonLab/MOMENT-1-{small,base,large} at the pinned commits ("Developed by: Auton
#   Lab, Carnegie Mellon University").
# - parameters: the paper §3.3, "Pre-training Setup": "approximately 125 (40, 385) million parameters" for Base
#   (Small, Large).
# - trained_on: the paper §3.1 and Appendix E, Table 10: the Time Series Pile, 13M unique time series from 13
#   domains (healthcare: ECG, EEG, hospital; human body; gait; power; weather; traffic; economics; audio; nature;
#   facilities; web services; sensors; synthetic).
# - trained_to: the paper §3.3, masked time-series modelling: 30% of the patches hidden and reconstructed.
# - worth_knowing: the paper §3.2: a patch is embedded "if all time steps are observed", and replaced by the mask
#   embedding otherwise (the adapter's rule, moment.MomentEmbedder._embeddable_series).
_MOMENT_CARD = dict(
    maker="Auton Lab, Carnegie Mellon University",
    reference=("Goswami et al. (2024). MOMENT: A Family of Open Time-series Foundation Models. International "
               "Conference on Machine Learning (ICML)."),
    url="https://arxiv.org/abs/2402.03885",
    trained_on=("About 13 million public time series from 13 fields, among them health recordings (ECG, EEG), "
                "body movement and gait, electricity, weather, traffic, economics and speech."),
    trained_to="fill_in",
    checked=_CHECKED,
    worth_knowing=("It reads each measure in blocks of 8 values and leaves out any block with a missing value, "
                   "so a window with gaps spread all through it may get no numbers and go unscored."),
)

for _size, _revision, _bytes, _width, _parameters in (
    ("small", "411e288267f82cce86296dbe4d6c8bc533cc162f", 151_615_328, 512, 40_000_000),
    ("base", "5e44b0ea26376a176360f87831124e018f876d96", 453_940_120, 768, 125_000_000),
    ("large", "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc", 1_385_501_256, 1024, 385_000_000),
):
    _register(
        f"moment_{_size}",
        builder=f"riseup.models.foundation.moment:Moment{_size.capitalize()}Embedder",
        summary=f"CMU MOMENT-1-{_size}: channel by channel, padded to 512; {_width} numbers per channel.",
        requires=("torch", "momentfm"),
        libraries=("momentfm", "transformers", "huggingface-hub"),
        params=("pooling",),
        weights=Weights(
            repo_id=f"AutonLab/MOMENT-1-{_size}",
            revision=_revision,
            licence="MIT",
            code_licence="MIT",
            size_bytes=_bytes,
        ),
        notes=(
            f"Weights MIT (model card AutonLab/MOMENT-1-{_size}); code MIT (momentfm, installed "
            "from GitHub at a pinned commit: its PyPI release does not install on Python 3.14)."
        ),
        card=Card(name=f"MOMENT-1-{_size}", parameters=_parameters, **_MOMENT_CARD),
        by_hand=MOMENT_INSTALL,
    )

# MantisV2's card. Its model card (paris-noah/MantisV2 at the pinned commit) states the licence only and points
# to the authors' repository, so every other value is from the MantisV2 report (arXiv:2602.17868); the ICML
# paper combining V1 and V2 (arXiv:2502.15637v2, Feofanov et al. 2026) agrees. Sources, read 2026-11-09:
# - maker: the report's affiliation, Huawei Noah's Ark Lab.
# - parameters: the report's Table 4, "MantisV2 ... 4.2M" (before pruning; RISE UP prunes nothing).
# - trained_on: the report §3.1 and §3.3, "Final pre-training": 2 million synthetic series generated by CauKer,
#   "based on Gaussian process kernel composition and structural causal models".
# - trained_to: the report §2.3, a contrastive objective: two views of one series close, different series apart.
# - worth_knowing: the report's abstract and §3.3: with the encoder frozen, its intermediate layers give the best
#   features; the adapter reads the last layer, the model's own output (mantis.py).

_register(
    "mantis_v2",
    builder="riseup.models.foundation.mantis:MantisV2Embedder",
    summary="Mantis V2 (4.2 M): a classification encoder, univariate, no mask; 256 numbers per channel.",
    requires=("torch", "mantis"),
    libraries=("mantis-tsfm", "safetensors", "huggingface-hub"),
    params=("pooling", "gap_fill"),
    weights=Weights(
        repo_id="paris-noah/MantisV2",
        revision="8f6ca35cb54ab14b120618943c6fca5ddf5a76a6",
        licence="Apache-2.0",
        code_licence="Apache-2.0",
        size_bytes=16_771_648,
    ),
    notes="Weights Apache-2.0 (model card paris-noah/MantisV2); code Apache-2.0 (mantis-tsfm).",
    card=Card(
        name="MantisV2",
        maker="Huawei Noah's Ark Lab",
        reference=("Feofanov et al. (2026). MantisV2: Closing the Zero-Shot Gap in Time Series Classification "
                   "with Synthetic Data and Test-Time Strategies. arXiv:2602.17868."),
        url="https://arxiv.org/abs/2602.17868",
        parameters=4_200_000,
        trained_on=("Two million computer-generated series (CauKer: random patterns combined through random "
                    "cause-and-effect links); no real recordings."),
        trained_to="tell_apart",
        checked=_CHECKED,
        worth_knowing=("It learned from computer-generated series only. Its makers get their best results, with "
                       "the model unchanged, from a layer inside the network; RISE UP reads the model's final "
                       "output."),
    ),
)

# TimesFM 2.5's card. The checkpoint is the transformers port (google/timesfm-2.5-200m-transformers at the pinned
# commit), whose model card names the original (google/timesfm-2.5-200m-pytorch, read at its revision of 2025-10-02) and
# the paper; the original's card lists the training data. TimesFM 2.5 has no paper of its own: both cards cite the
# paper of the first TimesFM (Das et al., ICML 2024, arXiv:2310.10688). Sources, read 2026-12-14:
# - name: the pinned card ("the official TimesFM 2.5 PyTorch release"); maker: the original's card ("Authors: Google
#   Research").
# - reference, url: both cards' citation and links; the pinned card for the url, being the checkpoint loaded.
# - parameters: the checkpoint's name in both cards, "timesfm-2.5-200m" (its decoder alone, which the adapter
#   loads, counts 198,521,280).
# - trained_on: the original's card only, "Data": GiftEvalPretrain, Wikimedia Pageviews (cutoff Nov 2023), Google
#   Trends top queries (cutoff end of 2022), "Synthetic and augmented data"; the amount is not stated. The pinned
#   card lists no data, so the text names the card it comes from.
# - trained_to: the pinned card ("pretrained decoder-only model for time-series forecasting").
# - worth_knowing: the paper of the first TimesFM, not of 2.5; the decoder's causal attention (the transformers
#   model's create_causal_mask); its mask built for front padding (timesfm.py, gaps filled by the makers' rule); each
#   series shifted to start at 0, so a measure constant from a window's start is read as constant rather than as
#   rounding noise, and a varying one moves by the unshifted path's rounding, which grows with level over spread
#   (timesfm.py's module docstring, measured there and in test_timesfm.py).

_TIMESFM_REVISION = "5a9806b9b291fad9233b5249d88263f1846304d3"
_TIMESFM_CHECKED = "2026-12-14"

_register(
    "timesfm_2p5",
    builder="riseup.models.foundation.timesfm:TimesFm25Embedder",
    summary=("Google TimesFM 2.5 (200 M): a forecasting decoder, univariate, gaps filled, up to 16,384 values; "
             "1280 numbers per channel."),
    requires=("torch", "transformers"),
    libraries=("transformers", "huggingface-hub"),
    params=("pooling", "gap_fill"),
    weights=Weights(
        repo_id="google/timesfm-2.5-200m-transformers",
        revision=_TIMESFM_REVISION,
        licence="Apache-2.0",
        code_licence="Apache-2.0",
        size_bytes=925_187_448,
    ),
    notes=("Weights Apache-2.0 (model card google/timesfm-2.5-200m-transformers); code Apache-2.0 (transformers; "
           "the makers' timesfm package, whose rule for gaps the adapter follows, is not installed)."),
    card=Card(
        name="TimesFM 2.5",
        maker="Google Research",
        reference=("No paper of its own. Das et al. (2024). A decoder-only foundation model for time-series "
                   "forecasting. ICML 2024, arXiv:2310.10688: the first TimesFM, which the makers cite."),
        url=f"https://huggingface.co/google/timesfm-2.5-200m-transformers/blob/{_TIMESFM_REVISION}/README.md",
        parameters=200_000_000,
        trained_on=("As listed on the card of the original weights, google/timesfm-2.5-200m-pytorch, which this "
                    "checkpoint converts: public series gathered for a forecasting benchmark (GIFT-Eval's "
                    "pre-training collection), "
                    "page views of Wikipedia and its sister sites to November 2023, Google Trends' top searches to the "
                    "end of 2022, and "
                    "computer-generated and altered series; no wearable or body recording is named."),
        trained_to="forecast",
        checked=_TIMESFM_CHECKED,
        worth_knowing=("Built to forecast the next values, not to tell series apart, and no paper describes this "
                       "version. Each part of a series is read with only the parts before it, so the last part is "
                       "the one that has read the whole window. It cannot be told which values are missing inside "
                       "a window: RISE UP fills them first, by its makers' rule. RISE UP also subtracts each "
                       "measure's first recorded value in the window from all its values, so a measure that holds "
                       "one value from the start (a heart rate recorded once, a constant 63.28) is read as constant, "
                       "as a constant zero is: the model scales each part by the spread of the values so far, which "
                       "for most other constants is only rounding error. For a measure that varies, the vector moves "
                       "by rounding only and becomes slightly more exact, most where a measure's level is large "
                       "against its spread."),
    ),
)

# PAT's cards. The model cards at RISEUP-Lab/pat-{small,medium,large}-29k are RISE UP's own (the authors' weights
# converted to safetensors, values unchanged), so every value is from the paper (Ruan et al., IEEE J Biomed Health
# Inform, doi:10.1109/JBHI.2026.3694809; arXiv:2411.15240v5, the accepted version) and the authors' repository
# (github.com/njacobsonlab/Pretrained-Actigraphy-Transformer: its README and notebooks). Sources, read 2026-11-10:
# - name: the paper's Supplementary Table 1 and Tables VI and VII ("PAT-S", "PAT-M", "PAT-L"); the README's weights.
# - maker: the paper's affiliations (all five authors were at Dartmouth College when the work was done); the
#   repository is the Jacobson lab's (njacobsonlab).
# - parameters: the encoder alone, the network RISE UP reads, counted on the authors' weights (274,720, 993,440 and
#   1,984,192; tests/models/foundation/test_pat.py). The paper's Tables VI and VII give 287K, 1.00M and 1.99M, its
#   fine-tuning head included (Supplementary Table 1): Dense(128) on 96 numbers, 12,416 parameters, and the Dense(1)
#   output on 128, 129, so 12,545 more; 287,265, 1,005,985 and 1,996,737 in all.
# - trained_on: the README's weights list, "Pretrained on 2003-2004, 2005-2006, 2011-2012, 2013-2014 NHANES Actigraphy
#   (N=29,307)", the set registered here (29k); the paper §III.A (the four cycles' participants, 7,176 + 7,455 +
#   6,907 + 7,769, each record at least 10,080 consecutive minutes) and §III.B.1 (2003-06 a hip-mounted ActiGraph
#   AM-7164, "summed activity counts per minute"; 2011-14 a wrist-worn ActiGraph GT3X+, "triaxial measurements were
#   summed into a single count per minute", no unit named: the card says so). NHANES's documentation of the 2011-14
#   minute file (Physical Activity Monitor - Minute, PAXMIN_G for 2011-12): the per-minute value is PAXMTSM, "MIMS
#   triaxial value for the minute", the sum of the three axes' Monitor-Independent Movement Summary units, not
#   activity counts (pat.py's docstring says the same); the card credits the unit to it.
# - trained_to: the paper §III.D, a masked autoencoder reconstructing the hidden minutes (mean squared error), with
#   90 % of a week's patches hidden (Supplementary Table 1).
# - worth_knowing: §III.B.1 (the devices' own per-minute summaries only, never another measure), with NHANES's
#   documentation above (MIMS on the wrist-worn device), and §III.F.2 (every downstream task on NHANES 2013-14
#   actigraphy); §III.B.1 again (each cycle standardised on its own with StandardScaler, "relative to all others who
#   used the same device", which "does not fully eliminate domain differences"), fitted on a people x minutes matrix
#   in the authors' notebooks (Fine-tuning/PAT_finetuning.ipynb cells 20 and 33); the README's two weight sets (29k:
#   2003-2004, 2005-2006, 2011-2012 and 2013-2014, N=29,307; 21k: 2003-2004, 2005-2006 and 2011-2012, N=21,538,
#   "Good if you want to conduct a study with 2013-2014 NHANES actigraphy data") with the paper §III.A and §III.F.1
#   (the model it reports learned from 2003-12, 21,538 people, and was tested on 2013-14). Only the 29k set is
#   registered here.
_PAT_CHECKED = "2026-11-10"
_PAT_CARD = dict(
    maker="Dartmouth College (the Jacobson lab)",
    reference=("Ruan et al. (2026). A Foundation Model for Wearable Movement Data in Mental Health Research. IEEE "
               "Journal of Biomedical and Health Informatics, doi:10.1109/JBHI.2026.3694809."),
    url="https://arxiv.org/abs/2411.15240",
    trained_on=("A week of movement, one value per minute, from each of 29,307 people in the US National Health and "
                "Nutrition Examination Survey (NHANES, 2003 to 2006 and 2011 to 2014): activity counts from a hip-worn "
                "ActiGraph AM-7164 in the earlier years, and in the later ones a wrist-worn ActiGraph GT3X+'s three "
                "directions summed into one value a minute. The makers' paper gives that value no unit; NHANES's "
                "documentation gives it in Monitor-Independent Movement Summary (MIMS) units."),
    trained_to="fill_in",
    checked=_PAT_CHECKED,
    worth_knowing=("It learned from the ActiGraph devices' own per-minute movement summaries only (activity counts on "
                   "the hip-worn device, the three directions summed on the wrist-worn one), never from ENMO or "
                   "another device's measure, and its makers tested it on those alone. They compared each minute with "
                   "the same minute in other people wearing the same device, to lessen the differences between "
                   "devices, and note that some remain. This version also learned from the 2013 to 2014 recordings "
                   "its makers tested on: their published results are for another version, trained without those "
                   "recordings (the makers' 21k set, which they recommend for a study of the 2013 to 2014 recordings; "
                   "not offered here), and a study of NHANES recordings from 2003 to 2014 includes people this one "
                   "has already seen."),
)

for _size, _letter, _revision, _bytes, _parameters in (
    ("small", "S", "73d7259d79d975f9df1229f8b87f9375e8e8ede0", 1_100_616, 274_720),
    ("medium", "M", "e81881b167a8ed9d7f195843d6c38e025ad4786f", 3_976_984, 993_440),
    ("large", "L", "3721a8892b99a4c0b7064631055c6d20dbf5c19e", 7_942_936, 1_984_192),
):
    _register(
        f"pat_{_size}",
        builder=f"riseup.models.foundation.pat:Pat{_size.capitalize()}Embedder",
        summary=(f"Dartmouth PAT-{_letter} ({_parameters / 1e6:.2f} M): movement only, one value a minute, at most a "
                 "week, each minute z-scored on people; 96 numbers per channel."),
        requires=("torch", "safetensors"),
        libraries=("safetensors", "huggingface-hub"),
        params=("pooling",),
        weights=Weights(
            repo_id=f"RISEUP-Lab/pat-{_size}-29k",
            revision=_revision,
            licence="CC-BY-4.0",
            code_licence="CC-BY-4.0",
            size_bytes=_bytes,
        ),
        notes=(
            "Weights CC-BY-4.0 (the authors' repository, njacobsonlab/Pretrained-Actigraphy-Transformer; their "
            f"PAT-{_letter}_29k Keras weights converted to safetensors, values unchanged, at "
            f"RISEUP-Lab/pat-{_size}-29k); code CC-BY-4.0 (pat.py and pat_network.py adapt the authors' Keras code, "
            "attributed at their top)."
        ),
        card=Card(name=f"PAT-{_letter}", parameters=_parameters, **_PAT_CARD),
    )


def weights_for(key: str) -> Weights:
    """The pinned checkpoint of one embedder, refusing an unknown key by name."""
    EMBEDDERS.get(key)
    return WEIGHTS[key]


def libraries_for(key: str) -> tuple[str, ...]:
    """The distributions computing one embedder's numbers (:data:`LIBRARIES`), refusing an unknown key by name;
    none for an embedder registered without :func:`_register`."""
    EMBEDDERS.get(key)
    return LIBRARIES.get(key, ())


def card_for(key: str) -> Card:
    """The card of one embedder, refusing an unknown key by name."""
    EMBEDDERS.get(key)
    return CARDS[key]


def install_words(key: str) -> str:
    """What to install so the embedder ``key`` can run here, as the clause a refusal ends with. **Pure.**

    ``install riseup[foundation]`` (:data:`FOUNDATION_EXTRA`); for an embedder whose library no extra can carry
    (:data:`BY_HAND`: MOMENT's), the extra and then the command that installs its library by hand.
    """
    EMBEDDERS.get(key)
    words = f"install {FOUNDATION_EXTRA}"
    if key in BY_HAND:
        words += f", then {CARDS[key].name}'s library by hand, which no extra of riseup can carry: {BY_HAND[key]}"
    return words


def unavailable_words(key: str, reason: str) -> str:
    """The one refusal of the embedder ``key`` whose library cannot be imported here. **Pure.**

    ``reason`` is ``EMBEDDERS.availability``'s (which package is missing); the sentence ends with what to install
    (:func:`install_words`), so MOMENT's names its install by hand.
    """
    return f"{key} cannot run here: {reason}; {install_words(key)}"


__all__ = [
    "BY_HAND",
    "CARDS",
    "Card",
    "EMBEDDERS",
    "FOUNDATION_EXTRA",
    "INPUT_SHAPE_KWARGS",
    "LAYOUT",
    "LIBRARIES",
    "MOMENT_INSTALL",
    "PERMITTED_LICENCES",
    "TRAINED_TO",
    "WEIGHTS",
    "Weights",
    "card_for",
    "install_words",
    "libraries_for",
    "unavailable_words",
    "weights_for",
]
