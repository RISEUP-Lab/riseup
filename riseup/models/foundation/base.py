"""The one interface every frozen embedder sits behind: an array window in, a vector out.

What goes in
------------
The array input of the array models: ``values``
of shape ``(n, L, epochs_per_day, C)`` -- *n* windows of *L* days, each day
``epochs_per_day`` slots (24 on an hourly grid), *C* channels such as
``steps`` and ``hr_avg`` -- and a same-shape boolean ``mask`` that is ``True``
where a slot holds an observed value. (This *mask* is the input-missingness
mask; a missing slot's value is zero-filled, and the mask is what says it is
missing.)

How a window is fed
-------------------
🛑 **Days are flattened into one series per channel**, in time order:
``(L, epochs_per_day)`` becomes ``L * epochs_per_day`` consecutive slots, so a
7-day hourly window is a 168-point series per channel. These models read
series, not calendars; the day boundary is not marked. Each subclass then says
how it hands a missing slot to its model (a ``NaN`` the model masks, a mask
the model takes, or a filled value) -- that is the model's own capability, and
its module states the choice.

What comes out
--------------
``(n, d)`` float32, one row per window. 🛑 **A window that cannot be embedded
gets a row of ``NaN``**, never a vector computed from nothing: a window with a
channel that has no observed slot at all (:meth:`Embedder.embeddable`), or one
a model's own rule cannot read (MOMENT: no fully observed patch). The
embeddings cache (``foundation/cache.py``) drops those rows and counts them.
One rule for every embedder, so a probe comparing two embedders compares them
on windows chosen the same way.

**Pooling** -- how a model's many internal vectors (one per patch, per
channel, plus summary tokens) become one vector per window -- is a parameter
of every embedder with **no default**: it changes what a stored embedding
means. Channels are always **concatenated**, channel by
channel in the order given, so ``d = C * width``: averaging them would mix
steps and heart rate into one number per dimension.

Determinism: the network is put in evaluation mode (no dropout) and run under
``torch.inference_mode``; the same input gives the same output on one device.
CPU and MPS agree to float rounding, not bit for bit -- the device is recorded
by the cache, never hashed. A model whose own code cannot run on Apple's MPS
says why (:attr:`Embedder.MPS_PROBLEM`): ``device="auto"`` then runs it on the
CPU, and ``device="mps"`` is refused with that reason.
"""

from __future__ import annotations

import abc
import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import catalogue
from riseup.models.foundation import weights as weights_io


class EmbedderError(ValueError):
    """An input the embedder refuses: a wrong shape, a window too long, a bad setting."""


def mps_problem(key: str, problem: str) -> str:
    """The one wording of the refusal of ``device="mps"`` for a model whose code cannot run there (``MPS_PROBLEM``).

    Said by :meth:`Embedder.load`, and by ``riseup.run.embed`` before it reads anything.
    """
    return f"{key} cannot run on Apple's MPS: {problem}. Use the CPU (device cpu, or auto)"


def series_length_problem(
    key: str, max_series_length: int | None, *, window_len: int, epochs_per_day: int
) -> str | None:
    """Why an embedder cannot read a window of this shape, or ``None`` when it can.

    The one wording of the refusal, used by :class:`Embedder` at construction
    and by ``models.experiment.plan_experiment`` before any fit:
    a window is ``window_len x epochs_per_day`` slots per channel, and an
    embedder with a :attr:`Embedder.MAX_SERIES_LENGTH` reads at most that many.
    """
    length = int(window_len) * int(epochs_per_day)
    if max_series_length is None or length <= max_series_length:
        return None
    return (f"{key} reads at most {max_series_length} slots per channel; a window of "
            f"{window_len} days x {epochs_per_day} slots is {length}. Use a shorter "
            "window or a coarser grid -- never truncate a window silently.")


def embedder_class(key: str) -> type[Embedder]:
    """The adapter class of one embedder, imported without torch and without its model's package.

    Resolves the catalogue entry's builder (``"module:attribute"``). The
    adapter modules import numpy only at module level, so the class -- its
    :attr:`Embedder.WIDTH`, :attr:`Embedder.MAX_SERIES_LENGTH`, how it reads a
    window -- is there where the model cannot run: planning an embedding run,
    checking an experiment, describing a model on a card. Constructing it is
    cheap and loads no weights. Running it needs ``catalogue.EMBEDDERS.build``,
    which first checks that torch and the model's package are installed; this
    function deliberately does not.

    Raises
    ------
    KeyError
        ``key`` is not in ``catalogue.EMBEDDERS``.
    TypeError
        The builder is not an :class:`Embedder` subclass, or it does not
        declare one of :data:`DECLARED_READING` as a bool, or one of
        :data:`DECLARED_INPUT` with a value its check passes, or it declares
        a :attr:`Embedder.SHIFTS_BY` that is not a name of :data:`SHIFTS`, or a
        :attr:`Embedder.GAP_EDGES` or :attr:`Embedder.RESCALES_BY` that does not
        match how its model meets gaps and scale (:func:`_gap_edges_problem`,
        :func:`_rescales_by_problem`).
    """
    import importlib

    builder = catalogue.EMBEDDERS.get(key).builder
    module_name, _, attribute = builder.partition(":")
    found = getattr(importlib.import_module(module_name), attribute)
    if not (isinstance(found, type) and issubclass(found, Embedder)):
        raise TypeError(f"{key}: the builder {builder!r} is not an Embedder class")
    for name, meaning in DECLARED_READING.items():
        if not isinstance(getattr(found, name, None), bool):
            raise TypeError(f"{key}: {found.__name__} must declare {name} ({meaning})")
    for name, (valid, meaning) in DECLARED_INPUT.items():
        if name not in _declared_names(found) or not valid(getattr(found, name)):
            raise TypeError(f"{key}: {found.__name__} must declare {name} ({meaning})")
    shift = found.SHIFTS_BY
    if shift is not None and not (isinstance(shift, str) and shift in SHIFTS):
        raise TypeError(f"{key}: {found.__name__} declares SHIFTS_BY {shift!r}; it must be None or one of "
                        f"{sorted(SHIFTS)}")
    problem = _gap_edges_problem(found) or _rescales_by_problem(found)
    if problem is not None:
        raise TypeError(f"{key}: {found.__name__} {problem}")
    return found


def _gap_edges_problem(cls: type[Embedder]) -> str | None:
    """Why a class's :attr:`Embedder.GAP_EDGES` does not fit its :attr:`Embedder.TAKES_MASK`, or ``None``.

    A model that takes no mask has its gaps filled by its adapter, which names its rule at a window's edges, one of
    :data:`GAP_EDGE_RULES`; a model that is told where values are missing names none.
    """
    edges = cls.GAP_EDGES
    if cls.TAKES_MASK:
        return None if edges is None else f"must declare GAP_EDGES None, since it takes a mask (got {edges!r})"
    if isinstance(edges, str) and edges in GAP_EDGE_RULES:
        return None
    return f"must declare GAP_EDGES, one of {list(GAP_EDGE_RULES)}, since it takes no mask (got {edges!r})"


def _rescales_by_problem(cls: type[Embedder]) -> str | None:
    """Why a class's :attr:`Embedder.RESCALES_BY` does not fit its :attr:`Embedder.RESCALES_INPUT`, or ``None``.

    A model that rescales what it reads itself names how, one of :data:`RESCALINGS`; any other names none.
    """
    by = cls.RESCALES_BY
    if not cls.RESCALES_INPUT:
        return None if by is None else (f"must declare RESCALES_BY None, since it does not rescale its input "
                                        f"(got {by!r})")
    if isinstance(by, str) and by in RESCALINGS:
        return None
    return f"must declare RESCALES_BY, one of {list(RESCALINGS)}, since it rescales its input (got {by!r})"


def _declared_names(cls: type) -> set[str]:
    """The attributes a class or one of its bases assigns: a bare annotation declares nothing."""
    return {name for klass in cls.__mro__ for name in vars(klass)}


def max_series_length(key: str) -> int | None:
    """An embedder's :attr:`Embedder.MAX_SERIES_LENGTH`, from its class, importing no torch."""
    return embedder_class(key).MAX_SERIES_LENGTH


#: The values :func:`facts` gives for how a model meets a gap and its channels.
GAPS: tuple[str, ...] = ("told", "filled")
CHANNELS: tuple[str, ...] = ("together", "one_at_a_time")

#: What the adapter of a model that takes no mask does at a window's edges when it fills the gaps
#: (:attr:`Embedder.GAP_EDGES`); a gap between two observed slots is filled by its ``gap_fill`` rule either way.
#: ``"held"``: the first observed value is held flat back to the window's start and the last flat to its end
#: (``mantis.fill_linear``); ``"start_left_out"``: the slots before the first observed value are left out, handed to
#: the model as padding it reads as absent, and the last observed value is held flat to the end
#: (``timesfm.fill_as_the_makers_do``, its makers' rule). Words only: no run spec reads it.
GAP_EDGE_RULES: tuple[str, ...] = ("held", "start_left_out")

#: How a model that rescales its input itself (:attr:`Embedder.RESCALES_INPUT`) does it (:attr:`Embedder.RESCALES_BY`):
#: ``"series"``, each series by the mean and spread of its observed values (Chronos-2's instance normalisation,
#: MOMENT's RevIN); ``"running"``, each patch by the running mean and spread of the values up to and including it,
#: padding left out: gap-filled values count, since the model masks only padding (TimesFM 2.5's
#: ``_update_running_stats`` and ``_revin``). Words only: no run spec reads it.
RESCALINGS: tuple[str, ...] = ("series", "running")

#: The facts about reading a window that every adapter declares, with no default,
#: and what each value means; :func:`embedder_class` refuses a class missing one.
DECLARED_READING: dict[str, str] = {
    "CHANNELS_TOGETHER": "True: channels read together; False: one at a time",
    "TAKES_MASK": "True: the model is told which values are missing; False: gaps are filled first",
    "RESCALES_INPUT": ("True: the model standardises each series by its own mean and spread (each series', or a "
                       "running one: RESCALES_BY), so a measure's units change nothing; False: what it reads depends "
                       "on the level or spread as recorded"),
}

#: The input steps fitted on people that an embedder may declare (:attr:`Embedder.FITTED_INPUT`).
#: ``"per_position_zscore"``: each slot of the window, per channel, standardised by a mean and a
#: standard deviation fitted on people's windows at that slot (``foundation/standardise.py``).
FITTED_INPUTS: tuple[str, ...] = ("per_position_zscore",)


#: The step that subtracts each channel's first observed value in the window (TimesFM 2.5, ``foundation/timesfm.py``,
#: which reads its name from here).
FIRST_OBSERVED: str = "first_observed"

#: The steps an adapter may take to subtract a value from each series before its model reads it
#: (:attr:`Embedder.SHIFTS_BY`; :func:`embedder_class` refuses any other), each with the words ``riseup.run.embed``
#: prints for it in a set's plan.
SHIFTS: dict[str, str] = {
    FIRST_OBSERVED: "each measure's first recorded value in the window is subtracted before the model",
}


def _is_fitted_input(value: t.Any) -> bool:
    return value is None or value in FITTED_INPUTS


def _is_slots_per_day(value: t.Any) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool) and value > 0)


def _is_column_list(value: t.Any) -> bool:
    return value is None or (isinstance(value, tuple) and bool(value)
                             and all(isinstance(v, str) and v for v in value) and len(set(value)) == len(value))


#: What an adapter declares about its input beyond how it reads a window, with no default:
#: each name -> (the check its value passes, what it means). :func:`embedder_class` refuses a class
#: that assigns none, or one that fails the check (a raise over a silent default).
DECLARED_INPUT: dict[str, tuple[t.Callable[[t.Any], bool], str]] = {
    "FITTED_INPUT": (_is_fitted_input, f"None, or the input step fitted on people it needs, one of {FITTED_INPUTS}"),
    "READS": (_is_column_list, "None for any measure, or a tuple of the epoch columns it may read, none twice"),
    "EPOCHS_PER_DAY": (_is_slots_per_day, "None for any resolution, or the one number of values a day it reads"),
}


def resolution_problem(key: str, reads_per_day: int | None, *, epochs_per_day: int) -> str | None:
    """Why an embedder cannot read windows at this resolution, or ``None`` when it can: the one wording of the
    refusal (:attr:`Embedder.EPOCHS_PER_DAY`), at construction and so wherever an embedder is built
    (``cache.build_embedder``, an experiment's load)."""
    from riseup.preprocessing.windowing.dense import SECONDS_PER_DAY

    if reads_per_day is None or int(epochs_per_day) == int(reads_per_day):
        return None
    return (f"{key} reads {int(reads_per_day):,} values a day, the resolution it was pre-trained on; these windows "
            f"have {int(epochs_per_day):,} a day. Build the canonical tables at that resolution "
            f"({SECONDS_PER_DAY // int(reads_per_day):,}-second epochs)")


#: Why a window gets no vector (:meth:`Embedder.embeddable`: a channel with no observed slot, or the model's own rule,
#: MOMENT's and PAT's a block of values with none of it missing), as ``riseup.run.embed`` and ``riseup.run.experiment``
#: print it. The models named are those whose adapter tightens the rule (``facts(key)["whole_blocks"]``).
NOT_EMBEDDABLE_WORDS: str = ("a channel never recorded in the window, or, for a model that reads blocks of values "
                             "(MOMENT, PAT), no block of a channel recorded whole")


def facts(key: str) -> dict[str, t.Any]:
    """How one embedder reads a window, derived from its adapter class and catalogue entry, never restated.

    What a model card says about reading (``catalogue.Card`` holds the rest),
    importing no torch (:func:`embedder_class`).

    Returns
    -------
    dict
        ``width``: numbers per measure (:attr:`Embedder.WIDTH`);
        ``max_series_length``: the most values per measure it reads, or
        ``None`` for no limit (:attr:`Embedder.MAX_SERIES_LENGTH`);
        ``resamples_to``: the length every series is resampled to first, or
        ``None`` (:attr:`Embedder.RESAMPLES_TO`);
        ``shifts_by``: the step that subtracts a value from each series first,
        a name of :data:`SHIFTS`, or ``None`` (:attr:`Embedder.SHIFTS_BY`);
        ``gaps``: ``"told"`` when the model is told which values are
        missing, ``"filled"`` when it cannot be, so the adapter fills gaps
        first (:attr:`Embedder.TAKES_MASK`);
        ``gap_edges``: for a model whose gaps are filled, what the adapter
        does at the window's edges, a name of :data:`GAP_EDGE_RULES`; else
        ``None`` (:attr:`Embedder.GAP_EDGES`);
        ``channels``: ``"together"`` when the measures go in as one
        multivariate series, else ``"one_at_a_time"``
        (:attr:`Embedder.CHANNELS_TOGETHER`);
        ``rescales``: whether the model standardises each series by its own
        mean and spread (each series', or a running one: ``rescales_by``), so
        the units a measure is recorded in change nothing
        (:attr:`Embedder.RESCALES_INPUT`);
        ``rescales_by``: for a model that does, how, a name of
        :data:`RESCALINGS`; else ``None`` (:attr:`Embedder.RESCALES_BY`);
        ``fitted_input``: the input step fitted on people it needs, or
        ``None`` (:attr:`Embedder.FITTED_INPUT`);
        ``reads``: the epoch columns it may read, or ``None`` for any
        (:attr:`Embedder.READS`);
        ``epochs_per_day``: the one number of values a day it reads, or
        ``None`` for any (:attr:`Embedder.EPOCHS_PER_DAY`);
        ``whole_blocks``: whether it reads blocks of values and gives no
        vector for a window with no block of a channel recorded whole, its
        adapter tightening :meth:`Embedder.embeddable`.
    """
    found = embedder_class(key)
    return {
        "width": found.WIDTH,
        "max_series_length": found.MAX_SERIES_LENGTH,
        "resamples_to": found.RESAMPLES_TO,
        "shifts_by": found.SHIFTS_BY,
        "gaps": "told" if found.TAKES_MASK else "filled",
        "gap_edges": found.GAP_EDGES,
        "channels": "together" if found.CHANNELS_TOGETHER else "one_at_a_time",
        "rescales": found.RESCALES_INPUT,
        "rescales_by": found.RESCALES_BY,
        "fitted_input": found.FITTED_INPUT,
        "reads": None if found.READS is None else list(found.READS),
        "epochs_per_day": found.EPOCHS_PER_DAY,
        "whole_blocks": found._embeddable_series is not Embedder._embeddable_series,
    }


class Embedder(abc.ABC):
    """A frozen pre-trained network mapping a window to a vector.

    Subclasses declare :attr:`key`, :attr:`POOLINGS`, :attr:`WIDTH`,
    :attr:`CHANNELS_TOGETHER`, :attr:`TAKES_MASK`, :attr:`RESCALES_INPUT`,
    :attr:`FITTED_INPUT`, :attr:`READS`, :attr:`EPOCHS_PER_DAY` and :attr:`MAX_SERIES_LENGTH` (and
    :attr:`RESAMPLES_TO` when the model reads one fixed length, :attr:`SHIFTS_BY` when the
    adapter shifts each series first, :attr:`GAP_EDGES` when it fills gaps, :attr:`RESCALES_BY`
    when the model rescales its input), and implement
    :meth:`_load` and :meth:`_embed_batch`. Construction is cheap and imports
    no torch; the weights load on the first :meth:`embed` (or :meth:`load`).

    Parameters
    ----------
    n_channels : int
        *C*, the channels every window carries.
    epochs_per_day : int
        Slots per day (24 for hourly).
    window_len : int
        *L*, days per window.
    pooling : str
        One of :attr:`POOLINGS`. Required: no default.
    """

    #: The ``catalogue.EMBEDDERS`` key.
    key: t.ClassVar[str]
    #: The pooling rules this model supports.
    POOLINGS: t.ClassVar[tuple[str, ...]]
    #: Numbers per channel after pooling.
    WIDTH: t.ClassVar[int]
    #: The longest series (slots per channel) the model reads, or ``None``.
    MAX_SERIES_LENGTH: t.ClassVar[int | None] = None
    #: The length every series is resampled to before the model reads it, or
    #: ``None`` when the model reads the series at its own length. A fact
    #: about how the adapter feeds the model, recorded in an embedding run's
    #: spec (``foundation/cache.py``) because it changes what the vector means.
    RESAMPLES_TO: t.ClassVar[int | None] = None
    #: How the series is resampled to :attr:`RESAMPLES_TO` (a name the adapter
    #: module defines beside its function, such as ``"linear_half_pixel"``), or
    #: ``None`` when nothing is resampled. Recorded beside the length, so a
    #: change of method changes the run.
    RESAMPLE_METHOD: t.ClassVar[str | None] = None
    #: What the adapter does at a window's edges when it fills the gaps of a
    #: model that takes no mask (a name of :data:`GAP_EDGE_RULES`), or
    #: ``None`` for a model that is told where values are missing;
    #: :func:`embedder_class` holds it to :attr:`TAKES_MASK`. Read only for
    #: the words that describe the model (:func:`facts`), never by a run's
    #: spec, where the model's key and its ``gap_fill`` setting name the rule.
    GAP_EDGES: t.ClassVar[str | None] = None
    #: How a model that rescales its input itself (:attr:`RESCALES_INPUT`)
    #: does it (a name of :data:`RESCALINGS`), or ``None`` for one that does
    #: not; :func:`embedder_class` holds the two together. Read only for the
    #: words that describe the model (:func:`facts`), never by a run's spec.
    RESCALES_BY: t.ClassVar[str | None] = None
    #: What the adapter subtracts from each series before the model reads it
    #: (a name of :data:`SHIFTS`, such as ``"first_observed"``, TimesFM
    #: 2.5's, which its adapter module defines beside its function), or
    #: ``None`` when it subtracts nothing. A fact about how the adapter feeds
    #: the model, recorded in an embedding run's spec (``foundation/cache.py``)
    #: because it changes the vector; ``None`` records nothing, so the run of
    #: an embedder that shifts nothing keeps its id.
    SHIFTS_BY: t.ClassVar[str | None] = None
    #: Whether the model reads a window's channels together, as one
    #: multivariate series in which they inform each other (``True``), or each
    #: channel on its own (``False``). Declared by every adapter, no default:
    #: it is the model's own capability, stated in its module.
    CHANNELS_TOGETHER: t.ClassVar[bool]
    #: Whether the model is told which values are missing (``True``: a mask,
    #: or a ``NaN`` it masks itself) or treats every value it sees as real
    #: (``False``), so the adapter fills gaps first and takes a ``gap_fill``
    #: setting. Declared by every adapter, no default; a test holds the two
    #: together.
    TAKES_MASK: t.ClassVar[bool]
    #: Whether the model standardises each series by its own mean and spread
    #: (each series', or a running one: :attr:`RESCALES_BY`) before reading
    #: it (``True``), so a measure's units, or any affine
    #: rescaling of it, change nothing; or reads the level or spread as
    #: recorded too (``False``). Declared by every adapter from its model's own
    #: code, the file and line beside it, no default: the page says it, and
    #: the embeddings cache relies on it (``foundation/cache.py``).
    RESCALES_INPUT: t.ClassVar[bool]
    #: The input step fitted on people the model needs before it reads a
    #: window (one of :data:`FITTED_INPUTS`), or ``None``. A fitted step's
    #: statistics are fitted by the embeddings cache on the people one job is
    #: fitted on and handed over with :meth:`use_statistics`; an embedding run
    #: then names those people (``foundation/cache.py``). Declared by every
    #: adapter, no default.
    FITTED_INPUT: t.ClassVar[str | None]
    #: The epoch columns the model may read (a tuple of names), or ``None``
    #: for any. Declared by every adapter, no default: a model pre-trained on
    #: one kind of measure names the columns of that kind, and
    #: ``cache.build_embedder`` refuses any other.
    READS: t.ClassVar[tuple[str, ...] | None]
    #: The one number of values a day the model reads (PAT: 1,440, one a
    #: minute, its pre-training resolution), or ``None`` for any. Declared by
    #: every adapter, no default; construction refuses another
    #: (:func:`resolution_problem`), and the page says so before planning.
    EPOCHS_PER_DAY: t.ClassVar[int | None]
    #: Why the model's own code cannot run on Apple's MPS (the file and line beside it), or ``None`` when it can. Not a
    #: fact about what a vector means: :meth:`load` reads it to choose the device (module docstring).
    MPS_PROBLEM: t.ClassVar[str | None] = None

    def __init__(self, *, n_channels: int, epochs_per_day: int, window_len: int, pooling: str) -> None:
        for name, value in (("n_channels", n_channels), ("epochs_per_day", epochs_per_day),
                            ("window_len", window_len)):
            if int(value) != value or value < 1:
                raise EmbedderError(f"{name} must be a positive whole number, got {value!r}")
        if pooling not in self.POOLINGS:
            raise EmbedderError(f"{self.key}: pooling must be one of {self.POOLINGS}, got {pooling!r}")
        self.n_channels = int(n_channels)
        self.epochs_per_day = int(epochs_per_day)
        self.window_len = int(window_len)
        self.pooling = pooling
        problem = (resolution_problem(self.key, self.EPOCHS_PER_DAY, epochs_per_day=self.epochs_per_day)
                   or series_length_problem(self.key, self.MAX_SERIES_LENGTH, window_len=self.window_len,
                                            epochs_per_day=self.epochs_per_day))
        if problem is not None:
            raise EmbedderError(problem)
        self._model: t.Any = None
        self._device: str | None = None

    # --- identity ---------------------------------------------------------

    @property
    def weights(self) -> catalogue.Weights:
        """The pinned checkpoint this embedder loads."""
        return catalogue.weights_for(self.key)

    @property
    def model_id(self) -> str:
        return self.weights.repo_id

    @property
    def revision(self) -> str:
        return self.weights.revision

    @property
    def series_length(self) -> int:
        """Slots per channel once the days are flattened: ``window_len * epochs_per_day``."""
        return self.window_len * self.epochs_per_day

    @property
    def d(self) -> int:
        """The embedding's width: ``n_channels * WIDTH``."""
        return self.n_channels * self.WIDTH

    def params(self) -> dict[str, t.Any]:
        """The settings that decide what an embedding means -- what a run spec hashes.

        Exactly ``catalogue.EMBEDDERS.get(key).params``, so the spec and the
        builder agree on one list (a test holds it).
        """
        return {name: getattr(self, name) for name in catalogue.EMBEDDERS.get(self.key).params}

    def describe(self) -> dict[str, t.Any]:
        """Everything a record needs to say which embedder made a vector."""
        return {
            "key": self.key,
            "model_id": self.model_id,
            "revision": self.revision,
            "licence": self.weights.licence,
            "d": self.d,
            "width_per_channel": self.WIDTH,
            "n_channels": self.n_channels,
            "epochs_per_day": self.epochs_per_day,
            "window_len": self.window_len,
            **self.params(),
        }

    # --- the input --------------------------------------------------------

    def _check(self, values: np.ndarray, mask: np.ndarray) -> None:
        expected = (self.window_len, self.epochs_per_day, self.n_channels)
        if values.ndim != 4 or tuple(values.shape[1:]) != expected:
            raise EmbedderError(
                f"{self.key}: values must be (n, {', '.join(map(str, expected))}), got {values.shape}"
            )
        if mask.shape != values.shape or mask.dtype != np.bool_:
            raise EmbedderError(f"{self.key}: mask must be bool and the shape of values, got "
                                f"{mask.dtype} {mask.shape}")
        if not np.isfinite(values[mask]).all():
            raise EmbedderError(f"{self.key}: a slot marked observed holds a non-finite value")

    def to_series(self, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(n, L, E, C)`` -> ``(n, C, L*E)``: one series per channel, days flattened in order.

        Returns the series as float32 with ``NaN`` at every unobserved slot, and
        the observed mask in the same layout.
        """
        n = values.shape[0]
        series = np.ascontiguousarray(values.transpose(0, 3, 1, 2), dtype=np.float32).reshape(
            n, self.n_channels, self.series_length
        )
        observed = np.ascontiguousarray(mask.transpose(0, 3, 1, 2)).reshape(
            n, self.n_channels, self.series_length
        )
        series = np.where(observed, series, np.float32(np.nan))
        return series, observed

    def embeddable(self, mask: np.ndarray) -> np.ndarray:
        """Which windows can be embedded: ``(n,)`` bool.

        Every channel must have at least one observed slot; a subclass may
        tighten this (:meth:`_embeddable_series`), never loosen it.
        """
        n = mask.shape[0]
        observed = np.ascontiguousarray(mask.transpose(0, 3, 1, 2)).reshape(
            n, self.n_channels, self.series_length
        )
        return observed.any(axis=2).all(axis=1) & self._embeddable_series(observed)

    def _embeddable_series(self, observed: np.ndarray) -> np.ndarray:
        """A model's own extra rule over ``(n, C, T)`` observed flags. Default: none."""
        return np.ones(observed.shape[0], dtype=bool)

    def use_statistics(self, statistics: t.Any) -> None:
        """Take the fitted input statistics (:attr:`FITTED_INPUT`); an embedder that needs none refuses them."""
        raise EmbedderError(f"{self.key} needs no input statistics fitted on people (FITTED_INPUT is None)")

    # --- running ----------------------------------------------------------

    def load(
        self,
        *,
        device: str = "cpu",
        weights_dir: str | pathlib.Path | None = None,
        cache_dir: str | pathlib.Path | None = None,
        download: bool = False,
    ) -> None:
        """Load the pinned weights onto ``device`` (``cpu``, ``mps``, ``cuda`` or ``auto``).

        ``auto`` takes the CUDA, then the MPS, then the CPU device, but never MPS
        for a model that cannot run there (:attr:`MPS_PROBLEM`), which runs on
        the CPU instead; :attr:`device` says where it ran.

        Raises ``weights.WeightsUnavailable`` when the checkpoint is not on this
        machine and ``download`` is False (``foundation/weights.py``), and
        :class:`EmbedderError` when ``device="mps"`` names a model that cannot run
        there.
        """
        from riseup.models import openmp

        openmp.load_torch_first()
        from riseup.models.train import device as devices

        resolved = str(devices.resolve_device(device))
        if resolved == "mps" and self.MPS_PROBLEM is not None:
            if device != "auto":
                raise EmbedderError(mps_problem(self.key, self.MPS_PROBLEM))
            resolved = "cpu"
        if self._model is not None and self._device == resolved:
            return
        path = weights_io.resolve(self.key, cache_dir=cache_dir, weights_dir=weights_dir,
                                  download=download)
        self._model = self._load(path, resolved)
        self._device = resolved

    @property
    def device(self) -> str | None:
        """Where the weights are loaded, or ``None`` before :meth:`load`."""
        return self._device

    def embed(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        *,
        batch_size: int,
        device: str = "cpu",
        weights_dir: str | pathlib.Path | None = None,
        cache_dir: str | pathlib.Path | None = None,
        download: bool = False,
        progress: bool = False,
    ) -> np.ndarray:
        """Embed ``n`` windows.

        Parameters
        ----------
        values : ndarray, shape (n, L, epochs_per_day, C)
            Float values; unobserved slots may hold anything (zero by the
            array contract) -- the mask decides.
        mask : ndarray of bool, same shape
            ``True`` where a slot is observed.
        batch_size : int
            Windows per forward pass. Throughput only: it changes no value.
        device : str
            ``cpu``, ``mps``, ``cuda`` or ``auto``.
        weights_dir, cache_dir, download
            Where the weights come from (:meth:`load`).
        progress : bool
            Show a ``tqdm`` bar over batches.

        Returns
        -------
        ndarray, shape (n, d), float32
            A row of ``NaN`` for every window :meth:`embeddable` rejects.
        """
        values = np.asarray(values)
        mask = np.asarray(mask)
        self._check(values, mask)
        if batch_size < 1:
            raise EmbedderError(f"batch_size must be positive, got {batch_size}")
        out = np.full((values.shape[0], self.d), np.nan, dtype=np.float32)
        keep = np.flatnonzero(self.embeddable(mask))
        if keep.size == 0:
            return out
        self.load(device=device, weights_dir=weights_dir, cache_dir=cache_dir, download=download)
        import torch
        from tqdm.auto import tqdm

        series, observed = self.to_series(values[keep], mask[keep])
        starts = range(0, keep.size, batch_size)
        with torch.inference_mode():
            for start in tqdm(starts, desc=f"embed {self.key}", unit="batch", disable=not progress):
                stop = start + batch_size
                vectors = self._embed_batch(series[start:stop], observed[start:stop])
                if vectors.shape != (min(stop, keep.size) - start, self.d):
                    raise RuntimeError(
                        f"{self.key} returned {vectors.shape}, expected "
                        f"({min(stop, keep.size) - start}, {self.d})"
                    )
                out[keep[start:stop]] = vectors
        return out

    @abc.abstractmethod
    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        """Build the network from the checkpoint at ``path`` on ``device``, in eval mode."""

    @abc.abstractmethod
    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """``(b, C, T)`` float32 series (``NaN`` where unobserved) and flags -> ``(b, d)`` float32."""


__all__ = ["CHANNELS", "Embedder", "EmbedderError", "GAPS", "GAP_EDGE_RULES", "NOT_EMBEDDABLE_WORDS", "RESCALINGS",
           "embedder_class", "facts", "max_series_length", "mps_problem", "series_length_problem"]
