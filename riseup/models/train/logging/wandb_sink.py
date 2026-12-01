"""The Weights & Biases sink -- an *export*, so it is an allow-list.

Everything else in the package writes inside the data's own perimeter. This
module sends numbers to a third-party service, which makes it the one place in
``riseup/`` that applies a disclosure floor itself: **only aggregate statistics
may leave**, never individual-level data or model weights, and **only a
statistic over more than** ``schema.DISCLOSURE_FLOOR`` **participants, on any
root** (the floor is the largest count withheld).

So the sink is built as what it lets through, not what it blocks:

- **Finite floats under a ``<set>/<name>`` key, and nothing else.** A string,
  an array, a table, an image or a histogram is refused by type -- those are
  logged locally (``logging/local.py``, ``logging/recording.py``).
- **Each value carries the number of distinct participants it was computed
  over** (``meters.Scalar``). Over the sink's ``floor`` participants or fewer
  (``schema.exceeds_floor``) it is *withheld* -- counted, and still in the
  local record. ``None`` marks a value that is no
  statistic of anyone's data (a learning rate, a throughput, an epoch number)
  and passes; a producer gives every statistic its count. The floor is
  :func:`floor_for_root`'s, which every caller of the sink passes (an
  experiment's rounds through ``experiments.pipeline.recording_factory``,
  pre-training through ``models/pretrain.py``): ``max(declared,
  schema.DISCLOSURE_FLOOR)`` on every root, local or ``gs://``, declared or
  not. The sink refuses a floor below ``schema.DISCLOSURE_FLOOR``, ``None``
  included, so no caller can send more.
- **No captured text.** ``console="off"``: an error message may quote data
  values (acceptable only while the text stays inside the governed
  environment), so stdout and stderr are never uploaded. Code, git
  state, the package list and host metadata are off too, and the host name W&B
  would put in its run record is replaced by :data:`NEUTRAL_HOST`. **System
  metrics stay on** -- GPU utilisation and memory describe the machine, not a
  participant, and they are what machine sizing is decided from.
- **No route for weights.** The sink exposes no ``watch``, ``save``, artifact or
  model API, so a checkpoint cannot be uploaded through it.
- **An allow-listed config.** Hyperparameters only; a key or value that looks
  like a location or an identifier is refused, so a bucket name never leaves.

**Where it runs**: an experiment's rounds take :func:`mode_for_root`'s
decision, offline on a ``gs://`` root (W&B writes its files to disk and sends
nothing), online on a local one. Pre-training's sink (``models/pretrain.py``)
is given no ``mode`` and keeps W&B's own default, online, on every root.

The same hardening applies on every root -- there is no switch, because one
path is one test. It guards against accident and misconfiguration, **not**
against someone editing this file; the real perimeter is the platform's own
egress control.

This is the only module in ``riseup/`` that imports ``wandb`` (a test sweeps
for a second), and it does so lazily.
"""

from __future__ import annotations

import math
import numbers
import re
import shutil
import tempfile
import typing as t

from riseup.models.io import runs
from riseup.models.train.meters import Scalar
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, paths

#: ``train/loss``, ``val/mse_hr_avg`` -- a set, a slash, a plain name.
SCALAR_NAME = re.compile(r"^[a-z]+/[a-z0-9_]+$")

#: W&B's two modes the package uses (:func:`mode_for_root`): ``online`` sends
#: as it goes; ``offline`` writes W&B's files to disk and sends nothing, so a
#: user can upload them later with ``wandb sync`` once that is allowed.
MODES: tuple[str, ...] = ("online", "offline")

#: The host name W&B records instead of the machine's (its run record carries
#: one even with metadata off): a constant, so no machine is named. The run store's
#: (``runs.NEUTRAL_HOST``), which a round's TensorBoard event file carries too.
NEUTRAL_HOST: str = runs.NEUTRAL_HOST

#: Config keys that name a place or a person, refused wherever they appear.
FORBIDDEN_CONFIG_KEYS: frozenset[str] = frozenset(
    {"data_root", "root", "run_dir", "output_dir", "path", "bucket", "participant_ids",
     "participant_id", "person_id", "api_key"}
)


def is_number(value: t.Any) -> bool:
    """Whether a reported value is a number: a real number of any kind (``np.float32`` included), never a bool.

    The one rule for a reported scalar's value, which the recording context's
    report gate (``logging/recording.py``) and this sink both apply; the sink
    then sends it as a Python ``float``, when finite.
    """
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def mode_for_root(root: paths.StorePath) -> str:
    """W&B's mode for a run on this dataset root: ``"offline"`` on a ``gs://`` (bucket) root, ``"online"`` locally.

    **The one function that decides it for an experiment's rounds**;
    pre-training's sink is given no mode and keeps W&B's own
    default. On a bucket root -- governed storage, such as
    a cloud research workspace -- W&B runs **offline until the data's terms
    allow** sending aggregate training curves from it: W&B's files are written
    to bounded scratch, copied into the round's ``wandb/`` and the scratch
    deleted (``logging/recording.py``), and nothing is sent. Lifting it, where
    the terms allow, is a change to this one function. A local root runs
    online, when ``--wandb`` asks for W&B at all.

    A pure function of the root's name: it reads nothing, so a missing local
    path is still ``"online"``. Any URI scheme counts as a bucket, ``gs://``
    being the one in use.
    """
    # Offline on a bucket until the data's terms allow sending from it:
    # lifting it is this one line, and nothing else decides a round's W&B mode.
    return "offline" if isinstance(paths.as_location(root), str) else "online"


def floor_for_root(root: paths.StorePath, *, filesystem=None) -> int:
    """The floor of a value sent to W&B from this root: it must be a statistic of more participants than this.

    **The one function every caller of the sink takes its floor from**: W&B
    receives nothing aggregating data from ``schema.DISCLOSURE_FLOOR``
    participants or fewer (the floor is the largest count withheld), on any
    root, local or ``gs://``, whether or not it declares a floor.
    A root declaring a higher
    ``DisclosureFloor`` (``canonical.dataset_disclosure_floor``) raises it,
    never lowers it. Outside every run id: what reaches W&B is no part of what
    a run computes.

    Parameters
    ----------
    root : Path or str
        The dataset root the run reads.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    int

    Raises
    ------
    ValueError
        A malformed ``DisclosureFloor`` (``canonical.dataset_disclosure_floor``).
    """
    declared = canonical.dataset_disclosure_floor(root, filesystem=filesystem)
    return max(declared or 0, schema.DISCLOSURE_FLOOR)


def check_floor(floor: t.Any) -> int:
    """``floor`` as the sink's floor, or refuse: a whole number of participants, at least ``schema.DISCLOSURE_FLOOR``.

    The one check of a floor bound for W&B, applied by :class:`WandbSink` and by
    ``logging/recording.WandbTarget``.
    """
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < schema.DISCLOSURE_FLOOR:
        raise ValueError(
            f"W&B's floor is a whole number of participants of at least {schema.DISCLOSURE_FLOOR}, got "
            f"{floor!r}: W&B receives nothing computed over that many participants or fewer, on any root "
            "(wandb_sink.floor_for_root gives a root's)")
    return floor


def _check_config(config: t.Any, *, where: str = "config") -> None:
    if isinstance(config, t.Mapping):
        for key, value in config.items():
            if str(key).lower() in FORBIDDEN_CONFIG_KEYS:
                raise ValueError(f"{where}.{key} may not be sent to W&B: it names a place or a person")
            _check_config(value, where=f"{where}.{key}")
    elif isinstance(config, (list, tuple)):
        for index, value in enumerate(config):
            _check_config(value, where=f"{where}[{index}]")
    elif isinstance(config, str):
        if "://" in config or "/" in config or "\\" in config:
            raise ValueError(f"{where}={config!r} looks like a location and may not be sent to W&B")
    elif not (config is None or isinstance(config, (bool, int, float))):
        raise TypeError(f"{where} has type {type(config).__name__}; only plain values are sent")


def settings_kwargs() -> dict[str, t.Any]:
    """The pinned ``wandb.Settings`` -- one definition, so a test can hold it.

    No console capture, no code, no git state, no package list
    (``x_save_requirements``), no host metadata (``x_disable_meta``) and a
    neutral host name; system metrics on (``x_disable_stats`` false). W&B's
    own console notes are kept short (``quiet``: one W&B run per round would
    otherwise print a block per round), and a run still open when another
    starts is finished first (``reinit``), never extended by the next one.
    """
    return {
        "console": "off",
        "save_code": False,
        "disable_git": True,
        "x_disable_meta": True,
        "x_disable_stats": False,
        "x_save_requirements": False,
        "host": NEUTRAL_HOST,
        "quiet": True,
        "reinit": "finish_previous",
    }


class WandbSink:
    """Send floor-checked scalars to a W&B run.

    The account is the user's own login (``wandb login`` or
    ``WANDB_API_KEY``): nothing here takes a key or an email.

    Parameters
    ----------
    project, name : str
        W&B's project and the run's display name.
    config : mapping
        Hyperparameters, checked by the allow-list before anything is sent.
    group, job_type : str, optional
        W&B's grouping of runs: an experiment's rounds are grouped by their
        task node and typed by their learner.
    entity : str, optional
        The team or user the project belongs to; W&B's default when ``None``.
    floor : int
        The largest number of distinct participants a withheld value may be
        computed over: an exported value is computed over more
        (:func:`floor_for_root`); at least ``schema.DISCLOSURE_FLOOR``, refused
        otherwise (:func:`check_floor`).
    mode : {"online", "offline"}, optional
        W&B's mode (:func:`mode_for_root`); W&B's own default when ``None``.
    directory : Path or str, optional
        Where W&B writes its files (its ``wandb/`` folder is made inside):
        the caller's, kept at close. ``None``: a scratch directory deleted at
        close.
    """

    def __init__(
        self,
        *,
        project: str,
        name: str,
        config: t.Mapping[str, t.Any],
        group: str | None = None,
        job_type: str | None = None,
        entity: str | None = None,
        floor: int = schema.DISCLOSURE_FLOOR,
        mode: str | None = None,
        directory: paths.StorePath | None = None,
    ) -> None:
        _check_config(config)
        if mode is not None and mode not in MODES:
            raise ValueError(f"W&B's mode is one of {list(MODES)}, got {mode!r}")
        floor = check_floor(floor)
        import wandb

        self.floor = floor
        self.n_withheld = 0
        self.n_sent = 0
        # W&B's own working files (its debug log included) go to the caller's
        # directory or to a scratch directory deleted at close -- never the repo
        # or a data root the caller did not name.
        self._owns_directory = directory is None
        self._directory = tempfile.mkdtemp(prefix="riseup-wandb-") if directory is None else str(directory)
        arguments: dict[str, t.Any] = {
            "project": project,
            "group": group,
            "name": name,
            "config": dict(config),
            "dir": self._directory,
            "settings": wandb.Settings(**settings_kwargs()),
        }
        for key, value in (("job_type", job_type), ("entity", entity), ("mode", mode)):
            if value is not None:
                arguments[key] = value
        self._run = wandb.init(**arguments)

    @property
    def directory(self) -> str:
        """Where W&B writes its files (``<directory>/wandb/``)."""
        return self._directory

    def log_scalars(self, scalars: t.Iterable[Scalar]) -> None:
        by_step: dict[int, dict[str, float]] = {}
        for scalar in scalars:
            if not isinstance(scalar, Scalar):
                raise TypeError("the W&B sink accepts meters.Scalar and nothing else")
            if not is_number(scalar.value):
                raise TypeError(f"{scalar.name}: only a float may be sent, got {type(scalar.value).__name__}")
            if not SCALAR_NAME.match(scalar.name):
                raise ValueError(f"{scalar.name!r} is not a <set>/<name> scalar key")
            if not math.isfinite(scalar.value):
                continue
            if scalar.n_participants is not None and not schema.exceeds_floor(scalar.n_participants,
                                                                               floor=self.floor):
                self.n_withheld += 1
                continue
            by_step.setdefault(int(scalar.step), {})[scalar.name] = float(scalar.value)
        for step, values in sorted(by_step.items()):
            self._run.log(values, step=step)
            self.n_sent += len(values)

    # Deliberately absent: log_text, log_histogram, log_figure, watch, save.
    # The engine offers non-scalars to loggers that have the method; this one
    # does not, so they stay local.

    def mirror(self) -> None:
        """Nothing to publish: W&B streams as it goes."""

    def close(self, exit_code: int = 0) -> None:
        """Finish the W&B run; a scratch directory of the sink's own is deleted, a caller's kept."""
        try:
            self._run.finish(exit_code=exit_code)
        finally:
            if self._owns_directory:
                shutil.rmtree(self._directory, ignore_errors=True)
