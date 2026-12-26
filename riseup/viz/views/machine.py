"""What the app says of the computer a run would use, or ran out of. **Pure.**

The facts are read by ``riseup.dashboard.machine``, which alone touches the machine; this says them in one line. The
words for a run that ended for want of memory (:data:`NO_OUTCOME_CAUSES`, :data:`OUT_OF_MEMORY`) are here too, shared
by the Preprocess and Models tabs, the label and split steps (``dashboard.pane.last_outcome``), explanations and a
foundation model's reading of the windows (``views.foundation``). And what Study design says where the modelling
library cannot be imported for want of the ``models`` extra (:func:`models_extra_words`), in place of a traceback.
"""

from __future__ import annotations

import dataclasses

from riseup.viz.words import plural

#: :attr:`Machine.engine` where PyTorch is not installed. Beside it the value is the device type training would pick
#: (``riseup.models.train.device.resolve_device``, ``"cuda"``, ``"mps"`` or ``"cpu"``), or ``None`` where it could
#: not be asked.
NO_PYTORCH: str = "no pytorch"

#: The extra that installs PyTorch, the one thing that would let deep-learning models run.
PYTORCH_EXTRA: str = "riseup[models]"

#: What a reader who installed the dashboard alone installs to design and train a study: the dashboard and the
#: ``models`` extra.
MODELS_INSTALL: str = "riseup[dashboard,models]"

#: The ``models`` extra's packages (``pyproject.toml``), each by the name Python imports it under; a test holds the
#: set to the extra.
MODELS_EXTRA_MODULES: frozenset[str] = frozenset({
    "PIL", "einops", "h5py", "pydantic", "ruamel", "safetensors", "schedulefree", "skops", "sklearn", "tensorboard",
    "torch", "torchaudio", "torchinfo", "torchvision", "wandb"})

#: What Study design needs the ``models`` extra for: the subject of its sentence (:func:`models_extra_words`).
DESIGNING: str = "Designing and training a study"

#: What a part of a page says after its own subject where the modelling library cannot be imported for want of the
#: ``models`` extra (:func:`models_extra_words`). ``uv tool install`` of an installed tool with another extra adds it.
NEEDS_MODELS_WORDS: str = (f"needs the `models` extra, which is not installed here: "
                           f"install `{MODELS_INSTALL}` the way you installed RISE UP "
                           f"(`uv tool install \"{MODELS_INSTALL}\"` or `pip install \"{MODELS_INSTALL}\"`), then "
                           "restart the app.")

#: What Study design says there.
MODELS_EXTRA_WORDS: str = f"{DESIGNING} {NEEDS_MODELS_WORDS}"

_SHARE_WORDS: str = " (the share of the computer this app may use)"

#: Why a run the app launched ended without recording how it ended, the likeliest cause first. A process the system
#: stops because the computer ran out of memory is ended outright, with no chance to record anything, and on a laptop
#: that is the likeliest way a long run ends unannounced; the other causes look the same afterwards.
NO_OUTCOME_CAUSES: str = ("On a laptop the likeliest cause is that the computer ran out of memory; it may also have "
                          "been stopped from outside, or the computer restarted.")

#: What a run met whose outcome records ``out_of_memory`` (a runner that caught Python's ``MemoryError``).
OUT_OF_MEMORY: str = "The computer ran out of memory."

#: The label of the count in a running experiment's output: ``models.experiment.PROGRESS_LABEL``, said again because
#: ``viz`` may not import ``models``; a test holds the two equal. It counts **model rounds**, one model in one round.
PROGRESS_LABEL: str = "model rounds"

#: The closed box holding a running job's command and the latest lines it printed: there for whoever wants to quote
#: the command or read the runner's own words, and needed by nobody to follow the run, so it is closed by default.
RUN_DETAILS_LABEL: str = "Command and output"

#: The closed box holding the command a button on the page would run: there for whoever would rather run it in a
#: terminal or quote it in their methods. Where the page cannot run it (a governed root) the command is shown open.
COMMAND_LABEL: str = "The command, to copy or run yourself"

#: What the output box holds before the job has printed anything.
NOTHING_YET: str = "(nothing yet)"


@dataclasses.dataclass(frozen=True)
class Machine:
    """What was found of the computer; ``None`` where a fact could not be read.

    Parameters
    ----------
    cores : int or None
        Processor cores this app may use.
    memory_bytes : int or None
        Memory this app may use.
    within_limit : bool
        Whether a limit on the app (a container's) is below what the computer has, in either of the two.
    engine : str or None
        See :data:`NO_PYTORCH`.
    engine_name : str or None
        The device's name where training records one (``"NVIDIA A100-SXM4-40GB"``).
    """

    cores: int | None
    memory_bytes: int | None
    within_limit: bool
    engine: str | None
    engine_name: str | None = None


def _gigabytes(n_bytes: int) -> str:
    """Whole gigabytes from 10 up, one decimal under it, so 512 MB is not said as 0 GB."""
    gigabytes = n_bytes / 1024 ** 3
    return f"{gigabytes:.0f}" if gigabytes >= 10 else f"{gigabytes:.1f}".removesuffix(".0")


def _resources_words(machine: Machine) -> str:
    parts = []
    if machine.cores is not None:
        parts.append(plural(machine.cores, "processor core"))
    if machine.memory_bytes is not None:
        parts.append(f"{_gigabytes(machine.memory_bytes)} GB of memory")
    if not parts:
        return ""
    return f"This computer: {' and '.join(parts)}{_SHARE_WORDS if machine.within_limit else ''}."


def _engine_words(machine: Machine) -> str:
    if machine.engine is None:
        return "Whether deep-learning models could use a GPU here could not be checked."
    if machine.engine == NO_PYTORCH:
        return f"Deep-learning models need PyTorch, which is not installed here: install `{PYTORCH_EXTRA}` to run them."
    if machine.engine == "cpu":
        return "Deep-learning models would run on the processor: no GPU was found."
    gpu = "Apple MPS" if machine.engine == "mps" else machine.engine_name or machine.engine.upper()
    return f"Deep-learning models would run on its GPU ({gpu})."


def models_extra_words(error: ModuleNotFoundError, what: str = DESIGNING) -> str | None:
    """What to install where an import failed for want of a package of the ``models`` extra; ``None`` otherwise.

    ``what`` and :data:`NEEDS_MODELS_WORDS` where the module that could not be found (``error.name``, its top-level
    package) is one of :data:`MODELS_EXTRA_MODULES`; ``None`` for any other module, which the page lets raise as it
    is, since installing the extra would not bring it.

    Parameters
    ----------
    error : ModuleNotFoundError
        As Python raises it: ``error.name`` is ``"pydantic"`` for ``No module named 'pydantic'``.
    what : str
        What needs the extra, the sentence's subject.

    Returns
    -------
    str or None
    """
    package = (error.name or "").partition(".")[0]
    return f"{what} {NEEDS_MODELS_WORDS}" if package in MODELS_EXTRA_MODULES else None


def machine_line(machine: Machine) -> str:
    """The computer and the engine in one line, leaving out what could not be read.

    Parameters
    ----------
    machine : Machine

    Returns
    -------
    str
        ``This computer: 8 processor cores and 24 GB of memory. Deep-learning models would run on its GPU (Apple MPS).``
    """
    return " ".join(words for words in (_resources_words(machine), _engine_words(machine)) if words)


def progress_words(machine: Machine) -> str:
    """What the count in a running experiment's output measures, and why it can seem to stall.

    The runner counts its model rounds (:data:`PROGRESS_LABEL`: one model in one round, the final round included),
    not time; a model round may train its model several times, so the plan's count of models trained
    (``models_view.plan_sentence``) is larger; and a neural network's model round is far slower than the others', more
    so on the processor than on a GPU (``resolve_device("auto")``).

    Parameters
    ----------
    machine : Machine

    Returns
    -------
    str
    """
    words = (f"The count in the run's output ({PROGRESS_LABEL}: 12/18, for example) is of model rounds, one model in "
             "one round each, not of time. A model round may train its model several times, so the plan's count of "
             "models trained is larger. Model rounds differ a great deal in length: a neural network such as the CNN "
             "can take several minutes for each round, so the count can seem to stall.")
    if machine.engine == "cpu":
        return words + " Here it trains on this computer's processor, as no GPU was found."
    if machine.engine in (None, NO_PYTORCH):
        return words
    gpu = "Apple MPS" if machine.engine == "mps" else machine.engine_name or machine.engine.upper()
    return words + f" Here it trains on the GPU ({gpu})."


__all__ = ["COMMAND_LABEL", "DESIGNING", "MODELS_EXTRA_MODULES", "MODELS_EXTRA_WORDS", "MODELS_INSTALL", "Machine",
           "NEEDS_MODELS_WORDS", "NOTHING_YET", "NO_OUTCOME_CAUSES", "NO_PYTORCH", "OUT_OF_MEMORY", "PROGRESS_LABEL",
           "PYTORCH_EXTRA", "RUN_DETAILS_LABEL", "machine_line", "models_extra_words", "progress_words"]
