"""Device, precision and seeding -- the three things that differ between a laptop and a GPU VM."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def resolve_device(name: str = "auto") -> torch.device:
    """``"auto"`` prefers CUDA, then Apple's MPS, then the CPU. A named device must exist."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' was asked for and no CUDA device is available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' was asked for and MPS is not available")
    return torch.device(name)


#: Compute capability at which NVIDIA GPUs gained bf16 *in hardware* -- Ampere
#: (A100, RTX 30xx) and everything after it. Turing (T4, sm_75) and Volta
#: (V100, sm_70) are below it.
NATIVE_BF16_CAPABILITY: int = 8


def has_native_bf16(device: torch.device) -> bool:
    """Whether this device runs bf16 **in hardware** rather than in emulation.

    🛑 Not ``torch.cuda.is_bf16_supported()``, which counts emulation and so
    answers *True* on a T4. Emulated bf16 runs, produces correct numbers, and
    bypasses the tensor cores fp16 would have used: a T4 measured **3.1x
    slower** under it (1.02 step/s against 3.19 on the same run),
    which is a defect rather than a tuning
    choice because nothing in the output says the slow path was taken.

    Compute capability, rather than the ``including_emulation=False`` keyword
    that newer torch offers, because the capability of a card does not depend
    on the version of torch asking.

    Parameters
    ----------
    device : torch.device

    Returns
    -------
    bool
        False for every non-CUDA device, including MPS.
    """
    if device.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= NATIVE_BF16_CAPABILITY


def resolve_precision(name: str, device: torch.device) -> str:
    """``"auto"`` -> what this device does well; an impossible request raises.

    bf16 needs no loss scaling and is the choice wherever the GPU has it **in
    hardware** (A100, H100). A T4 or V100 does not, and gets fp16 with a
    gradient scaler -- see :func:`has_native_bf16` for why the hardware
    qualifier is load-bearing. MPS and CPU train in fp32: autocast there buys
    little at this model size.
    """
    if name == "auto":
        if device.type != "cuda":
            return "fp32"
        return "bf16" if has_native_bf16(device) else "fp16"
    if name == "fp16" and device.type != "cuda":
        raise RuntimeError("fp16 needs a CUDA device (it relies on a CUDA gradient scaler)")
    if name == "bf16" and device.type == "cuda" and not has_native_bf16(device):
        # Refused rather than run: torch would emulate it, and an emulated run
        # is indistinguishable in the output from a fast one.
        raise RuntimeError(
            f"{torch.cuda.get_device_name(device)} has no bf16 in hardware (compute capability "
            f"{'.'.join(map(str, torch.cuda.get_device_capability(device)))}, below "
            f"{NATIVE_BF16_CAPABILITY}.0). torch would emulate it, measured 3.1x slower on a T4; "
            "use --precision fp16."
        )
    if name == "bf16" and device.type == "mps":
        raise RuntimeError("bf16 autocast is not supported on MPS here; use fp32")
    return name


def autocast_dtype(precision: str) -> torch.dtype | None:
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)


def device_name(device: torch.device) -> str:
    """What the compute ledger records -- ``"NVIDIA A100-SXM4-40GB"``, ``"mps"``, ``"cpu"``."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed python, numpy and torch; optionally ask for deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # TF32 matmuls: free speed on Ampere and later, no effect elsewhere.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def rng_state() -> dict:
    """Every generator a step can draw from, for an exact resume."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def load_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def peak_memory_bytes(device: torch.device) -> int | None:
    """Peak accelerator memory where the backend reports one; ``None`` on the CPU."""
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process -- the host-RAM half of machine sizing.

    One definition, ``riseup.preprocessing.io.processes.peak_rss_bytes``, which the run tree's round manifests and
    every runner's outcome record too.
    """
    from riseup.preprocessing.io import processes

    return processes.peak_rss_bytes()
