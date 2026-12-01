"""Precision selection -- the rule that `auto` must never choose an emulated path.

These run on any machine: a ``torch.device("cuda")`` is an address, not a
claim that a GPU exists, and the capability lookup is patched. That is the
point -- the defect this pins was found on a T4 and must be catchable without
one.
"""

from __future__ import annotations

import pytest
import torch

from riseup.models.train import device as devices

#: (major, minor) of the cards the project actually meets. Turing and Volta
#: emulate bf16; Ampere and Hopper have it in hardware.
TURING_T4 = (7, 5)
VOLTA_V100 = (7, 0)
AMPERE_A100 = (8, 0)
HOPPER_H100 = (9, 0)


@pytest.fixture
def pretend_cuda(monkeypatch):
    """Answer the capability and name lookups for a card that is not here."""

    def _pretend(capability: tuple[int, int], name: str = "Pretend GPU"):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
        return torch.device("cuda")

    return _pretend


@pytest.mark.parametrize(
    ("capability", "native"),
    [(VOLTA_V100, False), (TURING_T4, False), (AMPERE_A100, True), (HOPPER_H100, True)],
)
def test_native_bf16_is_a_hardware_question(pretend_cuda, capability, native):
    assert devices.has_native_bf16(pretend_cuda(capability)) is native


def test_a_non_cuda_device_never_claims_native_bf16():
    for name in ("cpu", "mps"):
        assert devices.has_native_bf16(torch.device(name)) is False


def test_auto_chooses_fp16_on_a_card_that_would_emulate_bf16(pretend_cuda):
    """The regression. `torch.cuda.is_bf16_supported()` says True on a T4 because
    it counts emulation, which measured 3.1x slower than fp16 there."""
    assert devices.resolve_precision("auto", pretend_cuda(TURING_T4, "Tesla T4")) == "fp16"


def test_auto_chooses_bf16_where_the_hardware_has_it(pretend_cuda):
    assert devices.resolve_precision("auto", pretend_cuda(AMPERE_A100)) == "bf16"


def test_auto_is_fp32_off_a_gpu():
    assert devices.resolve_precision("auto", torch.device("cpu")) == "fp32"


def test_asking_for_bf16_on_a_card_without_it_is_refused_and_says_what_to_use(pretend_cuda):
    with pytest.raises(RuntimeError, match="fp16"):
        devices.resolve_precision("bf16", pretend_cuda(TURING_T4, "Tesla T4"))


def test_asking_for_bf16_where_it_is_native_is_allowed(pretend_cuda):
    assert devices.resolve_precision("bf16", pretend_cuda(AMPERE_A100)) == "bf16"


def test_fp16_off_a_gpu_is_refused_because_the_scaler_is_cuda_only():
    with pytest.raises(RuntimeError, match="CUDA"):
        devices.resolve_precision("fp16", torch.device("cpu"))
