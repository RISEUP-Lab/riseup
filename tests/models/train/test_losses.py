"""The training losses (``models/train/losses.py``, ``registry.TRAINING_LOSSES``).

What this file holds: **every loss is weighted and normalised exactly as the cross-entropy is**
(``sum(w * loss) / normaliser``, ``sum(w)`` by default), so per-person weighting keeps its nominal
meaning -- one test per loss, each doubling one person's weights against a hand computation, scaling
every weight alike and passing the batch's normaliser; the focal loss's formula (its modulating
factor scales each row by its difficulty, and ``gamma`` 0 is the cross-entropy); the absolute error's;
each registry builder returning its loss with its setting bound; and each loss's task kinds.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from riseup.models import registry  # noqa: E402
from riseup.models.train import losses  # noqa: E402

#: Two people of three rows each; person A's weights doubled. Each person's rows sum to 1 before doubling.
PERSON_A = torch.tensor([True, True, True, False, False, False])
EVEN = torch.full((6,), 1 / 3)
DOUBLED = torch.where(PERSON_A, 2 * EVEN, EVEN)


def _class_rows(n_outputs: int):
    torch.manual_seed(0)
    logits = torch.randn(6, n_outputs)
    targets = torch.tensor([0, 1, 1, 0, 1, 0]) if n_outputs == 1 else torch.tensor([0, 2, 1, 2, 0, 1])
    return logits, targets


def _value_rows():
    torch.manual_seed(1)
    return torch.randn(6, 1), torch.randn(6)


def _per_row_cross_entropy(logits, targets):
    if logits.shape[-1] == 1:
        return torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], targets.float(), reduction="none")
    return torch.nn.functional.cross_entropy(logits, targets, reduction="none")


#: Each loss: (its function with its setting bound, rows, its per-row loss computed by hand).
CASES = {
    "cross_entropy_binary": (losses.weighted_cross_entropy, lambda: _class_rows(1), _per_row_cross_entropy),
    "cross_entropy_multiclass": (losses.weighted_cross_entropy, lambda: _class_rows(3), _per_row_cross_entropy),
    "focal_binary": (lambda *a, **k: losses.weighted_focal(*a, gamma=2.0, **k), lambda: _class_rows(1),
                     lambda o, y: (1 - torch.exp(-_per_row_cross_entropy(o, y))) ** 2.0 * _per_row_cross_entropy(o, y)),
    "focal_multiclass": (lambda *a, **k: losses.weighted_focal(*a, gamma=1.5, **k), lambda: _class_rows(3),
                         lambda o, y: (1 - torch.softmax(o, -1)[torch.arange(6), y]) ** 1.5
                         * _per_row_cross_entropy(o, y)),
    "mse": (losses.weighted_mse, _value_rows, lambda o, y: (o[:, 0] - y) ** 2),
    "mae": (losses.weighted_mae, _value_rows, lambda o, y: (o[:, 0] - y).abs()),
    "huber": (lambda *a, **k: losses.weighted_huber(*a, delta=0.5, **k), _value_rows,
              lambda o, y: torch.where((o[:, 0] - y).abs() <= 0.5, 0.5 * (o[:, 0] - y) ** 2,
                                       0.5 * ((o[:, 0] - y).abs() - 0.25))),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_loss_is_weighted_and_normalised_as_the_cross_entropy_is(case):
    """sum(w * loss) / sum(w): person A's rows count twice, the total renormalises, scaling every weight changes
    nothing, and the training batch's form divides by the normaliser given (the batch size)."""
    function, rows, by_hand = CASES[case]
    outputs, targets = rows()
    per_row = by_hand(outputs, targets)
    expected = (2 * per_row[PERSON_A].sum() / 3 + per_row[~PERSON_A].sum() / 3) / 3
    assert float(function(outputs, targets, DOUBLED)) == pytest.approx(float(expected), rel=1e-6)
    assert float(function(outputs, targets, EVEN)) == pytest.approx(float(per_row.mean()), rel=1e-6)
    assert float(function(outputs, targets, 5 * DOUBLED)) == pytest.approx(float(expected), rel=1e-6)
    assert float(function(outputs, targets, DOUBLED, normaliser=6)) == pytest.approx(
        float((DOUBLED * per_row).sum() / 6), rel=1e-6)


@pytest.mark.parametrize("n_outputs", [1, 3])
def test_focal_with_gamma_zero_is_the_cross_entropy_exactly(n_outputs):
    logits, targets = _class_rows(n_outputs)
    assert torch.equal(losses.weighted_focal(logits, targets, DOUBLED, gamma=0.0),
                       losses.weighted_cross_entropy(logits, targets, DOUBLED))


def test_focals_factor_scales_each_row_by_its_difficulty():
    """A row the network already gives its own class with probability near 1 contributes almost nothing; a row it
    gets wrong keeps almost its whole cross-entropy (a person whose rows are easy counts for less)."""
    logits = torch.tensor([[6.0], [-6.0]])  # row 0: class 1 at p ~ 0.998; row 1: class 1 at p ~ 0.002
    targets = torch.tensor([1, 1])
    weights = torch.ones(2)
    per_row = _per_row_cross_entropy(logits, targets)
    easy = float(losses.weighted_focal(logits[:1], targets[:1], weights[:1], gamma=2.0))
    hard = float(losses.weighted_focal(logits[1:], targets[1:], weights[1:], gamma=2.0))
    assert easy < 1e-5 * float(per_row[0]) + 1e-12
    assert hard == pytest.approx(float(per_row[1]), rel=1e-2)


def test_the_focal_gradient_flows_through_its_factor():
    """The reference implementation (torchvision's sigmoid_focal_loss) does not detach the factor; neither do we."""
    logits = torch.tensor([[0.3]], requires_grad=True)
    target = torch.tensor([1])
    losses.weighted_focal(logits, target, torch.ones(1), gamma=2.0).backward()
    p = torch.sigmoid(torch.tensor(0.3))
    # d/dz [-(1 - p)^2 log p] for p = sigmoid(z): (1 - p)^2 * (2 p log p - (1 - p)).
    expected = (1 - p) ** 2 * (2 * p * torch.log(p) - (1 - p))
    assert float(logits.grad[0, 0]) == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("key, setting, function", [
    ("cross_entropy", {}, "weighted_cross_entropy"), ("focal", {"gamma": 2.0}, "weighted_focal"),
    ("mse", {}, "weighted_mse"), ("mae", {}, "weighted_mae"), ("huber", {"delta": 0.5}, "weighted_huber"),
])
def test_each_builder_returns_its_loss_with_its_setting_bound(key, setting, function):
    built = registry.TRAINING_LOSSES.build(key, **setting)
    rows = _class_rows(1) if key in ("cross_entropy", "focal") else _value_rows()
    expected = getattr(losses, function)(*rows, DOUBLED, **setting)
    assert torch.equal(built(*rows, DOUBLED), expected)
    assert torch.equal(built(*rows, DOUBLED, normaliser=6), getattr(losses, function)(*rows, DOUBLED, normaliser=6,
                                                                                       **setting))


@pytest.mark.parametrize("key, setting", [("focal", {"gamma": -0.5}), ("focal", {"gamma": True}),
                                          ("huber", {"delta": 0.0}), ("huber", {"delta": float("nan")})])
def test_a_builder_refuses_a_setting_outside_its_range(key, setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        registry.TRAINING_LOSSES.build(key, **setting)


def test_each_loss_serves_classes_or_values():
    kinds = registry.TRAINING_LOSS_TASK_KINDS
    assert set(kinds) == set(registry.TRAINING_LOSSES.keys()) == {"cross_entropy", "focal", "mse", "mae", "huber"}
    assert kinds["cross_entropy"] == kinds["focal"] == registry.SUPERVISED_TASK_KINDS
    assert kinds["mse"] == kinds["mae"] == kinds["huber"] == registry.REGRESSION_TASK_KINDS
