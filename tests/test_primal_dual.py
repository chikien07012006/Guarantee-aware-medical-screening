import pytest
import torch

from src.training.primal_dual import PrimalDualLoss


@pytest.mark.parametrize("regularizer", ["quantile_gap", "cvar", "none"])
def test_rolling_threshold_is_detached_and_bank_keeps_recent_positives(regularizer):
    objective = PrimalDualLoss(0.2, beta=0.1, bank_size=4, regularizer=regularizer)
    labels = torch.tensor([1.0, 1.0, 1.0, 0.0])
    _, first = objective(torch.tensor([-1.0, 2.0, 3.0, -2.0]), labels)
    assert first["threshold"].item() == -1.0

    logits = torch.tensor([4.0, 5.0, 6.0, -2.0], requires_grad=True)
    loss, stats = objective(logits, labels)
    loss.backward()
    assert objective.bank.tolist() == [3.0, 4.0, 5.0, 6.0]
    assert stats["threshold"].item() == 3.0
    assert not objective.bank.requires_grad
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[-1] > 0


def test_single_class_batch_has_finite_loss_and_skips_dual_update():
    objective = PrimalDualLoss(0.05)
    logits = torch.tensor([1.0, 2.0], requires_grad=True)
    loss, stats = objective(logits, torch.ones_like(logits))
    loss.backward()
    assert stats is None
    assert objective.multiplier == 0
    assert torch.isfinite(logits.grad).all()


def test_toy_fnr_approaches_constraint_and_dual_settles():
    target = 1 / 85
    objective = PrimalDualLoss(target, dual_lr=0.15, bank_size=85, regularizer="none")
    spacing = torch.tensor(0.05, requires_grad=True)
    benign = torch.tensor(-0.6, requires_grad=True)
    optimizer = torch.optim.SGD([spacing, benign], lr=0.1)
    labels = torch.cat([torch.ones(85), torch.zeros(32)])
    trace = []
    for _ in range(800):
        logits = torch.cat([spacing * torch.arange(85), benign.expand(32)])
        loss, stats = objective(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trace.append(objective.update_dual(stats))

    assert trace[0]["fnr"] > target
    assert trace[100]["lambda"] > trace[0]["lambda"] > 0
    assert trace[-1]["fnr"] <= target
    assert trace[-1]["fnr"] == pytest.approx(target, abs=0.003)
    assert trace[-1]["fpr"] < trace[0]["fpr"]
    assert trace[-1]["lambda"] == 0
