"""Sibling rank-loss invariants: constant-per-group offset is zero; gradients flow."""

from __future__ import annotations

import torch

from train_value import rank_loss, u64_to_i64, within_root_corr


def test_u64_to_i64_fits_torch_int64():
    import torch

    for x in (0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1, 0x51B1_E5B1_B0A1_C0DE):
        t = torch.tensor(u64_to_i64(x), dtype=torch.int64)
        assert int(t.item()) == u64_to_i64(x)


def test_rank_loss_zero_when_constant_offset_per_group():
    target = torch.tensor([0.10, 0.40, 0.80, 0.20, 0.50, 0.70])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    pred = target.clone()
    pred[:3] += 0.15
    pred[3:] -= 0.22
    loss = rank_loss(pred, target, groups)
    assert float(loss.item()) < 1e-8, loss


def test_rank_loss_zero_when_predictions_equal_targets():
    target = torch.tensor([0.2, 0.3, 0.9, 0.1, 0.8])
    groups = torch.tensor([0, 0, 0, 1, 1])
    loss = rank_loss(target, target, groups)
    assert float(loss.item()) < 1e-8


def test_rank_loss_positive_when_order_disagrees():
    target = torch.tensor([0.1, 0.9, 0.2, 0.8])
    pred = torch.tensor([0.9, 0.1, 0.8, 0.2])
    groups = torch.tensor([0, 0, 1, 1])
    loss = rank_loss(pred, target, groups)
    assert float(loss.item()) > 0.1, loss


def test_rank_loss_independent_of_group_size_for_same_centred_error():
    # Two groups with the same per-row centred error, sizes 2 and 4: equal contribution.
    t2 = torch.tensor([0.0, 1.0])
    p2 = torch.tensor([0.2, 0.8])
    g2 = torch.tensor([0, 0])
    l2 = float(rank_loss(p2, t2, g2).item())
    t4 = torch.tensor([0.0, 1.0, 0.0, 1.0])
    p4 = torch.tensor([0.2, 0.8, 0.2, 0.8])
    g4 = torch.tensor([0, 0, 0, 0])
    l4 = float(rank_loss(p4, t4, g4).item())
    assert abs(l2 - l4) < 1e-6, (l2, l4)


def test_rank_loss_gradient_on_tiny_example():
    target = torch.tensor([0.1, 0.5, 0.9])
    groups = torch.tensor([0, 0, 0])
    pred = (target + 0.3).detach().requires_grad_(True)
    loss0 = rank_loss(pred, target, groups)
    assert float(loss0.item()) < 1e-8
    loss0.backward()
    assert pred.grad is not None
    assert torch.max(pred.grad.abs()).item() < 1e-6

    pred2 = torch.tensor([0.1, 0.5, 0.4], requires_grad=True)
    loss = rank_loss(pred2, target, groups)
    assert float(loss.item()) > 1e-4
    loss.backward()
    assert pred2.grad is not None
    assert torch.max(pred2.grad.abs()).item() > 1e-4


def test_within_root_corr_perfect():
    pred = [0.1, 0.5, 0.9]
    target = [0.1, 0.5, 0.9]
    groups = [list(range(3))]
    import numpy as np

    c = within_root_corr(np.asarray(pred), np.asarray(target), [np.asarray(groups[0])])
    assert abs(c - 1.0) < 1e-6, c
