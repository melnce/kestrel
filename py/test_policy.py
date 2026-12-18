"""Policy-net metrics, loss grouping, and shard-load refusals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from policy_arch import (
    POLICY_DENSE_LEN,
    POLICY_IDS_LEN,
    PolicyNet,
    decision_softmax_ce,
    recall_at_k,
)
from train_policy import (
    load_policy_shards,
    split_policy_by_game,
)
from train_value import MASK64, mix64
from value_arch import DENSE_LEN, IDS_LEN, LAYOUT_VERSION


def test_recall_at_k_hand_built():
    """Top-1 is the 0.9 play (mass 0.3); top-2 adds 0.5 (mass 0.2)."""
    scores = np.array([0.1, 0.9, 0.5, 0.0], dtype=np.float64)
    targets = np.array([0.5, 0.3, 0.2, 0.0], dtype=np.float64)
    dec = np.zeros(4, dtype=np.int64)
    assert recall_at_k(scores, targets, dec, 1) == pytest.approx(0.3)
    assert recall_at_k(scores, targets, dec, 2) == pytest.approx(0.5)
    assert recall_at_k(scores, targets, dec, 3) == pytest.approx(1.0)
    assert recall_at_k(scores, targets, dec, 12) == pytest.approx(1.0)


def test_recall_at_k_ties_keep_row_order():
    # Equal scores: take earlier rows first (row 0 then 1), not the later 0.9 mass.
    scores = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    targets = np.array([0.1, 0.2, 0.7], dtype=np.float64)
    dec = np.zeros(3, dtype=np.int64)
    assert recall_at_k(scores, targets, dec, 1) == pytest.approx(0.1)
    assert recall_at_k(scores, targets, dec, 2) == pytest.approx(0.3)


def test_recall_at_k_skips_zero_target_decisions():
    scores = np.array([1.0, 0.0, 0.5, 0.1], dtype=np.float64)
    targets = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    dec = np.array([0, 0, 1, 1], dtype=np.int64)
    # decision 0 skipped; decision 1 top-1 is score 0.5 (mass 1.0)
    assert recall_at_k(scores, targets, dec, 1) == pytest.approx(1.0)


def test_recall_at_k_two_decisions_averaged():
    scores = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    targets = np.array([0.0, 1.0, 0.25, 0.75], dtype=np.float64)
    dec = np.array([7, 7, 8, 8], dtype=np.int64)
    # dec 7 top-1 covers 1.0; dec 8 top-1 covers 0.25; mean 0.625
    assert recall_at_k(scores, targets, dec, 1) == pytest.approx(0.625)


def test_decision_softmax_ce_index_add_matches_manual():
    logits = torch.tensor([0.0, 1.0, 0.0, 2.0], dtype=torch.float32)
    targets = torch.tensor([0.5, 0.5, 0.0, 1.0], dtype=torch.float32)
    didx = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    loss = decision_softmax_ce(logits, targets, didx)

    def _ce(z, t):
        tsum = t.sum()
        if tsum <= 0:
            return None
        p = torch.softmax(z, dim=0)
        tn = t / tsum
        return float(-(tn * p.clamp_min(1e-12).log()).sum())

    e0 = _ce(logits[:2], targets[:2])
    e1 = _ce(logits[2:], targets[2:])
    assert e0 is not None and e1 is not None
    assert float(loss) == pytest.approx((e0 + e1) / 2.0, abs=1e-5)


def test_decision_softmax_ce_skips_zero_sum():
    logits = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float32)
    targets = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    didx = torch.tensor([0, 0, 1], dtype=torch.int64)
    loss = decision_softmax_ce(logits, targets, didx)
    p = torch.softmax(logits[2:3], dim=0)
    want = float(-(1.0 * p.clamp_min(1e-12).log()).sum())
    assert float(loss) == pytest.approx(want, abs=1e-5)


def test_zero_play_tower_changes_logits():
    torch.manual_seed(0)
    model = PolicyNet(8, emb=4, trunk=[8, 4], play_h=4, head_h=4, layout_version=LAYOUT_VERSION)
    rng = np.random.RandomState(0)
    n = 8
    dense = torch.from_numpy(rng.randn(n, DENSE_LEN).astype(np.float32))
    ids = torch.from_numpy(rng.randint(0, 8, size=(n, IDS_LEN), dtype=np.int64))
    play_ids = torch.from_numpy(rng.randint(0, 8, size=(n, POLICY_IDS_LEN), dtype=np.int64))
    play_dense = torch.from_numpy(rng.randn(n, POLICY_DENSE_LEN).astype(np.float32))
    with torch.no_grad():
        before = model(dense, ids, play_ids, play_dense).clone()
        model.play.weight.zero_()
        model.play.bias.zero_()
        after = model(dense, ids, play_ids, play_dense)
    assert float((before - after).abs().max()) > 1e-4


def test_split_policy_by_game_uses_mix64():
    rng = np.random.default_rng(2)
    gids = rng.integers(0, np.iinfo(np.uint64).max, size=200, dtype=np.uint64, endpoint=True)
    # two plays per game/decision
    game_id = np.repeat(gids, 2)
    decision = np.repeat(np.arange(200, dtype=np.int64), 2)
    seed = 5
    train, val = split_policy_by_game(game_id, decision, seed=seed)
    val_gids = {int(game_id[int(r)]) & MASK64 for r in val}
    train_gids = {int(game_id[int(r)]) & MASK64 for r in train}
    expected_val = {
        int(g) & MASK64
        for g in gids
        if mix64((int(g) & MASK64) ^ mix64(seed)) % 10 == 0
    }
    expected_train = {int(g) & MASK64 for g in gids} - expected_val
    assert expected_val and expected_train
    assert val_gids == expected_val
    assert train_gids == expected_train
    assert not (val_gids & train_gids)


def test_load_policy_shards_refuses_missing(tmp_path: Path):
    shard = tmp_path / "000000"
    shard.mkdir()
    np.save(shard / "dense.npy", np.zeros((1, 4), dtype=np.float32))
    (shard / "shard.json").write_text(json.dumps({"vocab": ["<empty>"], "encoding": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="missing policy"):
        load_policy_shards([shard])
