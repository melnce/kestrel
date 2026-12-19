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
    POLICY_PARITY_LIMIT,
    check_policy_parity_must_fail,
    check_policy_parity_ok,
    collate_decisions,
    load_policy_shards,
    split_policy_by_game,
)
from train_value import ParityError
from train_value import MASK64, mix64
from value_arch import (
    DENSE_LEN,
    DENSE_LEN_V1,
    IDS_LEN,
    IDS_LEN_V2,
    LAYOUT_VERSION,
    LAYOUT_VERSION_V1,
    dense_len_for,
    ids_len_for,
)


def test_policy_parity_limit_pass_and_fail():
    base = np.array([0.0, 1.0, -2.0], dtype=np.float32)
    py = base.copy()
    rs_ok = py + 5e-4
    assert check_policy_parity_ok(py, rs_ok) == pytest.approx(5e-4)
    rs_fail = py + 5e-3
    with pytest.raises(ParityError, match=str(POLICY_PARITY_LIMIT)):
        check_policy_parity_ok(py, rs_fail)
    assert check_policy_parity_must_fail(py, rs_fail) == pytest.approx(5e-3)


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


def _write_v1_policy_shard(
    path: Path,
    *,
    n_samples: int,
    plays_per_sample: int,
    vocab: list[str] | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    vocab = vocab or ["<empty>", "<unknown>", "<unrevealed>", "card-a"]
    dlen = dense_len_for(LAYOUT_VERSION_V1)
    ilen = ids_len_for(LAYOUT_VERSION_V1)
    assert dlen == DENSE_LEN_V1 and ilen == IDS_LEN_V2
    n_plays = n_samples * plays_per_sample
    rng = np.random.RandomState(0)
    np.save(path / "dense.npy", rng.randn(n_samples, dlen).astype(np.float32))
    np.save(path / "ids.npy", rng.randint(0, 4, size=(n_samples, ilen), dtype=np.uint16))
    np.save(path / "game_id.npy", np.arange(n_samples, dtype=np.uint64))
    prow = np.repeat(np.arange(n_samples, dtype=np.int64), plays_per_sample)
    np.save(path / "policy_row.npy", prow)
    np.save(path / "policy_ids.npy", rng.randint(0, 4, size=(n_plays, POLICY_IDS_LEN), dtype=np.uint16))
    np.save(path / "policy_dense.npy", rng.randn(n_plays, POLICY_DENSE_LEN).astype(np.float32))
    np.save(path / "policy_target.npy", rng.rand(n_plays).astype(np.float32))
    np.save(path / "policy_decision.npy", prow.copy())
    np.save(path / "policy_svp.npy", rng.randn(n_plays).astype(np.float32))
    (path / "shard.json").write_text(
        json.dumps(
            {
                "vocab": vocab,
                "encoding": {
                    "layout_version": LAYOUT_VERSION_V1,
                    "dense_len": dlen,
                    "ids_len": ilen,
                },
                "policy": {"dense_len": POLICY_DENSE_LEN, "ids_len": POLICY_IDS_LEN},
            }
        ),
        encoding="utf-8",
    )


def test_load_policy_shards_does_not_duplicate_state(tmp_path: Path):
    a = tmp_path / "000000"
    b = tmp_path / "000001"
    _write_v1_policy_shard(a, n_samples=5, plays_per_sample=4)
    _write_v1_policy_shard(b, n_samples=3, plays_per_sample=4)
    data = load_policy_shards([a, b])
    assert data["n_samples"] == 8
    assert data["dense"].shape[0] == 8
    assert data["ids"].shape[0] == 8
    assert data["game_id"].shape[0] == 8
    assert data["n"] == 32
    assert data["sample_idx"].shape[0] == 32
    assert data["play_ids"].shape[0] == 32
    # second shard's samples are offset by 5
    assert int(data["sample_idx"][20]) == 5
    assert data["ids"].dtype == np.uint16


def test_grouped_state_trunk_matches_per_row():
    torch.manual_seed(1)
    model = PolicyNet(8, emb=4, trunk=[8, 4], play_h=4, head_h=4, layout_version=LAYOUT_VERSION)
    rng = np.random.RandomState(1)
    plays = [2, 3, 1]
    n_dec = len(plays)
    n = int(sum(plays))
    dense_u = torch.from_numpy(rng.randn(n_dec, DENSE_LEN).astype(np.float32))
    ids_u = torch.from_numpy(rng.randint(0, 8, size=(n_dec, IDS_LEN), dtype=np.int64))
    play_ids = torch.from_numpy(rng.randint(0, 8, size=(n, POLICY_IDS_LEN), dtype=np.int64))
    play_dense = torch.from_numpy(rng.randn(n, POLICY_DENSE_LEN).astype(np.float32))
    didx = torch.tensor(np.repeat(np.arange(n_dec), plays), dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        grouped = model(dense_u, ids_u, play_ids, play_dense, decision_idx=didx)
        per_row = model(dense_u[didx], ids_u[didx], play_ids, play_dense)
    assert float((grouped - per_row).abs().max()) < 1e-6


def test_collate_one_state_per_decision():
    plays = 3
    item = {
        "dense": np.zeros(8, dtype=np.float32),
        "ids": np.zeros(4, dtype=np.uint16),
        "play_ids": np.zeros((plays, POLICY_IDS_LEN), dtype=np.uint16),
        "play_dense": np.zeros((plays, POLICY_DENSE_LEN), dtype=np.float32),
        "target": np.ones(plays, dtype=np.float32),
    }
    batch = collate_decisions([item, item])
    assert tuple(batch["dense"].shape) == (2, 8)
    assert tuple(batch["play_ids"].shape) == (6, POLICY_IDS_LEN)
    assert batch["decision_idx"].tolist() == [0, 0, 0, 1, 1, 1]
