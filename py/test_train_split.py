"""Val split must be a function of (game_id, seed) only, not the window."""

from __future__ import annotations

import numpy as np

from train_value import MASK64, mix64, split_by_game


def _data(*shards: list[int]) -> dict:
    return {"game_id": [np.asarray(s, dtype=np.uint64) for s in shards]}


def _gids(data: dict, pairs: np.ndarray) -> set[int]:
    return {int(data["game_id"][int(s)][int(r)]) for s, r in pairs}


def test_split_stable_when_window_grows():
    """Every game that is val (resp. train) in a small window stays val (train)
    after extra shards with new ids are appended — the split must not reshuffle
    unique ids of the whole loaded set.
    """
    shard_a = list(range(40))
    shard_b = list(range(40, 80))
    data1 = _data(shard_a, shard_b)
    extra = list(range(80, 200))
    data2 = _data(shard_a, shard_b, extra)

    train1, val1 = split_by_game(data1, seed=0)
    train2, val2 = split_by_game(data2, seed=0)

    val_ids_1 = _gids(data1, val1)
    train_ids_1 = _gids(data1, train1)
    val_ids_2 = _gids(data2, val2)
    train_ids_2 = _gids(data2, train2)

    assert val_ids_1 <= val_ids_2
    assert train_ids_1 <= train_ids_2
    assert not (val_ids_1 & train_ids_2)
    assert not (train_ids_1 & val_ids_2)


def test_split_uses_mix64_formula():
    rng = np.random.default_rng(1)
    gids = rng.integers(0, np.iinfo(np.uint64).max, size=500, dtype=np.uint64, endpoint=True)
    seed = 11
    data = {"game_id": [gids]}
    train, val = split_by_game(data, seed=seed)
    val_ids = _gids(data, val)
    train_ids = _gids(data, train)
    expected_val = set()
    expected_train = set()
    for raw in gids:
        g = int(raw) & MASK64
        if mix64(g ^ mix64(seed)) % 10 == 0:
            expected_val.add(g)
        else:
            expected_train.add(g)
    assert expected_val and expected_train
    assert val_ids == expected_val
    assert train_ids == expected_train


def test_val_share_on_random_uint64_ids():
    rng = np.random.default_rng(0)
    gids = rng.integers(0, np.iinfo(np.uint64).max, size=20_000, dtype=np.uint64, endpoint=True)
    data = {"game_id": [gids]}
    train, val = split_by_game(data, seed=7)
    share = len(val) / 20_000
    assert 0.08 <= share <= 0.12, share
    assert len(train) + len(val) == 20_000
