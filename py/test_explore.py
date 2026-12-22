"""Exploration-aware lambda targets, outcome mask, and explore_check slices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from explore_check import SLICE_NAMES, row_slices
from train_value import (
    find_shards,
    lambda_targets,
    load_shards,
    make_targets,
    outcome_clean_mask,
    refuse_explored_target,
)


LAM = 0.75
# G_2 = 1; G_1 = 0.25*0.8 + 0.75*1 = 0.95; G_0 = 0.25*0.6 + 0.75*0.95 = 0.8625
Y = np.array([1.0, 1.0, 1.0], dtype=np.float64)
SV = np.array([0.4, 0.6, 0.8], dtype=np.float64)
GID = np.array([7, 7, 7])
RND = np.array([1, 2, 3])
SEAT = np.array([0, 0, 0])
ZERO = np.zeros(3, dtype=np.uint8)


def _lambda_without_cut(gid, rnd, seat, label, search, lam):
    """Old formula: never cuts on explored. Sabotage check uses this."""
    gid = np.asarray(gid)
    rnd = np.asarray(rnd)
    seat = np.asarray(seat)
    label = np.asarray(label, dtype=np.float64)
    search = np.asarray(search, dtype=np.float64)
    n = int(label.shape[0])
    target = label.copy()
    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        groups.setdefault((int(gid[i]), int(seat[i])), []).append(i)
    for idxs in groups.values():
        idxs.sort(key=lambda i: (int(rnd[i]), i))
        g = float(label[idxs[-1]])
        target[idxs[-1]] = g
        for k in range(len(idxs) - 2, -1, -1):
            i = idxs[k]
            v_next = search[idxs[k + 1]]
            if not np.isfinite(v_next):
                g = float(label[i])
                target[i] = g
            else:
                g = (1.0 - lam) * float(v_next) + lam * g
                target[i] = g
    return target.astype(np.float32)


def test_lambda_all_zero_identical_to_today():
    old = _lambda_without_cut(GID, RND, SEAT, Y, SV, LAM)
    new = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ZERO)
    none = lambda_targets(GID, RND, SEAT, Y, SV, LAM)
    assert np.array_equal(new, old)
    assert np.array_equal(none, old)
    assert np.allclose(new, [0.8625, 0.95, 1.0], atol=1e-6)


def test_lambda_explore_last_round_own_seat():
    # last row explored: G_2 = sv_2 = 0.8; G_1 = 0.25*0.8 + 0.75*0.8 = 0.8
    # G_0 = 0.25*0.6 + 0.75*0.8 = 0.75
    ex = np.array([0, 0, 1], dtype=np.uint8)
    got = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ex)
    assert np.allclose(got, [0.75, 0.8, 0.8], atol=1e-6)


def test_lambda_explore_middle_round_own_seat():
    # middle explored: G_2 = 1 (uncut); G_1 = sv_1 = 0.6; G_0 = 0.25*0.6 + 0.75*0.6 = 0.6
    ex = np.array([0, 1, 0], dtype=np.uint8)
    got = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ex)
    assert np.allclose(got, [0.6, 0.6, 1.0], atol=1e-6)


def test_lambda_explore_first_round_own_seat():
    # first explored: G_2 = 1; G_1 = 0.95 as today; G_0 = sv_0 = 0.4
    ex = np.array([1, 0, 0], dtype=np.uint8)
    got = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ex)
    assert np.allclose(got, [0.4, 0.95, 1.0], atol=1e-6)


def test_lambda_explore_opponent_same_as_own():
    # bit 1 only (opponent explored) still cuts: explored != 0
    for flag in (1, 2, 3):
        ex = np.array([0, flag, 0], dtype=np.uint8)
        got = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ex)
        assert np.allclose(got, [0.6, 0.6, 1.0], atol=1e-6), flag


def test_lambda_nan_search_on_explored_excludes_earlier():
    sv = np.array([0.4, np.nan, 0.8], dtype=np.float64)
    ex = np.array([0, 1, 0], dtype=np.uint8)
    got = lambda_targets(GID, RND, SEAT, Y, sv, LAM, explored=ex)
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == np.float32(1.0)


def test_lambda_nan_search_on_last_explored_excludes_all():
    sv = np.array([0.4, 0.6, np.nan], dtype=np.float64)
    ex = np.array([0, 0, 1], dtype=np.uint8)
    got = lambda_targets(GID, RND, SEAT, Y, sv, LAM, explored=ex)
    assert np.all(np.isnan(got))


def test_sabotage_lambda_cut_required():
    """If the explored cut were removed, this case would match the old formula."""
    ex = np.array([0, 1, 0], dtype=np.uint8)
    cut = lambda_targets(GID, RND, SEAT, Y, SV, LAM, explored=ex)
    uncut = _lambda_without_cut(GID, RND, SEAT, Y, SV, LAM)
    assert not np.allclose(cut, uncut), "lambda cut is a no-op; the target cut was removed"
    assert np.allclose(uncut, [0.8625, 0.95, 1.0], atol=1e-6)
    assert np.allclose(cut, [0.6, 0.6, 1.0], atol=1e-6)


def test_outcome_mix_error_on_explored():
    data = {
        "label": [Y.astype(np.float32)],
        "search_value": [SV.astype(np.float32)],
        "explored": [np.array([0, 1, 0], dtype=np.uint8)],
        "game_id": [GID],
        "round": [RND],
        "seat": [SEAT],
    }
    with pytest.raises(SystemExit, match="explored"):
        refuse_explored_target(data, "outcome")
    with pytest.raises(SystemExit, match="explored"):
        refuse_explored_target(data, "mix")
    make_targets(data, "lambda", 0.5, LAM)  # lambda is allowed


def test_outcome_metric_mask():
    # two seats, 3 rounds; opponent explores at round 2 → skip rounds 1-2, keep 3
    gid = np.array([1, 1, 1, 1, 1, 1])
    rnd = np.array([1, 1, 2, 2, 3, 3])
    seat = np.array([0, 1, 0, 1, 0, 1])
    # seat 0 round 2: own=0 opp=1 → 2; seat 1 round 2: own=1 opp=0 → 1
    ex = np.array([0, 0, 2, 1, 0, 0], dtype=np.uint8)
    data = {
        "game_id": [gid],
        "round": [rnd],
        "seat": [seat],
        "explored": [ex],
    }
    pairs = np.array([[0, i] for i in range(6)], dtype=np.int64)
    mask = outcome_clean_mask(data, pairs)
    assert mask.tolist() == [False, False, False, False, True, True]


def test_outcome_metric_mask_all_zero():
    data = {
        "game_id": [GID],
        "round": [RND],
        "seat": [SEAT],
        "explored": [ZERO],
    }
    pairs = np.array([[0, i] for i in range(3)], dtype=np.int64)
    mask = outcome_clean_mask(data, pairs)
    assert mask.tolist() == [True, True, True]


def _write_v1_shard(path: Path, n: int, *, gid, rnd, seat, label, explored=None):
    path.mkdir(parents=True)
    np.save(path / "dense.npy", np.zeros((n, 406), np.float32))
    np.save(path / "ids.npy", np.zeros((n, 143), np.uint16))
    np.save(path / "game_id.npy", np.asarray(gid, dtype=np.uint64))
    np.save(path / "round.npy", np.asarray(rnd, dtype=np.uint16))
    np.save(path / "seat.npy", np.asarray(seat, dtype=np.uint8))
    np.save(path / "label.npy", np.asarray(label, dtype=np.float32))
    np.save(path / "hand_eval.npy", np.full(n, 0.5, np.float32))
    np.save(path / "search_value.npy", np.linspace(0.2, 0.8, n, dtype=np.float32))
    np.save(path / "truncated.npy", np.zeros(n, np.uint8))
    if explored is not None:
        np.save(path / "explored.npy", np.asarray(explored, dtype=np.uint8))
    meta = {
        "encoding": {"layout_version": 1, "dense_len": 406, "ids_len": 143},
        "vocab": ["", "<unknown>"],
        "eval": "eval_v1",
    }
    (path / "shard.json").write_text(json.dumps(meta), encoding="utf-8")


def test_load_shards_missing_explored_is_zeros(tmp_path: Path):
    a = tmp_path / "000000"
    b = tmp_path / "000001"
    _write_v1_shard(
        a,
        2,
        gid=[1, 1],
        rnd=[1, 1],
        seat=[0, 1],
        label=[1, 0],
        explored=[1, 2],
    )
    _write_v1_shard(
        b,
        2,
        gid=[2, 2],
        rnd=[1, 1],
        seat=[0, 1],
        label=[1, 0],
        explored=None,
    )
    data = load_shards(find_shards([tmp_path]))
    assert data["n"] == 4
    ex0 = np.asarray(data["explored"][0])
    ex1 = np.asarray(data["explored"][1])
    assert ex0.tolist() == [1, 2]
    assert ex1.tolist() == [0, 0]
    t = make_targets(data, "lambda", 0.5, LAM)
    # shard b is all-zero explored: targets finite
    assert np.all(np.isfinite(t[1]))


def test_row_slices_suffix():
    # game 1: no exploration → all (a)
    # game 2: own explores at round 2 → round 3 after_own, round 4 later; 1-2 skipped
    gid = np.array([1, 1, 2, 2, 2, 2, 2, 2, 2, 2])
    rnd = np.array([1, 2, 1, 1, 2, 2, 3, 3, 4, 4])
    seat = np.array([0, 0, 0, 1, 0, 1, 0, 1, 0, 1])
    ex = np.array([0, 0, 0, 0, 1, 2, 0, 0, 0, 0], dtype=np.uint8)
    sl = row_slices(gid, rnd, seat, ex)
    # game 1
    assert sl[0] == 0 and sl[1] == 0
    # game 2 rounds 1-2 skipped
    assert sl[2] == -1 and sl[3] == -1 and sl[4] == -1 and sl[5] == -1
    # round 3: after_own for seat 0, after_opp for seat 1
    assert SLICE_NAMES[sl[6]] == "after_own"
    assert SLICE_NAMES[sl[7]] == "after_opp"
    assert SLICE_NAMES[sl[8]] == "later"
    assert SLICE_NAMES[sl[9]] == "later"


def test_row_slices_after_both():
    gid = np.array([9, 9, 9, 9])
    rnd = np.array([1, 1, 2, 2])
    seat = np.array([0, 1, 0, 1])
    ex = np.array([3, 3, 0, 0], dtype=np.uint8)
    sl = row_slices(gid, rnd, seat, ex)
    assert sl[0] == -1 and sl[1] == -1
    assert SLICE_NAMES[sl[2]] == "after_both"
    assert SLICE_NAMES[sl[3]] == "after_both"
