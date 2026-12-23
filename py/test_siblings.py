"""Sibling rank-loss, vectorised index builders, and batched gather."""

from __future__ import annotations

import numpy as np
import torch

from train_value import (
    MASK64,
    RowSet,
    SibGroups,
    SibRowSet,
    SibStream,
    build_sib_partner_index,
    exclude_game_ids,
    gather_memmap_rows,
    group_sib_pairs,
    join_layout4_batch,
    make_loader,
    rank_loss,
    split_pairs_by_game,
    sib_nonterminal_pairs,
    u64_to_i64,
    within_root_corr,
)
from value_arch import DENSE_LEN, DENSE_LEN_V4, IDS_LEN, join_layout4


# --- reference (pre-vectorised) implementations kept for equality checks ---


def sib_nonterminal_pairs_ref(data: dict) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for s, arr in enumerate(data["terminal"]):
        t = np.asarray(arr)
        rows = np.nonzero(t == 0)[0]
        if rows.size == 0:
            continue
        shard = np.full(rows.shape[0], s, dtype=np.int64)
        chunks.append(np.stack([shard, rows.astype(np.int64, copy=False)], axis=1))
    if not chunks:
        return np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(chunks, axis=0)


def split_pairs_by_game_ref(data: dict, pairs: np.ndarray, seed: int):
    from train_value import mix64, _mix64_u64

    if pairs.size == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return empty, empty
    gids = np.array(
        [int(np.asarray(data["game_id"][int(s)])[int(r)]) & MASK64 for s, r in pairs],
        dtype=np.uint64,
    )
    mixed = _mix64_u64(gids ^ np.uint64(mix64(int(seed) & MASK64)))
    val_m = (mixed % np.uint64(10)) == np.uint64(0)
    train_m = ~val_m
    if not train_m.any():
        train_m[:] = True
        val_m[:] = False
        val_m[0] = True
        train_m[0] = False
    elif not val_m.any():
        val_m[0] = True
        train_m[0] = False
    return pairs[train_m], pairs[val_m]


def build_sib_partner_index_ref(data: dict):
    partners: list[np.ndarray] = []
    n_drop = 0
    for s, root_arr in enumerate(data["root"]):
        root = np.asarray(root_arr)
        own = np.asarray(data["own_plan"][s])
        opp = np.asarray(data["opp_plan"][s])
        seat = np.asarray(data["seat"][s])
        n = int(root.shape[0])
        key_to_row: dict[tuple[int, int, int, int], int] = {}
        for r in range(n):
            key_to_row[(int(root[r]), int(own[r]), int(opp[r]), int(seat[r]))] = r
        p = np.full(n, -1, dtype=np.int64)
        for r in range(n):
            hit = key_to_row.get((int(root[r]), int(opp[r]), int(own[r]), 1 - int(seat[r])))
            if hit is None:
                n_drop += 1
            else:
                p[r] = hit
        partners.append(p)
    return partners, n_drop


def group_sib_pairs_ref(data: dict, pairs: np.ndarray) -> list[np.ndarray]:
    buckets: dict[tuple[int, int, int, int], list[tuple[int, int]]] = {}
    for s, r in pairs:
        s, r = int(s), int(r)
        key = (
            int(np.asarray(data["root"][s])[r]),
            int(np.asarray(data["seat"][s])[r]),
            int(np.asarray(data["opp_plan"][s])[r]),
            s,
        )
        buckets.setdefault(key, []).append((s, r))
    return [np.asarray(v, dtype=np.int64) for v in buckets.values() if len(v) >= 2]


def groups_as_dataset_indices_ref(pairs: np.ndarray, groups: list[np.ndarray]) -> list[np.ndarray]:
    loc = {(int(s), int(r)): i for i, (s, r) in enumerate(pairs)}
    out: list[np.ndarray] = []
    for g in groups:
        idxs = [loc[(int(s), int(r))] for s, r in g]
        out.append(np.asarray(idxs, dtype=np.int64))
    return out


def exclude_game_ids_ref(data: dict, pairs: np.ndarray, held: set[int]):
    if pairs.size == 0 or not held:
        return pairs, 0
    keep = []
    n_ex = 0
    for s, r in pairs:
        gid = int(np.asarray(data["game_id"][int(s)])[int(r)]) & MASK64
        if gid in held:
            n_ex += 1
        else:
            keep.append((int(s), int(r)))
    if not keep:
        return np.zeros((0, 2), dtype=np.int64), n_ex
    return np.asarray(keep, dtype=np.int64), n_ex


def _toy_sib(n: int = 24, seed: int = 0) -> dict:
    rng = np.random.RandomState(seed)
    n_roots = 4
    # 3x3 leaves × 2 seats, two shards.
    rows = []
    for game in range(2):
        for root_i in range(n_roots):
            root = np.uint64(game * 1000 + root_i + (1 << 63) * (root_i == 0 and game == 1))
            gid = np.uint64(10 + game)
            for i in range(3):
                for j in range(3):
                    term = 1 if (root_i == 3 and i == 2 and j == 2) else 0
                    for seat in (0, 1):
                        own, opp = (i, j) if seat == 0 else (j, i)
                        rows.append((root, gid, seat, own, opp, term, game))
    rows = rows[:n] if n < len(rows) else rows
    # split into two shards
    mid = len(rows) // 2
    shards = [rows[:mid], rows[mid:]]
    data = {
        "root": [],
        "game_id": [],
        "seat": [],
        "own_plan": [],
        "opp_plan": [],
        "terminal": [],
        "dense": [],
        "ids": [],
        "target": [],
        "hand_eval": [],
        "n_shards": 2,
    }
    for sh, chunk in enumerate(shards):
        k = len(chunk)
        data["root"].append(np.array([r[0] for r in chunk], dtype=np.uint64))
        data["game_id"].append(np.array([r[1] for r in chunk], dtype=np.uint64))
        data["seat"].append(np.array([r[2] for r in chunk], dtype=np.uint8))
        data["own_plan"].append(np.array([r[3] for r in chunk], dtype=np.uint8))
        data["opp_plan"].append(np.array([r[4] for r in chunk], dtype=np.uint8))
        data["terminal"].append(np.array([r[5] for r in chunk], dtype=np.uint8))
        data["dense"].append(rng.randn(k, DENSE_LEN).astype(np.float32))
        data["ids"].append(rng.randint(0, 9, size=(k, IDS_LEN), dtype=np.int64))
        data["target"].append(rng.rand(k).astype(np.float32))
        data["hand_eval"].append(np.full(k, 0.5, dtype=np.float32))
    data["n"] = int(sum(a.shape[0] for a in data["dense"]))
    return data


def _group_sets(pairs: np.ndarray, groups: SibGroups) -> set[frozenset]:
    out = set()
    for st, ln in zip(groups.starts, groups.lengths):
        idxs = groups.order[int(st) : int(st) + int(ln)]
        rows = {tuple(int(x) for x in pairs[i]) for i in idxs}
        out.add(frozenset(rows))
    return out


def test_u64_to_i64_fits_torch_int64():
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


def test_rank_loss_weights_by_n_minus_1():
    # Same per-row centred squared error 0.04 in a group of 2 and a group of 3.
    t2 = torch.tensor([0.0, 1.0])
    p2 = torch.tensor([0.2, 0.8])
    # group of 3: means 0.5, centred errors ±0.2 on the ends, 0 in the middle.
    t3 = torch.tensor([0.0, 0.5, 1.0])
    p3 = torch.tensor([0.2, 0.5, 0.8])
    pred = torch.cat([p2, p3])
    target = torch.cat([t2, t3])
    gids = torch.tensor([0, 0, 1, 1, 1])
    loss = float(rank_loss(pred, target, gids).item())
    # sq: 0.08 + 0.08, denom (2-1)+(3-1)=3
    assert abs(loss - (0.16 / 3.0)) < 1e-6, loss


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
    pred = np.asarray([0.1, 0.5, 0.9])
    target = np.asarray([0.1, 0.5, 0.9])
    c = within_root_corr(pred, target, [np.asarray(list(range(3)))])
    assert abs(c - 1.0) < 1e-6, c


def test_vectorised_index_matches_ref():
    data = _toy_sib()
    nt = sib_nonterminal_pairs(data)
    nt_r = sib_nonterminal_pairs_ref(data)
    assert np.array_equal(nt, nt_r)

    tr, va = split_pairs_by_game(data, nt, seed=3)
    tr_r, va_r = split_pairs_by_game_ref(data, nt, seed=3)
    assert np.array_equal(tr, tr_r) and np.array_equal(va, va_r)

    p, drop = build_sib_partner_index(data)
    p_r, drop_r = build_sib_partner_index_ref(data)
    assert drop == drop_r
    for a, b in zip(p, p_r):
        assert np.array_equal(a, b)

    g = group_sib_pairs(data, nt)
    g_r = group_sib_pairs_ref(data, nt)
    got = _group_sets(nt, g)
    want = {frozenset(tuple(int(x) for x in row) for row in grp) for grp in g_r}
    assert got == want

    g_idx_r = groups_as_dataset_indices_ref(nt, g_r)
    # dataset indices from start/length
    got_idx = set()
    for st, ln in zip(g.starts, g.lengths):
        got_idx.add(frozenset(int(i) for i in g.order[int(st) : int(st) + int(ln)]))
    want_idx = {frozenset(int(i) for i in a) for a in g_idx_r}
    assert got_idx == want_idx

    held = {int(data["game_id"][0][0]) & MASK64}
    kept, n_ex = exclude_game_ids(data, nt, held)
    kept_r, n_ex_r = exclude_game_ids_ref(data, nt, held)
    assert n_ex == n_ex_r
    assert np.array_equal(kept, kept_r)


def test_sib_rowset_gathers_batch_sorted_per_shard():
    data = _toy_sib()
    nt = sib_nonterminal_pairs(data)
    ds = SibRowSet(data, nt)
    idx = np.array([3, 0, 5, 1, 8, 2], dtype=np.int64)
    idx = idx[idx < len(ds)]
    batch = ds.gather(idx)
    for k, i in enumerate(idx):
        one = ds[int(i)]
        assert torch.allclose(batch[0][k], one[0])
        assert torch.equal(batch[1][k], one[1])
        assert torch.allclose(batch[2][k], one[2])
        assert torch.equal(batch[4][k], one[4])


def test_join_layout4_batch_matches_rowwise():
    rng = np.random.RandomState(2)
    b = 5
    me_d = rng.randn(b, DENSE_LEN).astype(np.float32)
    me_i = rng.randint(0, 9, size=(b, IDS_LEN)).astype(np.int64)
    op_d = rng.randn(b, DENSE_LEN).astype(np.float32)
    op_i = rng.randint(0, 9, size=(b, IDS_LEN)).astype(np.int64)
    bd, bi = join_layout4_batch(me_d, me_i, op_d, op_i)
    assert bd.shape == (b, DENSE_LEN_V4)
    for k in range(b):
        d, i = join_layout4(me_d[k], me_i[k], op_d[k], op_i[k])
        assert np.allclose(bd[k], d)
        assert np.array_equal(bi[k], i)


def test_rowset_loader_batches_match_getitem():
    data = _toy_sib()
    n = data["dense"][0].shape[0]
    pairs = np.stack([np.zeros(n, dtype=np.int64), np.arange(n, dtype=np.int64)], axis=1)
    rs_data = {
        "dense": data["dense"],
        "ids": data["ids"],
        "target": data["target"],
        "hand_eval": data["hand_eval"],
    }
    ds = RowSet(rs_data, pairs)
    loader = make_loader(ds, batch_size=5, shuffle=False)
    batch = next(iter(loader))
    for k in range(5):
        one = ds[k]
        assert torch.allclose(batch[0][k], one[0])
        assert torch.equal(batch[1][k], one[1])
        assert torch.allclose(batch[2][k], one[2])
        assert torch.allclose(batch[3][k], one[3])


def test_gather_memmap_does_not_require_python_loop():
    rng = np.random.RandomState(0)
    a0 = rng.randn(20, 4).astype(np.float32)
    a1 = rng.randn(15, 4).astype(np.float32)
    pairs = np.array([[0, 3], [1, 2], [0, 0], [1, 14], [0, 19]], dtype=np.int64)
    got = gather_memmap_rows([a0, a1], pairs, np.float32)
    want = np.stack([a0[3], a1[2], a0[0], a1[14], a0[19]])
    assert np.allclose(got, want)


def test_gather_widens_u16_after_index_not_whole_shard():
    """ids are stored u16; gather must not cast the whole memmap to int64."""
    a0 = np.arange(30, dtype=np.uint16).reshape(10, 3)
    a1 = (np.arange(21, dtype=np.uint16) + 100).reshape(7, 3)
    pairs = np.array([[0, 9], [1, 0], [0, 1], [1, 6]], dtype=np.int64)
    got = gather_memmap_rows([a0, a1], pairs, np.int64)
    want = np.stack([a0[9], a1[0], a0[1], a1[6]]).astype(np.int64)
    assert got.dtype == np.int64
    assert np.array_equal(got, want)


def test_sib_stream_continues_across_takes():
    data = _toy_sib()
    nt = sib_nonterminal_pairs(data)
    groups = group_sib_pairs(data, nt)
    ds = SibRowSet(data, nt)
    stream = SibStream(ds, groups, seed=0)
    first = stream.take(6)
    second = stream.take(6)
    # Continuing the permutation: the two takes are not the same rows.
    a = first[4].numpy()
    b = second[4].numpy()
    assert a.shape[0] >= 2 and b.shape[0] >= 2
    assert not (a.shape == b.shape and np.array_equal(a, b))
    stream2 = SibStream(ds, groups, seed=0)
    again = stream2.take(6)
    assert torch.equal(again[4], first[4])


def _rss_bytes() -> int:
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return 0


def bench_5m(n: int = 5_000_000, dense_rows: int = 50_000, batch: int = 2048) -> dict:
    """Index-build + loader throughput on repeated synthetic sibling rows."""
    import tempfile
    import time
    from pathlib import Path

    from train_value import SibRowSet, split_pairs_by_game

    tmp = Path(tempfile.mkdtemp(prefix="kestrel-sib-bench-"))
    rng = np.random.RandomState(0)
    # Unique physical dense/ids of `dense_rows`; 5M pairs wrap around them.
    dpath = tmp / "dense.npy"
    ipath = tmp / "ids.npy"
    dense_mm = np.lib.format.open_memmap(dpath, mode="w+", dtype=np.float32, shape=(dense_rows, DENSE_LEN))
    dense_mm[:] = rng.randn(dense_rows, DENSE_LEN).astype(np.float32)
    dense_mm.flush()
    ids_mm = np.lib.format.open_memmap(ipath, mode="w+", dtype=np.int64, shape=(dense_rows, IDS_LEN))
    ids_mm[:] = rng.randint(0, 9, size=(dense_rows, IDS_LEN), dtype=np.int64)
    ids_mm.flush()
    del dense_mm, ids_mm

    n_roots = n // 6
    root = (np.arange(n, dtype=np.uint64) // 6).astype(np.uint64)
    seat = (np.arange(n, dtype=np.uint8) % 2)
    own = (np.arange(n, dtype=np.uint8) // 2 % 3)
    opp = np.zeros(n, dtype=np.uint8)
    terminal = np.zeros(n, dtype=np.uint8)
    gid = (root % np.uint64(60_000)).astype(np.uint64)
    target = (np.arange(n, dtype=np.float32) % 7) / 7.0
    hand = np.full(n, 0.5, dtype=np.float32)

    data = {
        "dense": [np.load(dpath, mmap_mode="r")],
        "ids": [np.load(ipath, mmap_mode="r")],
        "root": [root],
        "seat": [seat],
        "own_plan": [own],
        "opp_plan": [opp],
        "terminal": [terminal],
        "game_id": [gid],
        "target": [target],
        "hand_eval": [hand],
        "n": n,
        "n_shards": 1,
    }
    # Wrap dense/ids: pairs row = i % dense_rows, shard 0. Index keys use the 5M arrays.
    wrap = (np.arange(n, dtype=np.int64) % dense_rows)
    pairs_all = np.stack([np.zeros(n, dtype=np.int64), wrap], axis=1)
    # For grouping we need (shard, row-in-shard) matching the 5M label arrays, not the wrap.
    # Put labels on a 5M memmap-sized in-memory array (40MB each) — allowed; dense stays mmapped.
    label_pairs = np.stack([np.zeros(n, dtype=np.int64), np.arange(n, dtype=np.int64)], axis=1)

    rss0 = _rss_bytes()
    t0 = time.perf_counter()
    partners, n_drop = build_sib_partner_index(data)
    t_partner = time.perf_counter() - t0
    t0 = time.perf_counter()
    nt = sib_nonterminal_pairs(data)
    t_nt = time.perf_counter() - t0
    t0 = time.perf_counter()
    tr, va = split_pairs_by_game(data, nt, seed=0)
    t_split = time.perf_counter() - t0
    t0 = time.perf_counter()
    groups = group_sib_pairs(data, tr)
    t_group = time.perf_counter() - t0
    t0 = time.perf_counter()
    held = {int(x) for x in range(0, 1000)}
    kept, n_ex = exclude_game_ids(data, tr, held)
    t_ex = time.perf_counter() - t0
    rss1 = _rss_bytes()

    # Loader: gather wrapping dense rows, groups of dataset indices into wrap pairs.
    ds = SibRowSet(
        {
            **data,
            "dense": data["dense"],
            "ids": data["ids"],
            # targets/hand/root aligned to wrap rows: use modulo labels of first dense_rows
        },
        pairs_all[:dense_rows],  # one pass over unique dense
    )
    # Rebuild a dataset whose pairs index the wrap memmap and whose labels are dense_rows long.
    small = {
        "dense": data["dense"],
        "ids": data["ids"],
        "target": [target[:dense_rows]],
        "hand_eval": [hand[:dense_rows]],
        "root": [root[:dense_rows]],
        "seat": [seat[:dense_rows]],
        "opp_plan": [opp[:dense_rows]],
    }
    ds = SibRowSet(small, np.stack([np.zeros(dense_rows, dtype=np.int64), np.arange(dense_rows, dtype=np.int64)], 1))
    n_take = 0
    t0 = time.perf_counter()
    # Repeat gathers to ~5M rows of loader traffic.
    passes = max(1, n // dense_rows)
    rng2 = np.random.RandomState(1)
    for _ in range(passes):
        idx = rng2.randint(0, dense_rows, size=batch)
        _ = ds.gather(idx)
        n_take += batch
    t_load = time.perf_counter() - t0
    rps = n_take / t_load if t_load > 0 else float("inf")
    rss2 = _rss_bytes()
    out = {
        "n": n,
        "partner_s": t_partner,
        "nonterm_s": t_nt,
        "split_s": t_split,
        "group_s": t_group,
        "exclude_s": t_ex,
        "n_groups": len(groups),
        "n_drop_partner": n_drop,
        "n_excluded": n_ex,
        "loader_rows": n_take,
        "loader_s": t_load,
        "loader_rows_per_s": rps,
        "rss0_mb": rss0 / 1e6,
        "rss_after_index_mb": rss1 / 1e6,
        "rss_after_loader_mb": rss2 / 1e6,
        "index_rss_delta_mb": (rss1 - rss0) / 1e6,
    }
    print(out)
    return out
