#!/usr/bin/env python3
"""Train a value net on datagen shards and export net.json for the Rust bot."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from value_arch import (
    ARCH_FLAT,
    ARCH_SET,
    ARCH_SET2,
    DENSE_LEN,
    DENSE_LEN_V2,
    DENSE_LEN_V4,
    DENSE_OPP_HAND,
    EVAL_V1,
    EVAL_V2,
    IDS_LEN,
    IDS_LEN_V2,
    IDS_LEN_V4,
    ID_OPP_HAND,
    LAYOUT_VERSION,
    LAYOUT_VERSION_V1,
    LAYOUT_VERSION_V2,
    LAYOUT_VERSION_V4,
    SET_HAND_DEFAULT,
    SET_LOC_DEFAULT,
    SET_PAIR_DEFAULT,
    SET_UNIT_DEFAULT,
    SetValueNet,
    SetValueNet2,
    ValueNet,
    accuracy,
    brier,
    dense_len_for,
    dense_v2_to_v3,
    export_json,
    ids_len_for,
    ids_v2_to_v3,
    join_layout4,
    join_layout4_batch,
    load_init,
    log_loss,
    load_net_json,
    logit_prob_t,
    is_set_kind,
    n_parameters,
    parse_arch_kind,
    roc_auc,
    uses_features,
)

ROOT = Path(__file__).resolve().parents[1]

# SplitMix64 finalizer constants; same as `game_id` in engine/src/bot/datagen.rs.
MASK64 = (1 << 64) - 1
_MIX64_MUL1 = 0xBF58476D1CE4E5B9
_MIX64_MUL2 = 0x94D049BB133111EB


def u64_to_i64(x: int) -> int:
    """Bit-cast a uint64 into a Python int that fits in torch.int64."""
    x = int(x) & MASK64
    if x >= 1 << 63:
        return x - (1 << 64)
    return x


def mix64(z: int) -> int:
    """SplitMix64 finalizer; arithmetic mod 2^64."""
    z &= MASK64
    z = ((z ^ (z >> 30)) * _MIX64_MUL1) & MASK64
    z = ((z ^ (z >> 27)) * _MIX64_MUL2) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _mix64_u64(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.uint64)
    mul1 = np.uint64(_MIX64_MUL1)
    mul2 = np.uint64(_MIX64_MUL2)
    z = (z ^ (z >> np.uint64(30))) * mul1
    z = (z ^ (z >> np.uint64(27))) * mul2
    return z ^ (z >> np.uint64(31))


def find_shards(dirs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            raise SystemExit(f"data dir missing: {d}")
        shards = sorted(p for p in d.iterdir() if p.is_dir() and (p / "dense.npy").is_file())
        if not shards:
            raise SystemExit(f"no shards in {d}")
        out.extend(shards)
    return out


ORIGIN_NAMES = ("starter", "meta", "themed", "random")
ORIGIN_FILES = ("deck_origin.npy", "opp_origin.npy", "package_assembled.npy")


def load_shards(paths: list[Path]):
    dense, ids, gid, rnd, seat, label, hand, search, trunc = [], [], [], [], [], [], [], [], []
    explored: list = []
    own_o, opp_o, pkg = [], [], []
    has_origin = True
    vocab = None
    layout = None
    eval_version = None
    card_feat = loc_feat = None
    card_names = loc_names = None
    for p in paths:
        meta = json.loads((p / "shard.json").read_text(encoding="utf-8"))
        ev = shard_eval_version(meta)
        if eval_version is None:
            eval_version = ev
        elif ev != eval_version:
            raise SystemExit(
                f"{p}: eval {ev} != {eval_version} of the first shard "
                "(a residual net refuses shards from a different eval version)"
            )
        enc = meta["encoding"]
        lv = int(enc.get("layout_version", LAYOUT_VERSION_V1))
        if layout is None:
            layout = lv
        elif lv != layout:
            raise SystemExit(
                f"{p}: layout_version {lv} != {layout} of the first shard "
                "(a net refuses shards from a different layout)"
            )
        want_dense = dense_len_for(layout)
        want_ids = ids_len_for(layout)
        if enc.get("dense_len") != want_dense or enc.get("ids_len") != want_ids:
            raise SystemExit(
                f"{p}: encoding lengths dense={enc.get('dense_len')} ids={enc.get('ids_len')} "
                f"do not match layout v{layout} (dense {want_dense}, ids {want_ids})"
            )
        v = meta["vocab"]
        if vocab is None:
            vocab = v
        elif v != vocab:
            raise SystemExit(f"{p}: vocab does not match the first shard")
        dense.append(np.load(p / "dense.npy", mmap_mode="r"))
        ids.append(np.load(p / "ids.npy", mmap_mode="r"))
        gid.append(np.load(p / "game_id.npy", mmap_mode="r"))
        rnd.append(np.load(p / "round.npy", mmap_mode="r"))
        seat.append(np.load(p / "seat.npy", mmap_mode="r"))
        label.append(np.load(p / "label.npy", mmap_mode="r"))
        hand.append(np.load(p / "hand_eval.npy", mmap_mode="r"))
        sv_path = p / "search_value.npy"
        if sv_path.is_file():
            search.append(np.load(sv_path, mmap_mode="r"))
        else:
            search.append(np.full((dense[-1].shape[0],), np.nan, dtype=np.float32))
        trunc.append(np.load(p / "truncated.npy", mmap_mode="r"))
        ex_path = p / "explored.npy"
        if ex_path.is_file():
            explored.append(np.load(ex_path, mmap_mode="r"))
        else:
            explored.append(np.zeros((dense[-1].shape[0],), dtype=np.uint8))
        if uses_features(layout):
            cf = p / "card_features.npy"
            lf = p / "loc_features.npy"
            if not cf.is_file() or not lf.is_file():
                raise SystemExit(
                    f"{p}: v{layout} shard missing card_features.npy / loc_features.npy"
                )
            names = meta.get("features") or {}
            if card_feat is None:
                card_feat = np.load(cf)
                loc_feat = np.load(lf)
                card_names = list(names.get("card") or [])
                loc_names = list(names.get("loc") or [])
            else:
                if not np.array_equal(card_feat, np.load(cf)) or not np.array_equal(loc_feat, np.load(lf)):
                    raise SystemExit(f"{p}: feature matrices do not match the first shard")
        if all((p / f).is_file() for f in ORIGIN_FILES):
            own_o.append(np.load(p / "deck_origin.npy", mmap_mode="r"))
            opp_o.append(np.load(p / "opp_origin.npy", mmap_mode="r"))
            pkg.append(np.load(p / "package_assembled.npy", mmap_mode="r"))
        else:
            has_origin = False
    out = {
        "dense": dense,
        "ids": ids,
        "game_id": gid,
        "round": rnd,
        "seat": seat,
        "label": label,
        "hand_eval": hand,
        "search_value": search,
        "truncated": trunc,
        "explored": explored,
        "vocab": vocab,
        "layout_version": layout,
        "card_features": card_feat,
        "loc_features": loc_feat,
        "card_feat_names": card_names or [],
        "loc_feat_names": loc_names or [],
        "n_shards": len(paths),
        "n": int(sum(a.shape[0] for a in dense)),
        "has_origin": has_origin and len(own_o) == len(paths),
        "eval": eval_version or EVAL_V1,
    }
    if out["has_origin"]:
        out["deck_origin"] = own_o
        out["opp_origin"] = opp_o
        out["package_assembled"] = pkg
    return out


def _identity_collate(batch):
    """DataLoader collate when `__getitems__` already returns a stacked batch.

    Falls back to default collate if a PyTorch without `__getitems__` walks
    `__getitem__` and hands us a list of rows.
    """
    if isinstance(batch, tuple) and batch and torch.is_tensor(batch[0]):
        return batch
    return default_collate(batch)


def gather_memmap_rows(arrs: list, pairs: np.ndarray, dtype) -> np.ndarray:
    """Copy `pairs` (shard, row) from per-shard memmaps, one fancy index per shard.

    Indices are sorted by row inside each shard so sequential pages are sequential.
    Fancy-index first, then convert dtype, so a u16 ids memmap is not widened
    to int64 for the whole shard.
    """
    pairs = np.asarray(pairs, dtype=np.int64)
    n = int(pairs.shape[0])
    if n == 0:
        sample = arrs[0]
        if sample.ndim == 1:
            return np.zeros((0,), dtype=dtype)
        return np.zeros((0, sample.shape[1]), dtype=dtype)
    sample = arrs[int(pairs[0, 0])]
    if sample.ndim == 1:
        out = np.empty((n,), dtype=dtype)
    else:
        out = np.empty((n, sample.shape[1]), dtype=dtype)
    shards = pairs[:, 0]
    rows = pairs[:, 1]
    for s in np.unique(shards):
        m = shards == s
        dest = np.flatnonzero(m)
        idx = rows[m]
        order = np.argsort(idx, kind="mergesort")
        src = arrs[int(s)]
        got = np.asarray(src[idx[order]], dtype=dtype)
        out[dest[order]] = got
    return out


class RowSet(Dataset):
    def __init__(self, data: dict, pairs: np.ndarray):
        self.data = data
        self.pairs = np.asarray(pairs, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def gather(self, indices) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pairs = self.pairs[idx]
        dense = gather_memmap_rows(self.data["dense"], pairs, np.float32)
        ids = gather_memmap_rows(self.data["ids"], pairs, np.int64)
        y = gather_memmap_rows(self.data["target"], pairs, np.float32)
        hand = gather_memmap_rows(self.data["hand_eval"], pairs, np.float32)
        return (
            torch.from_numpy(np.ascontiguousarray(dense)),
            torch.from_numpy(np.ascontiguousarray(ids)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(np.ascontiguousarray(hand)),
        )

    def __getitems__(self, indices):
        return self.gather(indices)

    def __getitem__(self, i: int):
        t = self.gather([i])
        return tuple(x[0] for x in t)


def build_partner_index(data: dict) -> tuple[list[np.ndarray], int]:
    """Same-shard partner row for (game_id, round, other seat). -1 if unpaired.

    Datagen writes both seats of a game into the same shard, taken at the same
    moment before either plan. Cross-shard partners are not expected; those
    rows are counted as dropped.
    """
    partners: list[np.ndarray] = []
    n_drop = 0
    for s, gid_arr in enumerate(data["game_id"]):
        gid = np.asarray(gid_arr)
        rnd = np.asarray(data["round"][s])
        seat = np.asarray(data["seat"][s])
        n = int(gid.shape[0])
        key_to_row: dict[tuple[int, int, int], int] = {}
        for r in range(n):
            key_to_row[(int(gid[r]) & MASK64, int(rnd[r]), int(seat[r]))] = r
        p = np.full(n, -1, dtype=np.int64)
        for r in range(n):
            other = 1 - int(seat[r])
            hit = key_to_row.get((int(gid[r]) & MASK64, int(rnd[r]), other))
            if hit is None:
                n_drop += 1
            else:
                p[r] = hit
        partners.append(p)
    return partners, n_drop


def paired_pairs(pairs: np.ndarray, partners: list[np.ndarray]) -> np.ndarray:
    """Keep rows whose partner index is present in the same shard."""
    if pairs.size == 0:
        return pairs
    pp = _partner_pairs(pairs, partners)
    keep = pp[:, 1] >= 0
    if not keep.any():
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)[keep]


def _partner_pairs(pairs: np.ndarray, partners: list[np.ndarray]) -> np.ndarray:
    pairs = np.asarray(pairs, dtype=np.int64)
    pr = np.empty((pairs.shape[0],), dtype=np.int64)
    shards = pairs[:, 0]
    for s in np.unique(shards):
        m = shards == s
        pr[m] = np.asarray(partners[int(s)])[pairs[m, 1]]
    return np.stack([pairs[:, 0], pr], axis=1)


class FullViewRowSet(Dataset):
    """Join a layout-3 row with its same-game other-seat partner into layout 4.

    Does not materialise a joined copy of the shards: the partner index is
    one int64 per mmap row (~8 bytes), and join_layout4 runs per batch.
    """

    def __init__(self, data: dict, pairs: np.ndarray, partners: list[np.ndarray]):
        self.data = data
        self.pairs = np.asarray(pairs, dtype=np.int64)
        self.partners = partners

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def gather(self, indices) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pairs = self.pairs[idx]
        pp = _partner_pairs(pairs, self.partners)
        me_d = gather_memmap_rows(self.data["dense"], pairs, np.float32)
        me_i = gather_memmap_rows(self.data["ids"], pairs, np.int64)
        op_d = gather_memmap_rows(self.data["dense"], pp, np.float32)
        op_i = gather_memmap_rows(self.data["ids"], pp, np.int64)
        dense, ids = join_layout4_batch(me_d, me_i, op_d, op_i)
        y = gather_memmap_rows(self.data["target"], pairs, np.float32)
        hand = gather_memmap_rows(self.data["hand_eval"], pairs, np.float32)
        return (
            torch.from_numpy(np.ascontiguousarray(dense)),
            torch.from_numpy(np.ascontiguousarray(ids)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(np.ascontiguousarray(hand)),
        )

    def __getitems__(self, indices):
        return self.gather(indices)

    def __getitem__(self, i: int):
        t = self.gather([i])
        return tuple(x[0] for x in t)


def make_rowset(data: dict, pairs: np.ndarray, partners: list[np.ndarray] | None):
    if partners is None:
        return RowSet(data, pairs)
    return FullViewRowSet(data, pairs, partners)


SIB_FILES = (
    "sib_dense.npy",
    "sib_ids.npy",
    "sib_target.npy",
    "sib_value.npy",
    "sib_value_opp.npy",
    "sib_game_id.npy",
    "sib_round.npy",
    "sib_seat.npy",
    "sib_root.npy",
    "sib_own_plan.npy",
    "sib_opp_plan.npy",
    "sib_terminal.npy",
)


def find_sib_shards(dirs: list[Path]) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            raise SystemExit(f"data dir missing: {d}")
        shards = sorted(p for p in d.iterdir() if p.is_dir() and (p / "sib_dense.npy").is_file())
        out.extend(shards)
    return out


def close_mmaps(data: dict | None) -> None:
    """Close numpy memmaps so Windows can delete the files in tests."""
    if not data:
        return
    for v in data.values():
        if not isinstance(v, list):
            continue
        for i, a in enumerate(v):
            mm = getattr(a, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            v[i] = None


def load_sib_shards(paths: list[Path]) -> dict:
    """Memory-map sibling npy files. Layout 3 only; no materialised copies."""
    if not paths:
        raise SystemExit("--siblings: no shards with sib_dense.npy in --data / --sib-data")
    dense, ids, target, value, value_opp = [], [], [], [], []
    gid, rnd, seat, root, own, opp, term, hand = [], [], [], [], [], [], [], []
    vocab = None
    eval_version = None
    for p in paths:
        missing = [f for f in SIB_FILES if not (p / f).is_file()]
        if missing:
            raise SystemExit(f"{p}: sibling shard missing {missing}")
        meta_path = p / "shard.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            v = meta.get("vocab")
            if vocab is None:
                vocab = v
            elif v is not None and v != vocab:
                raise SystemExit(f"{p}: sibling vocab does not match the first sib shard")
            ev = shard_eval_version(meta)
            if eval_version is None:
                eval_version = ev
            elif ev != eval_version:
                raise SystemExit(f"{p}: sibling eval {ev} != {eval_version} of the first sib shard")
        dense.append(np.load(p / "sib_dense.npy", mmap_mode="r"))
        ids.append(np.load(p / "sib_ids.npy", mmap_mode="r"))
        target.append(np.load(p / "sib_target.npy", mmap_mode="r"))
        value.append(np.load(p / "sib_value.npy", mmap_mode="r"))
        value_opp.append(np.load(p / "sib_value_opp.npy", mmap_mode="r"))
        gid.append(np.load(p / "sib_game_id.npy", mmap_mode="r"))
        rnd.append(np.load(p / "sib_round.npy", mmap_mode="r"))
        seat.append(np.load(p / "sib_seat.npy", mmap_mode="r"))
        root.append(np.load(p / "sib_root.npy", mmap_mode="r"))
        own.append(np.load(p / "sib_own_plan.npy", mmap_mode="r"))
        opp.append(np.load(p / "sib_opp_plan.npy", mmap_mode="r"))
        term.append(np.load(p / "sib_terminal.npy", mmap_mode="r"))
        hp = p / "sib_hand_eval.npy"
        if hp.is_file():
            hand.append(np.load(hp, mmap_mode="r"))
        else:
            hand.append(np.full((dense[-1].shape[0],), 0.5, dtype=np.float32))
        if dense[-1].ndim != 2 or dense[-1].shape[1] != DENSE_LEN:
            raise SystemExit(
                f"{p}: sib_dense shape {dense[-1].shape} want [N, {DENSE_LEN}] (layout 3)"
            )
        if ids[-1].ndim != 2 or ids[-1].shape[1] != IDS_LEN:
            raise SystemExit(f"{p}: sib_ids shape {ids[-1].shape} want [N, {IDS_LEN}]")
    n = int(sum(a.shape[0] for a in dense))
    return {
        "dense": dense,
        "ids": ids,
        "target": target,
        "value": value,
        "value_opp": value_opp,
        "game_id": gid,
        "round": rnd,
        "seat": seat,
        "root": root,
        "own_plan": own,
        "opp_plan": opp,
        "terminal": term,
        "hand_eval": hand,
        "n": n,
        "n_shards": len(paths),
        "layout_version": LAYOUT_VERSION,
        "vocab": vocab,
        "eval": eval_version,
        "paths": paths,
    }


def _rows_as_void(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()


def match_key_rows(table: np.ndarray, query: np.ndarray) -> np.ndarray:
    """For each query row, index in `table` or -1. `table` rows should be unique."""
    tv = _rows_as_void(table)
    qv = _rows_as_void(query)
    n = int(tv.shape[0])
    out = np.full(qv.shape[0], -1, dtype=np.int64)
    if n == 0:
        return out
    order = np.argsort(tv, kind="mergesort")
    sorted_tv = tv[order]
    pos = np.searchsorted(sorted_tv, qv)
    pos = np.clip(pos, 0, n - 1)
    hit = sorted_tv[pos] == qv
    out[hit] = order[pos[hit]]
    return out


def gather_pairs_col(arrs: list, pairs: np.ndarray, dtype) -> np.ndarray:
    """Column gather of (shard, row) pairs from per-shard memmaps."""
    return gather_memmap_rows(arrs, pairs, dtype)


def sib_nonterminal_pairs(data: dict) -> np.ndarray:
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


def split_pairs_by_game(data: dict, pairs: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Same mix64(gid ^ mix64(seed)) % 10 == 0 val split, applied to a subset of rows."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0:
        empty = np.zeros((0, 2), dtype=np.int64)
        return empty, empty
    gids = gather_pairs_col(data["game_id"], pairs, np.uint64)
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


def build_sib_partner_index(data: dict) -> tuple[list[np.ndarray], int]:
    """Other seat of the same leaf: (root, own, opp, seat) ↔ (root, opp, own, 1-seat)."""
    partners: list[np.ndarray] = []
    n_drop = 0
    for s, root_arr in enumerate(data["root"]):
        root = np.asarray(root_arr, dtype=np.uint64).view(np.int64)
        own = np.asarray(data["own_plan"][s], dtype=np.int64)
        opp = np.asarray(data["opp_plan"][s], dtype=np.int64)
        seat = np.asarray(data["seat"][s], dtype=np.int64)
        self_k = np.column_stack((root, own, opp, seat))
        part_k = np.column_stack((root, opp, own, 1 - seat))
        p = match_key_rows(self_k, part_k)
        n_drop += int((p < 0).sum())
        partners.append(p)
    return partners, n_drop


class SibGroups:
    """Rank groups as start/length into a permutation of dataset indices."""

    __slots__ = ("order", "starts", "lengths")

    def __init__(self, order: np.ndarray, starts: np.ndarray, lengths: np.ndarray):
        self.order = np.asarray(order, dtype=np.int64)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.lengths.sum()) if self.lengths.size else 0


def group_sib_pairs(data: dict, pairs: np.ndarray) -> SibGroups:
    """Groups of dataset indices sharing (shard, root, seat, opp_plan). Size-1 dropped."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0:
        return SibGroups(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    root = gather_pairs_col(data["root"], pairs, np.uint64).view(np.int64)
    seat = gather_pairs_col(data["seat"], pairs, np.int64)
    opp = gather_pairs_col(data["opp_plan"], pairs, np.int64)
    shard = pairs[:, 0]
    order = np.lexsort((opp, seat, root, shard))
    sk = np.column_stack((shard[order], root[order], seat[order], opp[order]))
    if sk.shape[0] == 1:
        return SibGroups(order, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    diff = np.any(sk[1:] != sk[:-1], axis=1)
    bounds = np.concatenate(
        (np.array([0], dtype=np.int64), np.flatnonzero(diff) + 1, np.array([sk.shape[0]], dtype=np.int64))
    )
    lengths_all = np.diff(bounds)
    keep = lengths_all >= 2
    return SibGroups(order, bounds[:-1][keep], lengths_all[keep])


def groups_as_dataset_indices(pairs: np.ndarray, groups: SibGroups) -> SibGroups:
    """`group_sib_pairs` already returns dataset indices; kept for the old name."""
    del pairs
    return groups


class SibRowSet(Dataset):
    def __init__(self, data: dict, pairs: np.ndarray, partners: list[np.ndarray] | None = None):
        self.data = data
        self.pairs = np.asarray(pairs, dtype=np.int64)
        self.partners = partners

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def gather(self, indices):
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        pairs = self.pairs[idx]
        if self.partners is None:
            dense = gather_memmap_rows(self.data["dense"], pairs, np.float32)
            ids = gather_memmap_rows(self.data["ids"], pairs, np.int64)
        else:
            pp = _partner_pairs(pairs, self.partners)
            me_d = gather_memmap_rows(self.data["dense"], pairs, np.float32)
            me_i = gather_memmap_rows(self.data["ids"], pairs, np.int64)
            op_d = gather_memmap_rows(self.data["dense"], pp, np.float32)
            op_i = gather_memmap_rows(self.data["ids"], pp, np.int64)
            dense, ids = join_layout4_batch(me_d, me_i, op_d, op_i)
        y = gather_memmap_rows(self.data["target"], pairs, np.float32)
        hand = gather_memmap_rows(self.data["hand_eval"], pairs, np.float32)
        root = gather_memmap_rows(self.data["root"], pairs, np.uint64).view(np.int64)
        seat = gather_memmap_rows(self.data["seat"], pairs, np.int64)
        opp = gather_memmap_rows(self.data["opp_plan"], pairs, np.int64)
        return (
            torch.from_numpy(np.ascontiguousarray(dense)),
            torch.from_numpy(np.ascontiguousarray(ids)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(np.ascontiguousarray(hand)),
            torch.from_numpy(np.ascontiguousarray(root)),
            torch.from_numpy(np.ascontiguousarray(seat)),
            torch.from_numpy(np.ascontiguousarray(opp)),
        )

    def __getitems__(self, indices):
        return self.gather(indices)

    def __getitem__(self, i: int):
        t = self.gather([i])
        return tuple(x[0] for x in t)


class GroupBatchSampler:
    """Yield concatenations of whole groups; never splits a group across batches.

    Groups are `order[starts[i]:starts[i]+lengths[i]]` dataset indices.
    """

    def __init__(self, groups: SibGroups, batch_size: int, shuffle: bool, seed: int = 0):
        self.groups = groups
        self.batch_size = max(int(batch_size), 1)
        self.shuffle = shuffle
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self):
        n_g = len(self.groups)
        perm = np.arange(n_g, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch)
            rng.shuffle(perm)
        self._epoch += 1
        batch: list[np.ndarray] = []
        n = 0
        for gi in perm:
            ln = int(self.groups.lengths[gi])
            st = int(self.groups.starts[gi])
            idxs = self.groups.order[st : st + ln]
            if n + ln > self.batch_size and n > 0:
                yield np.concatenate(batch)
                batch = []
                n = 0
            batch.append(idxs)
            n += ln
        if batch:
            yield np.concatenate(batch)

    def __len__(self) -> int:
        n = self.groups.n_rows
        if n == 0:
            return 0
        return max(1, (n + self.batch_size - 1) // self.batch_size)


class SibStream:
    """Persistent sibling iterator: continues across epochs, wraps and reshuffles a pass."""

    def __init__(self, dataset: SibRowSet, groups: SibGroups, seed: int = 0):
        self.dataset = dataset
        self.groups = groups
        self.seed = int(seed)
        self._pass = 0
        self._gi = 0
        self._perm = np.arange(len(groups), dtype=np.int64)
        if len(groups):
            rng = np.random.default_rng(self.seed)
            rng.shuffle(self._perm)

    def _reshuffle(self) -> None:
        self._pass += 1
        self._gi = 0
        self._perm = np.arange(len(self.groups), dtype=np.int64)
        rng = np.random.default_rng(self.seed + self._pass)
        rng.shuffle(self._perm)

    def take(self, n_rows: int):
        n_rows = max(int(n_rows), 1)
        n_data = len(self.dataset)
        if n_data == 0:
            return self.dataset.gather(np.zeros(0, dtype=np.int64))
        if len(self.groups) == 0:
            start = self._gi
            idxs = (np.arange(n_rows, dtype=np.int64) + start) % n_data
            self._gi = int((start + n_rows) % n_data)
            return self.dataset.gather(idxs)
        parts: list[np.ndarray] = []
        n = 0
        guard = 0
        while n < n_rows and guard < len(self.groups) + 2:
            if self._gi >= len(self._perm):
                self._reshuffle()
                guard += 1
            gi = int(self._perm[self._gi])
            self._gi += 1
            st = int(self.groups.starts[gi])
            ln = int(self.groups.lengths[gi])
            parts.append(self.groups.order[st : st + ln])
            n += ln
        if not parts:
            return self.dataset.gather(np.zeros(0, dtype=np.int64))
        return self.dataset.gather(np.concatenate(parts))


def rank_loss(pred: torch.Tensor, target: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Sum of squared centred errors / sum_g (n_g - 1) over groups of size >= 2.

    A group of 3 has twice the weight of a group of 2. Size-1 groups contribute 0.
    """
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    group_ids = group_ids.reshape(-1)
    if pred.numel() == 0:
        return pred.sum() * 0.0
    n_g = int(group_ids.max().item()) + 1 if group_ids.numel() else 0
    if n_g == 0:
        return pred.sum() * 0.0
    ones = torch.ones_like(pred)
    counts = torch.zeros(n_g, device=pred.device, dtype=pred.dtype)
    counts.scatter_add_(0, group_ids, ones)
    sum_p = torch.zeros(n_g, device=pred.device, dtype=pred.dtype)
    sum_t = torch.zeros(n_g, device=pred.device, dtype=pred.dtype)
    sum_p.scatter_add_(0, group_ids, pred)
    sum_t.scatter_add_(0, group_ids, target)
    safe = counts.clamp_min(1.0)
    mean_p = sum_p / safe
    mean_t = sum_t / safe
    pc = pred - mean_p[group_ids]
    tc = target - mean_t[group_ids]
    sq = (pc - tc) ** 2
    df = (counts - 1.0).clamp_min(0.0)
    denom = df.sum()
    if float(denom.item()) <= 0.0:
        return pred.sum() * 0.0
    return sq.sum() / denom


def within_root_corr(
    pred: np.ndarray,
    target: np.ndarray,
    groups,
) -> float:
    """Pooled within-group correlation: mean cov / sqrt(mean var_p × mean var_t).

    `groups` is a `SibGroups` or a list of index arrays (tests).
    """
    cov_s = var_p = var_t = 0.0
    n = 0
    if isinstance(groups, SibGroups):
        seq = (
            groups.order[int(s) : int(s) + int(ln)]
            for s, ln in zip(groups.starts, groups.lengths)
        )
    else:
        seq = groups
    for g in seq:
        if len(g) < 2:
            continue
        p = np.asarray(pred[g], dtype=np.float64)
        t = np.asarray(target[g], dtype=np.float64)
        p = p - p.mean()
        t = t - t.mean()
        k = p.size - 1
        if k < 1:
            continue
        cov_s += float((p * t).sum() / k)
        var_p += float((p * p).sum() / k)
        var_t += float((t * t).sum() / k)
        n += 1
    if n == 0 or var_p <= 0.0 or var_t <= 0.0:
        return float("nan")
    return (cov_s / n) / ((var_p / n) * (var_t / n)) ** 0.5


def remap_group_ids(roots, seats, opps) -> torch.Tensor:
    """Dense 0..G-1 ids for (root, seat, opp) keys. Vectorised via lexsort."""
    r = roots.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    s = seats.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    o = opps.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    n = r.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=roots.device)
    order = np.lexsort((o, s, r))
    sk_r, sk_s, sk_o = r[order], s[order], o[order]
    new_group = np.empty(n, dtype=np.int64)
    new_group[0] = 0
    if n > 1:
        new_group[1:] = (
            (sk_r[1:] != sk_r[:-1]) | (sk_s[1:] != sk_s[:-1]) | (sk_o[1:] != sk_o[:-1])
        )
    gids = np.empty(n, dtype=np.int64)
    gids[order] = np.cumsum(new_group)
    return torch.from_numpy(gids).to(device=roots.device, dtype=torch.long)


def make_loader(dataset, batch_size: int, shuffle: bool, sampler=None) -> DataLoader:
    kw = dict(num_workers=0, collate_fn=_identity_collate)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **kw)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        **kw,
    )


def eval_sib(
    model,
    dataset: SibRowSet,
    groups: SibGroups,
    device: torch.device,
    residual: bool,
    batch_size: int,
) -> tuple[float, float | None, float | None]:
    """Validation sibling BCE, rank error, within-root corr. Preds stored by dataset index."""
    model.eval()
    n = len(dataset)
    if n == 0:
        return float("nan"), None, None
    pred = np.empty(n, dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    bs = max(int(batch_size), 1)
    with torch.no_grad():
        for start in range(0, n, bs):
            idxs = np.arange(start, min(start + bs, n), dtype=np.int64)
            s_dense, s_ids, s_y, s_hand, _r, _s, _o = dataset.gather(idxs)
            s_dense = s_dense.to(device)
            s_ids = s_ids.to(device)
            s_hand = s_hand.to(device)
            logit = model(s_dense, s_ids, id_dropout=0.0)
            if residual:
                logit = logit + logit_prob_t(s_hand)
            pred[idxs] = torch.sigmoid(logit).detach().cpu().numpy()
            y[idxs] = s_y.numpy()
    level = log_loss(y, pred)
    if len(groups) == 0:
        return level, None, None
    gids = np.full(n, -1, dtype=np.int64)
    for gi, (st, ln) in enumerate(zip(groups.starts, groups.lengths)):
        gids[groups.order[int(st) : int(st) + int(ln)]] = gi
    mask = gids >= 0
    if not mask.any():
        return level, None, within_root_corr(pred, y, groups)
    rank = float(
        rank_loss(
            torch.from_numpy(pred[mask]),
            torch.from_numpy(y[mask]),
            torch.from_numpy(gids[mask]),
        ).item()
    )
    corr = within_root_corr(pred, y, groups)
    return level, rank, corr


def split_by_game(data: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train/val split that depends only on (game_id, seed), not the window.

    is_val(gid) = mix64(gid ^ mix64(seed)) % 10 == 0, so a game that is val in
    one generation stays val when later gens add shards.
    """
    pairs = []
    gids = []
    for s, arr in enumerate(data["game_id"]):
        n = arr.shape[0]
        for r in range(n):
            pairs.append((s, r))
            gids.append(int(arr[r]) & MASK64)
    pairs = np.asarray(pairs, dtype=np.int64)
    gids = np.asarray(gids, dtype=np.uint64)
    mixed = _mix64_u64(gids ^ np.uint64(mix64(int(seed) & MASK64)))
    val_m = (mixed % np.uint64(10)) == np.uint64(0)
    train_m = ~val_m
    if not train_m.any():
        train_m[:] = True
    val_m = ~train_m
    if not val_m.any():
        val_m[0] = True
        train_m[0] = False
    return pairs[train_m], pairs[val_m]


def all_row_pairs(data: dict) -> np.ndarray:
    pairs = []
    for s, arr in enumerate(data["game_id"]):
        n = int(arr.shape[0])
        for r in range(n):
            pairs.append((s, r))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def game_id_set(data: dict) -> set[int]:
    parts = []
    for arr in data["game_id"]:
        u = np.unique(np.asarray(arr, dtype=np.uint64))
        if u.size:
            parts.append(u)
    if not parts:
        return set()
    return {int(x) & MASK64 for x in np.unique(np.concatenate(parts))}


def exclude_game_ids(
    data: dict, pairs: np.ndarray, held: set[int]
) -> tuple[np.ndarray, int]:
    """Drop rows whose game_id is in `held`. Returns (kept pairs, n excluded)."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0 or not held:
        return pairs, 0
    gids = gather_pairs_col(data["game_id"], pairs, np.uint64)
    held_arr = np.fromiter((np.uint64(x & MASK64) for x in held), dtype=np.uint64, count=len(held))
    drop = np.isin(gids, held_arr)
    n_ex = int(drop.sum())
    if n_ex == 0:
        return pairs, 0
    keep = ~drop
    if not keep.any():
        return np.zeros((0, 2), dtype=np.int64), n_ex
    return pairs[keep], n_ex


def refuse_val_data_mismatch(data: dict, other: dict) -> None:
    if other["vocab"] != data["vocab"]:
        raise SystemExit("val-data vocab does not match --data")
    if int(other["layout_version"]) != int(data["layout_version"]):
        raise SystemExit(
            f"val-data layout_version {other['layout_version']} != "
            f"--data layout_version {data['layout_version']}"
        )
    if other["eval"] != data["eval"]:
        raise SystemExit(
            f"val-data eval {other['eval']} != --data eval {data['eval']}"
        )


def collect(data: dict, pairs: np.ndarray, key: str) -> np.ndarray:
    sample = np.asarray(data[key][0])
    dtype = sample.dtype if sample.dtype != object else np.float32
    return gather_memmap_rows(data[key], np.asarray(pairs, dtype=np.int64), dtype)


def mix_targets(label: np.ndarray, search: np.ndarray, w: float) -> np.ndarray:
    y = np.asarray(label, dtype=np.float64)
    sv = np.asarray(search, dtype=np.float64)
    t = y.copy()
    m = np.isfinite(sv)
    t[m] = w * sv[m] + (1.0 - w) * y[m]
    return t.astype(np.float32)


def lambda_targets(
    gid: np.ndarray,
    rnd: np.ndarray,
    seat: np.ndarray,
    label: np.ndarray,
    search: np.ndarray,
    lam: float,
    explored: np.ndarray | None = None,
) -> np.ndarray:
    """Per seat and game, G_T = label, G_t = (1-L)·v_{t+1} + L·G_{t+1}.

    A row with ``explored != 0`` uses its own ``search_value`` as the target
    and as G for earlier rows, so nothing after a random move leaks backwards.
    If that ``search_value`` is not finite, this row and all earlier rows of
    the same game and seat are NaN (dropped from training). With all-zero
    ``explored`` the arithmetic is the same as the no-exploration formula.
    """
    gid = np.asarray(gid)
    rnd = np.asarray(rnd)
    seat = np.asarray(seat)
    label = np.asarray(label, dtype=np.float64)
    search = np.asarray(search, dtype=np.float64)
    n = int(label.shape[0])
    if explored is None:
        explored = np.zeros(n, dtype=np.uint8)
    else:
        explored = np.asarray(explored)
    target = label.copy()
    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        key = (int(gid[i]), int(seat[i]))
        groups.setdefault(key, []).append(i)
    for idxs in groups.values():
        idxs.sort(key=lambda i: (int(rnd[i]), i))
        if not idxs:
            continue
        g = float(label[idxs[-1]])
        target[idxs[-1]] = g
        last_i = idxs[-1]
        if int(explored[last_i]) != 0:
            if not np.isfinite(search[last_i]):
                for j in idxs:
                    target[j] = np.nan
                continue
            g = float(search[last_i])
            target[last_i] = g
        for k in range(len(idxs) - 2, -1, -1):
            i = idxs[k]
            if int(explored[i]) != 0:
                if not np.isfinite(search[i]):
                    for j in idxs[: k + 1]:
                        target[j] = np.nan
                    break
                g = float(search[i])
                target[i] = g
                continue
            v_next = search[idxs[k + 1]]
            if not np.isfinite(v_next):
                g = float(label[i])
                target[i] = g
            else:
                g = (1.0 - lam) * float(v_next) + lam * g
                target[i] = g
    return target.astype(np.float32)


def any_explored(data: dict) -> bool:
    for arr in data.get("explored") or []:
        if np.any(np.asarray(arr) != 0):
            return True
    return False


def refuse_explored_target(data: dict, mode: str) -> None:
    if any_explored(data):
        raise SystemExit(
            f"--target {mode} cannot be used when any row has explored != 0 "
            "(those games are off-policy; use --target lambda)"
        )


def make_targets(data: dict, mode: str, mix_w: float, lam: float) -> list[np.ndarray]:
    out = []
    for s, label in enumerate(data["label"]):
        label = np.asarray(label)
        if mode == "outcome":
            out.append(np.asarray(label, dtype=np.float32))
            continue
        search = np.asarray(data["search_value"][s])
        if mode == "mix":
            out.append(mix_targets(label, search, mix_w))
        elif mode == "lambda":
            ex = data["explored"][s] if "explored" in data else None
            out.append(
                lambda_targets(
                    data["game_id"][s],
                    data["round"][s],
                    data["seat"][s],
                    label,
                    search,
                    lam,
                    explored=ex,
                )
            )
        else:
            raise SystemExit(f"unknown --target {mode}")
    return out


def finite_target_pairs(data: dict, pairs: np.ndarray) -> np.ndarray:
    """Drop rows whose training target is NaN (explored + non-finite search_value)."""
    if pairs.size == 0:
        return pairs
    keep = []
    for s, r in pairs:
        t = data["target"][int(s)][int(r)]
        if np.isfinite(t):
            keep.append((int(s), int(r)))
    if not keep:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(keep, dtype=np.int64)


def outcome_clean_mask(data: dict, pairs: np.ndarray) -> np.ndarray:
    """True where no explored round exists at or after this row in the same game.

    Outcome labels after an off-policy mix draw are not comparable to the
    search's on-policy value; skip those rows (and every earlier row of that
    game) when scoring against the recorded result.
    """
    last_ex: dict[int, int] = {}
    for s, arr in enumerate(data["game_id"]):
        gid = np.asarray(arr)
        rnd = np.asarray(data["round"][s])
        ex = np.asarray(data["explored"][s]) if "explored" in data else np.zeros(len(gid))
        for i in range(int(gid.shape[0])):
            if int(ex[i]) != 0:
                g = int(gid[i]) & MASK64
                r = int(rnd[i])
                prev = last_ex.get(g)
                if prev is None or r > prev:
                    last_ex[g] = r
    n = 0 if pairs.size == 0 else int(pairs.shape[0])
    mask = np.ones(n, dtype=bool)
    for k, (s, r) in enumerate(pairs):
        g = int(np.asarray(data["game_id"][int(s)])[int(r)]) & MASK64
        rnd = int(np.asarray(data["round"][int(s)])[int(r)])
        cut = last_ex.get(g)
        if cut is not None and rnd <= cut:
            mask[k] = False
    return mask


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "logloss": log_loss(y, p),
        "auc": roc_auc(y, p),
        "accuracy": accuracy(y, p),
        "brier": brier(y, p),
    }


def calibration(y: np.ndarray, p: np.ndarray, buckets: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, buckets + 1)
    rows = []
    for i in range(buckets):
        lo, hi = edges[i], edges[i + 1]
        if i + 1 == buckets:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        n = int(m.sum())
        rows.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "n": n,
                "mean_pred": float(p[m].mean()) if n else None,
                "mean_label": float(y[m].mean()) if n else None,
            }
        )
    return rows


def by_round(y: np.ndarray, p: np.ndarray, rounds: np.ndarray, hand: np.ndarray) -> dict:
    bands = {"1-3": (1, 3), "4-6": (4, 6), "7-9": (7, 9), "10+": (10, 10_000)}
    out = {}
    for name, (lo, hi) in bands.items():
        m = (rounds >= lo) & (rounds <= hi)
        if not m.any():
            out[name] = {"n": 0}
            continue
        out[name] = {
            "n": int(m.sum()),
            "net": metrics(y[m], p[m]),
            "hand_eval": metrics(y[m], hand[m]),
        }
    return out


def predict_all(model: ValueNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    ps = []
    with torch.no_grad():
        for dense, ids, _y, hand in loader:
            dense = dense.to(device)
            ids = ids.to(device)
            hand = hand.to(device)
            ps.append(model.predict_proba(dense, ids, hand_eval=hand).cpu().numpy())
    return np.concatenate(ps, axis=0) if ps else np.zeros((0,), dtype=np.float32)


PARITY_LIMIT = 1e-4


class ParityError(Exception):
    pass


def compare_preds(py, rs) -> float:
    py = np.asarray(py, dtype=np.float64).reshape(-1)
    rs = np.asarray(rs, dtype=np.float64).reshape(-1)
    if len(rs) != len(py):
        raise ParityError(f"parity length mismatch: python {len(py)} rust {len(rs)}")
    if len(py) == 0:
        raise ParityError("parity: no rows")
    return float(np.max(np.abs(py - rs)))


def check_parity_ok(py, rs) -> float:
    diff = compare_preds(py, rs)
    if diff > PARITY_LIMIT:
        raise ParityError(f"parity FAIL max abs diff {diff:.6g} (limit {PARITY_LIMIT})")
    return diff


def check_parity_must_fail(py, rs) -> float:
    diff = compare_preds(py, rs)
    if diff <= PARITY_LIMIT:
        raise ParityError("parity check is broken: perturbing a weight did not fail")
    return diff


def shard_eval_version(meta: dict) -> str:
    """Eval that produced `hand_eval.npy`. Missing field is eval_v1 (old shards)."""
    v = meta.get("eval") or meta.get("residual_base")
    if v is None:
        return EVAL_V1
    if not isinstance(v, str) or v not in (EVAL_V1, EVAL_V2):
        raise SystemExit(f"unknown eval version {v!r} (want {EVAL_V1} or {EVAL_V2})")
    return v


def refuse_residual_from_nonresidual(init_is_residual: bool, want_residual: bool, init_path: str) -> None:
    """Like the v1/v2 layout refusal: do not silently convert a plain net into a residual."""
    if want_residual and not init_is_residual:
        raise SystemExit(
            f"--init {init_path} is not a residual net; "
            "retrain from scratch when switching to residual (no --init from a non-residual net)"
        )


def refuse_residual_eval_mismatch(init_base: str, shard_eval: str, init_path: str) -> None:
    if init_base != shard_eval:
        raise SystemExit(
            f"--init {init_path} residual_base {init_base} != shard eval {shard_eval}; "
            "retrain from scratch when switching eval versions"
        )


def perturb_output_bias(model: ValueNet, delta: float = 0.5) -> None:
    """Shift the final logit of every row; does not depend on a live hidden unit."""
    with torch.no_grad():
        model.layers[-1].bias[0] += delta


def refuse_full_view_arch(arch: str, full_view: bool) -> None:
    if not full_view:
        return
    if arch != ARCH_SET:
        raise SystemExit(
            f"--full-view requires --arch set (got {arch}; flat and set2 are refused)"
        )


def make_model(
    vocab_n: int,
    emb: int,
    hidden: list[int],
    layout: int,
    f_card: int,
    f_loc: int,
    arch: str,
    set_unit: int,
    set_loc: int,
    set_hand: int,
    set_pair: int = SET_PAIR_DEFAULT,
) -> ValueNet:
    if layout >= LAYOUT_VERSION_V4 and arch != ARCH_SET:
        raise SystemExit(
            f"layout 4 (full view) requires --arch set (got {arch}; flat and set2 are refused)"
        )
    if arch == ARCH_SET:
        return SetValueNet(
            vocab_n,
            emb,
            hidden,
            layout_version=layout,
            f_card=f_card,
            f_loc=f_loc,
            set_unit=set_unit,
            set_loc=set_loc,
            set_hand=set_hand,
        )
    if arch == ARCH_SET2:
        return SetValueNet2(
            vocab_n,
            emb,
            hidden,
            layout_version=layout,
            f_card=f_card,
            f_loc=f_loc,
            set_unit=set_unit,
            set_loc=set_loc,
            set_hand=set_hand,
            set_pair=set_pair,
        )
    return ValueNet(
        vocab_n,
        emb,
        hidden,
        layout_version=layout,
        f_card=f_card,
        f_loc=f_loc,
    )


MIGRATE_LIMIT = 1e-5


def migrate_v2_v3_selftest() -> float:
    """v2 net on v2 dense vs migrated v3 net on v3 dense: identical outputs."""
    device = torch.device("cpu")
    vocab_n, emb, hidden = 8, 4, [8, 4]
    vocab = [str(i) for i in range(vocab_n)]
    model_v2 = ValueNet(vocab_n, emb, hidden, layout_version=LAYOUT_VERSION_V2)
    rng = np.random.RandomState(1)
    dense_v2 = rng.randn(16, DENSE_LEN_V2).astype(np.float32)
    dense_v3 = dense_v2_to_v3(dense_v2)
    # Non-zero new fields must not change the migrated output (zero W1 cols).
    dense_v3_noise = dense_v3.copy()
    dense_v3_noise[:, 348 + 4] = 0.7
    dense_v3_noise[:, 348 + 5] = -1.2
    dense_v3_noise[:, DENSE_OPP_HAND] = 1.0
    dense_v3_noise[:, DENSE_OPP_HAND + 1] = 0.4
    ids_v2 = rng.randint(0, vocab_n, size=(16, IDS_LEN_V2), dtype=np.int64)
    ids_v3 = ids_v2_to_v3(ids_v2)
    ids_v3_noise = ids_v3.copy()
    ids_v3_noise[:, ID_OPP_HAND] = 3
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        v2_path = tmp / "v2.json"
        export_json(model_v2, vocab, {"test": True}, v2_path)
        model_v3 = load_init(v2_path, vocab_n, emb, hidden, device, LAYOUT_VERSION)
        v1_path = tmp / "v1.json"
        v1_path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "encoding": {"layout_version": LAYOUT_VERSION_V1},
                    "vocab": vocab,
                    "arch": {"emb": emb, "hidden": hidden},
                    "weights": {},
                }
            ),
            encoding="utf-8",
        )
        try:
            load_init(v1_path, vocab_n, emb, hidden, device, LAYOUT_VERSION)
            raise ParityError("selftest broken: v1→v3 init refusal did not fire")
        except SystemExit as e:
            if "retrain from scratch" not in str(e) and "layout v1" not in str(e):
                raise ParityError(str(e)) from e
        try:
            load_init(v2_path, vocab_n, emb, hidden, device, LAYOUT_VERSION_V1)
            raise ParityError("selftest broken: v2→v1 init refusal did not fire")
        except SystemExit as e:
            if "layout" not in str(e):
                raise ParityError(str(e)) from e
    model_v2.eval()
    model_v3.eval()
    with torch.no_grad():
        p2 = model_v2.predict_proba(
            torch.from_numpy(dense_v2), torch.from_numpy(ids_v2)
        ).cpu().numpy()
        p3 = model_v3.predict_proba(
            torch.from_numpy(dense_v3), torch.from_numpy(ids_v3)
        ).cpu().numpy()
        p3n = model_v3.predict_proba(
            torch.from_numpy(dense_v3_noise), torch.from_numpy(ids_v3_noise)
        ).cpu().numpy()
    diff = float(np.max(np.abs(p2 - p3)))
    diff_n = float(np.max(np.abs(p2 - p3n)))
    if diff > MIGRATE_LIMIT:
        raise ParityError(f"v2→v3 migrate max abs diff {diff:.6g} (limit {MIGRATE_LIMIT})")
    if diff_n > MIGRATE_LIMIT:
        raise ParityError(f"v2→v3 migrate with nonzero new cols {diff_n:.6g}")
    return max(diff, diff_n)


def migrate_v2_v3_datagen_selftest() -> float | None:
    """Same check on a few real encoded games. Skips if cargo is missing."""
    cargo = shutil.which("cargo")
    if cargo is None:
        return None
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d2 = tmp / "v2"
        d3 = tmp / "v3"
        for layout, out in ((LAYOUT_VERSION_V2, d2), (LAYOUT_VERSION, d3)):
            cmd = [
                cargo,
                "run",
                "--quiet",
                "--release",
                "--bin",
                "datagen",
                "--",
                "--games",
                "2",
                "--threads",
                "1",
                "--seed",
                "1",
                "--out",
                str(out),
                "--worlds",
                "2",
                "--cands",
                "2",
                "--decks",
                "starter",
                "--layout",
                str(layout),
                "--records",
                "0",
            ]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr)
                raise ParityError(f"datagen --layout {layout} failed with code {proc.returncode}")
        data2 = load_shards(find_shards([d2]))
        data3 = load_shards(find_shards([d3]))
        n = min(int(data2["n"]), int(data3["n"]), 64)
        if n < 2:
            raise ParityError(f"datagen migrate: too few rows {n}")
        dense2 = np.concatenate([np.asarray(a) for a in data2["dense"]], axis=0)[:n]
        dense3 = np.concatenate([np.asarray(a) for a in data3["dense"]], axis=0)[:n]
        ids2 = np.concatenate([np.asarray(a) for a in data2["ids"]], axis=0)[:n]
        ids3 = np.concatenate([np.asarray(a) for a in data3["ids"]], axis=0)[:n]
        mapped = ids_v2_to_v3(ids2)
        # Opp-hand id slots may be filled on v3 (public cards); bags must match.
        if not np.array_equal(mapped[:, :ID_OPP_HAND], ids3[:, :ID_OPP_HAND]):
            raise ParityError("datagen migrate: layout 2/3 own-side ids diverged (same seed)")
        if not np.array_equal(mapped[:, ID_OPP_HAND + 10 :], ids3[:, ID_OPP_HAND + 10 :]):
            raise ParityError("datagen migrate: layout 2/3 bag ids diverged (same seed)")
        vocab = data2["vocab"]
        f_card = int(data2["card_features"].shape[1]) if data2["card_features"] is not None else 0
        f_loc = int(data2["loc_features"].shape[1]) if data2["loc_features"] is not None else 0
        emb, hidden = 8, [16, 8]
        model_v2 = ValueNet(
            len(vocab),
            emb,
            hidden,
            layout_version=LAYOUT_VERSION_V2,
            f_card=f_card,
            f_loc=f_loc,
        )
        model_v2.set_feature_tables(
            data2["card_features"],
            data2["loc_features"],
            data2["card_feat_names"],
            data2["loc_feat_names"],
        )
        v2_path = tmp / "v2.json"
        export_json(model_v2, vocab, {"test": True}, v2_path)
        model_v3 = load_init(v2_path, len(vocab), emb, hidden, device, LAYOUT_VERSION)
        model_v3.set_feature_tables(
            data3["card_features"],
            data3["loc_features"],
            data3["card_feat_names"],
            data3["loc_feat_names"],
        )
        model_v2.eval()
        model_v3.eval()
        with torch.no_grad():
            p2 = model_v2.predict_proba(
                torch.from_numpy(np.asarray(dense2, dtype=np.float32)),
                torch.from_numpy(np.asarray(ids2, dtype=np.int64)),
            ).cpu().numpy()
            p3 = model_v3.predict_proba(
                torch.from_numpy(np.asarray(dense3, dtype=np.float32)),
                torch.from_numpy(np.asarray(ids3, dtype=np.int64)),
            ).cpu().numpy()
        diff = float(np.max(np.abs(p2 - p3)))
        if diff > MIGRATE_LIMIT:
            raise ParityError(
                f"v2→v3 datagen migrate max abs diff {diff:.6g} (limit {MIGRATE_LIMIT})"
            )
        rust_diff = rust_migrated_net_parity(v2_path, model_v3, vocab, dense3, ids3, tmp)
        return max(diff, rust_diff)


def rust_migrated_net_parity(
    v2_path: Path,
    model_v3: ValueNet,
    vocab: list,
    dense3: np.ndarray,
    ids3: np.ndarray,
    tmp: Path,
) -> float:
    """Export the migrated net and compare Python vs Rust netcheck on v3 rows."""
    cargo = shutil.which("cargo")
    if cargo is None:
        return 0.0
    v3_path = tmp / "v3.json"
    export_json(model_v3, vocab, {"migrated_from": str(v2_path)}, v3_path)
    data_dir = tmp / "v3"
    n = int(dense3.shape[0])
    model_v3.eval()
    with torch.no_grad():
        py = model_v3.predict_proba(
            torch.from_numpy(np.asarray(dense3, dtype=np.float32)),
            torch.from_numpy(np.asarray(ids3, dtype=np.int64)),
        ).cpu().numpy()
    cmd = [
        cargo,
        "run",
        "--quiet",
        "--release",
        "--bin",
        "netcheck",
        "--",
        "--net",
        str(v3_path),
        "--data",
        str(data_dir),
        "--rows",
        str(n),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise ParityError(f"netcheck migrated v3 failed with code {proc.returncode}")
    rs = np.array([float(x) for x in proc.stdout.split() if x.strip()], dtype=np.float64)
    diff = compare_preds(py, rs)
    if diff > PARITY_LIMIT:
        raise ParityError(f"migrated v3 rust/python max abs diff {diff:.6g}")
    return diff


def _selftest_parity_model(model: ValueNet, dense: np.ndarray, ids: np.ndarray, tag: str) -> tuple[float, float]:
    """Unperturbed match, length-mismatch fail, bias perturb fail, restore."""
    with torch.no_grad():
        py = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    rs = py.copy()
    d1 = check_parity_ok(py, rs)
    try:
        compare_preds(py, rs[: max(len(rs) - 1, 0)])
        raise ParityError(f"selftest {tag} broken: length mismatch did not fail")
    except ParityError as e:
        if "length mismatch" not in str(e):
            raise
    perturb_output_bias(model, 0.5)
    with torch.no_grad():
        py2 = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    d2 = check_parity_must_fail(py2, rs)
    perturb_output_bias(model, -0.5)
    with torch.no_grad():
        py3 = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    check_parity_ok(py3, rs)
    return d1, d2


def selftest() -> None:
    """Prove unperturbed preds match and a bias perturb is detected, without cargo."""
    rng = np.random.RandomState(0)
    dense = rng.randn(16, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(16, IDS_LEN), dtype=np.int64)
    model = ValueNet(8, 4, [8, 4])
    d1, d2 = _selftest_parity_model(model, dense, ids, "flat")
    set_model = SetValueNet(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8)
    d1s, d2s = _selftest_parity_model(set_model, dense, ids, "set")
    set2_model = SetValueNet2(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8, set_pair=8)
    d1s2, d2s2 = _selftest_parity_model(set2_model, dense, ids, "set2")

    y = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    sv = np.array([0.4, 0.6, 0.8], dtype=np.float64)
    gid = np.array([7, 7, 7])
    rnd = np.array([1, 2, 3])
    seat = np.array([0, 0, 0])
    mix = mix_targets(y, sv, 0.5)
    if not np.allclose(mix, [0.7, 0.8, 0.9], atol=1e-6):
        raise ParityError(f"selftest mix_targets {mix}")
    nan_sv = np.array([np.nan, 0.6, np.nan], dtype=np.float64)
    mix_nan = mix_targets(y, nan_sv, 0.5)
    if not np.allclose(mix_nan, [1.0, 0.8, 1.0], atol=1e-6):
        raise ParityError(f"selftest mix nan fallback {mix_nan}")
    lam = lambda_targets(gid, rnd, seat, y, sv, 0.75)
    # G_2 = 1; G_1 = 0.25*0.8 + 0.75*1 = 0.95; G_0 = 0.25*0.6 + 0.75*0.95 = 0.8625
    if not np.allclose(lam, [0.8625, 0.95, 1.0], atol=1e-6):
        raise ParityError(f"selftest lambda_targets {lam}")
    hand = np.full((16,), 0.5, dtype=np.float32)
    for tag, m in (("flat", model), ("set", set_model), ("set2", set2_model)):
        m.residual = True
        m.zero_last_layer()
        with torch.no_grad():
            z = m.forward(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
            pr = m.predict_proba(
                torch.from_numpy(dense),
                torch.from_numpy(ids),
                hand_eval=torch.from_numpy(hand),
            ).cpu().numpy()
        if float(np.max(np.abs(z))) > 1e-5:
            raise ParityError(
                f"selftest {tag} residual zero last layer logit {float(np.max(np.abs(z)))}"
            )
        if float(np.max(np.abs(pr - 0.5))) > 1e-5:
            raise ParityError(f"selftest {tag} residual equals hand_eval {pr[:3]}")
        m.residual = False
    try:
        refuse_residual_from_nonresidual(False, True, "nets/gen0.json")
        raise ParityError("selftest broken: residual init refusal did not fire")
    except SystemExit as e:
        if "not a residual net" not in str(e):
            raise ParityError(str(e)) from e
    refuse_residual_from_nonresidual(True, True, "nets/res.json")
    refuse_residual_from_nonresidual(False, False, "nets/gen0.json")
    refuse_residual_eval_mismatch("eval_v1", "eval_v1", "nets/res.json")
    try:
        refuse_residual_eval_mismatch("eval_v1", "eval_v2", "nets/res.json")
        raise ParityError("selftest broken: residual_base mismatch refusal did not fire")
    except SystemExit as e:
        if "residual_base" not in str(e):
            raise ParityError(str(e)) from e
    if shard_eval_version({}) != EVAL_V1 or shard_eval_version({"eval": "eval_v2"}) != EVAL_V2:
        raise ParityError("selftest shard_eval_version")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        vocab = [str(i) for i in range(8)]
        flat_path = tmp / "flat.json"
        set_path = tmp / "set.json"
        set2_path = tmp / "set2.json"
        export_json(ValueNet(8, 4, [8, 4]), vocab, {"test": True}, flat_path)
        export_json(
            SetValueNet(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8),
            vocab,
            {"test": True},
            set_path,
        )
        export_json(
            SetValueNet2(8, 4, [8, 4], set_unit=8, set_loc=8, set_hand=8, set_pair=8),
            vocab,
            {"test": True},
            set2_path,
        )
        flat_obj = json.loads(flat_path.read_text(encoding="utf-8"))
        if "kind" in flat_obj.get("arch", {}):
            raise ParityError("selftest broken: flat export wrote arch.kind")
        set_obj = json.loads(set_path.read_text(encoding="utf-8"))
        if parse_arch_kind(set_obj.get("arch")) != ARCH_SET:
            raise ParityError("selftest broken: set export missing arch.kind")
        set2_obj = json.loads(set2_path.read_text(encoding="utf-8"))
        if parse_arch_kind(set2_obj.get("arch")) != ARCH_SET2:
            raise ParityError("selftest broken: set2 export missing arch.kind")
        if "rho" not in set2_obj.get("weights", {}):
            raise ParityError("selftest broken: set2 export missing weights.rho")
        try:
            load_init(flat_path, 8, 4, [8, 4], torch.device("cpu"), LAYOUT_VERSION, kind=ARCH_SET)
            raise ParityError("selftest broken: flat→set init refusal did not fire")
        except SystemExit as e:
            if "do not mix architectures" not in str(e):
                raise ParityError(str(e)) from e
        try:
            load_init(set_path, 8, 4, [8, 4], torch.device("cpu"), LAYOUT_VERSION, kind=ARCH_FLAT)
            raise ParityError("selftest broken: set→flat init refusal did not fire")
        except SystemExit as e:
            if "do not mix architectures" not in str(e):
                raise ParityError(str(e)) from e
        try:
            load_init(
                set_path,
                8,
                4,
                [8, 4],
                torch.device("cpu"),
                LAYOUT_VERSION,
                kind=ARCH_SET2,
                set_unit=8,
                set_loc=8,
                set_hand=8,
                set_pair=8,
            )
            raise ParityError("selftest broken: set→set2 init refusal did not fire")
        except SystemExit as e:
            if "do not mix architectures" not in str(e):
                raise ParityError(str(e)) from e
        loaded_set = load_init(
            set_path,
            8,
            4,
            [8, 4],
            torch.device("cpu"),
            LAYOUT_VERSION,
            kind=ARCH_SET,
            set_unit=8,
            set_loc=8,
            set_hand=8,
        )
        if not isinstance(loaded_set, SetValueNet) or isinstance(loaded_set, SetValueNet2):
            raise ParityError("selftest broken: load_init set did not return SetValueNet")
        loaded_set2 = load_init(
            set2_path,
            8,
            4,
            [8, 4],
            torch.device("cpu"),
            LAYOUT_VERSION,
            kind=ARCH_SET2,
            set_unit=8,
            set_loc=8,
            set_hand=8,
            set_pair=8,
        )
        if not isinstance(loaded_set2, SetValueNet2):
            raise ParityError("selftest broken: load_init set2 did not return SetValueNet2")
        l4 = SetValueNet(
            8, 4, [8, 4], layout_version=LAYOUT_VERSION_V4, set_unit=8, set_loc=8, set_hand=8
        )
        if l4.omega is not None:
            raise ParityError("selftest broken: layout-4 set net still has omega")
        if l4.emb_opp_deck is None:
            raise ParityError("selftest broken: layout-4 set net missing emb_opp_deck")
        l4_path = tmp / "set_l4.json"
        export_json(l4, vocab, {"test": True}, l4_path)
        l4_obj = json.loads(l4_path.read_text(encoding="utf-8"))
        if int(l4_obj["encoding"]["layout_version"]) != 4:
            raise ParityError("selftest broken: layout-4 export layout_version")
        if "emb_opp_deck" not in l4_obj["weights"]:
            raise ParityError("selftest broken: layout-4 export missing emb_opp_deck")
        if "omega" in l4_obj["weights"]:
            raise ParityError("selftest broken: layout-4 export wrote omega")
        try:
            load_init(
                set_path,
                8,
                4,
                [8, 4],
                torch.device("cpu"),
                LAYOUT_VERSION_V4,
                kind=ARCH_SET,
                set_unit=8,
                set_loc=8,
                set_hand=8,
            )
            raise ParityError("selftest broken: v3→v4 init refusal did not fire")
        except SystemExit as e:
            if "another layout" not in str(e) and "layout v" not in str(e):
                raise ParityError(str(e)) from e
        try:
            ValueNet(8, 4, [8, 4], layout_version=LAYOUT_VERSION_V4)
            raise ParityError("selftest broken: flat layout 4 did not refuse")
        except ValueError as e:
            if "flat" not in str(e):
                raise ParityError(str(e)) from e
        try:
            SetValueNet2(
                8,
                4,
                [8, 4],
                layout_version=LAYOUT_VERSION_V4,
                set_unit=8,
                set_loc=8,
                set_hand=8,
                set_pair=8,
            )
            raise ParityError("selftest broken: set2 layout 4 did not refuse")
        except ValueError as e:
            if "set2" not in str(e):
                raise ParityError(str(e)) from e
    _full_view_selftest()
    mig = migrate_v2_v3_selftest()
    cargo_mig = migrate_v2_v3_datagen_selftest()
    extra = f"  v2→v3 max abs diff {mig:.3e}"
    if cargo_mig is not None:
        extra += f"  datagen {cargo_mig:.3e}"
    print(
        f"selftest ok  unperturbed diff {d1:.3e}  perturbed-bias diff {d2:.3e}  "
        f"set unperturbed {d1s:.3e}  set perturbed-bias {d2s:.3e}  "
        f"set2 unperturbed {d1s2:.3e}  set2 perturbed-bias {d2s2:.3e}  "
        f"mix/lambda/residual/full-view ok{extra}"
    )


def _full_view_selftest() -> None:
    """Join property, partner index, unpaired drop, game-level split, sabotage."""
    n = 8
    rng = np.random.RandomState(1)
    dense = rng.randn(n, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(n, IDS_LEN), dtype=np.int64)
    # Two games × two seats × two rounds, plus one unpaired row.
    gid = np.array([10, 10, 10, 10, 11, 11, 11, 11], dtype=np.uint64)
    rnd = np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int32)
    seat = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    # Duplicate last as unpaired extra with unique (gid, round, seat) already used
    # — instead append a lonely seat-0 round of game 12.
    gid = np.concatenate([gid, np.array([12], dtype=np.uint64)])
    rnd = np.concatenate([rnd, np.array([1], dtype=np.int32)])
    seat = np.concatenate([seat, np.array([0], dtype=np.int32)])
    dense = np.concatenate([dense, rng.randn(1, DENSE_LEN).astype(np.float32)], axis=0)
    ids = np.concatenate([ids, rng.randint(0, 8, size=(1, IDS_LEN), dtype=np.int64)], axis=0)
    data = {
        "dense": [dense],
        "ids": [ids],
        "game_id": [gid],
        "round": [rnd],
        "seat": [seat],
        "label": [np.zeros(len(gid), dtype=np.float32)],
        "hand_eval": [np.full(len(gid), 0.5, dtype=np.float32)],
        "target": [np.zeros(len(gid), dtype=np.float32)],
    }
    partners, n_drop = build_partner_index(data)
    if n_drop != 1:
        raise ParityError(f"selftest partner drop {n_drop}")
    if int(partners[0][0]) != 1 or int(partners[0][1]) != 0:
        raise ParityError("selftest partner of seat 0 round 1")
    if int(partners[0][-1]) != -1:
        raise ParityError("selftest unpaired last row")
    all_p = all_row_pairs(data)
    kept = paired_pairs(all_p, partners)
    if len(kept) != 8:
        raise ParityError(f"selftest paired_pairs {len(kept)}")
    ds = FullViewRowSet(data, kept, partners)
    d0, i0, _, _ = ds[0]
    j_dense, j_ids = join_layout4(dense[0], ids[0], dense[1], ids[1])
    if not np.array_equal(d0.numpy(), j_dense) or not np.array_equal(i0.numpy(), j_ids):
        raise ParityError("selftest FullViewRowSet join mismatch")
    if j_dense.shape != (DENSE_LEN_V4,) or j_ids.shape != (IDS_LEN_V4,):
        raise ParityError("selftest join_layout4 shape")
    # Sabotage: join with the other seat's next round. Must differ.
    sab_d, sab_i = join_layout4(dense[0], ids[0], dense[3], ids[3])
    if np.array_equal(sab_d, j_dense) and np.array_equal(sab_i, j_ids):
        raise ParityError("selftest sabotage join matched the true partner")
    train, val = split_by_game(data, seed=0)
    train_g = {int(gid[int(r)]) & MASK64 for _, r in train}
    val_g = {int(gid[int(r)]) & MASK64 for _, r in val}
    if train_g & val_g:
        raise ParityError(f"selftest split mixed seats of a game: {train_g & val_g}")
    for g in set(int(x) & MASK64 for x in gid):
        seats_train = {(int(seat[int(r)]), int(rnd[int(r)])) for s, r in train if int(gid[int(r)]) & MASK64 == g}
        seats_val = {(int(seat[int(r)]), int(rnd[int(r)])) for s, r in val if int(gid[int(r)]) & MASK64 == g}
        if seats_train and seats_val:
            raise ParityError(f"selftest game {g} split across train/val")
    try:
        refuse_full_view_arch(ARCH_FLAT, True)
        raise ParityError("selftest broken: full-view flat refusal did not fire")
    except SystemExit as e:
        if "arch set" not in str(e):
            raise ParityError(str(e)) from e
    try:
        refuse_full_view_arch(ARCH_SET2, True)
        raise ParityError("selftest broken: full-view set2 refusal did not fire")
    except SystemExit as e:
        if "arch set" not in str(e):
            raise ParityError(str(e)) from e
    refuse_full_view_arch(ARCH_SET, True)
    refuse_full_view_arch(ARCH_FLAT, False)


def first_rows(data_dir: Path, n: int):
    shards = find_shards([data_dir])
    dense = []
    ids = []
    hand = []
    got = 0
    for sh in shards:
        d = np.load(sh / "dense.npy", mmap_mode="r")
        i = np.load(sh / "ids.npy", mmap_mode="r")
        h = np.load(sh / "hand_eval.npy", mmap_mode="r")
        take = min(n - got, d.shape[0])
        dense.append(np.asarray(d[:take]))
        ids.append(np.asarray(i[:take]))
        hand.append(np.asarray(h[:take]))
        got += take
        if got >= n:
            break
    return (
        np.concatenate(dense, axis=0),
        np.concatenate(ids, axis=0),
        np.concatenate(hand, axis=0),
    )


def first_rows_joined(data_dir: Path, n: int):
    """Join layout-3 shard rows into layout 4, skipping unpaired, up to n rows."""
    shards = find_shards([data_dir])
    data = load_shards(shards)
    partners, _ = build_partner_index(data)
    dense = []
    ids = []
    hand = []
    got = 0
    for s in range(data["n_shards"]):
        p = partners[s]
        n_s = int(data["dense"][s].shape[0])
        for r in range(n_s):
            pr = int(p[r])
            if pr < 0:
                continue
            d, i = join_layout4(
                data["dense"][s][r],
                data["ids"][s][r],
                data["dense"][s][pr],
                data["ids"][s][pr],
            )
            dense.append(d)
            ids.append(i)
            hand.append(float(data["hand_eval"][s][r]))
            got += 1
            if got >= n:
                break
        if got >= n:
            break
    if not dense:
        raise SystemExit(f"no paired layout-3 rows in {data_dir}")
    return (
        np.stack(dense, axis=0),
        np.stack(ids, axis=0),
        np.asarray(hand, dtype=np.float32),
    )


def parity_check(
    net_path: Path,
    data_dir: Path,
    model: ValueNet,
    device: torch.device,
    rows: int = 2000,
    full_view: bool = False,
) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        print("cargo not on PATH; skipping Rust/Python parity check")
        return
    if full_view or int(getattr(model, "layout_version", LAYOUT_VERSION)) >= LAYOUT_VERSION_V4:
        dense, ids, hand = first_rows_joined(data_dir, rows)
    else:
        dense, ids, hand = first_rows(data_dir, rows)
    model.eval()
    with torch.no_grad():
        py = model.predict_proba(
            torch.from_numpy(dense).to(device),
            torch.from_numpy(ids.astype(np.int64)).to(device),
            hand_eval=torch.from_numpy(hand.astype(np.float32)).to(device),
        ).cpu().numpy()
    cmd = [
        cargo,
        "run",
        "--quiet",
        "--release",
        "--bin",
        "netcheck",
        "--",
        "--net",
        str(net_path),
        "--data",
        str(data_dir),
        "--rows",
        str(len(py)),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(f"netcheck failed with code {proc.returncode}")
    rs = np.array([float(x) for x in proc.stdout.split() if x.strip()], dtype=np.float64)
    try:
        diff = check_parity_ok(py, rs)
    except ParityError as e:
        raise SystemExit(str(e)) from e
    print(f"parity ok  max abs diff {diff:.3e}  rows {len(py)}")

    # Honesty: perturb the output bias so every row moves, even if hidden unit 0 is dead.
    perturb_output_bias(model, 0.5)
    with torch.no_grad():
        py2 = model.predict_proba(
            torch.from_numpy(dense).to(device),
            torch.from_numpy(ids.astype(np.int64)).to(device),
            hand_eval=torch.from_numpy(hand.astype(np.float32)).to(device),
        ).cpu().numpy()
    perturb_output_bias(model, -0.5)
    try:
        diff2 = check_parity_must_fail(py2, rs)
    except ParityError as e:
        raise SystemExit(str(e)) from e
    print(f"parity perturb-check ok  (diff rose to {diff2:.3e})")


def rss_suffix() -> str:
    """Linux RSS figure; omitted on Windows where `resource` is missing."""
    try:
        import resource as _resource

        rss_mb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return f"  max_rss_mb {rss_mb:.1f}"
    except Exception:
        return ""


def fmt_row(name: str, m: dict) -> str:
    auc = m["auc"]
    if auc is None or (isinstance(auc, float) and auc != auc):
        auc_s = "  n/a "
    else:
        auc_s = f"{auc:.4f}"
    return (
        f"{name:<12}  logloss {m['logloss']:.4f}  auc {auc_s}  "
        f"acc {m['accuracy']:.4f}  brier {m['brier']:.4f}"
    )


def fmt_cal(rows: list[dict]) -> str:
    parts = []
    for r in rows:
        if not r["n"]:
            continue
        parts.append(
            f"[{r['lo']:.1f}-{r['hi']:.1f}] n={r['n']} pred={r['mean_pred']:.3f} actual={r['mean_label']:.3f}"
        )
    return "  ".join(parts) if parts else "(empty)"


def jsonable(obj):
    """JSON has no NaN/Inf; serde_json refuses them in net.json."""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return x
    return obj


def subset_report(y: np.ndarray, p: np.ndarray, mask: np.ndarray, min_n: int = 8) -> dict | None:
    n = int(mask.sum())
    if n < min_n:
        return None
    m = metrics(y[mask], p[mask])
    m["n"] = n
    m["calibration"] = calibration(y[mask], p[mask])
    return jsonable(m)


def origin_reports(data: dict, pairs: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    if not data.get("has_origin"):
        return {}
    own = collect(data, pairs, "deck_origin").astype(np.int64)
    opp = collect(data, pairs, "opp_origin").astype(np.int64)
    pkg = collect(data, pairs, "package_assembled").astype(np.int64)
    by_own = {}
    for i, name in enumerate(ORIGIN_NAMES):
        row = subset_report(y, p, own == i)
        if row:
            by_own[name] = row
            print(fmt_row(f"own {name}", row) + f"  n={row['n']}")
            print(f"  cal {fmt_cal(row['calibration'])}")
    by_pair = {}
    for i, a in enumerate(ORIGIN_NAMES):
        for j, b in enumerate(ORIGIN_NAMES):
            row = subset_report(y, p, (own == i) & (opp == j))
            if row:
                key = f"{a}-{b}"
                by_pair[key] = row
                print(fmt_row(f"pair {key}", row) + f"  n={row['n']}")
                print(f"  cal {fmt_cal(row['calibration'])}")
    themed = {}
    is_themed = own == 2
    for flag, label in ((1, "assembled"), (0, "not_assembled")):
        row = subset_report(y, p, is_themed & (pkg == flag))
        if row:
            themed[label] = row
            print(fmt_row(f"themed {label}", row) + f"  n={row['n']}")
            print(f"  cal {fmt_cal(row['calibration'])}")
    return {"by_origin": by_own, "by_matchup": by_pair, "themed_package": themed}


def apply_init_arch_defaults(args) -> None:
    """Copy arch / emb / hidden / set_* from --init so a set residual net loads without extra flags."""
    if not args.init:
        return
    path = Path(args.init)
    obj = json.loads(path.read_text(encoding="utf-8"))
    arch = obj.get("arch") or {}
    args.arch = parse_arch_kind(arch)
    args.emb = int(arch["emb"])
    args.hidden = ",".join(str(int(x)) for x in arch["hidden"])
    if "set_unit" in arch:
        args.set_unit = int(arch["set_unit"])
    if "set_loc" in arch:
        args.set_loc = int(arch["set_loc"])
    if "set_hand" in arch:
        args.set_hand = int(arch["set_hand"])
    if "set_pair" in arch:
        args.set_pair = int(arch["set_pair"])
    print(
        f"init {path}: arch {args.arch} emb {args.emb} hidden {args.hidden}"
        + (
            f" set_unit={args.set_unit} set_loc={args.set_loc} set_hand={args.set_hand}"
            if is_set_kind(args.arch)
            else ""
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="prove parity ok/fail branches without cargo")
    ap.add_argument("--data", nargs="+")
    ap.add_argument(
        "--val-data",
        nargs="+",
        default=None,
        metavar="DIR",
        help="frozen held-out shards; scored after training, not used for early stopping",
    )
    ap.add_argument("--out")
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--finetune-lr",
        type=float,
        default=None,
        help="learning rate when --init is set (overrides --lr)",
    )
    ap.add_argument("--emb", type=int, default=16)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument(
        "--arch",
        choices=(ARCH_FLAT, ARCH_SET, ARCH_SET2),
        default=ARCH_FLAT,
        help="value-net architecture (default flat; set = Deep Sets; set2 = pairwise ρ + max)",
    )
    ap.add_argument(
        "--set-unit",
        type=int,
        default=SET_UNIT_DEFAULT,
        help=f"set-arch unit encoder width φ (default {SET_UNIT_DEFAULT})",
    )
    ap.add_argument(
        "--set-loc",
        type=int,
        default=SET_LOC_DEFAULT,
        help=f"set-arch location encoder width ψ (default {SET_LOC_DEFAULT})",
    )
    ap.add_argument(
        "--set-hand",
        type=int,
        default=SET_HAND_DEFAULT,
        help=f"set-arch hand encoder width χ/ω (default {SET_HAND_DEFAULT})",
    )
    ap.add_argument(
        "--set-pair",
        type=int,
        default=SET_PAIR_DEFAULT,
        help=f"set2 pairwise ρ width (default {SET_PAIR_DEFAULT})",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--id-dropout",
        type=float,
        default=0.2,
        help="replace slot ids with <unknown> this often (v2/v3; features still applied)",
    )
    ap.add_argument(
        "--target",
        choices=("outcome", "mix", "lambda"),
        default="outcome",
        help="training label: game outcome, mix with search_value, or TD-lambda (default outcome)",
    )
    ap.add_argument(
        "--mix",
        type=float,
        default=0.5,
        metavar="W",
        help="mix target W·search_value + (1-W)·label (default 0.5)",
    )
    ap.add_argument(
        "--lambda",
        dest="td_lambda",
        type=float,
        default=0.75,
        metavar="L",
        help="TD-lambda: G_t = (1-L)·v_{t+1} + L·G_{t+1} (default 0.75)",
    )
    ap.add_argument(
        "--residual",
        action="store_true",
        help="train a residual on logit(hand_eval); last layer starts at 0",
    )
    ap.add_argument(
        "--full-view",
        action="store_true",
        help="join each layout-3 row with the other seat of the same game/round into layout 4 (set arch only)",
    )
    ap.add_argument(
        "--siblings",
        action="store_true",
        help="train on sib_*.npy next to the shards (level + rank losses)",
    )
    ap.add_argument(
        "--sib-level",
        type=float,
        default=1.0,
        metavar="W1",
        help="weight on sibling BCE vs search target (default 1.0; only with --siblings)",
    )
    ap.add_argument(
        "--sib-rank",
        type=float,
        default=5.0,
        metavar="W2",
        help="weight on sibling within-root rank MSE (default 5.0; only with --siblings)",
    )
    ap.add_argument(
        "--sib-ratio",
        type=float,
        default=1.0,
        metavar="R",
        help="sibling rows per normal row in each step (default 1.0; stream continues across epochs)",
    )
    ap.add_argument(
        "--sib-data",
        nargs="+",
        default=None,
        metavar="DIR",
        help="extra dirs that supply only sibling rows (their normal rows are excluded from the normal loss)",
    )
    ap.add_argument(
        "--distill",
        nargs="+",
        default=None,
        metavar="NET",
        help="teacher net.json files; train targets move towards the sigmoid of their mean logit",
    )
    ap.add_argument(
        "--distill-w",
        type=float,
        default=0.5,
        metavar="W",
        help="teacher share of the normal-row target, 0..1 (default 0.5; only with --distill)",
    )
    ap.add_argument(
        "--distill-sib-w",
        type=float,
        default=0.5,
        metavar="W",
        help="teacher share of the sibling-row target, 0..1 (default 0.5; only with --distill)",
    )
    args = ap.parse_args()
    for w in (args.distill_w, args.distill_sib_w):
        if not 0.0 <= w <= 1.0:
            ap.error("--distill-w and --distill-sib-w must be in [0, 1]")
    if args.sib_data:
        args.siblings = True
    apply_init_arch_defaults(args)
    if args.selftest:
        try:
            selftest()
        except ParityError as e:
            raise SystemExit(str(e)) from e
        return
    if not args.data or not args.out:
        ap.error("--data and --out are required")

    hidden = [int(x) for x in args.hidden.split(",") if x.strip()]
    lr = args.lr
    if args.init is not None and args.finetune_lr is not None:
        lr = args.finetune_lr
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device.startswith("cuda") and device.type != "cuda":
        print("cuda not available; using cpu")
        device = torch.device("cpu")

    data_dirs = [Path(d) for d in args.data]
    shards = find_shards(data_dirs)
    data = load_shards(shards)
    if args.target in ("outcome", "mix"):
        refuse_explored_target(data, args.target)
    data["target"] = make_targets(data, args.target, args.mix, args.td_lambda)
    vocab = data["vocab"]
    shard_layout = int(data["layout_version"])
    full_view = bool(args.full_view)
    if full_view:
        if shard_layout != LAYOUT_VERSION:
            raise SystemExit(
                f"--full-view needs layout-3 shards (got layout {shard_layout})"
            )
        refuse_full_view_arch(parse_arch_kind({"kind": args.arch}), True)
        layout = LAYOUT_VERSION_V4
    else:
        layout = shard_layout
    partners = None
    if full_view:
        partners, n_unpaired = build_partner_index(data)
        print(f"full-view join: dropped {n_unpaired} unpaired layout-3 rows")
    train_pairs, val_pairs = split_by_game(data, seed=args.seed)
    n_train_all = len(train_pairs)
    train_pairs = finite_target_pairs(data, train_pairs)
    n_drop = n_train_all - len(train_pairs)
    if n_drop:
        print(f"dropped {n_drop} train rows with non-finite lambda targets after exploration")
    if len(train_pairs) == 0:
        raise SystemExit("no training rows left after dropping non-finite lambda targets")
    if partners is not None:
        n_before = len(train_pairs)
        train_pairs = paired_pairs(train_pairs, partners)
        val_pairs = paired_pairs(val_pairs, partners)
        n_join_drop = n_before - len(train_pairs)
        if n_join_drop:
            print(f"full-view: dropped {n_join_drop} unpaired train rows after split")
        if len(train_pairs) == 0:
            raise SystemExit("no training rows left after full-view partner join")
    val_fixed = None
    val_fixed_dirs: list[Path] = []
    if args.val_data:
        val_fixed_dirs = [Path(d) for d in args.val_data]
        val_fixed = load_shards(find_shards(val_fixed_dirs))
        refuse_val_data_mismatch(data, val_fixed)
        if args.target in ("outcome", "mix"):
            refuse_explored_target(val_fixed, args.target)
        held = game_id_set(val_fixed)
        train_pairs, n_excl = exclude_game_ids(data, train_pairs, held)
        print(f"excluded {n_excl} train rows overlapping --val-data by game_id")
        if len(train_pairs) == 0:
            raise SystemExit("no training rows left after excluding --val-data game_ids")
        val_fixed["target"] = make_targets(val_fixed, "outcome", args.mix, args.td_lambda)
    vf_partners = None
    if full_view and val_fixed is not None:
        vf_partners, vf_unpaired = build_partner_index(val_fixed)
        print(f"full-view val-data join: dropped {vf_unpaired} unpaired rows")
    f_card = int(data["card_features"].shape[1]) if data["card_features"] is not None else 0
    f_loc = int(data["loc_features"].shape[1]) if data["loc_features"] is not None else 0
    id_dropout = float(args.id_dropout) if uses_features(shard_layout) else 0.0
    arch = parse_arch_kind({"kind": args.arch})
    refuse_full_view_arch(arch, full_view)
    print(
        f"rows {data['n']}  shards {data['n_shards']}  vocab {len(vocab)}  "
        f"layout v{layout}  F_card {f_card}  F_loc {f_loc}  "
        f"train {len(train_pairs)}  val {len(val_pairs)}  device {device}  lr {lr}"
        + ("  (finetune)" if args.init is not None else "")
        + f"  target {args.target}"
        + (f" mix={args.mix}" if args.target == "mix" else "")
        + (f" lambda={args.td_lambda}" if args.target == "lambda" else "")
        + ("  residual" if args.residual else "")
        + f"  arch {arch}"
        + (
            f"  set_unit={args.set_unit} set_loc={args.set_loc} set_hand={args.set_hand}"
            + (f" set_pair={args.set_pair}" if arch == ARCH_SET2 else "")
            if is_set_kind(arch)
            else ""
        )
        + ("  full-view" if full_view else "")
        + (
            f"  siblings level={args.sib_level} rank={args.sib_rank} ratio={args.sib_ratio}"
            if args.siblings
            else ""
        )
    )

    init_residual = False
    if args.init:
        model = load_init(
            Path(args.init),
            len(vocab),
            args.emb,
            hidden,
            device,
            layout,
            kind=arch,
            set_unit=args.set_unit,
            set_loc=args.set_loc,
            set_hand=args.set_hand,
            set_pair=args.set_pair,
        )
        init_residual = bool(model.residual)
        refuse_residual_from_nonresidual(init_residual, bool(args.residual), args.init)
    else:
        model = make_model(
            len(vocab),
            args.emb,
            hidden,
            layout,
            f_card,
            f_loc,
            arch,
            args.set_unit,
            args.set_loc,
            args.set_hand,
            args.set_pair,
        ).to(device)
    residual = bool(args.residual or init_residual)
    model.residual = residual
    if residual:
        shard_eval = data["eval"]
        if args.init:
            refuse_residual_eval_mismatch(
                getattr(model, "residual_base", None) or EVAL_V1,
                shard_eval,
                args.init,
            )
        model.residual_base = shard_eval
    if residual and not init_residual:
        model.zero_last_layer()
    if uses_features(layout):
        model.set_feature_tables(
            data["card_features"],
            data["loc_features"],
            data["card_feat_names"],
            data["loc_feat_names"],
        )
        model.to(device)
    n_params = n_parameters(model)
    print(f"params {n_params}")

    train_loader = make_loader(
        make_rowset(data, train_pairs, partners), args.batch, shuffle=True
    )
    val_loader = make_loader(
        make_rowset(data, val_pairs, partners), args.batch, shuffle=False
    )
    sib = None
    sib_stream = None
    sib_val_set = None
    sib_val_groups = None
    sib_w1 = float(args.sib_level)
    sib_w2 = float(args.sib_rank)
    sib_ratio = float(args.sib_ratio)
    sib_data_dirs: list[Path] = [Path(d) for d in (args.sib_data or [])]
    if args.siblings:
        if shard_layout != LAYOUT_VERSION:
            raise SystemExit(
                f"--siblings needs layout-3 shards (got layout {shard_layout}; "
                "sib_*.npy are always layout 3)"
            )
        sib_paths = find_sib_shards(data_dirs + sib_data_dirs)
        sib = load_sib_shards(sib_paths)
        if sib.get("vocab") is not None and sib["vocab"] != vocab:
            raise SystemExit("sibling shard vocab does not match --data")
        if sib.get("eval") is not None and sib["eval"] != data["eval"]:
            raise SystemExit(
                f"sibling shard eval {sib['eval']} != --data eval {data['eval']}"
            )
        sib_partners = None
        if full_view:
            sib_partners, sib_unpaired = build_sib_partner_index(sib)
            print(f"sibling full-view join: dropped {sib_unpaired} unpaired leaf rows")
        nt = sib_nonterminal_pairs(sib)
        if sib_partners is not None:
            nt = paired_pairs(nt, sib_partners)
        sib_train_pairs, sib_val_pairs = split_pairs_by_game(sib, nt, seed=args.seed)
        if args.val_data:
            held = game_id_set(val_fixed) if val_fixed is not None else set()
            sib_train_pairs, n_s_ex = exclude_game_ids(sib, sib_train_pairs, held)
            if n_s_ex:
                print(f"excluded {n_s_ex} sibling train rows overlapping --val-data")
        if len(sib_train_pairs) == 0:
            raise SystemExit("--siblings: no non-terminal train rows after split")
        sib_train_groups = group_sib_pairs(sib, sib_train_pairs)
        sib_val_groups = group_sib_pairs(sib, sib_val_pairs)
        sib_train_set = SibRowSet(sib, sib_train_pairs, sib_partners)
        sib_val_set = SibRowSet(sib, sib_val_pairs, sib_partners) if len(sib_val_pairs) else None
        sib_stream = SibStream(sib_train_set, sib_train_groups, seed=args.seed)
        print(
            f"siblings  rows {sib['n']}  nonterm train {len(sib_train_pairs)}  "
            f"val {len(sib_val_pairs)}  rank-groups train {len(sib_train_groups)}  "
            f"val {len(sib_val_groups) if sib_val_groups is not None else 0}"
            + (f"  sib-data {[str(d) for d in sib_data_dirs]}" if sib_data_dirs else "")
        )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    teachers = []
    for tp in args.distill or []:
        # Building a net draws random numbers; keep the run's own random state.
        with torch.random.fork_rng():
            t = load_net_json(Path(tp), device, layout, len(vocab))
        if t.residual:
            refuse_residual_eval_mismatch(t.residual_base or EVAL_V1, data["eval"], tp)
        if uses_features(layout):
            # net.json holds no feature tables; without them the teacher is a different net.
            t.set_feature_tables(data["card_features"], data["loc_features"])
            t.to(device)
        t.eval()
        for q in t.parameters():
            q.requires_grad_(False)
        teachers.append(t)
    if teachers:
        print(
            f"distill {len(teachers)} teachers  w {args.distill_w}  sib-w {args.distill_sib_w}: "
            + " ".join(args.distill)
        )

    def _soften(y, dense, ids, hand, w):
        """Blend targets with the teachers. Validation always scores the plain targets."""
        if not teachers or w == 0.0:
            return y
        with torch.no_grad():
            z = sum(
                logit_prob_t(t.predict_proba(dense, ids, hand_eval=hand)) for t in teachers
            ) / len(teachers)
            return (1.0 - w) * y + w * torch.sigmoid(z)

    def _sib_losses(batch):
        s_dense, s_ids, s_y, s_hand, s_root, s_seat, s_opp = batch
        s_dense = s_dense.to(device)
        s_ids = s_ids.to(device)
        s_y = s_y.to(device)
        s_hand = s_hand.to(device)
        s_y = _soften(s_y, s_dense, s_ids, s_hand, args.distill_sib_w)
        logit = model(s_dense, s_ids, id_dropout=id_dropout)
        if residual:
            logit = logit + logit_prob_t(s_hand)
        level = torch.nn.functional.binary_cross_entropy_with_logits(logit, s_y)
        pred = torch.sigmoid(logit)
        gids = remap_group_ids(s_root.to(device), s_seat.to(device), s_opp.to(device))
        rank = rank_loss(pred, s_y, gids)
        return level, rank

    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        sib_level_acc = 0.0
        sib_rank_acc = 0.0
        sib_n = 0
        t_epoch = time.perf_counter()
        for dense, ids, y, hand in train_loader:
            dense = dense.to(device)
            ids = ids.to(device)
            y = y.to(device)
            hand = hand.to(device)
            y = _soften(y, dense, ids, hand, args.distill_w)
            opt.zero_grad(set_to_none=True)
            logit = model(dense, ids, id_dropout=id_dropout)
            if residual:
                logit = logit + logit_prob_t(hand)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
            if sib_stream is not None and (sib_w1 != 0.0 or sib_w2 != 0.0):
                n_sib = max(1, int(round(sib_ratio * float(y.numel()))))
                sb = sib_stream.take(n_sib)
                if sb[2].numel() > 0:
                    level, rank = _sib_losses(sb)
                    loss = loss + sib_w1 * level + sib_w2 * rank
                    sib_level_acc += float(level.item()) * sb[2].numel()
                    sib_rank_acc += float(rank.item()) * sb[2].numel()
                    sib_n += sb[2].numel()
            loss.backward()
            opt.step()
            total += float(loss.item()) * y.numel()
            n += y.numel()
        val_p = predict_all(model, val_loader, device)
        y_val = collect(data, val_pairs, "label")
        y_val_target = collect(data, val_pairs, "target")
        clean = outcome_clean_mask(data, val_pairs)
        if clean.any():
            vl = log_loss(y_val[clean], val_p[clean])
        else:
            vl = float("inf")
        val_bce = log_loss(y_val_target, val_p) if len(val_p) else float("inf")
        extra = ""
        choose = vl
        val_sib_level = val_sib_rank = val_sib_corr = None
        if sib_val_set is not None and sib_val_groups is not None:
            val_sib_level, val_sib_rank, val_sib_corr = eval_sib(
                model, sib_val_set, sib_val_groups, device, residual, args.batch
            )
            choose = val_bce
            if val_sib_level is not None and val_sib_level == val_sib_level:
                choose = choose + sib_w1 * val_sib_level
            if val_sib_rank is not None:
                choose = choose + sib_w2 * val_sib_rank
            extra = (
                f"  val_bce {val_bce:.4f}  val_sib_level "
                f"{val_sib_level if val_sib_level is not None else float('nan'):.4f}  "
                f"val_sib_rank {val_sib_rank if val_sib_rank is not None else float('nan'):.4f}  "
                f"val_sib_corr {val_sib_corr if val_sib_corr is not None else float('nan'):.4f}  "
                f"val_score {choose:.4f}"
            )
            if sib_n:
                extra += (
                    f"  train_sib_level {sib_level_acc / max(sib_n, 1):.4f}  "
                    f"train_sib_rank {sib_rank_acc / max(sib_n, 1):.4f}"
                )
        elif sib_n:
            extra = (
                f"  train_sib_level {sib_level_acc / max(sib_n, 1):.4f}  "
                f"train_sib_rank {sib_rank_acc / max(sib_n, 1):.4f}"
            )
        print(
            f"epoch {epoch:02d}  train_bce {total / max(n, 1):.4f}  val_logloss {vl:.4f}  "
            f"epoch_s {time.perf_counter() - t_epoch:.2f}"
            f"{extra}{rss_suffix()}"
        )
        if choose < best_loss - 1e-6:
            best_loss = choose
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_p = predict_all(model, val_loader, device)
    y_val = collect(data, val_pairs, "label")
    hand = collect(data, val_pairs, "hand_eval")
    rounds = collect(data, val_pairs, "round")
    clean = outcome_clean_mask(data, val_pairs)
    if not clean.any():
        print("val outcome metrics: no rows without exploration at or after them")
        y_m = y_val
        p_m = val_p
        hand_m_arr = hand
        rounds_m = rounds
        pairs_m = val_pairs
        net_m = metrics(y_val, val_p)
        hand_m = metrics(y_val, hand)
    else:
        y_m = y_val[clean]
        p_m = val_p[clean]
        hand_m_arr = hand[clean]
        rounds_m = rounds[clean]
        pairs_m = val_pairs[clean]
        net_m = metrics(y_m, p_m)
        hand_m = metrics(y_m, hand_m_arr)
    print("val net       " + fmt_row("", net_m).strip())
    print("val hand_eval " + fmt_row("", hand_m).strip())
    sib_val_rank = None
    sib_val_corr = None
    sib_val_level = None
    if sib_val_set is not None and sib_val_groups is not None:
        sib_val_level, sib_val_rank, sib_val_corr = eval_sib(
            model, sib_val_set, sib_val_groups, device, residual, args.batch
        )
        print(
            f"val sib level {sib_val_level if sib_val_level is not None else float('nan'):.4f}  "
            f"rank {sib_val_rank if sib_val_rank is not None else float('nan'):.4f}  "
            f"within-root corr {sib_val_corr if sib_val_corr is not None else float('nan'):.4f}"
        )
    print(fmt_row("net", net_m))
    print(fmt_row("hand_eval", hand_m))
    cal = calibration(y_m, p_m)
    rnd = by_round(y_m, p_m, rounds_m, hand_m_arr)
    for name, row in rnd.items():
        if row.get("n"):
            print(
                f"round {name:<4} n={row['n']:<5}  net {row['net']['logloss']:.4f}/{row['net']['auc'] if row['net']['auc'] == row['net']['auc'] else float('nan'):.4f}  "
                f"hand {row['hand_eval']['logloss']:.4f}/{row['hand_eval']['auc'] if row['hand_eval']['auc'] == row['hand_eval']['auc'] else float('nan'):.4f}"
            )

    origin = origin_reports(data, pairs_m, y_m, p_m)

    vf_net = vf_hand = None
    if val_fixed is not None:
        vf_pairs = all_row_pairs(val_fixed)
        if vf_partners is not None:
            vf_pairs = paired_pairs(vf_pairs, vf_partners)
        vf_loader = make_loader(
            make_rowset(val_fixed, vf_pairs, vf_partners), args.batch, shuffle=False
        )
        vf_p = predict_all(model, vf_loader, device)
        vf_y = collect(val_fixed, vf_pairs, "label")
        vf_h = collect(val_fixed, vf_pairs, "hand_eval")
        vf_clean = outcome_clean_mask(val_fixed, vf_pairs)
        if vf_clean.any():
            vf_net = metrics(vf_y[vf_clean], vf_p[vf_clean])
            vf_hand = metrics(vf_y[vf_clean], vf_h[vf_clean])
        else:
            vf_net = metrics(vf_y, vf_p)
            vf_hand = metrics(vf_y, vf_h)
        print("val_fixed net       " + fmt_row("", vf_net).strip())
        print("val_fixed hand_eval " + fmt_row("", vf_hand).strip())

    meta = {
        "data": [str(d) for d in data_dirs],
        "rows": data["n"],
        "train_rows": int(len(train_pairs)),
        "val_rows": int(len(val_pairs)),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "emb": args.emb,
        "hidden": hidden,
        "arch": arch,
        "set_unit": args.set_unit if is_set_kind(arch) else None,
        "set_loc": args.set_loc if is_set_kind(arch) else None,
        "set_hand": args.set_hand if is_set_kind(arch) else None,
        "set_pair": args.set_pair if arch == ARCH_SET2 else None,
        "params": n_params,
        "best_epoch": best_epoch,
        "id_dropout": id_dropout,
        "layout_version": layout,
        "full_view": full_view,
        "target": args.target,
        "mix": args.mix,
        "lambda": args.td_lambda,
        "residual": residual,
        "residual_base": model.residual_base if residual else None,
        "init": str(args.init) if args.init else None,
        "finetune_lr": args.finetune_lr,
        "siblings": bool(args.siblings),
        "sib_level": sib_w1 if args.siblings else None,
        "sib_rank": sib_w2 if args.siblings else None,
        "sib_ratio": sib_ratio if args.siblings else None,
        "sib_data": [str(d) for d in sib_data_dirs] if sib_data_dirs else None,
        "distill": args.distill,
        "distill_w": args.distill_w if args.distill else None,
        "distill_sib_w": args.distill_sib_w if args.distill else None,
        "sib_val_level": sib_val_level,
        "sib_val_rank": sib_val_rank,
        "sib_val_corr": sib_val_corr,
        "val": {"net": net_m, "hand_eval": hand_m},
        "calibration": cal,
        "by_round": rnd,
        "by_origin": origin.get("by_origin"),
        "by_matchup": origin.get("by_matchup"),
        "themed_package": origin.get("themed_package"),
    }
    if vf_net is not None and vf_hand is not None:
        meta["val_fixed"] = {
            "net": vf_net,
            "hand_eval": vf_hand,
            "rows": int(val_fixed["n"]),
            "data": [str(d) for d in val_fixed_dirs],
        }
    meta = jsonable(meta)
    out = Path(args.out)
    export_json(model, vocab, meta, out)
    print(f"wrote {out}")
    parity_check(out, data_dirs[0], model, device, full_view=full_view)
    close_mmaps(data)
    close_mmaps(sib)
    if val_fixed is not None:
        close_mmaps(val_fixed)


if __name__ == "__main__":
    main()
