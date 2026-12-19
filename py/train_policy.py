#!/usr/bin/env python3
"""Train a policy net on datagen --policy-data shards and export JSON for the Rust bot.

Softmax cross-entropy is grouped per ``policy_decision`` with ``index_add``
(see ``policy_arch.decision_softmax_ce``). Optional ``--bce-weight`` adds a
per-row BCE on the raw mix target.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from policy_arch import (
    KIND,
    POLICY_DENSE_LEN,
    POLICY_IDS_LEN,
    PolicyNet,
    decision_softmax_ce,
    export_policy_json,
    load_policy_init,
    recall_at_k,
)
from train_value import (
    MASK64,
    ParityError,
    _mix64_u64,
    compare_preds,
    find_shards,
    mix64,
)

POLICY_PARITY_LIMIT = 1e-3


def check_policy_parity_ok(py, rs) -> float:
    diff = compare_preds(py, rs)
    if diff > POLICY_PARITY_LIMIT:
        raise ParityError(
            f"parity FAIL max abs diff {diff:.6g} (limit {POLICY_PARITY_LIMIT})"
        )
    return diff


def check_policy_parity_must_fail(py, rs) -> float:
    diff = compare_preds(py, rs)
    if diff <= POLICY_PARITY_LIMIT:
        raise ParityError("parity check is broken: perturbing a weight did not fail")
    return diff
from value_arch import LAYOUT_VERSION, dense_len_for, ids_len_for, uses_features

ROOT = Path(__file__).resolve().parents[1]
POLICY_FILES = (
    "policy_row.npy",
    "policy_ids.npy",
    "policy_dense.npy",
    "policy_target.npy",
    "policy_decision.npy",
    "policy_svp.npy",
)


def load_policy_shards(paths: list[Path]) -> dict:
    if not paths:
        raise SystemExit("no shards")
    vocab = None
    layout = None
    card_feat = loc_feat = None
    card_names = loc_names = None
    dense_l = ids_l = None
    chunks: list[dict] = []
    for p in paths:
        meta = json.loads((p / "shard.json").read_text(encoding="utf-8"))
        missing = [f for f in POLICY_FILES if not (p / f).is_file()]
        if missing or "policy" not in meta:
            raise SystemExit(
                f"{p}: missing policy files {missing or ['policy key in shard.json']}; "
                "refuse shards without --policy-data (incl. policy_svp.npy)"
            )
        enc = meta["encoding"]
        lv = int(enc.get("layout_version", 1))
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
                f"do not match layout v{layout}"
            )
        pol = meta["policy"]
        if int(pol.get("dense_len", -1)) != POLICY_DENSE_LEN or int(pol.get("ids_len", -1)) != POLICY_IDS_LEN:
            raise SystemExit(
                f"{p}: policy dense/ids {pol.get('dense_len')}/{pol.get('ids_len')} "
                f"!= {POLICY_DENSE_LEN}/{POLICY_IDS_LEN}"
            )
        v = meta["vocab"]
        if vocab is None:
            vocab = v
        elif v != vocab:
            raise SystemExit(f"{p}: vocab does not match the first shard")
        if uses_features(layout):
            cf = p / "card_features.npy"
            lf = p / "loc_features.npy"
            if not cf.is_file() or not lf.is_file():
                raise SystemExit(f"{p}: v{layout} shard missing feature matrices")
            names = meta.get("features") or {}
            if card_feat is None:
                card_feat = np.load(cf)
                loc_feat = np.load(lf)
                card_names = list(names.get("card") or [])
                loc_names = list(names.get("loc") or [])
            else:
                if not np.array_equal(card_feat, np.load(cf)) or not np.array_equal(
                    loc_feat, np.load(lf)
                ):
                    raise SystemExit(f"{p}: feature matrices do not match the first shard")
        # One copy of state features per sample row. Policy rows keep a global
        # sample index plus the small play arrays (not a duplicated state).
        state_dense = np.ascontiguousarray(np.load(p / "dense.npy"), dtype=np.float32)
        state_ids = np.load(p / "ids.npy")
        if state_ids.dtype == np.uint16:
            state_ids = np.ascontiguousarray(state_ids)
        else:
            state_ids = np.ascontiguousarray(state_ids, dtype=np.uint16)
        gid = np.ascontiguousarray(np.load(p / "game_id.npy"), dtype=np.uint64)
        prow = np.load(p / "policy_row.npy")
        pids = np.load(p / "policy_ids.npy")
        pdense = np.load(p / "policy_dense.npy")
        ptgt = np.load(p / "policy_target.npy")
        pdec = np.load(p / "policy_decision.npy")
        psvp = np.load(p / "policy_svp.npy")
        n_s = int(state_dense.shape[0])
        m = int(prow.shape[0])
        if state_ids.shape[0] != n_s or gid.shape[0] != n_s:
            raise SystemExit(f"{p}: sample array length mismatch")
        if pids.shape != (m, POLICY_IDS_LEN) or pdense.shape != (m, POLICY_DENSE_LEN):
            raise SystemExit(f"{p}: policy array shapes {pids.shape} {pdense.shape}")
        if dense_l is None:
            dense_l = int(state_dense.shape[1])
            ids_l = int(state_ids.shape[1])
        prow = prow.astype(np.int64, copy=False)
        if m and (int(prow.min()) < 0 or int(prow.max()) >= n_s):
            raise SystemExit(f"{p}: policy_row out of range for {n_s} samples")
        if pids.dtype == np.uint16:
            play_ids = np.ascontiguousarray(pids)
        else:
            play_ids = np.ascontiguousarray(pids, dtype=np.uint16)
        chunks.append(
            {
                "dense": state_dense,
                "ids": state_ids,
                "game_id": gid,
                "sample_idx": prow,
                "play_ids": play_ids,
                "play_dense": np.ascontiguousarray(pdense, dtype=np.float32),
                "target": np.ascontiguousarray(ptgt, dtype=np.float32),
                "decision": np.ascontiguousarray(pdec, dtype=np.int64),
                "svp": np.ascontiguousarray(psvp, dtype=np.float32),
            }
        )
    dense = np.concatenate([c["dense"] for c in chunks], axis=0)
    ids = np.concatenate([c["ids"] for c in chunks], axis=0)
    game_id = np.concatenate([c["game_id"] for c in chunks], axis=0)
    play_ids = np.concatenate([c["play_ids"] for c in chunks], axis=0)
    play_dense = np.concatenate([c["play_dense"] for c in chunks], axis=0)
    target = np.concatenate([c["target"] for c in chunks], axis=0)
    svp = np.concatenate([c["svp"] for c in chunks], axis=0)
    sample_idx = np.empty((play_ids.shape[0],), dtype=np.int64)
    decision = np.empty((play_ids.shape[0],), dtype=np.int64)
    sample_off = 0
    dec_off = 0
    pos = 0
    for c in chunks:
        n_s = int(c["dense"].shape[0])
        n_p = int(c["decision"].shape[0])
        if n_p:
            sample_idx[pos : pos + n_p] = c["sample_idx"] + sample_off
            d = c["decision"] + dec_off
            decision[pos : pos + n_p] = d
            dec_off = int(d.max()) + 1
        sample_off += n_s
        pos += n_p
    n_policy = int(play_ids.shape[0])
    n_samples = int(dense.shape[0])
    del chunks
    return {
        "dense": dense,
        "ids": ids,
        "game_id": game_id,
        "sample_idx": sample_idx,
        "play_ids": play_ids,
        "play_dense": play_dense,
        "target": target,
        "decision": decision,
        "svp": svp,
        "vocab": vocab,
        "layout_version": layout,
        "card_features": card_feat,
        "loc_features": loc_feat,
        "card_feat_names": card_names or [],
        "loc_feat_names": loc_names or [],
        "n": n_policy,
        "n_samples": n_samples,
        "n_shards": len(paths),
        "dense_len": dense_l,
        "ids_len": ids_l,
    }


def split_policy_by_game(
    game_id: np.ndarray, decision: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train/val split of policy rows by the linked sample's game id.

    Same hash as ``train_value.split_by_game``: mix64(gid ^ mix64(seed)) % 10 == 0.
    Every row of a decision shares a game and stays on the same side.
    """
    gid = np.asarray(game_id, dtype=np.uint64) & np.uint64(MASK64)
    mixed = _mix64_u64(gid ^ np.uint64(mix64(int(seed) & MASK64)))
    row_val = (mixed % np.uint64(10)) == np.uint64(0)
    # Decision follows its first row's game.
    order = np.argsort(decision, kind="mergesort")
    dec = decision[order]
    first = np.empty(dec.shape, dtype=bool)
    first[0] = True
    if len(dec) > 1:
        first[1:] = dec[1:] != dec[:-1]
    first_idx = order[first]
    dec_ids = decision[first_idx]
    dec_val = row_val[first_idx]
    val_dec_ids = dec_ids[dec_val]
    if val_dec_ids.size == 0:
        val_dec_ids = dec_ids[:1]
    train_dec_ids = dec_ids[~np.isin(dec_ids, val_dec_ids)]
    if train_dec_ids.size == 0:
        train_dec_ids = dec_ids[:1]
        val_dec_ids = val_dec_ids[val_dec_ids != dec_ids[0]]
        if val_dec_ids.size == 0:
            val_dec_ids = dec_ids[1:2] if dec_ids.size > 1 else dec_ids[:1]
    is_val = np.isin(decision, val_dec_ids)
    rows = np.arange(len(decision), dtype=np.int64)
    train = rows[~is_val]
    val = rows[is_val]
    if len(train) == 0:
        train, val = val, train
    if len(val) == 0:
        val = train[:1].copy()
        train = train[1:]
    return train, val


def play_game_ids(data: dict) -> np.ndarray:
    """Per-policy-row game id via the linked sample (not a stored copy)."""
    return np.asarray(data["game_id"])[np.asarray(data["sample_idx"], dtype=np.int64)]


def exclude_game_ids_policy(data: dict, rows: np.ndarray, held: set[int]) -> tuple[np.ndarray, int]:
    if rows.size == 0 or not held:
        return rows, 0
    gid = play_game_ids(data)
    keep = []
    n_ex = 0
    for r in rows:
        if int(gid[int(r)]) & MASK64 in held:
            n_ex += 1
        else:
            keep.append(int(r))
    if not keep:
        return np.zeros((0,), dtype=np.int64), n_ex
    return np.asarray(keep, dtype=np.int64), n_ex


def game_id_set_policy(data: dict) -> set[int]:
    return {int(x) & MASK64 for x in np.asarray(data["game_id"]).reshape(-1)}


def refuse_mismatch(data: dict, other: dict) -> None:
    if other["vocab"] != data["vocab"]:
        raise SystemExit("--val-data vocab does not match --data")
    if other["layout_version"] != data["layout_version"]:
        raise SystemExit(
            f"--val-data layout v{other['layout_version']} != --data v{data['layout_version']}"
        )


def group_decisions(decision: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    """List of row-index arrays, one per decision, in file order."""
    if rows.size == 0:
        return []
    sub = rows[np.argsort(decision[rows], kind="mergesort")]
    dec = decision[sub]
    groups: list[np.ndarray] = []
    i = 0
    n = len(sub)
    while i < n:
        j = i + 1
        while j < n and dec[j] == dec[i]:
            j += 1
        groups.append(sub[i:j].copy())
        i = j
    return groups


class DecisionSet(Dataset):
    def __init__(self, data: dict, groups: list[np.ndarray]):
        self.data = data
        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, i: int):
        idx = self.groups[i]
        sample = int(self.data["sample_idx"][idx[0]])
        return {
            "dense": self.data["dense"][sample],
            "ids": self.data["ids"][sample],
            "play_ids": self.data["play_ids"][idx],
            "play_dense": self.data["play_dense"][idx],
            "target": self.data["target"][idx],
        }


def collate_decisions(batch: list[dict]) -> dict[str, torch.Tensor]:
    """One state per decision, plays concatenated, ``decision_idx`` 0..B-1."""
    n_plays = [int(item["target"].shape[0]) for item in batch]
    dense = np.stack([p["dense"] for p in batch], axis=0)
    ids = np.stack([p["ids"] for p in batch], axis=0)
    play_ids = np.concatenate([p["play_ids"] for p in batch], axis=0)
    play_dense = np.concatenate([p["play_dense"] for p in batch], axis=0)
    target = np.concatenate([p["target"] for p in batch], axis=0)
    decision_idx = np.concatenate(
        [np.full(n, i, dtype=np.int64) for i, n in enumerate(n_plays)], axis=0
    )
    return {
        "dense": torch.from_numpy(np.ascontiguousarray(dense, dtype=np.float32)),
        "ids": torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int64)),
        "play_ids": torch.from_numpy(np.ascontiguousarray(play_ids, dtype=np.int64)),
        "play_dense": torch.from_numpy(np.ascontiguousarray(play_dense, dtype=np.float32)),
        "target": torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)),
        "decision_idx": torch.from_numpy(decision_idx),
    }


def random_order_scores(n: int, rng: np.random.RandomState) -> np.ndarray:
    perm = rng.permutation(n)
    scores = np.empty(n, dtype=np.float64)
    scores[perm] = np.arange(n, 0, -1, dtype=np.float64)
    return scores


def metrics_table(
    logits: np.ndarray,
    targets: np.ndarray,
    decision: np.ndarray,
    svp: np.ndarray,
    seed: int,
) -> dict:
    """Per-decision val metrics: CE (net) and recall@K for net / svp / random."""
    groups = group_decisions(decision, np.arange(len(decision), dtype=np.int64))
    ce_vals: list[float] = []
    rec_net = {k: [] for k in (4, 8, 12)}
    rec_svp = {k: [] for k in (4, 8, 12)}
    rec_rnd = {k: [] for k in (4, 8, 12)}
    rng = np.random.RandomState(seed)
    for idx in groups:
        t = targets[idx].astype(np.float64)
        tsum = float(t.sum())
        if tsum <= 0:
            continue
        z = logits[idx].astype(np.float64)
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum().clip(min=1e-12)
        tn = t / tsum
        ce_vals.append(float(-(tn * np.log(p.clip(min=1e-12))).sum()))
        s_net = logits[idx]
        s_svp = np.asarray(svp[idx], dtype=np.float64)
        s_svp = np.where(np.isfinite(s_svp), s_svp, np.finfo(np.float64).min)
        s_rnd = random_order_scores(len(idx), rng)
        for k in (4, 8, 12):
            rec_net[k].append(recall_at_k(s_net, t, np.zeros(len(idx), dtype=np.int64), k))
            rec_svp[k].append(recall_at_k(s_svp, t, np.zeros(len(idx), dtype=np.int64), k))
            rec_rnd[k].append(recall_at_k(s_rnd, t, np.zeros(len(idx), dtype=np.int64), k))
    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    out = {
        "n_decisions": len(ce_vals),
        "cross_entropy": _mean(ce_vals),
        "recall": {
            str(k): {"net": _mean(rec_net[k]), "svp": _mean(rec_svp[k]), "random": _mean(rec_rnd[k])}
            for k in (4, 8, 12)
        },
    }
    return out


def rss_suffix() -> str:
    try:
        import resource as _resource

        rss_mb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return f"  rss {rss_mb:.0f} MB"
    except Exception:
        return ""


def print_val_table(m: dict) -> None:
    print(f"val decisions {m['n_decisions']}", flush=True)
    print(f"{'metric':<16} {'net':>10} {'svp':>10} {'random':>10}", flush=True)
    ce = m["cross_entropy"]
    print(f"{'cross-entropy':<16} {ce:10.4f} {'—':>10} {'—':>10}", flush=True)
    for k in (4, 8, 12):
        r = m["recall"][str(k)]
        print(
            f"{'recall@'+str(k):<16} {r['net']:10.4f} {r['svp']:10.4f} {r['random']:10.4f}",
            flush=True,
        )


def predict_logits(model: PolicyNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            logit = model(
                batch["dense"].to(device),
                batch["ids"].to(device),
                batch["play_ids"].to(device),
                batch["play_dense"].to(device),
                decision_idx=batch["decision_idx"].to(device),
            )
            out.append(logit.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float32)


def first_policy_rows(data: dict, n: int):
    """First N policy rows with state gathered per play (pnetcheck layout)."""
    take = min(n, data["n"])
    si = data["sample_idx"][:take]
    return (
        data["dense"][si],
        np.asarray(data["ids"][si], dtype=np.int64),
        np.asarray(data["play_ids"][:take], dtype=np.int64),
        data["play_dense"][:take],
    )


def parity_check(net_path: Path, data_dir: Path, model: PolicyNet, device: torch.device, rows: int = 2000) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        print("cargo not on PATH; skipping Rust/Python parity check", flush=True)
        return
    print(f"parity: running pnetcheck on {rows} rows", flush=True)
    shards = find_shards([data_dir])
    data = load_policy_shards(shards)
    dense, ids, play_ids, play_dense = first_policy_rows(data, rows)
    cpu_model = copy.deepcopy(model).cpu().float().eval()
    with torch.no_grad():
        py = (
            cpu_model(
                torch.from_numpy(dense),
                torch.from_numpy(ids.astype(np.int64)),
                torch.from_numpy(play_ids.astype(np.int64)),
                torch.from_numpy(play_dense),
            )
            .cpu()
            .numpy()
        )
    cmd = [
        cargo,
        "run",
        "--quiet",
        "--release",
        "--bin",
        "pnetcheck",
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
        raise ParityError(f"pnetcheck failed with code {proc.returncode}")
    rs = np.array([float(x) for x in proc.stdout.split() if x.strip()], dtype=np.float64)
    diff = check_policy_parity_ok(py, rs)
    max_abs_logit = float(np.max(np.abs(np.concatenate([py.reshape(-1), rs.reshape(-1)]))))
    print(
        f"parity ok  max abs logit diff {diff:.3e}  max |logit| {max_abs_logit:.3e}  "
        f"(limit {POLICY_PARITY_LIMIT})  rows {len(py)}",
        flush=True,
    )


def perturb_head_bias(model: PolicyNet, delta: float = 0.5) -> None:
    with torch.no_grad():
        model.head[-1].bias[0] += delta


def selftest() -> None:
    """Prove unperturbed logits match and a head-bias perturb is detected, without cargo."""
    model = PolicyNet(8, emb=4, trunk=[8, 4], play_h=4, head_h=4, layout_version=LAYOUT_VERSION)
    rng = np.random.RandomState(0)
    from value_arch import DENSE_LEN, IDS_LEN

    n = 16
    dense = rng.randn(n, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(n, IDS_LEN), dtype=np.int64)
    play_ids = rng.randint(0, 8, size=(n, POLICY_IDS_LEN), dtype=np.int64)
    play_dense = rng.randn(n, POLICY_DENSE_LEN).astype(np.float32)
    with torch.no_grad():
        py = model(
            torch.from_numpy(dense),
            torch.from_numpy(ids),
            torch.from_numpy(play_ids),
            torch.from_numpy(play_dense),
        ).cpu().numpy()
    rs = py.copy()
    d1 = check_policy_parity_ok(py, rs)
    try:
        compare_preds(py, rs[: max(len(rs) - 1, 0)])
        raise ParityError("selftest broken: length mismatch did not fail")
    except ParityError as e:
        if "length mismatch" not in str(e):
            raise
    perturb_head_bias(model, 0.5)
    with torch.no_grad():
        py2 = model(
            torch.from_numpy(dense),
            torch.from_numpy(ids),
            torch.from_numpy(play_ids),
            torch.from_numpy(play_dense),
        ).cpu().numpy()
    d2 = check_policy_parity_must_fail(py2, rs)
    perturb_head_bias(model, -0.5)
    with torch.no_grad():
        py3 = model(
            torch.from_numpy(dense),
            torch.from_numpy(ids),
            torch.from_numpy(play_ids),
            torch.from_numpy(play_dense),
        ).cpu().numpy()
    check_policy_parity_ok(py3, rs)

    # Hand-built recall@K (also covered by pytest).
    scores = np.array([0.1, 0.9, 0.5, 0.0], dtype=np.float64)
    targets = np.array([0.5, 0.3, 0.2, 0.0], dtype=np.float64)
    dec = np.zeros(4, dtype=np.int64)
    if abs(recall_at_k(scores, targets, dec, 1) - 0.3) > 1e-9:
        raise ParityError("selftest recall@1")
    if abs(recall_at_k(scores, targets, dec, 2) - 0.5) > 1e-9:
        raise ParityError("selftest recall@2")

    print(
        f"selftest ok  unperturbed diff {d1:.3e}  perturbed-bias diff {d2:.3e}  "
        "recall@K ok"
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
        help="frozen held-out shards; excluded from train by game_id",
    )
    ap.add_argument("--out")
    ap.add_argument("--init", default=None)
    ap.add_argument("--no-init", action="store_true", help="ignore --init and train from scratch")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32, help="decisions per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=None)
    ap.add_argument("--emb", type=int, default=8)
    ap.add_argument("--trunk", default="128,64")
    ap.add_argument("--play", type=int, default=64)
    ap.add_argument("--head", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--bce-weight",
        type=float,
        default=0.0,
        help="optional per-row BCE on the raw target (default 0)",
    )
    args = ap.parse_args()
    if args.selftest:
        try:
            selftest()
        except ParityError as e:
            raise SystemExit(str(e)) from e
        return
    if not args.data or not args.out:
        ap.error("--data and --out are required")
    if args.no_init:
        args.init = None

    trunk = [int(x) for x in args.trunk.split(",") if x.strip()]
    lr = args.lr
    if args.init is not None and args.finetune_lr is not None:
        lr = args.finetune_lr
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device.startswith("cuda") and device.type != "cuda":
        print("cuda not available; using cpu")
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dirs = [Path(d) for d in args.data]
    shards = find_shards(data_dirs)
    data = load_policy_shards(shards)
    vocab = data["vocab"]
    layout = int(data["layout_version"])
    train_rows, val_rows = split_policy_by_game(
        play_game_ids(data), data["decision"], seed=args.seed
    )
    val_fixed = None
    val_fixed_dirs: list[Path] = []
    if args.val_data:
        val_fixed_dirs = [Path(d) for d in args.val_data]
        val_fixed = load_policy_shards(find_shards(val_fixed_dirs))
        refuse_mismatch(data, val_fixed)
        held = game_id_set_policy(val_fixed)
        train_rows, n_excl = exclude_game_ids_policy(data, train_rows, held)
        print(f"excluded {n_excl} train policy rows overlapping --val-data by game_id")
        if len(train_rows) == 0:
            raise SystemExit("no training rows left after excluding --val-data game_ids")
    f_card = int(data["card_features"].shape[1]) if data["card_features"] is not None else 0
    f_loc = int(data["loc_features"].shape[1]) if data["loc_features"] is not None else 0
    train_g = group_decisions(data["decision"], train_rows)
    val_g = group_decisions(data["decision"], val_rows)
    print(
        f"policy rows {data['n']}  samples {data['n_samples']}  shards {data['n_shards']}  vocab {len(vocab)}  "
        f"layout v{layout}  F_card {f_card}  F_loc {f_loc}  "
        f"train_dec {len(train_g)}  val_dec {len(val_g)}  device {device}  lr {lr}"
        + ("  (finetune)" if args.init is not None else "")
        + f"  bce_weight {args.bce_weight}"
        + rss_suffix(),
        flush=True,
    )

    if args.init:
        model = load_policy_init(
            Path(args.init),
            len(vocab),
            args.emb,
            trunk,
            args.play,
            args.head,
            device,
            layout,
        )
    else:
        model = PolicyNet(
            len(vocab),
            args.emb,
            trunk,
            args.play,
            args.head,
            layout_version=layout,
            f_card=f_card,
            f_loc=f_loc,
        ).to(device)
    if uses_features(layout):
        model.set_feature_tables(
            data["card_features"],
            data["loc_features"],
            data["card_feat_names"],
            data["loc_feat_names"],
        )
        model.to(device)

    train_loader = DataLoader(
        DecisionSet(data, train_g),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_decisions,
    )
    val_loader = DataLoader(
        DecisionSet(data, val_g),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_decisions,
    )
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=args.weight_decay,
    )

    best_state = None
    best_loss = float("inf")
    bad = 0
    bce_w = float(args.bce_weight)
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        total = 0.0
        n_dec = 0
        for batch in train_loader:
            dense = batch["dense"].to(device)
            ids = batch["ids"].to(device)
            play_ids = batch["play_ids"].to(device)
            play_dense = batch["play_dense"].to(device)
            y = batch["target"].to(device)
            didx = batch["decision_idx"].to(device)
            opt.zero_grad(set_to_none=True)
            logit = model(dense, ids, play_ids, play_dense, decision_idx=didx)
            loss = decision_softmax_ce(logit, y, didx)
            if bce_w > 0:
                loss = loss + bce_w * torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
            loss.backward()
            opt.step()
            nd = int(didx.max().item()) + 1
            total += float(loss.item()) * nd
            n_dec += nd
        model.eval()
        with torch.no_grad():
            vtotal = 0.0
            vn = 0
            for batch in val_loader:
                logit = model(
                    batch["dense"].to(device),
                    batch["ids"].to(device),
                    batch["play_ids"].to(device),
                    batch["play_dense"].to(device),
                    decision_idx=batch["decision_idx"].to(device),
                )
                y = batch["target"].to(device)
                didx = batch["decision_idx"].to(device)
                loss = decision_softmax_ce(logit, y, didx)
                nd = int(didx.max().item()) + 1 if didx.numel() else 0
                vtotal += float(loss.item()) * nd
                vn += nd
        vl = vtotal / max(vn, 1)
        dt = time.perf_counter() - t_epoch
        print(
            f"epoch {epoch:02d}  train_ce {total / max(n_dec, 1):.4f}  val_ce {vl:.4f}  "
            f"{dt:.1f}s{rss_suffix()}",
            flush=True,
        )
        if vl < best_loss - 1e-6:
            best_loss = vl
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

    # Val logits in group order (same as val_loader, shuffle=False).
    val_logits = predict_logits(model, val_loader, device)
    val_idx = np.concatenate(val_g, axis=0) if val_g else np.zeros((0,), dtype=np.int64)
    table = metrics_table(
        val_logits,
        data["target"][val_idx],
        data["decision"][val_idx],
        data["svp"][val_idx],
        seed=args.seed,
    )
    print_val_table(table)

    vf_table = None
    if val_fixed is not None:
        vf_groups = group_decisions(
            val_fixed["decision"], np.arange(val_fixed["n"], dtype=np.int64)
        )
        vf_loader = DataLoader(
            DecisionSet(val_fixed, vf_groups),
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_decisions,
        )
        vf_logits = predict_logits(model, vf_loader, device)
        vf_idx = np.concatenate(vf_groups, axis=0) if vf_groups else np.zeros((0,), dtype=np.int64)
        vf_table = metrics_table(
            vf_logits,
            val_fixed["target"][vf_idx],
            val_fixed["decision"][vf_idx],
            val_fixed["svp"][vf_idx],
            seed=args.seed,
        )
        print("val_fixed")
        print_val_table(vf_table)

    meta = {
        "kind": KIND,
        "data": [str(d) for d in data_dirs],
        "rows": data["n"],
        "train_rows": int(len(train_rows)),
        "val_rows": int(len(val_rows)),
        "train_decisions": len(train_g),
        "val_decisions": len(val_g),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "emb": args.emb,
        "trunk": trunk,
        "play": args.play,
        "head": args.head,
        "bce_weight": bce_w,
        "layout_version": layout,
        "init": str(args.init) if args.init else None,
        "loss": "softmax_ce grouped by policy_decision via index_add; optional row BCE",
        "val": table,
    }
    if vf_table is not None:
        meta["val_fixed"] = {
            **vf_table,
            "rows": int(val_fixed["n"]),
            "data": [str(d) for d in val_fixed_dirs],
        }
    out = Path(args.out)
    export_policy_json(model, vocab, meta, out)
    print(f"wrote {out}")
    parity_check(out, data_dirs[0], model, device)


if __name__ == "__main__":
    main()
