#!/usr/bin/env python3
"""Train a value net on datagen shards and export net.json for the Rust bot."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from value_arch import (
    DENSE_LEN,
    IDS_LEN,
    LAYOUT_VERSION,
    LAYOUT_VERSION_V1,
    ValueNet,
    accuracy,
    brier,
    dense_len_for,
    export_json,
    load_init,
    log_loss,
    roc_auc,
)

ROOT = Path(__file__).resolve().parents[1]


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
    dense, ids, gid, rnd, seat, label, hand, trunc = [], [], [], [], [], [], [], []
    own_o, opp_o, pkg = [], [], []
    has_origin = True
    vocab = None
    layout = None
    card_feat = loc_feat = None
    card_names = loc_names = None
    for p in paths:
        meta = json.loads((p / "shard.json").read_text(encoding="utf-8"))
        enc = meta["encoding"]
        lv = int(enc.get("layout_version", LAYOUT_VERSION_V1))
        if layout is None:
            layout = lv
        elif lv != layout:
            raise SystemExit(
                f"{p}: layout_version {lv} != {layout} of the first shard "
                "(a v2 net refuses v1 shards and vice versa)"
            )
        want_dense = dense_len_for(layout)
        if enc.get("dense_len") != want_dense or enc.get("ids_len") != IDS_LEN:
            raise SystemExit(
                f"{p}: encoding lengths dense={enc.get('dense_len')} ids={enc.get('ids_len')} "
                f"do not match layout v{layout} (dense {want_dense}, ids {IDS_LEN})"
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
        trunc.append(np.load(p / "truncated.npy", mmap_mode="r"))
        if layout == LAYOUT_VERSION:
            cf = p / "card_features.npy"
            lf = p / "loc_features.npy"
            if not cf.is_file() or not lf.is_file():
                raise SystemExit(f"{p}: v2 shard missing card_features.npy / loc_features.npy")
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
        "truncated": trunc,
        "vocab": vocab,
        "layout_version": layout,
        "card_features": card_feat,
        "loc_features": loc_feat,
        "card_feat_names": card_names or [],
        "loc_feat_names": loc_names or [],
        "n_shards": len(paths),
        "n": int(sum(a.shape[0] for a in dense)),
        "has_origin": has_origin and len(own_o) == len(paths),
    }
    if out["has_origin"]:
        out["deck_origin"] = own_o
        out["opp_origin"] = opp_o
        out["package_assembled"] = pkg
    return out


class RowSet(Dataset):
    def __init__(self, data: dict, pairs: np.ndarray):
        self.data = data
        self.pairs = pairs  # (shard, row)

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def __getitem__(self, i: int):
        s, r = int(self.pairs[i, 0]), int(self.pairs[i, 1])
        dense = np.array(self.data["dense"][s][r], dtype=np.float32, copy=True)
        ids = np.array(self.data["ids"][s][r], dtype=np.int64, copy=True)
        y = float(self.data["label"][s][r])
        return torch.from_numpy(dense), torch.from_numpy(ids), torch.tensor(y, dtype=torch.float32)


def split_by_game(data: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    pairs = []
    gids = []
    for s, arr in enumerate(data["game_id"]):
        n = arr.shape[0]
        for r in range(n):
            pairs.append((s, r))
            gids.append(int(arr[r]))
    pairs = np.asarray(pairs, dtype=np.int64)
    gids = np.asarray(gids, dtype=np.uint64)
    unique = np.unique(gids)
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    n_val = max(1, int(round(0.1 * len(unique)))) if len(unique) > 1 else 1
    if n_val >= len(unique) and len(unique) > 1:
        n_val = len(unique) - 1
    val_set = set(unique[:n_val].tolist())
    train_m = np.array([g not in val_set for g in gids], dtype=bool)
    if not train_m.any():
        train_m[:] = True
    val_m = ~train_m
    if not val_m.any():
        val_m[0] = True
        train_m[0] = False
    return pairs[train_m], pairs[val_m]


def collect(data: dict, pairs: np.ndarray, key: str) -> np.ndarray:
    out = []
    for s, r in pairs:
        out.append(data[key][int(s)][int(r)])
    return np.asarray(out)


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
        for dense, ids, _ in loader:
            dense = dense.to(device)
            ids = ids.to(device)
            ps.append(model.predict_proba(dense, ids).cpu().numpy())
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


def perturb_output_bias(model: ValueNet, delta: float = 0.5) -> None:
    """Shift the final logit of every row; does not depend on a live hidden unit."""
    with torch.no_grad():
        model.layers[-1].bias[0] += delta


def selftest() -> None:
    """Prove unperturbed preds match and a bias perturb is detected, without cargo."""
    model = ValueNet(8, 4, [8, 4])
    rng = np.random.RandomState(0)
    dense = rng.randn(16, DENSE_LEN).astype(np.float32)
    ids = rng.randint(0, 8, size=(16, IDS_LEN), dtype=np.int64)
    with torch.no_grad():
        py = model.predict_proba(torch.from_numpy(dense), torch.from_numpy(ids)).cpu().numpy()
    rs = py.copy()
    d1 = check_parity_ok(py, rs)
    try:
        compare_preds(py, rs[: max(len(rs) - 1, 0)])
        raise ParityError("selftest broken: length mismatch did not fail")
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
    print(f"selftest ok  unperturbed diff {d1:.3e}  perturbed-bias diff {d2:.3e}")


def first_rows(data_dir: Path, n: int):
    shards = find_shards([data_dir])
    dense = []
    ids = []
    got = 0
    for sh in shards:
        d = np.load(sh / "dense.npy", mmap_mode="r")
        i = np.load(sh / "ids.npy", mmap_mode="r")
        take = min(n - got, d.shape[0])
        dense.append(np.asarray(d[:take]))
        ids.append(np.asarray(i[:take]))
        got += take
        if got >= n:
            break
    return np.concatenate(dense, axis=0), np.concatenate(ids, axis=0)


def parity_check(net_path: Path, data_dir: Path, model: ValueNet, device: torch.device, rows: int = 2000) -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        print("cargo not on PATH; skipping Rust/Python parity check")
        return
    dense, ids = first_rows(data_dir, rows)
    model.eval()
    with torch.no_grad():
        py = model.predict_proba(
            torch.from_numpy(dense).to(device),
            torch.from_numpy(ids.astype(np.int64)).to(device),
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
        ).cpu().numpy()
    perturb_output_bias(model, -0.5)
    try:
        diff2 = check_parity_must_fail(py2, rs)
    except ParityError as e:
        raise SystemExit(str(e)) from e
    print(f"parity perturb-check ok  (diff rose to {diff2:.3e})")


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="prove parity ok/fail branches without cargo")
    ap.add_argument("--data", nargs="+")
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
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--id-dropout",
        type=float,
        default=0.2,
        help="replace slot ids with <unknown> this often (v2 only; features still applied)",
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
    vocab = data["vocab"]
    layout = int(data["layout_version"])
    train_pairs, val_pairs = split_by_game(data, seed=args.seed)
    f_card = int(data["card_features"].shape[1]) if data["card_features"] is not None else 0
    f_loc = int(data["loc_features"].shape[1]) if data["loc_features"] is not None else 0
    id_dropout = float(args.id_dropout) if layout == LAYOUT_VERSION else 0.0
    print(
        f"rows {data['n']}  shards {data['n_shards']}  vocab {len(vocab)}  "
        f"layout v{layout}  F_card {f_card}  F_loc {f_loc}  "
        f"train {len(train_pairs)}  val {len(val_pairs)}  device {device}  lr {lr}"
        + ("  (finetune)" if args.init is not None else "")
    )

    if args.init:
        model = load_init(Path(args.init), len(vocab), args.emb, hidden, device, layout)
    else:
        model = ValueNet(
            len(vocab),
            args.emb,
            hidden,
            layout_version=layout,
            f_card=f_card,
            f_loc=f_loc,
        ).to(device)
    if layout == LAYOUT_VERSION:
        model.set_feature_tables(
            data["card_features"],
            data["loc_features"],
            data["card_feat_names"],
            data["loc_feat_names"],
        )
        model.to(device)

    train_loader = DataLoader(
        RowSet(data, train_pairs),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(
        RowSet(data, val_pairs),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    best_state = None
    best_loss = float("inf")
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for dense, ids, y in train_loader:
            dense = dense.to(device)
            ids = ids.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logit = model(dense, ids, id_dropout=id_dropout)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * y.numel()
            n += y.numel()
        val_p = predict_all(model, val_loader, device)
        y_val = collect(data, val_pairs, "label")
        vl = log_loss(y_val, val_p)
        print(f"epoch {epoch:02d}  train_bce {total / max(n, 1):.4f}  val_logloss {vl:.4f}")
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

    val_p = predict_all(model, val_loader, device)
    y_val = collect(data, val_pairs, "label")
    hand = collect(data, val_pairs, "hand_eval")
    rounds = collect(data, val_pairs, "round")
    net_m = metrics(y_val, val_p)
    hand_m = metrics(y_val, hand)
    print("val net       " + fmt_row("", net_m).strip())
    print("val hand_eval " + fmt_row("", hand_m).strip())
    print(fmt_row("net", net_m))
    print(fmt_row("hand_eval", hand_m))
    cal = calibration(y_val, val_p)
    rnd = by_round(y_val, val_p, rounds, hand)
    for name, row in rnd.items():
        if row.get("n"):
            print(
                f"round {name:<4} n={row['n']:<5}  net {row['net']['logloss']:.4f}/{row['net']['auc'] if row['net']['auc'] == row['net']['auc'] else float('nan'):.4f}  "
                f"hand {row['hand_eval']['logloss']:.4f}/{row['hand_eval']['auc'] if row['hand_eval']['auc'] == row['hand_eval']['auc'] else float('nan'):.4f}"
            )

    origin = origin_reports(data, val_pairs, y_val, val_p)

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
        "id_dropout": id_dropout,
        "layout_version": layout,
        "init": str(args.init) if args.init else None,
        "finetune_lr": args.finetune_lr,
        "val": {"net": net_m, "hand_eval": hand_m},
        "calibration": cal,
        "by_round": rnd,
        "by_origin": origin.get("by_origin"),
        "by_matchup": origin.get("by_matchup"),
        "themed_package": origin.get("themed_package"),
    }
    meta = jsonable(meta)
    out = Path(args.out)
    export_json(model, vocab, meta, out)
    print(f"wrote {out}")
    parity_check(out, data_dirs[0], model, device)


if __name__ == "__main__":
    main()
