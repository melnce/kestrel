#!/usr/bin/env python3
"""Score a value net on explored self-play shards against real outcomes.

Uses only rows with no exploration at or after them in the same game, then
prints one table row per slice:

  no_explore_earlier  — no exploration anywhere earlier in the game
  after_own           — the round right after this seat explored
  after_opp           — right after the opponent explored
  after_both          — right after both seats explored
  later               — later rows in the on-policy suffix
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_value import (
    RowSet,
    all_row_pairs,
    calibration,
    find_shards,
    load_shards,
    metrics,
    outcome_clean_mask,
    predict_all,
)
from value_arch import load_net_json, uses_features

SLICE_NAMES = (
    "no_explore_earlier",
    "after_own",
    "after_opp",
    "after_both",
    "later",
)


def concat(data: dict, key: str) -> np.ndarray:
    return np.concatenate([np.asarray(a) for a in data[key]], axis=0)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, buckets: int = 10) -> float:
    n = int(np.asarray(y).shape[0])
    if n == 0:
        return float("nan")
    acc = 0.0
    for row in calibration(y, p, buckets):
        if not row["n"] or row["mean_pred"] is None or row["mean_label"] is None:
            continue
        acc += row["n"] * abs(row["mean_pred"] - row["mean_label"])
    return float(acc / n)


def clustered_diff_se(diff: np.ndarray, gid: np.ndarray) -> float:
    """Cluster-robust SE of mean(pred - outcome), clustered by game_id."""
    diff = np.asarray(diff, dtype=np.float64).reshape(-1)
    gid = np.asarray(gid).reshape(-1)
    n = int(diff.shape[0])
    if n == 0:
        return float("nan")
    mean = float(diff.mean())
    groups: dict[int, list[float]] = {}
    for d, g in zip(diff, gid):
        groups.setdefault(int(g), []).append(float(d))
    gcount = len(groups)
    if gcount < 2:
        return float("nan")
    acc = 0.0
    for vals in groups.values():
        s = sum(v - mean for v in vals)
        acc += s * s
    var = (gcount / (gcount - 1.0)) * acc / (n * n)
    return float(np.sqrt(var))


def row_slices(
    gid: np.ndarray,
    rnd: np.ndarray,
    seat: np.ndarray,
    explored: np.ndarray,
) -> np.ndarray:
    """Slice id per row: -1 skip, 0..4 = SLICE_NAMES."""
    gid = np.asarray(gid)
    rnd = np.asarray(rnd)
    seat = np.asarray(seat)
    explored = np.asarray(explored)
    n = int(gid.shape[0])
    out = np.full(n, -1, dtype=np.int8)
    last_ex: dict[int, int] = {}
    bits: dict[tuple[int, int, int], int] = {}
    for i in range(n):
        g = int(gid[i])
        r = int(rnd[i])
        s = int(seat[i])
        e = int(explored[i])
        bits[(g, s, r)] = e
        if e != 0:
            prev = last_ex.get(g)
            if prev is None or r > prev:
                last_ex[g] = r
    for i in range(n):
        g = int(gid[i])
        r = int(rnd[i])
        s = int(seat[i])
        cut = last_ex.get(g)
        if cut is not None and r <= cut:
            continue
        if cut is None:
            out[i] = 0
            continue
        if r == cut + 1:
            prev = bits.get((g, s, cut), 0)
            own = prev & 1
            opp = (prev >> 1) & 1
            if own and opp:
                out[i] = 3
            elif own:
                out[i] = 1
            elif opp:
                out[i] = 2
            else:
                out[i] = 4
        else:
            out[i] = 4
    return out


def _fmt(x, width: int, prec: int = 4) -> str:
    if x is None or (isinstance(x, float) and (x != x or x in (float("inf"), float("-inf")))):
        return f"{'n/a':>{width}}"
    return f"{x:{width}.{prec}f}"


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'slice':<20} {'n':>7} {'mean_pred':>10} {'mean_y':>10} "
        f"{'diff':>10} {'se':>10} {'logloss':>9} {'auc':>8} {'ece':>8}"
    )
    print(header)
    for row in rows:
        n = int(row["n"])
        if n == 0:
            print(
                f"{row['slice']:<20} {0:7d} {'n/a':>10} {'n/a':>10} "
                f"{'n/a':>10} {'n/a':>10} {'n/a':>9} {'n/a':>8} {'n/a':>8}"
            )
            continue
        print(
            f"{row['slice']:<20} {n:7d} {_fmt(row['mean_pred'], 10)} {_fmt(row['mean_y'], 10)} "
            f"{_fmt(row['diff'], 10)} {_fmt(row['se'], 10)} {_fmt(row['logloss'], 9)} "
            f"{_fmt(row['auc'], 8)} {_fmt(row['ece'], 8)}"
        )


def slice_metrics(
    pred: np.ndarray,
    y: np.ndarray,
    gid: np.ndarray,
    mask: np.ndarray,
    name: str,
) -> dict:
    n = int(mask.sum())
    out = {
        "slice": name,
        "n": n,
        "mean_pred": None,
        "mean_y": None,
        "diff": None,
        "se": None,
        "logloss": None,
        "auc": None,
        "ece": None,
    }
    if n == 0:
        return out
    p = np.asarray(pred[mask], dtype=np.float64)
    yy = np.asarray(y[mask], dtype=np.float64)
    gg = np.asarray(gid[mask])
    m = metrics(yy, p)
    diff = p - yy
    out.update(
        {
            "mean_pred": float(p.mean()),
            "mean_y": float(yy.mean()),
            "diff": float(diff.mean()),
            "se": clustered_diff_se(diff, gg),
            "logloss": m["logloss"],
            "auc": m["auc"],
            "ece": expected_calibration_error(yy, p),
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", required=True, help="value-net json")
    ap.add_argument("--data", required=True, help="datagen output directory")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4096)
    args = ap.parse_args()

    data_dir = Path(args.data)
    shards = find_shards([data_dir])
    data = load_shards(shards)
    layout = int(data["layout_version"])
    vocab = data["vocab"]
    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    model = load_net_json(Path(args.net), device, layout, len(vocab))
    if uses_features(layout):
        model.set_feature_tables(
            data["card_features"],
            data["loc_features"],
            data["card_feat_names"],
            data["loc_feat_names"],
        )
        model.to(device)

    data["target"] = [np.asarray(a, dtype=np.float32) for a in data["label"]]
    pairs = all_row_pairs(data)
    loader = DataLoader(
        RowSet(data, pairs),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
    )
    pred_pairs = predict_all(model, loader, device)

    gid = concat(data, "game_id")
    rnd = concat(data, "round")
    seat = concat(data, "seat")
    y = concat(data, "label")
    explored = concat(data, "explored")
    if pred_pairs.shape[0] != y.shape[0]:
        raise SystemExit(f"prediction length {pred_pairs.shape[0]} != rows {y.shape[0]}")

    clean = outcome_clean_mask(data, pairs)
    slices = row_slices(gid, rnd, seat, explored)
    # Eligible rows: no exploration at or after (clean). Slice -1 is the rest.
    table = []
    for sid, name in enumerate(SLICE_NAMES):
        mask = clean & (slices == sid)
        table.append(slice_metrics(pred_pairs, y, gid, mask, name))
    print_table(table)
    print(f"rows {int(y.shape[0])}  outcome-clean {int(clean.sum())}  device {device}")


if __name__ == "__main__":
    main()
