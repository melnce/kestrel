#!/usr/bin/env python3
"""Bradley-Terry / Elo ladder from `matchup --results-csv` files.

Players are policy spec strings (e.g. `matrix-net:nets/gen5.json`). `matrix`
is anchored at Elo 0. Pure NumPy; no new dependencies.

    python py/elo.py nets/results.csv [more.csv ...]
    python py/elo.py --selftest
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

SCALE = 400.0
LN10 = math.log(10.0)
ANCHOR = "matrix"


def load_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    return rows


def matches_from_rows(rows: list[dict[str, str]]) -> list[tuple[str, str, float, int]]:
    """(a, b, A's score-points, n games). Draws and capped count as 0.5 each."""
    out: list[tuple[str, str, float, int]] = []
    for row in rows:
        a = (row.get("a") or "").strip()
        b = (row.get("b") or "").strip()
        if not a or not b:
            continue
        try:
            n = int(float(row.get("games") or 0))
        except ValueError:
            continue
        if n <= 0:
            continue
        aw = _f(row.get("a_wins"), 0.0)
        bw = _f(row.get("b_wins"), 0.0)
        draws = _f(row.get("draws"), 0.0)
        capped = _f(row.get("capped"), 0.0)
        score_a = aw + 0.5 * (draws + capped)
        out.append((a, b, score_a, n))
    return out


def _f(v: str | None, default: float) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def fit_elo(
    matches: list[tuple[str, str, float, int]],
    anchor: str = ANCHOR,
    ridge: float = 1e-4,
    max_iter: int = 80,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, int]]:
    """Newton / Fisher scoring. Returns players, elo, se, games-per-player."""
    players: list[str] = []
    seen: set[str] = set()
    for a, b, _, _ in matches:
        for p in (a, b):
            if p not in seen:
                seen.add(p)
                players.append(p)
    if anchor not in seen:
        players.append(anchor)
        seen.add(anchor)

    idx = {p: i for i, p in enumerate(players)}
    k = len(players)
    free = [i for i in range(k) if players[i] != anchor]
    m = len(free)
    inv = {i: t for t, i in enumerate(free)}
    r = np.zeros(k)
    games = {p: 0 for p in players}
    for a, b, _, n in matches:
        games[a] += n
        games[b] += n

    if m == 0:
        return players, r, np.zeros(k), games

    h = np.eye(m) * ridge
    for _ in range(max_iter):
        g = np.zeros(m)
        h = np.eye(m) * ridge
        for a, b, s, n in matches:
            i, j = idx[a], idx[b]
            p = 1.0 / (1.0 + 10.0 ** ((r[j] - r[i]) / SCALE))
            p = min(max(p, 1e-15), 1.0 - 1e-15)
            d = (LN10 / SCALE) * (s - n * p)
            w = n * p * (1.0 - p) * (LN10 / SCALE) ** 2
            if i in inv:
                g[inv[i]] += d
                h[inv[i], inv[i]] += w
            if j in inv:
                g[inv[j]] -= d
                h[inv[j], inv[j]] += w
            if i in inv and j in inv:
                h[inv[i], inv[j]] -= w
                h[inv[j], inv[i]] -= w
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(h, g, rcond=None)
        for t, i in enumerate(free):
            r[i] += step[t]
        if float(np.max(np.abs(step))) < 1e-8:
            break

    try:
        cov = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(h)
    se = np.zeros(k)
    for t, i in enumerate(free):
        se[i] = math.sqrt(max(float(cov[t, t]), 0.0))
    return players, r, se, games


def format_table(
    players: list[str],
    elo: np.ndarray,
    se: np.ndarray,
    games: dict[str, int],
) -> str:
    z = 1.96
    order = sorted(range(len(players)), key=lambda i: (-elo[i], players[i]))
    name_w = max(6, max(len(players[i]) for i in order))
    lines = [
        f"{'player':<{name_w}}  {'Elo':>8}  {'95% CI':>21}  {'games':>7}",
    ]
    for i in order:
        lo = elo[i] - z * se[i]
        hi = elo[i] + z * se[i]
        lines.append(
            f"{players[i]:<{name_w}}  {elo[i]:8.1f}  [{lo:8.1f}, {hi:8.1f}]  {games[players[i]]:7d}"
        )
    return "\n".join(lines)


def selftest() -> None:
    """Synthetic results with a known order: matrix > greedy > random."""
    header = (
        "timestamp,a,b,seed,pairing,deck_mode,games,"
        "a_wins,b_wins,draws,capped,pair_score,ci_lo,ci_hi,elo,elo_lo,elo_hi,sprt"
    )
    # ~70% matrix vs greedy, ~90% greedy vs random, ~99% matrix vs random.
    rows = [
        "t,matrix,greedy,1,on,starter,400,280,120,0,0,,,,,,,",
        "t,greedy,random,1,on,starter,400,360,40,0,0,,,,,,,",
        "t,matrix,random,1,on,starter,400,396,4,0,0,,,,,,,",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "results.csv"
        path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
        matches = matches_from_rows(load_rows([path]))
        players, elo, se, games = fit_elo(matches)
        by_name = {p: elo[i] for i, p in enumerate(players)}
        assert abs(by_name["matrix"]) < 1e-6, by_name
        assert by_name["matrix"] > by_name["greedy"] > by_name["random"], by_name
        assert games["matrix"] == 800, games
        assert games["greedy"] == 800, games
        assert games["random"] == 800, games
        # Rough Elo from 70% is about +147; 90% about +382 vs opponent.
        assert by_name["greedy"] < -50, by_name
        assert by_name["random"] < by_name["greedy"] - 50, by_name
        print(format_table(players, elo, se, games))
        print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="*", type=Path, help="results CSV from matchup --results-csv")
    ap.add_argument("--selftest", action="store_true", help="synthetic order check")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.csv:
        ap.error("need RESULTS.csv [more.csv ...] (or --selftest)")
    rows = load_rows(args.csv)
    matches = matches_from_rows(rows)
    if not matches:
        raise SystemExit("no matchup rows in the given CSV files")
    players, elo, se, games = fit_elo(matches)
    print(format_table(players, elo, se, games))


if __name__ == "__main__":
    main()
