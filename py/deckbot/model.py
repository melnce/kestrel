"""Additive logistic model of deck strength against the field.

Features, in order: legendary, card, legendary×card, card pairs, count
tables (curve / spells / alignment, 13 bins each), distance to the nearest
real list (13 bins), total-cost linear and quadratic.

Prior variances are named constants matching the prototype. numpy + scipy
only; the MAP is IRLS with conjugate gradient, no torch.
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from deckbot.catalog import Catalog, Deck, parse_deck

# Prior variances: legendary, card, legendary×card, pair, count tables, total cost.
VAR_LEGENDARY = 0.1
VAR_CARD = 0.015
VAR_LEG_CARD = 0.002
VAR_PAIR = 0.0005
VAR_COUNT = 0.02
VAR_COST = 0.1
VAR_NOVELTY = 0.1
VAR = (VAR_LEGENDARY, VAR_CARD, VAR_LEG_CARD, VAR_PAIR, VAR_COUNT, VAR_COST)

COST_CENTER = 44.0
COST_SCALE = 8.0
COUNT_BINS = 13
SPELL_ST_ROW = 6


def quad(t):
    u = (t - COST_CENTER) / COST_SCALE
    return u, u * u


def _idx(cat: Catalog, deck: Deck) -> list[int]:
    c = sorted(cat.ci[x] for x in deck[1])
    l = cat.li[deck[0]]
    return (
        [l]
        + [cat.o_c + x for x in c]
        + [cat.o_lc + l * cat.n_c + x for x in c]
        + [cat.o_p + a * cat.n_c + b for a, b in itertools.combinations(c, 2)]
    )


def feature_matrix(cat: Catalog, decks: list[Deck]) -> sp.csr_matrix:
    """Sparse feature matrix, one row per deck. Same layout as prototype `F`."""
    if not decks:
        return sp.csr_matrix((0, cat.n_f))
    i_rows: list[np.ndarray] = []
    v_rows: list[np.ndarray] = []
    for d in decks:
        c = [cat.ci[x] for x in d[1]]
        q = cat.st[:, c].sum(1)
        u = quad(cat.co[c].sum())
        i = _idx(cat, d)
        i = (
            i
            + [cat.o_t + COUNT_BINS * k + int(v) for k, v in enumerate(q)]
            + [cat.o_n + cat.nov(cat.li[d[0]], c)]
            + [cat.n_f - 2, cat.n_f - 1]
        )
        i_rows.append(np.asarray(i, np.int64))
        v_rows.append(np.r_[np.ones(len(i) - 2), u])
    n = len(i_rows[0])
    data = np.concatenate(v_rows)
    indices = np.concatenate(i_rows)
    indptr = np.arange(0, n * len(i_rows) + 1, n)
    return sp.csr_matrix((data, indices, indptr), shape=(len(i_rows), cat.n_f))


def prior_scale(cat: Catalog, var: tuple[float, ...] = VAR) -> np.ndarray:
    return np.sqrt(
        np.r_[
            np.full(cat.n_l, var[0]),
            np.full(cat.n_c, var[1]),
            np.full(cat.n_l * cat.n_c, var[2]),
            np.full(cat.n_c * cat.n_c, var[3]),
            np.full(cat.n_t * COUNT_BINS, var[4]),
            np.full(COUNT_BINS, VAR_NOVELTY),
            np.full(2, var[5]),
        ]
    )


def fit(cat: Catalog, x: sp.spmatrix, y: np.ndarray, var: tuple[float, ...] = VAR) -> np.ndarray:
    """MAP logistic regression with Gaussian prior, IRLS + CG."""
    s = prior_scale(cat, var)
    z = (x @ sp.diags(s)).tocsr()
    used = np.unique(z.indices)
    z = z[:, used]
    zt = z.T.tocsr()
    b = np.zeros(len(used))
    for _ in range(8):
        q = 1 / (1 + np.exp(-z @ b))
        g = zt @ (y - q) - b
        w = np.maximum(q * (1 - q), 1e-4)
        h = sl.LinearOperator(
            (len(used),) * 2, matvec=lambda v: zt @ (w * (z @ v)) + v, dtype=float
        )
        d, _i = sl.cg(h, g, rtol=1e-4, maxiter=300)
        b = b + d
        if abs(d).max() < 1e-4:
            break
    out = np.zeros(cat.n_f)
    out[used] = b * s[used]
    return out


def logloss(x: sp.spmatrix, y: np.ndarray, b: np.ndarray) -> float:
    z = x @ b
    return float(np.mean(np.logaddexp(0, z) - y * z))


def load_games(
    sched_paths: list,
    games_paths: list,
) -> tuple[list[Deck], list[Deck], np.ndarray]:
    """Join schedule lines to result lines by id. Ignores a torn last result line."""
    a: list[Deck] = []
    b: list[Deck] = []
    y: list[float] = []
    for sched, games in zip(sched_paths, games_paths):
        if not games.exists() or not sched.exists():
            continue
        scores = _read_scores(games)
        for line in sched.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 4 or parts[0] not in scores:
                continue
            a.append(parse_deck(parts[2]))
            b.append(parse_deck(parts[3]))
            y.append(scores[parts[0]])
    return a, b, np.asarray(y, float)


def _read_scores(path) -> dict[str, float]:
    raw = path.read_bytes()
    if not raw:
        return {}
    if not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        raw = raw[: nl + 1] if nl >= 0 else b""
    out: dict[str, float] = {}
    for line in raw.decode("utf-8").splitlines():
        p = line.split()
        if len(p) == 3:
            out[p[0]] = float(p[1])
    return out
