"""Human-result correction: bot score + card/legendary residuals + player skill.

Fitted on few tournament records and shrunk hard. Without `--results` the
correction is off (beta=1, zero vector).
"""

from __future__ import annotations

import numpy as np

from deckbot.catalog import Catalog
from deckbot.model import SPELL_ST_ROW, feature_matrix


def hcorr(cat: Catalog, b: np.ndarray, verbose: int = 0):
    """Return (beta, mean_bot_score, correction in feature space)."""
    players = [
        p
        for p in cat.records
        if all(d[0] in cat.li and all(x in cat.ci for x in d[1]) for d in p.decks)
        and p.wins + p.losses > 0
        and len(p.decks) == 2
    ]
    if not players:
        return 1.0, 0.0, np.zeros(cat.n_f)

    s0 = np.array([feature_matrix(cat, p.decks[0:1]) @ b for p in players])[:, 0]
    s1 = np.array([feature_matrix(cat, p.decks[1:2]) @ b for p in players])[:, 0]
    s = (s0 + s1) / 2
    m = float(s.mean())
    s = s - m

    def clamp_spells(k: int) -> int:
        return min(4, max(1, k))

    sp = (
        np.array(
            [
                [sum(clamp_spells(cat.n_spells(d)) == j for d in p.decks) / 2 for j in (1, 2, 3, 4)]
                for p in players
            ],
            float,
        )
        * 0.45
    )
    n = len(players)
    w = np.array([p.wins for p in players], float)
    nobs = w + np.array([p.losses for p in players], float)
    mat = np.zeros((n, cat.n_l + cat.n_c))
    pl: dict[str, int] = {}
    k_pl = []
    for i, p in enumerate(players):
        k_pl.append(pl.setdefault(p.player.lower(), len(pl)))
        for d in p.decks:
            mat[i, cat.li[d[0]]] += 0.5
            for x in d[1]:
                mat[i, cat.n_l + cat.ci[x]] += 0.5
    z = np.zeros((n, len(pl)))
    z[np.arange(n), k_pl] = 1
    ev = np.array(
        [[p.event == e for e in ("Q1", "Q2", "Q3", "Main")] for p in players], float
    )
    x = np.c_[ev, s, sp / 0.45, mat, z]
    lam = np.r_[
        np.full(5, 1e-2),
        np.full(4, 1 / 0.03),
        np.full(cat.n_l, 1 / 0.02),
        np.full(cat.n_c, 1 / 0.003),
        np.full(len(pl), 10),
    ]
    q_ = np.zeros(x.shape[1])
    for _ in range(6):
        q = 1 / (1 + np.exp(-x @ q_))
        h = x.T @ (x * (nobs * q * (1 - q))[:, None]) + np.diag(lam)
        q_ = q_ + np.linalg.solve(h, x.T @ (w - nobs * q) - lam * q_)
    out = np.zeros(cat.n_f)
    out[: cat.n_l] = q_[9 : 9 + cat.n_l]
    out[cat.o_c : cat.o_c + cat.n_c] = q_[9 + cat.n_l : 9 + cat.n_l + cat.n_c]
    row = SPELL_ST_ROW
    out[cat.o_t + 13 * row : cat.o_t + 13 * row + 13] = [
        q_[5 + clamp_spells(j) - 1] for j in range(13)
    ]
    if verbose:
        print("beta", np.round(q_[4], 3), "spells", np.round(q_[5:9], 3))
    return max(0.2, float(q_[4])), m, out
