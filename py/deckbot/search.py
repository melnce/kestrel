"""Local search over the 12-card list, and disjoint two-deck search."""

from __future__ import annotations

import collections
import itertools
import random
import sys

import numpy as np

from deckbot.catalog import Catalog, Deck
from deckbot.model import VAR, feature_matrix, fit, quad

MIN_SPELLS = 2
MAX_SPELLS = 5


def _fix_spells(cat: Catalog, c: list[int], minsp: int, maxsp: int, bad: np.ndarray) -> list[int]:
    """Swap toward [minsp, maxsp] so a banned/filled start is still legal."""
    c = list(c)
    ns = int(cat.isp[c].sum())
    in_c = set(c)
    free_u = [i for i in range(cat.n_c) if not cat.isp[i] and i not in in_c and not bad[i]]
    free_s = [i for i in range(cat.n_c) if cat.isp[i] and i not in in_c and not bad[i]]
    while ns > maxsp and free_u:
        i = next(k for k, x in enumerate(c) if cat.isp[x])
        in_c.discard(c[i])
        c[i] = free_u.pop()
        in_c.add(c[i])
        ns -= 1
    while ns < minsp and free_s:
        i = next(k for k, x in enumerate(c) if not cat.isp[x])
        in_c.discard(c[i])
        c[i] = free_s.pop()
        in_c.add(c[i])
        ns += 1
    return c


def parts(cat: Catalog, b: np.ndarray):
    p = b[cat.o_p : cat.o_t].reshape(cat.n_c, cat.n_c)
    # F only stores unordered pairs at (a, b) with a < b. After MAP the lower
    # triangle is zero; triu keeps random test vectors consistent with F.
    p = np.triu(p, 1)
    return (
        b[: cat.n_l],
        b[cat.o_c : cat.o_c + cat.n_c],
        b[cat.o_lc : cat.o_lc + cat.n_l * cat.n_c].reshape(cat.n_l, cat.n_c),
        p + p.T,
    )


def gen(cat: Catalog, b: np.ndarray):
    return (
        b[cat.o_t : cat.o_t + cat.n_t * 13].reshape(cat.n_t, 13),
        b[-2:],
        b[cat.o_n : cat.o_n + 13],
    )


def cstat(cat: Catalog, c, g) -> float:
    t, q, _ = g
    k = cat.st[:, c].sum(1)
    u = quad(cat.co[c].sum())
    return float(t[np.arange(cat.n_t), k].sum() + q[0] * u[0] + q[1] * u[1])


def climb_value(cat: Catalog, leg_i: int, c, L, C, lc, p, g) -> float:
    """Dense score of a 12-card index list. Must match `feature_matrix @ b`."""
    v = C + lc[leg_i]
    c = list(c)
    return float(
        L[leg_i]
        + v[c].sum()
        + p[np.ix_(c, c)].sum() / 2
        + cstat(cat, c, g)
        + g[2][cat.nov(leg_i, c)]
    )


def nongame_delta(
    cat: Catalog, leg_i: int, c, x: int, g, drop: tuple[str, ...] = ()
) -> np.ndarray:
    """Change in count/cost/novelty if card `x` is replaced by each index.

    `drop` names terms to omit (`novelty`, `counts`, `cost`). Production
    climb passes `drop=()`; the sabotage test drops `novelty`.
    """
    t, qd, nv = g
    ov = cat.hm[leg_i][:, c].sum(1)
    k0 = cat.st[:, c].sum(1)
    t0 = cat.co[c].sum()
    g0 = cstat(cat, c, g)
    kk = k0[:, None] - cat.st[:, [x]] + cat.st
    u = quad(t0 - cat.co[x] + cat.co)
    extra = np.zeros(cat.n_c)
    if "counts" not in drop and "cost" not in drop:
        extra = extra + t[np.arange(cat.n_t)[:, None], kk].sum(0) + qd[0] * u[0] + qd[1] * u[1] - g0
    else:
        if "counts" not in drop:
            extra = extra + t[np.arange(cat.n_t)[:, None], kk].sum(0) - t[np.arange(cat.n_t), k0].sum()
        if "cost" not in drop:
            u0 = quad(t0)
            extra = extra + qd[0] * u[0] + qd[1] * u[1] - (qd[0] * u0[0] + qd[1] * u0[1])
    if "novelty" not in drop:
        extra = extra + nv[
            12 - np.minimum(12, (ov[:, None] - cat.hm[leg_i][:, [x]] + cat.hm[leg_i]).max(0))
        ] - nv[12 - ov.max()]
    return extra


def swap_delta(
    cat: Catalog, leg_i: int, c, x: int, v, p, g, drop: tuple[str, ...] = ()
) -> np.ndarray:
    """Length-nC delta of climb_value if `x` (in `c`) is replaced by each card."""
    s_p = p[:, c].sum(1)
    extra = nongame_delta(cat, leg_i, c, x, g, drop=drop)
    return v + s_p - p[:, x] - (v[x] + s_p[x]) + extra


def climb(
    cat: Catalog,
    leg_i: int,
    c,
    L,
    C,
    lc,
    p,
    g,
    ban=(),
    minsp: int = MIN_SPELLS,
    maxsp: int = MAX_SPELLS,
    rng=random,
    drop: tuple[str, ...] = (),
):
    """Best single-swap ascent. `c` is a list of card indices.

    `drop` omits named terms from the swap *delta* only (sabotage). The
    returned value is always the full `climb_value`.
    """
    del rng
    v = C + lc[leg_i]
    c = list(c)
    bad = np.zeros(cat.n_c, bool)
    if len(list(ban)):
        bad[list(ban)] = True
    c = [x for x in c if not bad[x]]
    free = [x for x in range(cat.n_c) if not bad[x] and x not in c]
    while len(c) < 12 and free:
        ns = cat.isp[c].sum() if c else 0
        pick = None
        best_s = -1e9
        for j in free:
            n2 = ns + cat.isp[j]
            if not c:
                n2 = cat.isp[j]
            if len(c) == 11 and (n2 < minsp or n2 > maxsp):
                continue
            s = float(v[j] + (p[j, c].sum() if c else 0))
            if s > best_s:
                best_s = s
                pick = j
        if pick is None:
            pick = free[0]
        c.append(pick)
        free.remove(pick)
    if len(c) != 12:
        return sorted(c), -1e9
    c = _fix_spells(cat, c, minsp, maxsp, bad)
    if len(c) != 12:
        return sorted(c), -1e9
    for _ in range(cat.n_c * 12 + 8):
        ns = cat.isp[c].sum()
        best = (1e-9, None)
        for i, x in enumerate(c):
            gv = swap_delta(cat, leg_i, c, x, v, p, g, drop=drop)
            gv = np.where(bad, -9, gv)
            gv[c] = -9
            n2 = ns - cat.isp[x] + cat.isp
            gv = np.where((n2 < minsp) | (n2 > maxsp), -9, gv)
            j = int(gv.argmax())
            if gv[j] > best[0]:
                best = (gv[j], (i, j))
        if best[1] is None:
            break
        c[best[1][0]] = best[1][1]
    c = sorted(c)
    return c, climb_value(cat, leg_i, c, L, C, lc, p, g)


def parse_field_events(spec: str | None) -> dict[str, float] | None:
    """Parse `--field-events Event=weight,...`. None/empty → all events count 1."""
    if spec is None or not str(spec).strip():
        return None
    out: dict[str, float] = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--field-events: want Event=weight, got {part!r}")
        name, raw = part.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"--field-events: empty event name in {part!r}")
        out[name] = float(raw)
    return out or None


def field(
    cat: Catalog, field_events: dict[str, float] | None = None
) -> tuple[list[Deck], np.ndarray]:
    """Opponent mix: 75% tournament frequency + 25% sqrt list weights.

    `--field-events Event=weight` is the weight per deck for that event.
    Without it every event in the records counts 1. An event named in the
    argument that does not appear in the records is an error.
    `Q3=1,Main=2` matches the old hardcoded mix.
    """
    rec_events = {r.event for r in cat.records}
    if field_events:
        missing = [e for e in field_events if e not in rec_events]
        if missing:
            raise ValueError(
                "--field-events: not in records: " + ", ".join(missing)
            )
        event_w = field_events
    else:
        event_w = {e: 1.0 for e in rec_events}

    t_lists = sum(n**0.5 for *_, n in cat.weighted)
    w: dict[Deck, float] = {}
    list_frac = 0.25 if cat.records else 1.0
    if t_lists > 0:
        for leg, cs, n in cat.weighted:
            w[(leg, cs)] = w.get((leg, cs), 0.0) + list_frac * n**0.5 / t_lists
    if cat.records:
        c: collections.Counter[Deck] = collections.Counter()
        for rec in cat.records:
            ew = event_w.get(rec.event)
            if not ew:
                continue
            for d in rec.decks:
                if d in cat.pool_set:
                    c[d] += ew
        tot = sum(c.values())
        if tot:
            for d, n in c.items():
                w[d] = w.get(d, 0.0) + 0.75 * n / tot
    keys = list(w)
    vals = np.array([w[k] for k in keys], float)
    s = vals.sum()
    if s <= 0:
        raise ValueError("empty field")
    return keys, vals / s


def posterior(cat: Catalog, x, y, rng: np.random.Generator, k: int, var=VAR):
    """Perturb-and-MAP: Poisson-reweighted bootstrap of the games."""
    out = []
    if len(y) == 0:
        return out
    for _ in range(k):
        r = np.repeat(np.arange(len(y)), rng.poisson(1, len(y)))
        if len(r) == 0:
            r = np.arange(len(y))
        out.append(fit(cat, x[r], y[r], var))
    return out


def starts(cat: Catalog, b: np.ndarray, leg_i: int, k: int = 25) -> list[list[int]]:
    ds = [d for d in cat.pool if d[0] == cat.legs[leg_i]]
    s = feature_matrix(cat, ds) @ b
    order = np.argsort(-s)
    return [[cat.ci[x] for x in ds[i][1]] for i in order[:k]]


def optimise(
    cat: Catalog,
    leg_i: int,
    b: np.ndarray,
    start_lists: list[list[int]],
    ban=(),
) -> list[tuple[float, tuple[int, ...]]]:
    L, C, lc, p = parts(cat, b)
    g = gen(cat, b)
    best = []
    ban_set = set(ban)
    for s in start_lists:
        c = [x for x in s if x not in ban_set]
        free = [x for x in range(cat.n_c) if x not in ban_set and x not in c]
        while len(c) < 12 and free:
            c.append(max(free, key=lambda x: C[x] + lc[leg_i, x] + p[x, c].sum()))
            free.remove(c[-1])
        if len(c) < 12:
            continue
        q, val = climb(cat, leg_i, c, L, C, lc, p, g, ban=ban)
        best.append((val, tuple(int(i) for i in q)))
    return sorted(set(best), reverse=True)


def _pair_score_fn(cat: Catalog, b: np.ndarray):
    L, C, lc, p = parts(cat, b)
    g = gen(cat, b)

    def s(leg_i, c):
        c = list(c)
        k = int(cat.isp[c].sum())
        if k < MIN_SPELLS or k > MAX_SPELLS:
            return -99.0
        return climb_value(cat, leg_i, c, L, C, lc, p, g)

    return s, (L, C, lc, p, g)


def joint(cat: Catalog, l1, c1, l2, c2, s, m):
    while True:
        c1, v1 = climb(cat, l1, c1, *m, ban=c2)
        c2, v2 = climb(cat, l2, c2, *m, ban=c1)
        best = (v1 + v2 + 1e-6, None)
        for i in range(12):
            for j in range(12):
                a = c1[:]
                b = c2[:]
                a[i], b[j] = b[j], a[i]
                t = s(l1, a) + s(l2, b)
                if t > best[0]:
                    best = (t, (a, b))
        if best[1] is None:
            return v1 + v2, tuple(sorted(map(int, c1))), tuple(sorted(map(int, c2)))
        c1, c2 = best[1]


def _pair_key(
    cat: Catalog, d1: Deck, d2: Deck
) -> tuple[int, tuple[int, ...], int, tuple[int, ...]] | None:
    if d1[0] == d2[0]:
        return None
    if d1[0] not in cat.li or d2[0] not in cat.li:
        return None
    if set(d1[1]) & set(d2[1]):
        return None
    if not all(x in cat.ci for x in d1[1] + d2[1]):
        return None
    a = (cat.li[d1[0]], tuple(cat.ci[x] for x in d1[1]))
    b = (cat.li[d2[0]], tuple(cat.ci[x] for x in d2[1]))
    if a <= b:
        return (a[0], a[1], b[0], b[1])
    return (b[0], b[1], a[0], a[1])


def _take_starts(
    keys: list[tuple[int, tuple[int, ...], int, tuple[int, ...]]],
    max_starts: int,
    rng: np.random.Generator,
) -> list[tuple[int, tuple[int, ...], int, tuple[int, ...]]]:
    if max_starts == 0 or len(keys) <= max_starts:
        return keys
    idx = rng.choice(len(keys), size=max_starts, replace=False)
    return [keys[int(i)] for i in idx]


def pair_starts(
    cat: Catalog,
    max_starts: int = 300,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, tuple[int, ...], int, tuple[int, ...]]]:
    """Start pairs for `pairs_search`. 0 = all; default 300.

    With records: only disjoint pairs people brought. Without: a seeded
    random sample of disjoint real-list pairs, never a full enumeration
    unless max_starts is 0.
    """
    rng = rng or np.random.default_rng(0)
    if cat.records:
        keys: list[tuple[int, tuple[int, ...], int, tuple[int, ...]]] = []
        seen: set[tuple] = set()
        for rec in cat.records:
            if len(rec.decks) != 2:
                continue
            k = _pair_key(cat, rec.decks[0], rec.decks[1])
            if k is None or k in seen:
                continue
            seen.add(k)
            keys.append(k)
        return _take_starts(keys, max_starts, rng)

    by_leg: dict[str, list[Deck]] = collections.defaultdict(list)
    for d in cat.pool:
        by_leg[d[0]].append(d)
    legs = [lg for lg, ds in by_leg.items() if ds]
    if len(legs) < 2:
        return []

    if max_starts == 0:
        keys = []
        seen = set()
        for d1, d2 in itertools.combinations(cat.pool, 2):
            k = _pair_key(cat, d1, d2)
            if k is None or k in seen:
                continue
            seen.add(k)
            keys.append(k)
        return keys

    keys = []
    seen = set()
    attempts = 0
    cap = max(max_starts * 400, 10_000)
    while len(keys) < max_starts and attempts < cap:
        attempts += 1
        i, j = (int(x) for x in rng.choice(len(legs), size=2, replace=False))
        d1 = by_leg[legs[i]][int(rng.integers(len(by_leg[legs[i]])))]
        d2 = by_leg[legs[j]][int(rng.integers(len(by_leg[legs[j]])))]
        k = _pair_key(cat, d1, d2)
        if k is None or k in seen:
            continue
        seen.add(k)
        keys.append(k)
    return keys


def pairs_search(
    cat: Catalog,
    b: np.ndarray,
    max_starts: int = 300,
    rng: np.random.Generator | None = None,
) -> list[tuple[float, tuple[int, tuple[int, ...], int, tuple[int, ...]]]]:
    """Two decks, different legendaries, no shared card."""
    s, m = _pair_score_fn(cat, b)
    seeds = pair_starts(cat, max_starts=max_starts, rng=rng)
    out = {}
    n = len(seeds)
    for i, k in enumerate(seeds):
        print(f"pairs start {i + 1}/{n}", file=sys.stderr, flush=True)
        w, c1, c2 = joint(cat, k[0], list(k[1]), k[2], list(k[3]), s, m)
        if set(c1) & set(c2) or k[0] == k[2]:
            continue
        if not (MIN_SPELLS <= int(cat.isp[list(c1)].sum()) <= MAX_SPELLS):
            continue
        if not (MIN_SPELLS <= int(cat.isp[list(c2)].sum()) <= MAX_SPELLS):
            continue
        if len(c1) != 12 or len(c2) != 12:
            continue
        out[(k[0], c1, k[2], c2)] = w
    return sorted(((v, k) for k, v in out.items()), reverse=True)


def vs_field_rate(cat: Catalog, b: np.ndarray, deck: Deck, fd: list[Deck], fw: np.ndarray) -> float:
    z = float((feature_matrix(cat, [deck]) @ b)[0] - (feature_matrix(cat, fd) @ b) @ fw)
    return float(1 / (1 + np.exp(-z)))


N_CONTEXT_LEGS = 4
N_CONTEXT_DECKS = 6
CARD_RATING_SCALE = 25


def context_decks(
    cat: Catalog,
    b: np.ndarray,
    n_legs: int = N_CONTEXT_LEGS,
    n_decks: int = N_CONTEXT_DECKS,
) -> list[tuple[int, tuple[int, ...]]]:
    """`n_decks` best optimised lists of each of the `n_legs` strongest Legendaries."""
    scored: list[tuple[float, int, list]] = []
    for li in range(cat.n_l):
        st = starts(cat, b, li, k=max(12, n_decks * 4))
        opt = optimise(cat, li, b, st)
        top = float(opt[0][0]) if opt else -1e18
        scored.append((top, li, opt))
    scored.sort(reverse=True)
    out: list[tuple[int, tuple[int, ...]]] = []
    for _v, li, opt in scored[:n_legs]:
        for _vv, c in opt[:n_decks]:
            out.append((li, c))
    return out


def _count_json(n: float):
    r = round(float(n))
    if abs(float(n) - r) < 1e-9:
        return int(r)
    return float(n)


def card_context_ratings(
    cat: Catalog,
    b: np.ndarray,
    decks: list[tuple[int, tuple[int, ...]]] | None = None,
) -> list[dict]:
    """Card ratings from how a card sits in good decks, not the bare coefficient.

    For each of the 6 best optimised decks of the 4 strongest Legendaries:
    `card + legendary×card + pair-sum(deck) * 11 / (12 - card in deck)`.
    Subtract the list-count-weighted mean over cards, then ×25 (percentage
    points near a 50% win rate). `b` should be half-corrected.
    """
    if decks is None:
        decks = context_decks(cat, b)
    _L, C, lc, p = parts(cat, b)
    raw = np.zeros(cat.n_c)
    for i in range(cat.n_c):
        vals = []
        for li, c in decks:
            in_deck = int(i in c)
            pair = float(p[i, list(c)].sum()) if c else 0.0
            vals.append(C[i] + lc[li, i] + pair * 11 / (12 - in_deck))
        raw[i] = float(np.mean(vals)) if vals else 0.0
    n_lists = np.array(
        [
            sum(n for _leg, cs, n in cat.weighted if cat.cards[i] in cs)
            for i in range(cat.n_c)
        ],
        float,
    )
    wsum = float(n_lists.sum())
    center = float(np.dot(n_lists, raw) / wsum) if wsum else float(raw.mean())
    rating = CARD_RATING_SCALE * (raw - center)
    order = np.argsort(-rating)
    return [
        {
            "id": cat.cards[int(i)],
            "rating": float(rating[int(i)]),
            "n_lists": _count_json(n_lists[int(i)]),
        }
        for i in order
    ]
