"""Model, climb, pairs, and sabotage gates for deckbot."""

from __future__ import annotations

import collections
import json

import numpy as np
import pytest

from deckbot.catalog import Record, catalog_from_docs, format_deck, load_records_json, parse_deck
from deckbot.hcorr import HALF_CORR, record_events
from deckbot.run import _finalists, parse_tagged_decks
from deckbot.model import feature_matrix, fit
from deckbot.search import (
    MAX_SPELLS,
    MIN_SPELLS,
    card_context_ratings,
    climb,
    climb_value,
    field,
    gen,
    pair_starts,
    pairs_search,
    parse_field_events,
    parts,
    swap_delta,
)

# Fitted deck scores vs a known additive truth; cited in the PR.
SYNTHETIC_GAMES = 12_000
SYNTHETIC_CARDS = 60


def _synth_catalog(n_cards=SYNTHETIC_CARDS, n_legs=3, seed=0):
    rng = np.random.default_rng(seed)
    collect = []
    for i in range(n_cards):
        collect.append(
            {
                "id": f"c{i:02d}",
                "type": "spell" if i < 12 else "unit",
                "cost": int(i % 8) + 1,
                "alignment": ["good", "evil", "neutral"][i % 3],
                "legendary": False,
            }
        )
    ids = [c["id"] for c in collect]
    legs = [f"leg{k}" for k in range(n_legs)]
    items = list(collect)
    for leg in legs:
        items.append(
            {
                "id": leg,
                "type": "unit",
                "cost": 7,
                "alignment": "neutral",
                "legendary": True,
            }
        )
    lists = {}
    used: set[int] = set()
    for k, leg in enumerate(legs):
        rows = []
        for j in range(8):
            local = np.random.default_rng(seed * 1000 + k * 8 + j)
            spells = local.choice(12, size=3, replace=False)
            units = local.choice(np.arange(12, n_cards), size=9, replace=False)
            idx = [int(x) for x in list(spells) + list(units)]
            used.update(idx)
            rows.append([1.0] + idx)
        lists[leg] = rows
    for cidx in range(n_cards):
        if cidx in used:
            continue
        if cidx < 12:
            sp = [cidx] + [x for x in range(12) if x != cidx][:2]
            un = list(range(12, 21))
        else:
            sp = [0, 1, 2]
            un = [cidx] + [x for x in range(12, n_cards) if x != cidx][:8]
        lists[legs[0]].append([1.0] + [int(x) for x in sp + un])
        used.add(cidx)
    return catalog_from_docs(items, {"cards": ids, "lists": lists})


def _rand_deck(cat, rng):
    spells = [i for i in range(cat.n_c) if cat.isp[i]]
    units = [i for i in range(cat.n_c) if not cat.isp[i]]
    nsp = int(rng.integers(MIN_SPELLS, MAX_SPELLS + 1))
    si = rng.choice(spells, size=nsp, replace=False)
    ui = rng.choice(units, size=12 - nsp, replace=False)
    idx = sorted(int(x) for x in list(si) + list(ui))
    leg = int(rng.integers(cat.n_l))
    return cat.deck_from_idx(leg, idx)


def test_fitted_scores_correlate_with_additive_truth():
    cat = _synth_catalog()
    assert cat.n_c == SYNTHETIC_CARDS
    rng = np.random.default_rng(1)
    true_leg = rng.normal(0, 0.55, cat.n_l)
    true_card = rng.normal(0, 0.40, cat.n_c)

    def truth(d):
        return float(true_leg[cat.li[d[0]]] + true_card[cat.card_idx(d[1])].sum())

    a = [_rand_deck(cat, rng) for _ in range(SYNTHETIC_GAMES)]
    b = [_rand_deck(cat, rng) for _ in range(SYNTHETIC_GAMES)]
    z = np.array([truth(x) - truth(y) for x, y in zip(a, b)])
    p = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p).astype(float)
    x = (feature_matrix(cat, a) - feature_matrix(cat, b)).tocsr()
    coef = fit(cat, x, y)
    hold = [_rand_deck(cat, rng) for _ in range(120)]
    pred = (feature_matrix(cat, hold) @ coef).ravel()
    real = np.array([truth(d) for d in hold])
    pred = pred - pred.mean()
    real = real - real.mean()
    corr = float(np.corrcoef(pred, real)[0, 1])
    assert corr > 0.9, f"corr={corr:.3f} with {SYNTHETIC_GAMES} games"


def test_climb_value_matches_sparse_matrix():
    cat = _synth_catalog(n_cards=24, n_legs=2, seed=2)
    rng = np.random.default_rng(3)
    b = rng.normal(0, 0.08, cat.n_f)
    b[cat.o_n : cat.o_n + 13] = np.linspace(-0.8, 0.8, 13)
    L, C, lc, p = parts(cat, b)
    g = gen(cat, b)
    start = [cat.ci[x] for x in cat.pool[0][1]]
    li = cat.li[cat.pool[0][0]]
    ban = [start[0]]
    q, v = climb(cat, li, start, L, C, lc, p, g, ban=ban)
    assert len(q) == 12
    assert len(set(q)) == 12
    assert start[0] not in q
    nsp = int(cat.isp[q].sum())
    assert MIN_SPELLS <= nsp <= MAX_SPELLS
    deck = cat.deck_from_idx(li, q)
    sparse = float((feature_matrix(cat, [deck]) @ b)[0])
    assert abs(v - sparse) < 1e-6, f"climb {v} sparse {sparse}"
    # Same identity on the unclimbed start.
    v0 = climb_value(cat, li, start, L, C, lc, p, g)
    d0 = cat.deck_from_idx(li, start)
    s0 = float((feature_matrix(cat, [d0]) @ b)[0])
    assert abs(v0 - s0) < 1e-6


def test_sabotage_drop_novelty_breaks_delta_equality():
    cat = _synth_catalog(n_cards=24, n_legs=2, seed=4)
    rng = np.random.default_rng(5)
    b = rng.normal(0, 0.05, cat.n_f)
    b[cat.o_n : cat.o_n + 13] = np.linspace(-1.5, 1.5, 13)
    L, C, lc, p = parts(cat, b)
    g = gen(cat, b)
    v = C + lc[0]
    # A real list of leg 0 (novelty 0). Swap in a card that only appears under leg 1.
    d0 = next(d for d in cat.pool if d[0] == cat.legs[0])
    c = [cat.ci[x] for x in d0[1]]
    other = next(d for d in cat.pool if d[0] == cat.legs[1])
    foreign = [cat.ci[x] for x in other[1] if x not in d0[1]]
    assert foreign, "need a card not in the starting list"
    x = c[0]
    j = foreign[0]
    new = list(c)
    new[new.index(x)] = j
    old_s = float((feature_matrix(cat, [cat.deck_from_idx(0, c)]) @ b)[0])
    new_s = float((feature_matrix(cat, [cat.deck_from_idx(0, new)]) @ b)[0])
    true = new_s - old_s
    full = float(swap_delta(cat, 0, c, x, v, p, g)[j])
    dropped = float(swap_delta(cat, 0, c, x, v, p, g, drop=("novelty",))[j])
    assert abs(full - true) < 1e-6, f"full delta {full} true {true}"
    assert abs(dropped - true) > 1e-4, f"sabotage should fail: dropped {dropped} true {true}"


def test_records_prefer_gw_gl_over_match_wins(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            [
                {
                    "player": "p1",
                    "event": "Main",
                    "wins": 5,
                    "losses": 1,
                    "gw": 12,
                    "gl": 3,
                    "decks": [
                        {"legendary": "leg0", "cards": [f"c{i:02d}" for i in range(12)]},
                        {"legendary": "leg1", "cards": [f"c{i:02d}" for i in range(12, 24)]},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    recs = load_records_json(path)
    assert len(recs) == 1
    assert recs[0].wins == 12
    assert recs[0].losses == 3


def test_records_fall_back_to_wins_losses(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            [
                {
                    "player": "p2",
                    "event": "Q3",
                    "wins": 4,
                    "losses": 2,
                    "decks": [
                        {"legendary": "leg0", "cards": [f"c{i:02d}" for i in range(12)]},
                        {"legendary": "leg1", "cards": [f"c{i:02d}" for i in range(12, 24)]},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    recs = load_records_json(path)
    assert recs[0].wins == 4
    assert recs[0].losses == 2


def _catalog_with_events():
    cat = _synth_catalog(n_cards=24, n_legs=2, seed=8)
    d_main, d_q3, d_q1, d_cup, d_pair = cat.pool[0], cat.pool[1], cat.pool[2], cat.pool[3], cat.pool[4]
    cat.records = [
        Record("a", "Main", 10, 2, [d_main, d_pair]),
        Record("b", "Q3", 6, 4, [d_q3, d_pair]),
        Record("c", "Q1", 8, 1, [d_q1, d_pair]),
        Record("d", "Cup", 3, 3, [d_cup, d_pair]),
    ]
    return cat, d_main, d_q3, d_q1, d_cup, d_pair


def _legacy_q3_main_field(cat):
    """Hard-coded Q3=1, Main=2 mix (what field() did before --field-events)."""
    t_lists = sum(n**0.5 for *_, n in cat.weighted)
    w = {}
    list_frac = 0.25 if cat.records else 1.0
    if t_lists > 0:
        for leg, cs, n in cat.weighted:
            w[(leg, cs)] = w.get((leg, cs), 0.0) + list_frac * n**0.5 / t_lists
    c: collections.Counter = collections.Counter()
    for rec in cat.records:
        if rec.event in ("Q3", "Main"):
            for d in rec.decks:
                if d in cat.pool_set:
                    c[d] += 2 if rec.event == "Main" else 1
    tot = sum(c.values())
    if tot:
        for d, n in c.items():
            w[d] = w.get(d, 0.0) + 0.75 * n / tot
    keys = list(w)
    vals = np.array([w[k] for k in keys], float)
    return {k: float(v / vals.sum()) for k, v in zip(keys, vals)}


def test_field_events_q3_main_matches_legacy():
    cat, *_ = _catalog_with_events()
    keys, vals = field(cat, parse_field_events("Q3=1,Main=2"))
    got = {k: float(v) for k, v in zip(keys, vals)}
    want = _legacy_q3_main_field(cat)
    assert got.keys() == want.keys()
    for k in want:
        assert abs(got[k] - want[k]) < 1e-12, k


def test_field_events_unknown_is_error():
    cat, *_ = _catalog_with_events()
    with pytest.raises(ValueError, match="not in records"):
        field(cat, {"Swiss": 1.0})


def test_field_default_uses_every_event():
    cat, d_main, d_q3, d_q1, d_cup, d_pair = _catalog_with_events()
    all_map = {k: float(v) for k, v in zip(*field(cat))}
    q3_main = {k: float(v) for k, v in zip(*field(cat, {"Q3": 1, "Main": 2}))}
    assert all_map[d_q1] > q3_main.get(d_q1, 0.0)
    assert all_map[d_cup] > q3_main.get(d_cup, 0.0)
    assert q3_main[d_main] > all_map[d_main]
    assert d_pair in all_map and d_q3 in all_map


def test_hcorr_uses_every_event_name():
    cat, *_ = _catalog_with_events()
    assert record_events(cat) == ["Cup", "Main", "Q1", "Q3"]


def _disjoint_pair_catalog():
    """Two legendaries on disjoint card halves so every cross pair shares no card."""
    n_cards = 36
    collect = []
    for i in range(n_cards):
        collect.append(
            {
                "id": f"c{i:02d}",
                "type": "spell" if i % 18 < 6 else "unit",
                "cost": int(i % 8) + 1,
                "alignment": ["good", "evil", "neutral"][i % 3],
                "legendary": False,
            }
        )
    ids = [c["id"] for c in collect]
    legs = ["leg0", "leg1"]
    items = list(collect)
    for leg in legs:
        items.append(
            {
                "id": leg,
                "type": "unit",
                "cost": 7,
                "alignment": "neutral",
                "legendary": True,
            }
        )
    lists = {"leg0": [], "leg1": []}
    for side, leg in enumerate(legs):
        base = side * 18
        spells = list(range(base, base + 6))
        units = list(range(base + 6, base + 18))
        for j in range(6):
            sp = spells[:3] if j % 2 == 0 else spells[3:]
            un = units[j % 4 : j % 4 + 9]
            if len(un) < 9:
                un = units[-(9 - len(un)) :] + un
            lists[leg].append([1.0] + [int(x) for x in sp + un])
    return catalog_from_docs(items, {"cards": ids, "lists": lists})


def test_pairs_never_share_a_card():
    cat = _disjoint_pair_catalog()
    rng = np.random.default_rng(7)
    b = rng.normal(0, 0.1, cat.n_f)
    ranked = pairs_search(cat, b, max_starts=8, rng=np.random.default_rng(7))
    assert ranked, "expected at least one disjoint pair"
    for _v, (l1, c1, l2, c2) in ranked:
        assert l1 != l2
        assert len(c1) == 12 and len(c2) == 12
        assert len(set(c1)) == 12 and len(set(c2)) == 12
        assert not set(c1) & set(c2)
        assert MIN_SPELLS <= int(cat.isp[list(c1)].sum()) <= MAX_SPELLS
        assert MIN_SPELLS <= int(cat.isp[list(c2)].sum()) <= MAX_SPELLS


def test_pair_starts_from_records_are_disjoint_brought_pairs():
    cat = _disjoint_pair_catalog()
    d0 = next(d for d in cat.pool if d[0] == "leg0")
    d1 = next(d for d in cat.pool if d[0] == "leg1")
    d1b = next(d for d in cat.pool if d[0] == "leg1" and d != d1)
    overlap = (
        d0,
        ("leg1", tuple(sorted(set(d0[1][:6] + d1[1][6:])))),
    )
    cat.records = [
        Record("p", "Main", 1, 1, [d0, d1]),
        Record("q", "Q3", 1, 1, list(overlap)),
        Record("r", "Q1", 1, 1, [d0, d1b]),
    ]
    starts = pair_starts(cat, max_starts=0, rng=np.random.default_rng(0))
    assert len(starts) == 2
    for l1, c1, l2, c2 in starts:
        assert l1 != l2
        assert not set(c1) & set(c2)
    capped = pair_starts(cat, max_starts=1, rng=np.random.default_rng(0))
    assert len(capped) == 1
    assert capped[0] in starts


def test_pair_starts_without_records_are_seeded_sample():
    cat = _disjoint_pair_catalog()
    a = pair_starts(cat, max_starts=7, rng=np.random.default_rng(1))
    b = pair_starts(cat, max_starts=7, rng=np.random.default_rng(1))
    c = pair_starts(cat, max_starts=7, rng=np.random.default_rng(2))
    assert len(a) == 7
    assert a == b
    assert a != c
    for l1, c1, l2, c2 in a:
        assert l1 != l2
        assert not set(c1) & set(c2)


def test_finalists_per_legendary_spacing_and_extras(tmp_path):
    assert HALF_CORR == 0.5
    cat = _synth_catalog(n_cards=24, n_legs=2, seed=2)
    rng = np.random.default_rng(3)
    b = rng.normal(0, 0.08, cat.n_f)
    extra_d = (cat.legs[0], tuple(sorted(cat.cards[1:13])))
    extra_path = tmp_path / "extra.txt"
    extra_path.write_text(f"mine {format_deck(extra_d)}\n", encoding="utf-8")
    pair_a = cat.pool[0]
    pair_b = cat.pool[-1]
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps([[format_deck(pair_a), format_deck(pair_b)]]),
        encoding="utf-8",
    )
    cands = _finalists(
        cat,
        b,
        per_legendary=2,
        extra=parse_tagged_decks(extra_path),
        pairs_path=pairs_path,
    )
    tags = dict(cands)
    by_leg: dict[str, list[tuple[str, ...]]] = {}
    for d, t in cands:
        if t == "new":
            by_leg.setdefault(d[0], []).append(d[1])
    for cards in by_leg.values():
        assert len(cards) <= 2
        for i, a in enumerate(cards):
            for g in cards[:i]:
                assert len(set(a) - set(g)) >= 3
    assert extra_d in tags
    assert pair_a in tags
    assert pair_b in tags
    assert parse_tagged_decks(extra_path) == [(extra_d, "mine")]


def test_card_context_ratings_tiny_model():
    """Hand-made coefficients; expected ratings are the numbers below.

    One context deck: legendary 0, cards 0..11 (c12 not in it).
    C[0]=0.4, LC[0,0]=0.1, P[0,1]=P[1,0]=0.2, P[0,12]=P[12,0]=0.12.
    Lists: {0..11}×1 and {1..12}×1, so n_lists is 1,2,2,…,2,1.

    raw[0] = 0.4+0.1+0.2*11/11 = 0.7   (in deck)
    raw[1] = 0.0+0.0+0.2*11/11 = 0.2
    raw[2..11] = 0
    raw[12] = 0.12*11/12 = 0.11         (not in deck)
    center = (1*0.7 + 2*0.2 + 1*0.11) / 24 = 1.21/24
    rating = 25 * (raw - center)
    """
    n_cards = 13
    collect = []
    for i in range(n_cards):
        collect.append(
            {
                "id": f"c{i:02d}",
                "type": "spell" if i < 3 else "unit",
                "cost": 2,
                "alignment": "neutral",
                "legendary": False,
            }
        )
    ids = [c["id"] for c in collect]
    items = list(collect) + [
        {
            "id": "leg0",
            "type": "unit",
            "cost": 7,
            "alignment": "neutral",
            "legendary": True,
        }
    ]
    lists = {"leg0": [[1.0] + list(range(12)), [1.0] + list(range(1, 13))]}
    cat = catalog_from_docs(items, {"cards": ids, "lists": lists})
    assert cat.cards == ids
    assert cat.n_c == 13
    b = np.zeros(cat.n_f)
    b[cat.o_c + 0] = 0.4
    b[cat.o_lc + 0] = 0.1
    b[cat.o_p + 0 * cat.n_c + 1] = 0.2
    b[cat.o_p + 0 * cat.n_c + 12] = 0.12
    decks = [(0, tuple(range(12)))]
    rows = card_context_ratings(cat, b, decks=decks)
    got = {r["id"]: r for r in rows}
    center = 1.21 / 24
    assert got["c00"]["n_lists"] == 1
    assert got["c01"]["n_lists"] == 2
    assert got["c12"]["n_lists"] == 1
    assert got["c00"]["rating"] == pytest.approx(25 * (0.7 - center))
    assert got["c01"]["rating"] == pytest.approx(25 * (0.2 - center))
    assert got["c02"]["rating"] == pytest.approx(25 * (0.0 - center))
    assert got["c12"]["rating"] == pytest.approx(25 * (0.11 - center))
    # 16.2396, 3.7396, -1.2604, 1.4896 (4 d.p.)
    assert got["c00"]["rating"] == pytest.approx(16.239583333333332)
    assert got["c01"]["rating"] == pytest.approx(3.739583333333333)
    assert got["c02"]["rating"] == pytest.approx(-1.2604166666666667)
    assert got["c12"]["rating"] == pytest.approx(1.4895833333333335)
