"""Card pool, community lists, and optional tournament records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Deck = tuple[str, tuple[str, ...]]


@dataclass
class Record:
    player: str
    event: str
    wins: float
    losses: float
    decks: list[Deck]


@dataclass
class Catalog:
    """Feature layout and list statistics for one card pool.

    `cards` is the sorted set of collectible ids that appear in the lists.
    Legendaries live in `legs` and are not part of the 12-card feature space.
    """

    cd: dict[str, dict[str, Any]]
    cards: list[str]
    legs: list[str]
    pool: list[Deck]
    weighted: list[tuple[str, tuple[str, ...], float]]
    records: list[Record] = field(default_factory=list)
    ci: dict[str, int] = field(init=False)
    li: dict[str, int] = field(init=False)
    n_c: int = field(init=False)
    n_l: int = field(init=False)
    n_t: int = field(init=False)
    o_c: int = field(init=False)
    o_lc: int = field(init=False)
    o_p: int = field(init=False)
    o_t: int = field(init=False)
    o_n: int = field(init=False)
    n_f: int = field(init=False)
    co: np.ndarray = field(init=False)
    spx: np.ndarray = field(init=False)
    isp: np.ndarray = field(init=False)
    st: np.ndarray = field(init=False)
    hm: list[np.ndarray] = field(init=False)
    pool_set: set[Deck] = field(init=False)

    def __post_init__(self) -> None:
        self.ci = {c: i for i, c in enumerate(self.cards)}
        self.li = {l: i for i, l in enumerate(self.legs)}
        self.n_c = len(self.cards)
        self.n_l = len(self.legs)
        self.o_c = self.n_l
        self.o_lc = self.o_c + self.n_c
        self.o_p = self.o_lc + self.n_l * self.n_c
        self.o_t = self.o_p + self.n_c * self.n_c
        self.co = np.array([float(self.cd[c].get("cost", 0) or 0) for c in self.cards], float)
        self.spx = np.array([self.cd[c].get("type") == "spell" for c in self.cards])
        self.isp = self.spx.astype(int)
        al = [str(self.cd[c].get("alignment")) for c in self.cards]
        # Count tables whose 0..12 value is learned: curve, spells, alignment.
        self.st = np.array(
            [
                self.co <= 1,
                self.co <= 2,
                self.co <= 3,
                self.co <= 4,
                self.co >= 6,
                self.co >= 7,
                self.spx,
                [a == "good" for a in al],
                [a == "evil" for a in al],
            ],
            dtype=int,
        )
        self.n_t = len(self.st)
        self.o_n = self.o_t + self.n_t * 13
        self.n_f = self.o_n + 13 + 2
        self.hm = []
        for leg in self.legs:
            rows = [[c in d[1] for c in self.cards] for d in self.pool if d[0] == leg]
            if not rows:
                raise ValueError(f"legendary {leg} has no lists")
            self.hm.append(np.array(rows, np.int16))
        self.pool_set = set(self.pool)
        self._check_spell_row()

    def _check_spell_row(self) -> None:
        row = 6
        if not (self.st[row] == self.spx.astype(int)).all():
            raise AssertionError("spell count table is not ST row 6")

    def nov(self, leg_i: int, card_idx: list[int] | np.ndarray) -> int:
        """Cards away from the nearest real list of this Legendary (0..12)."""
        overlap = self.hm[leg_i][:, card_idx].sum(1)
        return 12 - int(overlap.max())

    def n_spells(self, deck: Deck) -> int:
        return sum(self.cd[x].get("type") == "spell" for x in deck[1])

    def card_idx(self, names: tuple[str, ...] | list[str]) -> list[int]:
        return [self.ci[x] for x in names]

    def deck_from_idx(self, leg_i: int, idx: list[int] | tuple[int, ...]) -> Deck:
        return (self.legs[leg_i], tuple(self.cards[i] for i in idx))


def parse_deck(s: str) -> Deck:
    legendary, rest = s.split(":", 1)
    cards = tuple(sorted(c for c in rest.split(",") if c))
    return (legendary, cards)


def format_deck(d: Deck) -> str:
    return d[0] + ":" + ",".join(d[1])


def load_cards_json(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["cards"] if isinstance(raw, dict) and "cards" in raw else raw
    out: dict[str, dict[str, Any]] = {}
    for c in items:
        if not isinstance(c, dict) or "id" not in c:
            raise ValueError(f"{path}: card object needs id")
        out[c["id"]] = c
    return out


def load_lists_json(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "cards" not in raw or "lists" not in raw:
        raise ValueError(f"{path}: want {{cards, lists}}")
    return raw


def load_records_json(path: Path) -> list[Record]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["records"] if isinstance(raw, dict) and "records" in raw else raw
    out: list[Record] = []
    for p in items:
        decks_raw = p.get("decks") or []
        if len(decks_raw) != 2:
            continue
        # Single games (`gw`/`gl`). `wins`/`losses` are matches (best of 3).
        if p.get("gw") is not None and p.get("gl") is not None:
            wins, losses = p["gw"], p["gl"]
        else:
            wins, losses = p.get("wins"), p.get("losses")
        if wins is None or losses is None:
            continue
        decks = []
        for d in decks_raw:
            cards = tuple(sorted(d["cards"]))
            decks.append((d["legendary"], cards))
        out.append(
            Record(
                player=str(p.get("player", p.get("name", "player"))),
                event=str(p.get("event", p.get("ev", ""))),
                wins=float(wins),
                losses=float(losses),
                decks=decks,
            )
        )
    return out


def catalog_from_docs(
    cards_doc,
    lists_doc,
    records: list[Record] | None = None,
    src: str = "lists",
) -> Catalog:
    if isinstance(cards_doc, dict) and "cards" in cards_doc:
        items = cards_doc["cards"]
    else:
        items = cards_doc
    cd = {c["id"]: c for c in items}
    if "cards" not in lists_doc or "lists" not in lists_doc:
        raise ValueError(f"{src}: want {{cards, lists}}")
    index_cards: list[str] = list(lists_doc["cards"])
    weighted: list[tuple[str, tuple[str, ...], float]] = []
    for leg, rows in lists_doc["lists"].items():
        for row in rows:
            if len(row) != 13:
                raise ValueError(f"{src}: list row for {leg} wants [weight, 12 indexes]")
            weight = float(row[0])
            names = []
            for ix in row[1:]:
                i = int(ix)
                if i < 0 or i >= len(index_cards):
                    raise ValueError(f"{src}: index {i} out of range for {leg}")
                names.append(index_cards[i])
            missing = [n for n in names if n not in cd]
            if missing:
                raise ValueError(f"unknown cards {missing}")
            weighted.append((leg, tuple(sorted(names)), weight))
    pool = sorted({(l, c) for l, c, _ in weighted})
    cards = sorted({x for _, c in pool for x in c})
    legs = sorted({l for l, _ in pool})
    missing = [c for c in cards if c not in cd]
    if missing:
        raise ValueError(f"unknown cards {missing}")
    recs = records or []
    recs = [
        r
        for r in recs
        if r.wins + r.losses > 0
        and all(d[0] in legs and all(x in cards for x in d[1]) for d in r.decks)
    ]
    return Catalog(
        cd=cd,
        cards=cards,
        legs=legs,
        pool=pool,
        weighted=weighted,
        records=recs,
    )


def catalog_from_files(
    lists_path: Path,
    cards_path: Path,
    results_path: Path | None = None,
) -> Catalog:
    cd = load_cards_json(cards_path)
    doc = load_lists_json(lists_path)
    records = load_records_json(results_path) if results_path is not None else None
    return catalog_from_docs(
        {"cards": list(cd.values())},
        doc,
        records,
        src=str(lists_path),
    )
