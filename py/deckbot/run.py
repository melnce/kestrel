"""Run-directory commands: init, round, play, auto, final, pairs, report."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

from deckbot.catalog import Catalog, Deck, format_deck, parse_deck
from deckbot.hcorr import HALF_CORR, hcorr
from deckbot.model import feature_matrix, fit, load_games
from deckbot.search import (
    card_context_ratings,
    climb,
    field,
    gen,
    optimise,
    pairs_search,
    parts,
    posterior,
    starts,
    vs_field_rate,
)

SCHED = "sched{n}.txt"
GAMES = "games{n}.txt"
FINAL_SCHED = "final_sched.txt"
FINAL_GAMES = "final_games.txt"
FINALISTS = "finalists.json"
PAIRS = "pairs.json"
REPORT_JSON = "report.json"
REPORT_TXT = "report.txt"


def sched_path(run: Path, n: int) -> Path:
    return run / SCHED.format(n=n)


def games_path(run: Path, n: int) -> Path:
    return run / GAMES.format(n=n)


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def repo_root(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for c in [p, *p.parents]:
        if (c / "cards" / "sets").is_dir() and (c / "Cargo.toml").exists():
            return c
    here = Path(__file__).resolve()
    for c in here.parents:
        if (c / "cards" / "sets").is_dir() and (c / "Cargo.toml").exists():
            return c
    return p


def find_deckduel(explicit: str | None, root: Path) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"deckduel not found: {p}")
        return p
    names = ["deckduel.exe", "deckduel"] if os.name == "nt" else ["deckduel", "deckduel.exe"]
    candidates: list[Path] = []
    for base in (Path.cwd(), root, root / "target" / "release", Path.cwd() / "target" / "release"):
        for n in names:
            candidates.append(base / n)
            candidates.append(base / "target" / "release" / n)
    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve() if p.exists() else p
        if rp in seen:
            continue
        seen.add(rp)
        if rp.is_file():
            return rp
    which = shutil.which("deckduel") or shutil.which("deckduel.exe")
    if which:
        return Path(which)
    raise SystemExit(
        "deckduel not found; pass --duel or run: cargo build --release --bin deckduel"
    )


def newest_round(run: Path) -> int | None:
    n = 0
    while sched_path(run, n + 1).exists():
        n += 1
    return n or None


def _draw_init_deck(cat: Catalog, rng: random.Random) -> Deck:
    w = [r[2] ** 0.5 for r in cat.weighted]
    leg, cards, _ = rng.choices(cat.weighted, w)[0]
    cards = list(cards)
    u = rng.random()
    if u < 0.5:
        return (leg, tuple(cards))
    if u > 0.92:
        leg = rng.choice(cat.legs)
    for i in rng.sample(range(12), rng.randint(1, 5)):
        x = rng.choice(cat.cards)
        if x not in cards:
            cards[i] = x
    return (leg, tuple(sorted(cards)))


def write_schedule(path: Path, rows: list[tuple[str, int, Deck, Deck]]) -> None:
    lines = [f"{i} {seed} {format_deck(a)} {format_deck(b)}" for i, seed, a, b in rows]
    atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))


def cmd_init(cat: Catalog, run: Path, games: int, seed: int) -> Path:
    path = sched_path(run, 1)
    if path.exists():
        return path
    rng = random.Random(seed)
    rows = []
    for i in range(games):
        rows.append((f"r1_{i}", rng.getrandbits(48), _draw_init_deck(cat, rng), _draw_init_deck(cat, rng)))
    write_schedule(path, rows)
    return path


def _fit_all(cat: Catalog, run: Path):
    n = newest_round(run) or 0
    scheds = [sched_path(run, i) for i in range(1, n + 1)]
    games = [games_path(run, i) for i in range(1, n + 1)]
    a, b, y = load_games(scheds, games)
    if len(y) == 0:
        raise SystemExit(f"no games in {run}; run play first")
    x = (feature_matrix(cat, a) - feature_matrix(cat, b)).tocsr()
    coef = fit(cat, x, y)
    return x, y, coef


def cmd_round(
    cat: Catalog,
    run: Path,
    games: int,
    seed: int,
    field_events: dict[str, float] | None = None,
) -> Path:
    n = newest_round(run)
    if n is None:
        raise SystemExit(f"no schedule in {run}; run init first")
    out = sched_path(run, n + 1)
    if out.exists():
        return out
    x, y, coef = _fit_all(cat, run)
    r = n + 1
    pyr = random.Random(seed + 100 + r)
    npr = np.random.default_rng(seed + 100 + r)
    try:
        fd, fw = field(cat, field_events)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    beta, _m, hc = hcorr(cat, coef)
    props: list[Deck] = []
    for di, bdraw in enumerate(posterior(cat, x, y, npr, 6)):
        if di % 2:
            bdraw = bdraw + hc / beta
        L, C, lc, p = parts(cat, bdraw)
        g = gen(cat, bdraw)
        base = float((feature_matrix(cat, fd) @ bdraw) @ fw)
        cands = []
        for li in range(cat.n_l):
            st = [[cat.ci[x] for x in d[1]] for d in cat.pool if d[0] == cat.legs[li]]
            for s in pyr.sample(st, min(6, len(st))):
                q, v = climb(cat, li, s, L, C, lc, p, g)
                cands.append((v - base, li, tuple(int(z) for z in q)))
        sc = feature_matrix(cat, cat.pool) @ bdraw - base
        for i in np.argsort(-sc)[:4]:
            d = cat.pool[int(i)]
            cands.append(
                (float(sc[i]), cat.li[d[0]], tuple(sorted(cat.ci[x] for x in d[1])))
            )
        cands = sorted(set(cands), reverse=True)
        props.extend((cat.legs[li], tuple(cat.cards[i] for i in q)) for _, li, q in cands[:14])
    props = list(dict.fromkeys(props))
    if not props:
        props = list(fd)
    rows = []
    for i in range(games):
        d = props[i % len(props)]
        if pyr.random() < 0.25:
            cards = list(d[1])
            for j in pyr.sample(range(12), pyr.randint(1, 3)):
                xcard = pyr.choice(cat.cards)
                if xcard not in cards:
                    cards[j] = xcard
            d = (d[0], tuple(sorted(cards)))
        opp = fd[int(npr.choice(len(fd), p=fw))]
        a, bdeck = (d, opp) if i % 2 else (opp, d)
        rows.append((f"r{r}_{i}", pyr.getrandbits(48), a, bdeck))
    write_schedule(out, rows)
    return out


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        raw = raw[: nl + 1] if nl >= 0 else b""
    done = set()
    for line in raw.decode("utf-8").splitlines():
        p = line.split()
        if len(p) == 3:
            done.add(p[0])
    return done


def _sched_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(line.split()[0])
    return ids


def schedule_complete(sched: Path, games: Path) -> bool:
    want = set(_sched_ids(sched))
    return bool(want) and want <= _done_ids(games)


def cmd_play(
    run: Path,
    spec: str,
    threads: int,
    deck_info: str,
    duel: Path,
    sets: Path,
    sched: Path | None = None,
    games: Path | None = None,
) -> Path:
    if sched is None:
        n = newest_round(run)
        if n is None:
            raise SystemExit(f"no schedule in {run}; run init first")
        sched = sched_path(run, n)
        games = games_path(run, n)
    assert games is not None
    if schedule_complete(sched, games):
        return games
    cmd = [
        str(duel),
        "--spec",
        spec,
        "--threads",
        str(max(1, threads)),
        "--deck-info",
        deck_info,
        "--in",
        str(sched),
        "--out",
        str(games),
        "--cards",
        str(sets),
    ]
    games.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(repo_root()))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return games


def cmd_auto(
    cat: Catalog,
    run: Path,
    rounds: int,
    games: int,
    seed: int,
    spec: str,
    threads: int,
    deck_info: str,
    duel: Path,
    sets: Path,
    field_events: dict[str, float] | None = None,
) -> None:
    cmd_init(cat, run, games, seed)
    for r in range(1, rounds + 1):
        cmd_play(
            run,
            spec,
            threads,
            deck_info,
            duel,
            sets,
            sched=sched_path(run, r),
            games=games_path(run, r),
        )
        if r < rounds:
            cmd_round(cat, run, games, seed, field_events=field_events)


def parse_tagged_decks(path: Path) -> list[tuple[Deck, str]]:
    """One `tag deck` per line (`legendary:card1,...,card12`)."""
    out: list[tuple[Deck, str]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"{path}:{n}: want `tag deck`")
        tag, ds = parts
        out.append((parse_deck(ds), tag))
    return out


def _finalists(
    cat: Catalog,
    coef: np.ndarray,
    per_legendary: int = 1,
    extra: list[tuple[Deck, str]] | None = None,
    pairs_path: Path | None = None,
) -> list[tuple[Deck, str]]:
    beta, _m, hc = hcorr(cat, coef)
    bl = coef + HALF_CORR * hc / beta
    out: dict[Deck, str] = {}
    n_keep = max(0, int(per_legendary))
    for li in range(cat.n_l):
        st = starts(cat, bl, li, k=max(12, n_keep * 6))
        opt = optimise(cat, li, bl, st)
        got: list[tuple[int, ...]] = []
        for _v, c in opt:
            if len(got) < n_keep and all(len(set(c) - set(g)) >= 3 for g in got):
                got.append(c)
                out.setdefault(cat.deck_from_idx(li, c), "new")
        if st:
            out.setdefault(cat.deck_from_idx(li, st[0]), "real")
    if extra:
        for d, tag in extra:
            out.setdefault(d, tag)
    if pairs_path is not None and pairs_path.exists():
        keep = json.loads(pairs_path.read_text(encoding="utf-8"))
        if keep:
            a, bdeck = keep[0]
            out.setdefault(parse_deck(a), "pair")
            out.setdefault(parse_deck(bdeck), "pair")
    return list(out.items())


def cmd_final(
    cat: Catalog,
    run: Path,
    games: int,
    seed: int,
    spec: str,
    threads: int,
    deck_info: str,
    duel: Path,
    sets: Path,
    field_events: dict[str, float] | None = None,
    per_legendary: int = 1,
    extra_decks: Path | None = None,
) -> Path:
    sched = run / FINAL_SCHED
    out_games = run / FINAL_GAMES
    if not sched.exists():
        _x, _y, coef = _fit_all(cat, run)
        extra = None
        if extra_decks is not None:
            if not extra_decks.is_file():
                raise SystemExit(f"--decks not found: {extra_decks}")
            extra = parse_tagged_decks(extra_decks)
        cands = _finalists(
            cat,
            coef,
            per_legendary=per_legendary,
            extra=extra,
            pairs_path=run / PAIRS,
        )
        atomic_write(
            run / FINALISTS,
            json.dumps([[format_deck(d), t] for d, t in cands], indent=2) + "\n",
        )
        try:
            fd, fw = field(cat, field_events)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        rng = np.random.default_rng(seed + 999)
        rr = random.Random(seed + 999)
        opp = [fd[i] for i in rng.choice(len(fd), games, p=fw)]
        seeds = [rr.getrandbits(48) for _ in range(games)]
        rows = []
        for g in range(games):
            for i, (d, _t) in enumerate(cands):
                a, b = (d, opp[g]) if g % 2 else (opp[g], d)
                rows.append((f"F{i}_{g}", seeds[g], a, b))
        write_schedule(sched, rows)
    cmd_play(run, spec, threads, deck_info, duel, sets, sched=sched, games=out_games)
    return out_games


def cmd_pairs(cat: Catalog, run: Path, seed: int, max_starts: int = 300) -> Path:
    path = run / PAIRS
    if path.exists():
        return path
    _x, _y, coef = _fit_all(cat, run)
    beta, _m, hc = hcorr(cat, coef)
    bl = coef + HALF_CORR * hc / beta
    ranked = pairs_search(
        cat, bl, max_starts=max_starts, rng=np.random.default_rng(seed)
    )
    keep = []
    seen: dict[tuple[int, int], int] = {}
    for _v, (l1, c1, l2, c2) in ranked:
        key = (l1, l2)
        cap = 2 if len(seen) < 2 else 1
        if seen.get(key, 0) >= cap or len(keep) >= 4:
            continue
        seen[key] = seen.get(key, 0) + 1
        d1 = format_deck(cat.deck_from_idx(l1, c1))
        d2 = format_deck(cat.deck_from_idx(l2, c2))
        keep.append([d1, d2])
    atomic_write(path, json.dumps(keep, indent=2) + "\n")
    return path


def _wald(mean: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    se = (mean * (1 - mean) / n) ** 0.5
    z = 1.96
    return max(0.0, mean - z * se), min(1.0, mean + z * se)


def _final_scores(run: Path) -> list[dict]:
    js = run / FINALISTS
    sched = run / FINAL_SCHED
    games = run / FINAL_GAMES
    if not (js.exists() and sched.exists() and games.exists()):
        return []
    cands = json.loads(js.read_text(encoding="utf-8"))
    scores = {}
    raw = games.read_bytes()
    if not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        raw = raw[: nl + 1] if nl >= 0 else b""
    for line in raw.decode("utf-8").splitlines():
        p = line.split()
        if len(p) == 3:
            scores[p[0]] = float(p[1])
    rows = []
    for line in sched.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        i, _seed, a, b = line.split()
        if i not in scores:
            continue
        rows.append((i, parse_deck(a), parse_deck(b), scores[i]))
    out = []
    for i, (ds, tag) in enumerate(cands):
        d = parse_deck(ds)
        xs = []
        for gid, da, db, sc in rows:
            if not gid.startswith(f"F{i}_"):
                continue
            if da == d:
                xs.append(sc)
            elif db == d:
                xs.append(1 - sc)
        if not xs:
            continue
        mean = float(np.mean(xs))
        lo, hi = _wald(mean, len(xs))
        out.append(
            {
                "deck": ds,
                "tag": tag,
                "mean": mean,
                "n": len(xs),
                "ci95": [lo, hi],
            }
        )
    out.sort(key=lambda r: -r["mean"])
    return out


def cmd_report(
    cat: Catalog, run: Path, field_events: dict[str, float] | None = None
) -> tuple[Path, Path]:
    x, y, coef = _fit_all(cat, run)
    beta, _m, hc = hcorr(cat, coef)
    bb = coef + hc / beta
    try:
        fd, fw = field(cat, field_events)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    best = []
    best_real = []
    for li in range(cat.n_l):
        st = starts(cat, bb, li, k=12)
        opt = optimise(cat, li, bb, st)
        if opt:
            d = cat.deck_from_idx(li, opt[0][1])
            best.append(
                {
                    "legendary": d[0],
                    "cards": list(d[1]),
                    "rate": vs_field_rate(cat, coef, d, fd, fw),
                    "rate_human": vs_field_rate(cat, bb, d, fd, fw),
                    "spells": cat.n_spells(d),
                    "novelty": cat.nov(li, [cat.ci[x] for x in d[1]]),
                    "logit": float(opt[0][0]),
                }
            )
        if st:
            d = cat.deck_from_idx(li, st[0])
            best_real.append(
                {
                    "legendary": d[0],
                    "cards": list(d[1]),
                    "rate": vs_field_rate(cat, coef, d, fd, fw),
                    "rate_human": vs_field_rate(cat, bb, d, fd, fw),
                    "spells": cat.n_spells(d),
                    "novelty": 0,
                }
            )
    best.sort(key=lambda r: -r["rate"])
    best_real.sort(key=lambda r: -r["rate"])
    bl = coef + HALF_CORR * hc / beta
    card_ratings = card_context_ratings(cat, bl)
    report = {
        "games": int(len(y)),
        "beta": beta,
        "best_per_legendary": best,
        "best_real_per_legendary": best_real,
        "final": _final_scores(run),
        "card_ratings": card_ratings,
        "human_correction": bool(cat.records),
    }
    jpath = run / REPORT_JSON
    tpath = run / REPORT_TXT
    atomic_write(jpath, json.dumps(report, indent=2) + "\n")
    atomic_write(tpath, _format_report(report) + "\n")
    return jpath, tpath


def _format_report(r: dict) -> str:
    lines = [
        f"games {r['games']}  beta {r['beta']:.3f}  human_correction {r['human_correction']}",
        "",
        "Best deck per Legendary",
        f"{'legendary':<28} {'bot':>6} {'human':>6} {'sp':>3} {'dist':>4}  cards",
    ]
    for row in r["best_per_legendary"]:
        lines.append(
            f"{row['legendary']:<28} {row['rate']:.3f} {row['rate_human']:.3f} "
            f"{row['spells']:>3} {row['novelty']:>4}  {' '.join(row['cards'])}"
        )
    lines += [
        "",
        "Best real list per Legendary",
        f"{'legendary':<28} {'bot':>6} {'human':>6} {'sp':>3}  cards",
    ]
    for row in r["best_real_per_legendary"]:
        lines.append(
            f"{row['legendary']:<28} {row['rate']:.3f} {row['rate_human']:.3f} "
            f"{row['spells']:>3}  {' '.join(row['cards'])}"
        )
    if r["final"]:
        lines += ["", "Final (95% Wald interval)", f"{'mean':>6}  {'lo':>6}  {'hi':>6}  {'n':>4}  tag   deck"]
        for row in r["final"]:
            lo, hi = row["ci95"]
            lines.append(
                f"{row['mean']:.3f}  {lo:.3f}  {hi:.3f}  {row['n']:>4}  {row['tag']:<5} {row['deck']}"
            )
    lines += ["", "Card ratings (context, half-corrected, ×25 pp)", f"{'rating':>8}  {'n':>4}  id"]
    for row in r["card_ratings"]:
        lines.append(f"{row['rating']:+8.4f}  {row['n_lists']:>4}  {row['id']}")
    return "\n".join(lines)
