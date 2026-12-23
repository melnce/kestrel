"""python -m deckbot <command> --run DIR ..."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from deckbot.catalog import catalog_from_files
from deckbot.run import (
    cmd_auto,
    cmd_final,
    cmd_init,
    cmd_pairs,
    cmd_play,
    cmd_report,
    cmd_round,
    find_deckduel,
    repo_root,
)
from deckbot.search import parse_field_events


def _add_data(p: argparse.ArgumentParser, results: bool = True) -> None:
    p.add_argument("--run", required=True, type=Path, help="run directory")
    p.add_argument("--lists", required=True, type=Path, help="closed-decks.json (cards + lists)")
    p.add_argument("--cards", required=True, type=Path, help="cards json (id, type, cost, alignment)")
    if results:
        p.add_argument("--results", type=Path, default=None, help="optional tournament records")


def _add_field(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--field-events",
        default=None,
        help='event=weight per deck, e.g. "Q3=1,Main=2"; default all events weight 1',
    )


def _add_play(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", required=True, help="bot spec, e.g. greedy or matrix@worlds=2,cands=4")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--deck-info", choices=("open", "closed"), default="open")
    p.add_argument("--duel", type=Path, default=None, help="path to deckduel binary")
    p.add_argument("--sets", type=Path, default=None, help="engine cards/sets directory")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deckbot")
    sub = p.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="write round-1 schedule")
    _add_data(init)
    init.add_argument("--games", type=int, default=400)
    init.add_argument("--seed", type=int, default=1)

    rnd = sub.add_parser("round", help="fit and write the next schedule")
    _add_data(rnd)
    _add_field(rnd)
    rnd.add_argument("--games", type=int, default=400)
    rnd.add_argument("--seed", type=int, default=1)

    play = sub.add_parser("play", help="run deckduel on the newest schedule")
    play.add_argument("--run", required=True, type=Path)
    _add_play(play)

    auto = sub.add_parser("auto", help="init/play/round loop, resumable")
    _add_data(auto)
    _add_play(auto)
    _add_field(auto)
    auto.add_argument("--rounds", type=int, required=True)
    auto.add_argument("--games", type=int, required=True)
    auto.add_argument("--seed", type=int, default=1)

    final = sub.add_parser("final", help="paired finalist test")
    _add_data(final)
    _add_play(final)
    _add_field(final)
    final.add_argument("--games", type=int, required=True)
    final.add_argument("--seed", type=int, default=1)
    final.add_argument(
        "--per-legendary",
        type=int,
        default=1,
        help="new decks to keep per Legendary (3 cards apart)",
    )
    final.add_argument(
        "--decks",
        type=Path,
        default=None,
        help="extra finalists: one `tag deck` per line",
    )

    pairs = sub.add_parser("pairs", help="two decks with no shared card")
    _add_data(pairs)
    pairs.add_argument("--seed", type=int, default=1)
    pairs.add_argument(
        "--starts",
        type=int,
        default=300,
        help="how many start pairs to optimise (0 = all)",
    )

    report = sub.add_parser("report", help="JSON + text table")
    _add_data(report)
    _add_field(report)
    return p


def _load(args):
    return catalog_from_files(args.lists, args.cards, getattr(args, "results", None))


def _play_bits(args, root: Path):
    duel = find_deckduel(str(args.duel) if args.duel else None, root)
    sets = Path(args.sets) if args.sets else root / "cards" / "sets"
    return {
        "spec": args.spec,
        "threads": args.threads,
        "deck_info": args.deck_info,
        "duel": duel,
        "sets": sets,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    root = repo_root()
    if args.cmd == "play":
        cmd_play(run, **_play_bits(args, root))
        return 0
    cat = _load(args)
    try:
        field_events = parse_field_events(getattr(args, "field_events", None))
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if args.cmd == "init":
        cmd_init(cat, run, args.games, args.seed)
    elif args.cmd == "round":
        cmd_round(cat, run, args.games, args.seed, field_events=field_events)
    elif args.cmd == "auto":
        cmd_auto(
            cat,
            run,
            args.rounds,
            args.games,
            args.seed,
            field_events=field_events,
            **_play_bits(args, root),
        )
    elif args.cmd == "final":
        cmd_final(
            cat,
            run,
            args.games,
            args.seed,
            field_events=field_events,
            per_legendary=args.per_legendary,
            extra_decks=args.decks,
            **_play_bits(args, root),
        )
    elif args.cmd == "pairs":
        cmd_pairs(cat, run, args.seed, max_starts=args.starts)
    elif args.cmd == "report":
        j, t = cmd_report(cat, run, field_events=field_events)
        print(t.read_text(encoding="utf-8"))
        print(f"wrote {j}")
    else:
        raise SystemExit(f"unknown command {args.cmd}")
    return 0
