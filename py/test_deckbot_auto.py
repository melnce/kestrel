"""End-to-end auto: greedy spec, 2×200 games, kill once, resume."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from deckbot.catalog import format_deck, parse_deck

REPO = Path(__file__).resolve().parent.parent
PY = Path(__file__).resolve().parent

KA = [
    "bagheera",
    "musketeer",
    "roo",
    "shahrazad",
    "shield-maiden",
    "dark-omen",
    "cowardly-lion",
    "ali-baba",
    "spellbook",
    "lancelot",
    "fairy-godmother",
    "boitata",
]
PIGS = [
    "count-orlok",
    "rumple",
    "axe-throw",
    "mind-palace",
    "piglet",
    "big-bad-wolf",
    "wicked-witch-of-the-west",
    "en-passant",
    "bridge-troll",
    "frog-prince",
    "impundulu",
    "ellen-trechend",
]
# Hand-made model rows: id, type, cost, alignment. Engine still loads cards/sets.
CARD_ROWS = [
    ("king-arthur", "unit", 7, "good", True),
    ("three-not-so-little-pigs", "unit", 7, "neutral", True),
    ("bagheera", "unit", 2, "good", False),
    ("musketeer", "unit", 2, "good", False),
    ("roo", "unit", 2, "good", False),
    ("shahrazad", "unit", 2, "good", False),
    ("shield-maiden", "unit", 3, "good", False),
    ("dark-omen", "spell", 3, "neutral", False),
    ("cowardly-lion", "unit", 3, "good", False),
    ("ali-baba", "unit", 3, "good", False),
    ("spellbook", "spell", 4, "neutral", False),
    ("lancelot", "unit", 4, "good", False),
    ("fairy-godmother", "unit", 5, "good", False),
    ("boitata", "unit", 5, "good", False),
    ("rumple", "unit", 2, "evil", False),
    ("axe-throw", "spell", 2, "neutral", False),
    ("mind-palace", "spell", 3, "neutral", False),
    ("piglet", "unit", 2, "good", False),
    ("big-bad-wolf", "unit", 3, "evil", False),
    ("wicked-witch-of-the-west", "unit", 3, "evil", False),
    ("en-passant", "spell", 3, "neutral", False),
    ("frog-prince", "unit", 3, "neutral", False),
    ("impundulu", "unit", 5, "evil", False),
    ("ellen-trechend", "unit", 8, "evil", False),
    ("rain-of-arrows", "spell", 5, "neutral", False),
    ("searing-light", "spell", 3, "neutral", False),
    ("bullseye", "spell", 1, "neutral", False),
    ("don-quixote", "unit", 2, "good", False),
    ("count-orlok", "unit", 4, "evil", False),
    ("bridge-troll", "unit", 5, "evil", False),
]


def _collectibles() -> list[str]:
    return [c[0] for c in CARD_ROWS if not c[4]]


def write_fixtures(dir: Path) -> tuple[Path, Path]:
    cards = [
        {
            "id": i,
            "type": t,
            "cost": cost,
            "alignment": al,
            "legendary": leg,
        }
        for i, t, cost, al, leg in CARD_ROWS
    ]
    pool = _collectibles()
    index = {n: i for i, n in enumerate(pool)}
    ka2 = KA[:]
    ka2[0] = "don-quixote"
    ka2[1] = "bullseye"
    pigs2 = PIGS[:]
    pigs2[2] = "rain-of-arrows"
    pigs2[3] = "searing-light"
    lists = {
        "king-arthur": [
            [2.0] + [index[c] for c in KA],
            [1.0] + [index[c] for c in ka2],
        ],
        "three-not-so-little-pigs": [
            [2.0] + [index[c] for c in PIGS],
            [1.0] + [index[c] for c in pigs2],
        ],
    }
    cards_path = dir / "cards.json"
    lists_path = dir / "lists.json"
    cards_path.write_text(json.dumps(cards), encoding="utf-8")
    lists_path.write_text(json.dumps({"cards": pool, "lists": lists}), encoding="utf-8")
    return lists_path, cards_path


def deckduel_bin() -> Path:
    name = "deckduel.exe" if os.name == "nt" else "deckduel"
    path = REPO / "target" / "release" / name
    if not path.is_file():
        subprocess.check_call(
            ["cargo", "build", "--release", "--bin", "deckduel"], cwd=REPO
        )
    assert path.is_file(), path
    return path


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PY) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _complete_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        raw = raw[: nl + 1] if nl >= 0 else b""
    out = set()
    for line in raw.decode("utf-8").splitlines():
        p = line.split()
        if len(p) == 3:
            out.add(p[0])
    return out


def _sched_ids(path: Path) -> set[str]:
    return {ln.split()[0] for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def test_auto_two_rounds_kill_and_resume(tmp_path: Path):
    lists, cards = write_fixtures(tmp_path)
    run = tmp_path / "run"
    duel = deckduel_bin()
    threads = str(min(4, os.cpu_count() or 2))
    base = [
        sys.executable,
        "-m",
        "deckbot",
        "auto",
        "--run",
        str(run),
        "--lists",
        str(lists),
        "--cards",
        str(cards),
        "--spec",
        "greedy",
        "--rounds",
        "2",
        "--games",
        "200",
        "--threads",
        threads,
        "--duel",
        str(duel),
        "--sets",
        str(REPO / "cards" / "sets"),
        "--seed",
        "1",
    ]
    proc = subprocess.Popen(
        base,
        cwd=str(REPO),
        env=_env(),
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    games1 = run / "games1.txt"
    deadline = time.time() + 90
    try:
        while time.time() < deadline:
            if len(_complete_ids(games1)) >= 8:
                break
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        n_before = len(_complete_ids(games1))
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        # If the first run already finished, resume is still required to be a no-op success.
        if n_before > 0 and games1.exists():
            raw = games1.read_bytes()
            if raw.endswith(b"\n") and len(raw) > 8:
                games1.write_bytes(raw[:-5])
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)

    resume = subprocess.run(base, cwd=str(REPO), env=_env(), capture_output=True, text=True)
    assert resume.returncode == 0, resume.stderr + resume.stdout
    s1, g1 = run / "sched1.txt", run / "games1.txt"
    s2, g2 = run / "sched2.txt", run / "games2.txt"
    assert s1.exists() and s2.exists()
    assert _sched_ids(s1) <= _complete_ids(g1)
    assert _sched_ids(s2) <= _complete_ids(g2)
    assert len(_sched_ids(s1)) == 200
    assert len(_sched_ids(s2)) == 200

    report = subprocess.run(
        [
            sys.executable,
            "-m",
            "deckbot",
            "report",
            "--run",
            str(run),
            "--lists",
            str(lists),
            "--cards",
            str(cards),
        ],
        cwd=str(REPO),
        env=_env(),
        capture_output=True,
        text=True,
    )
    assert report.returncode == 0, report.stderr
    text = (run / "report.txt").read_text(encoding="utf-8")
    assert "Best deck per Legendary" in text
    assert "king-arthur" in text
    data = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert data["games"] == 400
    assert {row["legendary"] for row in data["best_per_legendary"]} >= {
        "king-arthur",
        "three-not-so-little-pigs",
    }

    pairs = subprocess.run(
        [
            sys.executable,
            "-m",
            "deckbot",
            "pairs",
            "--run",
            str(run),
            "--lists",
            str(lists),
            "--cards",
            str(cards),
        ],
        cwd=str(REPO),
        env=_env(),
        capture_output=True,
        text=True,
    )
    assert pairs.returncode == 0, pairs.stderr
    dumped = json.loads((run / "pairs.json").read_text(encoding="utf-8"))
    assert dumped
    for a, b in dumped:
        da, db = parse_deck(a), parse_deck(b)
        assert da[0] != db[0]
        assert not set(da[1]) & set(db[1])
        assert len(da[1]) == 12 and len(db[1]) == 12
        _ = format_deck(da)
