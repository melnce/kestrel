#!/usr/bin/env python3
"""One generation of the self-play loop: datagen, train, gate, append ladder.csv."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# When --gate-pool is set (default decks/meta), the main vs-matrix gate is the
# meta-pool matchup; vs_matrix_meta_* stay empty on new rows and
# vs_matrix_starter_* holds the 400-game starter-deck check. --gate-pool ""
# restores the old starter main gate + vs_matrix_meta_* extra matchup.
LADDER_HEADER = [
    "gen",
    "games",
    "samples",
    "val_logloss",
    "val_auc",
    "hand_logloss",
    "hand_auc",
    "vs_matrix_wr",
    "vs_matrix_lo",
    "vs_matrix_hi",
    "vs_greedy_wr",
    "vs_greedy_lo",
    "vs_greedy_hi",
    "ms_decision_net",
    "ms_decision_matrix",
    "vs_matrix_meta_wr",
    "vs_matrix_meta_lo",
    "vs_matrix_meta_hi",
    "vs_matrix_pair_score",
    "vs_matrix_pair_lo",
    "vs_matrix_pair_hi",
    "vs_matrix_rho",
    "vs_matrix_elo",
    "vs_matrix_elo_lo",
    "vs_matrix_elo_hi",
    "vs_matrix_sprt",
    "gate_pool",
    "gate_opts",
    "vs_matrix_starter_wr",
    "vs_matrix_starter_lo",
    "vs_matrix_starter_hi",
    "best_net",
    "vs_best_pair_score",
    "vs_best_pair_lo",
    "vs_best_pair_hi",
    "vs_best_elo",
    "vs_best_elo_lo",
    "vs_best_elo_hi",
    "vs_best_sprt",
    "val_fixed_logloss",
    "val_fixed_auc",
]

DATAGEN_SPECS_HEADER = ["gen", "timestamp", "a_spec", "b_spec", "explore"]


def apply_policy_opts(spec: str, opts: str) -> str:
    """Append seat policy options as PolicySpec @suffix (comma-extend if @ already present)."""
    extra = opts.strip()
    if not extra:
        return spec
    if "@" in spec:
        return f"{spec},{extra}"
    return f"{spec}@{extra}"


def apply_pnet(spec: str, path: str | None) -> str:
    """Append ``pnet=PATH`` to a matrix PolicySpec. No-op when path is empty."""
    if not path:
        return spec
    return apply_policy_opts(spec, f"pnet={path}")


POLICY_TRAINING_SKIP_MSG = "policy training: skipped (no policy shards in window)"


def has_policy_shards(data_dir: Path) -> bool:
    """True when any shard under ``data_dir`` has ``policy_row.npy`` (same dirs as train_policy find_shards)."""
    if not data_dir.is_dir():
        return False
    shards = sorted(p for p in data_dir.iterdir() if p.is_dir() and (p / "dense.npy").is_file())
    return any((p / "policy_row.npy").is_file() for p in shards)


def validate_policy_val_data_dirs(dirs: list[str] | None) -> None:
    if not dirs:
        return
    for raw in dirs:
        d = Path(raw)
        if not has_policy_shards(d):
            raise SystemExit(f"--policy-val-data dir has no policy shards: {raw}")


def prepare_policy_train_cmd(
    *,
    train_dirs: list[str],
    root: Path,
    gen: int,
    net_path: Path,
    python: str,
    epochs: int,
    device: str,
    no_init: bool,
    seed: int,
    policy_val_data: list[str] | None,
) -> tuple[list[str], str] | None:
    policy_dirs = [d for d in train_dirs if has_policy_shards(Path(d))]
    if not policy_dirs:
        return None
    return build_train_policy_cmd(
        root=root,
        gen=gen,
        train_dirs=policy_dirs,
        net_path=net_path,
        python=python,
        epochs=epochs,
        device=device,
        no_init=no_init,
        seed=seed,
        val_data=policy_val_data,
    )


def build_train_policy_cmd(
    *,
    root: Path,
    gen: int,
    train_dirs: list[str],
    net_path: Path,
    python: str,
    epochs: int,
    device: str,
    no_init: bool,
    seed: int = 0,
    val_data: list[str] | None = None,
) -> tuple[list[str], str]:
    """Assemble train_policy.py argv. Fine-tunes ``nets/pgen{K-1}.json`` when present."""
    cmd = [
        python,
        str(root / "py" / "train_policy.py"),
        "--data",
        *train_dirs,
        "--out",
        str(net_path),
        "--epochs",
        str(epochs),
        "--device",
        device,
        "--seed",
        str(seed),
    ]
    if val_data:
        cmd += ["--val-data", *[str(d) for d in val_data]]
    prev = root / "nets" / f"pgen{gen - 1}.json"
    if gen > 0 and not no_init and prev.is_file():
        cmd += ["--init", str(prev)]
        init_line = f"policy training: initializing weights from {prev}"
    elif no_init:
        init_line = "policy training: random initialization (--no-init)"
    else:
        init_line = "policy training: random initialization (no previous pgen)"
    return cmd, init_line


def build_datagen_cmd(
    *,
    games: int,
    threads: int,
    seed: int,
    out: str | Path,
    a: str,
    b: str,
    worlds: int,
    cands: int,
    deck_mix: str,
    deck_pool: str,
    same_category: float,
    min_card_count: int,
    layout: int,
    coverage: str | None = None,
    policy_data: bool = False,
    explore: float = 0.0,
    prior_file: str | None = None,
    siblings: str | None = None,
    sib_prob: float | None = None,
    sib_search: str | None = None,
) -> list[str]:
    cmd = [
        "cargo",
        "run",
        "--release",
        "--bin",
        "datagen",
        "--",
        "--games",
        str(games),
        "--threads",
        str(threads),
        "--seed",
        str(seed),
        "--out",
        str(out),
        "--a",
        a,
        "--b",
        b,
        "--worlds",
        str(worlds),
        "--cands",
        str(cands),
        "--deck-mix",
        deck_mix,
        "--deck-pool",
        deck_pool,
        "--same-category",
        str(same_category),
        "--min-card-count",
        str(min_card_count),
        "--layout",
        str(layout),
    ]
    if coverage:
        cmd += ["--coverage", coverage]
    if policy_data:
        cmd.append("--policy-data")
    if explore > 0.0:
        cmd += ["--explore", str(explore)]
    if prior_file:
        cmd += ["--prior-file", prior_file]
    if siblings:
        cmd += ["--siblings", siblings]
    if sib_prob is not None:
        cmd += ["--sib-prob", str(sib_prob)]
    if sib_search:
        cmd += ["--sib-search", sib_search]
    return cmd


def resolve_selfplay_net(raw: str | None) -> Path | None:
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_file():
        raise SystemExit(f"missing self-play net {path}")
    return path


def build_datagen_policy_specs(
    gen: int,
    root: Path,
    *,
    datagen_a_opts: str = "",
    datagen_b_opts: str = "",
    require_prev_net: bool = True,
    selfplay_net: Path | None = None,
) -> tuple[str, str]:
    if selfplay_net is not None:
        base = f"matrix-net:{selfplay_net}"
        a = b = base
    elif gen == 0:
        base = "matrix"
        a = b = base
    else:
        prev = root / "nets" / f"gen{gen - 1}.json"
        if require_prev_net and not prev.is_file():
            raise SystemExit(f"missing previous net {prev}")
        base = f"matrix-net:{prev}"
        a = b = base
    return (
        apply_policy_opts(a, datagen_a_opts),
        apply_policy_opts(b, datagen_b_opts),
    )


def append_datagen_specs(path: Path, row: list) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(DATAGEN_SPECS_HEADER)
            w.writerow(row)
        return
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def configure_stdio() -> None:
    """Windows cp1252 consoles crash on report.md (emoji / · in deck names)."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def run(cmd: list[str], cwd: Path | None = None) -> str:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=cwd or ROOT,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return ""


def run_out(cmd: list[str]) -> str:
    """Run a command, streaming stdout and stderr live, and return combined text.

    Datagen / matchup print progress on stderr and a summary line on stdout.
    `capture_output=True` hid those progress lines until the process exited,
    so a multi-hour Windows run looked hung. Merge both streams so batch
    lines show as they happen; the summary parser still finds its line.
    """
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    text = "".join(chunks)
    if rc != 0:
        raise SystemExit(rc)
    return text


def parse_matchup(text: str) -> dict:
    games = re.search(
        r"(\d+) games; A \((.+?)\) (\d+)\s+B \((.+?)\) (\d+)\s+draws (\d+)\s+capped (\d+)",
        text,
    )
    wr = re.search(r"A win rate ([0-9.]+)\s+95% Wilson \[([0-9.]+), ([0-9.]+)\]", text)
    times = re.findall(r"plan ms\s+(.+?)\s+mean ([0-9.]+)\s+median ([0-9.]+)\s+p95 ([0-9.]+)", text)
    if not games or not wr:
        raise SystemExit("failed to parse matchup output:\n" + text)
    out = {
        "games": int(games.group(1)),
        "a": games.group(2),
        "a_wins": int(games.group(3)),
        "b": games.group(4),
        "b_wins": int(games.group(5)),
        "draws": int(games.group(6)),
        "capped": int(games.group(7)),
        "winrate": float(wr.group(1)),
        "wilson_lo": float(wr.group(2)),
        "wilson_hi": float(wr.group(3)),
        "ms": {},
        "pair_score": None,
        "pair_lo": None,
        "pair_hi": None,
        "rho": None,
        "elo": None,
        "elo_lo": None,
        "elo_hi": None,
        "sprt": "",
    }
    for name, mean, med, p95 in times:
        out["ms"][name.strip()] = {"mean": float(mean), "median": float(med), "p95": float(p95)}
    pairs = re.search(
        r"(\d+) pairs  pair score ([0-9.eE+-]+)  95% \[([0-9.eE+-]+), ([0-9.eE+-]+)\]",
        text,
    )
    if pairs:
        out["pair_n"] = int(pairs.group(1))
        out["pair_score"] = float(pairs.group(2))
        out["pair_lo"] = float(pairs.group(3))
        out["pair_hi"] = float(pairs.group(4))
    rho = re.search(r"^rho (\S+)$", text, re.M)
    if rho:
        out["rho"] = rho.group(1)
    elo = re.search(r"^Elo (\S+)  95% \[(\S+), (\S+)\]$", text, re.M)
    if elo:
        out["elo"] = elo.group(1)
        out["elo_lo"] = elo.group(2)
        out["elo_hi"] = elo.group(3)
    sprt = re.search(r"^SPRT (accept H1|accept H0|inconclusive \(max games\))$", text, re.M)
    if sprt:
        out["sprt"] = sprt.group(1)
    return out


def plan_ms_median(parsed: dict, spec: str | None = None, *, index: int = 0):
    """Median plan ms for a side.

    Prefer the key matching `spec` (the argv that was passed, e.g. `matrix` or
    `matrix@worlds=4,cands=24`). Fall back to the `index`-th `plan ms` row so
    the B-side column is filled even when the key is not the bare word `matrix`.
    """
    ms = parsed.get("ms") or {}
    if spec:
        row = ms.get(spec)
        if row:
            med = row.get("median")
            if med is not None:
                return med
    values = list(ms.values())
    if 0 <= index < len(values):
        med = values[index].get("median")
        if med is not None:
            return med
    return ""


def print_anomalies(data_dir: Path, n: int = 20) -> None:
    """Print the top of report.md's Anomalies section (report + records stay on disk)."""
    path = data_dir / "report.md"
    if not path.is_file():
        print(f"(no {path} to print anomalies from)", flush=True)
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "## Anomalies"), None)
    if start is None:
        print("(no ## Anomalies section in report.md)", flush=True)
        return
    print("---- datagen anomalies ----", flush=True)
    for line in lines[start : start + n]:
        print(line, flush=True)
    print("----", flush=True)


def parse_datagen(text: str) -> dict:
    new_m = re.search(
        r"(\d+) games, (\d+) samples, (\d+) truncated, (\d+) budget_hits, "
        r"max_triggers (\d+) in (\d+) shards, [0-9.]+s "
        r"\(([0-9.]+) games/s, ([0-9.]+) samples/s\)",
        text,
    )
    if new_m:
        return {
            "games": int(new_m.group(1)),
            "samples": int(new_m.group(2)),
            "truncated": int(new_m.group(3)),
            "budget_hits": int(new_m.group(4)),
            "max_triggers": int(new_m.group(5)),
            "shards": int(new_m.group(6)),
            "games_per_s": float(new_m.group(7)),
            "samples_per_s": float(new_m.group(8)),
        }
    old_m = re.search(
        r"(\d+) games, (\d+) samples, (\d+) truncated, (\d+) shards in [0-9.]+s "
        r"\(([0-9.]+) games/s, ([0-9.]+) samples/s\)",
        text,
    )
    if old_m:
        return {
            "games": int(old_m.group(1)),
            "samples": int(old_m.group(2)),
            "truncated": int(old_m.group(3)),
            "budget_hits": None,
            "max_triggers": None,
            "shards": int(old_m.group(4)),
            "games_per_s": float(old_m.group(5)),
            "samples_per_s": float(old_m.group(6)),
        }
    raise SystemExit("failed to parse datagen output:\n" + text)


def arch_from_net(path: Path) -> tuple[int, str, float | None]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    arch = obj["arch"]
    hidden = ",".join(str(x) for x in arch["hidden"])
    wd = obj.get("meta", {}).get("weight_decay")
    try:
        wd_f = float(wd) if wd is not None else None
    except (TypeError, ValueError):
        wd_f = None
    return int(arch["emb"]), hidden, wd_f


def build_train_cmd(
    *,
    root: Path,
    gen: int,
    train_dirs: list[str],
    net_path: Path,
    python: str,
    epochs: int,
    device: str,
    lr: float,
    id_dropout: float,
    target: str,
    mix: float,
    td_lambda: float,
    residual: bool,
    layout: int,
    no_init: bool,
    finetune_lr: float,
    emb: int | None,
    hidden: str | None,
    weight_decay: float | None,
    val_data: list[str] | None = None,
    arch: str | None = None,
    set_unit: int | None = None,
    set_loc: int | None = None,
    set_hand: int | None = None,
    set_pair: int | None = None,
    full_view: bool = False,
    siblings: bool = False,
    sib_level: float | None = None,
    sib_rank: float | None = None,
    sib_ratio: float | None = None,
    sib_data: list[str] | None = None,
) -> tuple[list[str], str]:
    """Assemble train_value.py argv and a one-line init summary (for logging)."""
    train_cmd = [
        python,
        str(root / "py" / "train_value.py"),
        "--data",
        *train_dirs,
        "--out",
        str(net_path),
        "--epochs",
        str(epochs),
        "--device",
        device,
        "--lr",
        str(lr),
        "--id-dropout",
        str(id_dropout),
        "--target",
        target,
        "--mix",
        str(mix),
        "--lambda",
        str(td_lambda),
    ]
    if residual:
        train_cmd += ["--residual"]
    if full_view:
        train_cmd += ["--full-view"]
    if val_data:
        train_cmd += ["--val-data", *[str(d) for d in val_data]]

    prev_net: Path | None = None
    if gen > 0:
        prev_net = root / "nets" / f"gen{gen - 1}.json"

    use_init = gen > 0 and not no_init
    if use_init:
        assert prev_net is not None
        prev_obj = json.loads(prev_net.read_text(encoding="utf-8"))
        prev_layout = int(prev_obj.get("encoding", {}).get("layout_version", 1))
        migrate_v2_to_v3 = prev_layout == 2 and layout == 3
        if full_view and prev_layout != 4:
            raise SystemExit(
                f"--init {prev_net} is layout v{prev_layout} but --full-view trains layout 4; "
                "retrain from scratch (no --init from another layout)"
            )
        if prev_layout != layout and not migrate_v2_to_v3:
            raise SystemExit(
                f"--init {prev_net} is layout v{prev_layout} but this run is layout v{layout}; "
                "retrain from scratch when switching to v2 (no --init from a v1 net)"
            )
        prev_residual = bool(prev_obj.get("residual"))
        if residual and not prev_residual:
            raise SystemExit(
                f"--init {prev_net} is not a residual net; "
                "retrain from scratch when switching to residual (no --init from a non-residual net)"
            )
        train_cmd += ["--init", str(prev_net), "--finetune-lr", str(finetune_lr)]
        if emb is None or hidden is None or weight_decay is None:
            n_emb, n_hidden, n_wd = arch_from_net(prev_net)
            if emb is None:
                emb = n_emb
            if hidden is None:
                hidden = n_hidden
            if weight_decay is None and n_wd is not None:
                weight_decay = n_wd
        init_line = f"training: initializing weights from {prev_net}"
        if migrate_v2_to_v3:
            init_line += " (v2→v3 W1 zero-column migrate)"
    else:
        if (
            no_init
            and prev_net is not None
            and prev_net.is_file()
            and (emb is None or hidden is None or weight_decay is None)
        ):
            n_emb, n_hidden, n_wd = arch_from_net(prev_net)
            if emb is None:
                emb = n_emb
            if hidden is None:
                hidden = n_hidden
            if weight_decay is None and n_wd is not None:
                weight_decay = n_wd
        if no_init:
            init_line = "training: random initialization (--no-init)"
        else:
            init_line = "training: random initialization (gen 0)"

    if emb is not None:
        train_cmd += ["--emb", str(emb)]
    if hidden is not None:
        train_cmd += ["--hidden", str(hidden)]
    if weight_decay is not None:
        train_cmd += ["--weight-decay", str(weight_decay)]
    if arch is not None:
        train_cmd += ["--arch", arch]
    if set_unit is not None:
        train_cmd += ["--set-unit", str(set_unit)]
    if set_loc is not None:
        train_cmd += ["--set-loc", str(set_loc)]
    if set_hand is not None:
        train_cmd += ["--set-hand", str(set_hand)]
    if set_pair is not None:
        train_cmd += ["--set-pair", str(set_pair)]
    if siblings:
        train_cmd += ["--siblings"]
        if sib_level is not None:
            train_cmd += ["--sib-level", str(sib_level)]
        if sib_rank is not None:
            train_cmd += ["--sib-rank", str(sib_rank)]
        if sib_ratio is not None:
            train_cmd += ["--sib-ratio", str(sib_ratio)]
    if sib_data:
        train_cmd += ["--sib-data", *[str(d) for d in sib_data]]
    return train_cmd, init_line


def matchup_argv(
    *,
    a: str,
    b: str,
    threads: int,
    results_csv: Path | str,
    seed: int = 1,
    games: int | None = None,
    sprt: str | None = None,
    max_games: int | None = None,
    deck_pool: str | None = None,
) -> list[str]:
    cmd = [
        "cargo",
        "run",
        "--release",
        "--bin",
        "matchup",
        "--",
        "--a",
        a,
        "--b",
        b,
        "--seed",
        str(seed),
        "--threads",
        str(threads),
        "--results-csv",
        str(results_csv),
    ]
    if sprt:
        cmd += ["--sprt", sprt]
        if max_games is not None:
            cmd += ["--max-games", str(max_games)]
    else:
        cmd += ["--games", str(games if games is not None else 400)]
    if deck_pool:
        cmd += ["--deck-pool", deck_pool]
    return cmd


def build_gate_cmds(
    *,
    net_path: Path | str,
    threads: int,
    results_csv: Path | str,
    gate_games: int = 400,
    gate_sprt: str | None = None,
    gate_pool: str = "decks/meta",
    gate_opts: str = "",
    best_net: str | Path | None = None,
    best_sprt: str = "0,10",
    best_max_games: int = 3000,
    datagen_deck_pool: str = "decks/meta",
) -> dict[str, list[str]]:
    """Pure matchup argv for the vs-matrix, vs-greedy, extra, and optional vs-best gates."""
    net_spec = apply_policy_opts(f"matrix-net:{net_path}", gate_opts)
    matrix_spec = apply_policy_opts("matrix", gate_opts)
    # greedy has no @k=v suffix; PolicySpec::parse only accepts the exact string.
    greedy_spec = "greedy"
    pool = (gate_pool or "").strip()
    cmds: dict[str, list[str]] = {
        "vs_matrix": matchup_argv(
            a=net_spec,
            b=matrix_spec,
            threads=threads,
            results_csv=results_csv,
            games=gate_games,
            sprt=gate_sprt,
            deck_pool=pool or None,
        ),
        "vs_greedy": matchup_argv(
            a=net_spec,
            b=greedy_spec,
            threads=threads,
            results_csv=results_csv,
            games=gate_games,
        ),
    }
    extra = matchup_argv(
        a=net_spec,
        b=matrix_spec,
        threads=threads,
        results_csv=results_csv,
        games=gate_games,
        deck_pool=None if pool else datagen_deck_pool,
    )
    if pool:
        cmds["vs_starter"] = extra
    else:
        cmds["vs_matrix_meta"] = extra
    if best_net:
        best_spec = apply_policy_opts(f"matrix-net:{best_net}", gate_opts)
        cmds["vs_best"] = matchup_argv(
            a=net_spec,
            b=best_spec,
            threads=threads,
            results_csv=results_csv,
            sprt=best_sprt,
            max_games=best_max_games,
            deck_pool=pool or None,
        )
    return cmds


def append_ladder(path: Path, header: list[str], row: list) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(row)
        return
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(row)
        return
    old_header = rows[0]
    if old_header == header:
        with path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        return
    mapped = [header]
    for r in rows[1:]:
        d = dict(zip(old_header, r))
        mapped.append([d.get(c, "") for c in header])
    mapped.append([str(x) if x is not None else "" for x in row])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(mapped)


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gate-games", type=int, default=400)
    ap.add_argument(
        "--gate-sprt",
        default=None,
        metavar="ELO0,ELO1",
        help="run the vs-matrix (best-so-far baseline) gate as an SPRT instead of --gate-games",
    )
    ap.add_argument(
        "--gate-pool",
        default="decks/meta",
        metavar="DIR",
        help="deck pool for the main vs-matrix gate (default decks/meta). "
        'Empty string restores matchup default decks (Three Pigs vs King Arthur)',
    )
    ap.add_argument(
        "--gate-opts",
        default="",
        metavar="STR",
        help="policy options appended to both sides of every gate (e.g. worlds=4,cands=24)",
    )
    ap.add_argument(
        "--best-net",
        default=None,
        metavar="PATH",
        help="after the other gates, SPRT the new net against this previous net",
    )
    ap.add_argument(
        "--best-sprt",
        default="0,10",
        metavar="ELO0,ELO1",
        help="SPRT hypotheses for --best-net (default 0,10)",
    )
    ap.add_argument(
        "--best-max-games",
        type=int,
        default=3000,
        metavar="N",
        help="--max-games for the --best-net SPRT (default 3000)",
    )
    ap.add_argument(
        "--val-data",
        nargs="+",
        default=None,
        metavar="DIR",
        help="passed to train_value.py as a frozen held-out set (not used for early stopping)",
    )
    ap.add_argument(
        "--policy-val-data",
        nargs="+",
        default=None,
        metavar="DIR",
        help="passed to train_policy.py as --val-data when --train-policy is on (not loop --val-data)",
    )
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--cands", type=int, default=12)
    ap.add_argument("--deck-mix", default="meta=0.5,themed=0.33,random=0.17")
    ap.add_argument("--deck-pool", default="decks/meta")
    ap.add_argument("--same-category", type=float, default=0.8)
    ap.add_argument("--coverage", default=None)
    ap.add_argument("--min-card-count", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=3e-4)
    ap.add_argument("--emb", type=int, default=None)
    ap.add_argument("--hidden", default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument(
        "--arch",
        choices=("flat", "set", "set2"),
        default=None,
        help="passed to train_value.py (default flat there)",
    )
    ap.add_argument("--set-unit", type=int, default=None)
    ap.add_argument("--set-loc", type=int, default=None)
    ap.add_argument("--set-hand", type=int, default=None)
    ap.add_argument("--set-pair", type=int, default=None)
    ap.add_argument(
        "--layout",
        type=int,
        choices=(1, 2, 3),
        default=2,
        help="encoder layout passed to datagen (1=v1, 2=v2, 3=v3 hand deltas + opp-hand slots; default 2)",
    )
    ap.add_argument(
        "--id-dropout",
        type=float,
        default=0.2,
        help="passed to train_value.py (v2/v3; default 0.2)",
    )
    ap.add_argument(
        "--datagen-a-opts",
        default="",
        metavar="STR",
        help="append @STR to seat A policy spec for datagen (e.g. oracle=2)",
    )
    ap.add_argument(
        "--datagen-b-opts",
        default="",
        metavar="STR",
        help="append @STR to seat B policy spec for datagen (e.g. oracle=2)",
    )
    ap.add_argument(
        "--print-datagen-cmd",
        action="store_true",
        help="print datagen policy specs and cargo command, then exit",
    )
    ap.add_argument(
        "--policy-data",
        action="store_true",
        help="pass --policy-data to datagen (per-play mix targets; default off)",
    )
    ap.add_argument(
        "--datagen-explore",
        type=float,
        default=0.0,
        metavar="P",
        help="pass --explore P to datagen (per-seat random mix draw; default 0, off)",
    )
    ap.add_argument(
        "--datagen-prior-file",
        default=None,
        help="pass --prior-file FILE to datagen (weighted closed-deck prior; default none)",
    )
    ap.add_argument(
        "--train-policy",
        action="store_true",
        help="after value-net training, train a policy net if this gen has policy shards (default off)",
    )
    ap.add_argument(
        "--policy-net",
        default=None,
        metavar="PATH",
        help="append pnet=PATH to both datagen policy specs (default off)",
    )
    ap.add_argument(
        "--selfplay-net",
        default=None,
        metavar="PATH",
        help="use PATH for both self-play seats (matrix-net:PATH); default gen{K-1}",
    )
    ap.add_argument(
        "--target",
        choices=("outcome", "mix", "lambda"),
        default="outcome",
        help="passed to train_value.py (default outcome)",
    )
    ap.add_argument(
        "--mix",
        type=float,
        default=0.5,
        metavar="W",
        help="passed to train_value.py mix weight (default 0.5)",
    )
    ap.add_argument(
        "--lambda",
        dest="td_lambda",
        type=float,
        default=0.75,
        metavar="L",
        help="passed to train_value.py TD-lambda (default 0.75)",
    )
    ap.add_argument(
        "--residual",
        action="store_true",
        help="passed to train_value.py: residual on hand_eval",
    )
    ap.add_argument(
        "--full-view",
        action="store_true",
        help="passed to train_value.py: join both seats into layout 4 (set arch only)",
    )
    ap.add_argument(
        "--no-init",
        action="store_true",
        help="train from scratch (no --init/--finetune-lr); skip layout/residual init checks",
    )
    ap.add_argument(
        "--datagen-siblings",
        default=None,
        metavar="GxG",
        help="pass --siblings GxG to datagen (default off)",
    )
    ap.add_argument(
        "--sib-prob",
        type=float,
        default=None,
        metavar="P",
        help="pass --sib-prob P to datagen (only useful with --datagen-siblings)",
    )
    ap.add_argument(
        "--sib-search",
        default=None,
        metavar="OPTS",
        help="pass --sib-search OPTS to datagen (default worlds=2,cands=8 there)",
    )
    ap.add_argument(
        "--siblings",
        action="store_true",
        help="pass --siblings to train_value.py (train on sib_*.npy; default off)",
    )
    ap.add_argument(
        "--sib-level",
        type=float,
        default=None,
        metavar="W1",
        help="pass --sib-level W1 to train_value.py",
    )
    ap.add_argument(
        "--sib-rank",
        type=float,
        default=None,
        metavar="W2",
        help="pass --sib-rank W2 to train_value.py",
    )
    ap.add_argument(
        "--sib-ratio",
        type=float,
        default=None,
        metavar="R",
        help="pass --sib-ratio R to train_value.py (sibling rows per normal row)",
    )
    ap.add_argument(
        "--sib-data",
        nargs="+",
        default=None,
        metavar="DIR",
        help="pass --sib-data DIR to train_value.py (sibling-only extra dirs)",
    )
    args = ap.parse_args()
    validate_policy_val_data_dirs(args.policy_val_data)
    if not 0.0 <= args.datagen_explore <= 1.0:
        raise SystemExit("--datagen-explore must be in [0, 1]")

    gen = args.gen
    data_dir = ROOT / "data" / f"gen{gen}"
    net_path = ROOT / "nets" / f"gen{gen}.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "nets").mkdir(parents=True, exist_ok=True)

    selfplay_net = resolve_selfplay_net(args.selfplay_net)
    require_prev = not args.print_datagen_cmd
    a, b = build_datagen_policy_specs(
        gen,
        ROOT,
        datagen_a_opts=args.datagen_a_opts,
        datagen_b_opts=args.datagen_b_opts,
        require_prev_net=require_prev,
        selfplay_net=selfplay_net,
    )
    a = apply_pnet(a, args.policy_net)
    b = apply_pnet(b, args.policy_net)

    coverage = args.coverage
    if coverage is None and gen > 0:
        prev_report = ROOT / "data" / f"gen{gen - 1}" / "report.json"
        if prev_report.is_file():
            coverage = str(prev_report)

    dg_cmd = build_datagen_cmd(
        games=args.games,
        threads=args.threads,
        seed=args.seed + gen,
        out=data_dir,
        a=a,
        b=b,
        worlds=args.worlds,
        cands=args.cands,
        deck_mix=args.deck_mix,
        deck_pool=args.deck_pool,
        same_category=args.same_category,
        min_card_count=args.min_card_count,
        layout=args.layout,
        coverage=coverage,
        policy_data=args.policy_data,
        explore=args.datagen_explore,
        prior_file=args.datagen_prior_file,
        siblings=args.datagen_siblings,
        sib_prob=args.sib_prob,
        sib_search=args.sib_search,
    )
    if args.print_datagen_cmd:
        print(f"datagen seat A: {a}", flush=True)
        print(f"datagen seat B: {b}", flush=True)
        print("+", " ".join(dg_cmd), flush=True)
        return

    print(f"datagen seat A: {a}", flush=True)
    print(f"datagen seat B: {b}", flush=True)
    specs_path = ROOT / "nets" / "datagen_specs.csv"
    append_datagen_specs(
        specs_path,
        [
            gen,
            datetime.now(timezone.utc).isoformat(),
            a,
            b,
            args.datagen_explore,
        ],
    )
    dg = run_out(dg_cmd)
    dg_stats = parse_datagen(dg)
    print_anomalies(data_dir)

    train_dirs = []
    lo = max(0, gen - args.window + 1)
    for g in range(lo, gen + 1):
        d = ROOT / "data" / f"gen{g}"
        if d.is_dir():
            train_dirs.append(str(d))
    if not train_dirs:
        raise SystemExit("no training data dirs")

    train_cmd, init_line = build_train_cmd(
        root=ROOT,
        gen=gen,
        train_dirs=train_dirs,
        net_path=net_path,
        python=sys.executable,
        epochs=args.epochs,
        device=args.device,
        lr=args.lr,
        id_dropout=args.id_dropout,
        target=args.target,
        mix=args.mix,
        td_lambda=args.td_lambda,
        residual=args.residual,
        layout=args.layout,
        no_init=args.no_init,
        finetune_lr=args.finetune_lr,
        emb=args.emb,
        hidden=args.hidden,
        weight_decay=args.weight_decay,
        val_data=args.val_data,
        arch=args.arch,
        set_unit=args.set_unit,
        set_loc=args.set_loc,
        set_hand=args.set_hand,
        set_pair=args.set_pair,
        full_view=args.full_view,
        siblings=args.siblings,
        sib_level=args.sib_level,
        sib_rank=args.sib_rank,
        sib_ratio=args.sib_ratio,
        sib_data=args.sib_data,
    )
    print(init_line, flush=True)
    run(train_cmd)

    if args.train_policy:
        pnet_path = ROOT / "nets" / f"pgen{gen}.json"
        prep = prepare_policy_train_cmd(
            train_dirs=train_dirs,
            root=ROOT,
            gen=gen,
            net_path=pnet_path,
            python=sys.executable,
            epochs=args.epochs,
            device=args.device,
            no_init=args.no_init,
            seed=args.seed,
            policy_val_data=args.policy_val_data,
        )
        if prep is None:
            print(POLICY_TRAINING_SKIP_MSG, flush=True)
        else:
            pcmd, pinit = prep
            print(pinit, flush=True)
            run(pcmd)

    results_csv = ROOT / "nets" / "results.csv"
    gate_cmds = build_gate_cmds(
        net_path=net_path,
        threads=args.threads,
        results_csv=results_csv,
        gate_games=args.gate_games,
        gate_sprt=args.gate_sprt,
        gate_pool=args.gate_pool,
        gate_opts=args.gate_opts,
        best_net=args.best_net,
        best_sprt=args.best_sprt,
        best_max_games=args.best_max_games,
        datagen_deck_pool=args.deck_pool,
    )

    vs_matrix = parse_matchup(run_out(gate_cmds["vs_matrix"]))
    vs_greedy = parse_matchup(run_out(gate_cmds["vs_greedy"]))
    vs_starter = None
    vs_matrix_meta = None
    if "vs_starter" in gate_cmds:
        vs_starter = parse_matchup(run_out(gate_cmds["vs_starter"]))
    if "vs_matrix_meta" in gate_cmds:
        vs_matrix_meta = parse_matchup(run_out(gate_cmds["vs_matrix_meta"]))
    vs_best = None
    if "vs_best" in gate_cmds:
        vs_best = parse_matchup(run_out(gate_cmds["vs_best"]))

    meta = {}
    if net_path.is_file():
        meta = json.loads(net_path.read_text(encoding="utf-8")).get("meta", {})
    val = meta.get("val", {})
    net_m = val.get("net", {})
    hand_m = val.get("hand_eval", {})
    vf = meta.get("val_fixed") or {}
    vf_net = vf.get("net") or {}

    def _opt(d: dict | None, key: str):
        if not d:
            return ""
        v = d.get(key)
        return v if v is not None else ""

    ladder = ROOT / "nets" / "ladder.csv"
    row = [
        gen,
        dg_stats["games"],
        dg_stats["samples"],
        net_m.get("logloss", ""),
        net_m.get("auc", ""),
        hand_m.get("logloss", ""),
        hand_m.get("auc", ""),
        vs_matrix["winrate"],
        vs_matrix["wilson_lo"],
        vs_matrix["wilson_hi"],
        vs_greedy["winrate"],
        vs_greedy["wilson_lo"],
        vs_greedy["wilson_hi"],
        plan_ms_median(vs_matrix, vs_matrix.get("a"), index=0),
        plan_ms_median(vs_matrix, vs_matrix.get("b"), index=1),
        _opt(vs_matrix_meta, "winrate"),
        _opt(vs_matrix_meta, "wilson_lo"),
        _opt(vs_matrix_meta, "wilson_hi"),
        vs_matrix["pair_score"] if vs_matrix["pair_score"] is not None else "",
        vs_matrix["pair_lo"] if vs_matrix["pair_lo"] is not None else "",
        vs_matrix["pair_hi"] if vs_matrix["pair_hi"] is not None else "",
        vs_matrix["rho"] if vs_matrix["rho"] is not None else "",
        vs_matrix["elo"] if vs_matrix["elo"] is not None else "",
        vs_matrix["elo_lo"] if vs_matrix["elo_lo"] is not None else "",
        vs_matrix["elo_hi"] if vs_matrix["elo_hi"] is not None else "",
        vs_matrix.get("sprt") or "",
        args.gate_pool or "",
        args.gate_opts or "",
        _opt(vs_starter, "winrate"),
        _opt(vs_starter, "wilson_lo"),
        _opt(vs_starter, "wilson_hi"),
        str(args.best_net) if args.best_net else "",
        _opt(vs_best, "pair_score"),
        _opt(vs_best, "pair_lo"),
        _opt(vs_best, "pair_hi"),
        _opt(vs_best, "elo"),
        _opt(vs_best, "elo_lo"),
        _opt(vs_best, "elo_hi"),
        (vs_best or {}).get("sprt") or "",
        vf_net.get("logloss", ""),
        vf_net.get("auc", ""),
    ]
    append_ladder(ladder, LADDER_HEADER, row)
    print(f"appended {ladder}")


if __name__ == "__main__":
    configure_stdio()
    main()
