"""Gate argv, ladder remap, and --val-data pass-through for loop.py."""

from __future__ import annotations

import csv
from pathlib import Path

from loop import (
    LADDER_HEADER,
    append_ladder,
    build_gate_cmds,
    build_train_cmd,
)

OLD_LADDER_HEADER = [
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
]


def _flags(cmd: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    i = 0
    while i < len(cmd):
        if cmd[i].startswith("--"):
            if i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
                out[cmd[i]] = cmd[i + 1]
                i += 2
                continue
            out[cmd[i]] = None
        i += 1
    return out


def test_default_main_gate_uses_meta_pool():
    cmds = build_gate_cmds(
        net_path="nets/gen1.json",
        threads=4,
        results_csv="nets/results.csv",
    )
    flags = _flags(cmds["vs_matrix"])
    assert flags["--deck-pool"] == "decks/meta"
    assert flags["--a"] == "matrix-net:nets/gen1.json"
    assert flags["--b"] == "matrix"
    assert "vs_starter" in cmds
    assert "--deck-pool" not in cmds["vs_starter"]
    assert "vs_matrix_meta" not in cmds
    assert "vs_best" not in cmds


def test_empty_gate_pool_restores_default_decks():
    cmds = build_gate_cmds(
        net_path="nets/gen1.json",
        threads=4,
        results_csv="nets/results.csv",
        gate_pool="",
    )
    assert "--deck-pool" not in cmds["vs_matrix"]
    assert "vs_starter" not in cmds
    meta_flags = _flags(cmds["vs_matrix_meta"])
    assert meta_flags["--deck-pool"] == "decks/meta"


def test_gate_opts_reach_both_specs():
    cmds = build_gate_cmds(
        net_path="X",
        threads=2,
        results_csv="nets/results.csv",
        gate_opts="worlds=4,cands=24",
    )
    flags = _flags(cmds["vs_matrix"])
    assert flags["--a"] == "matrix-net:X@worlds=4,cands=24"
    assert flags["--b"] == "matrix@worlds=4,cands=24"
    greedy = _flags(cmds["vs_greedy"])
    assert greedy["--a"] == "matrix-net:X@worlds=4,cands=24"
    assert greedy["--b"] == "greedy@worlds=4,cands=24"


def test_best_net_h2h_sprt():
    cmds = build_gate_cmds(
        net_path="nets/gen5.json",
        threads=4,
        results_csv="nets/results.csv",
        best_net="nets/gen3.json",
    )
    h2h = cmds["vs_best"]
    flags = _flags(h2h)
    assert flags["--a"] == "matrix-net:nets/gen5.json"
    assert flags["--b"] == "matrix-net:nets/gen3.json"
    assert flags["--sprt"] == "0,10"
    assert flags["--max-games"] == "3000"
    assert flags["--seed"] == "1"
    assert flags["--results-csv"] == "nets/results.csv"
    assert flags["--deck-pool"] == "decks/meta"
    assert "--games" not in h2h
    i = h2h.index("--sprt")
    assert h2h[i : i + 4] == ["--sprt", "0,10", "--max-games", "3000"]


def test_append_ladder_remaps_old_header(tmp_path: Path):
    path = tmp_path / "ladder.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(OLD_LADDER_HEADER)
        w.writerow(["0"] * len(OLD_LADDER_HEADER))
    new_row = [""] * len(LADDER_HEADER)
    new_row[0] = "1"
    append_ladder(path, LADDER_HEADER, new_row)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == LADDER_HEADER
    assert rows[1][0] == "0"
    n_new = len(LADDER_HEADER) - len(OLD_LADDER_HEADER)
    assert rows[1][len(OLD_LADDER_HEADER) :] == [""] * n_new
    assert rows[2][0] == "1"
    assert len(rows[2]) == len(LADDER_HEADER)


def _train_kwargs(tmp_path: Path, **extra):
    kw = dict(
        root=tmp_path,
        gen=0,
        train_dirs=["data/gen0"],
        net_path=tmp_path / "nets" / "gen0.json",
        python="python",
        epochs=20,
        device="cpu",
        lr=1e-3,
        id_dropout=0.2,
        target="outcome",
        mix=0.5,
        td_lambda=0.75,
        residual=False,
        layout=2,
        no_init=False,
        finetune_lr=3e-4,
        emb=None,
        hidden=None,
        weight_decay=None,
    )
    kw.update(extra)
    return kw


def test_build_train_cmd_omits_val_data_by_default(tmp_path: Path):
    cmd, _ = build_train_cmd(**_train_kwargs(tmp_path))
    assert "--val-data" not in cmd


def test_build_train_cmd_val_data_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(
        **_train_kwargs(tmp_path, val_data=["data/holdout", "data/holdout2"])
    )
    i = cmd.index("--val-data")
    assert cmd[i : i + 3] == ["--val-data", "data/holdout", "data/holdout2"]
