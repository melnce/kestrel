"""Gate argv, ladder remap, and --val-data pass-through for loop.py."""

from __future__ import annotations

import csv
from pathlib import Path

from loop import (
    DATAGEN_SPECS_HEADER,
    LADDER_HEADER,
    POLICY_TRAINING_SKIP_MSG,
    append_datagen_specs,
    append_ladder,
    apply_pnet,
    build_datagen_cmd,
    build_datagen_policy_specs,
    build_gate_cmds,
    build_train_cmd,
    build_train_policy_cmd,
    has_policy_shards,
    parse_matchup,
    plan_ms_median,
    prepare_policy_train_cmd,
    resolve_selfplay_net,
    validate_policy_val_data_dirs,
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
    assert greedy["--b"] == "greedy"


def test_gate_opts_leave_greedy_plain():
    cmds = build_gate_cmds(
        net_path="X",
        threads=2,
        results_csv="nets/results.csv",
        gate_opts="worlds=4,cands=24",
    )
    greedy = _flags(cmds["vs_greedy"])
    assert greedy["--b"] == "greedy"
    assert "greedy@" not in greedy["--b"]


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


MATCHUP_WITH_OPTS_MS = """\
4 games; A (matrix-net:nets/gen1.json@worlds=4,cands=24) 2  B (matrix@worlds=4,cands=24) 2  draws 0  capped 0
A win rate 0.5000  95% Wilson [0.1500, 0.8500]
plan ms  matrix-net:nets/gen1.json@worlds=4,cands=24  mean 10.00  median 9.00  p95 12.00
plan ms  matrix@worlds=4,cands=24  mean 8.00  median 7.50  p95 11.00
"""

MATCHUP_BARE_MATRIX_MS = """\
4 games; A (matrix-net:nets/gen1.json) 2  B (matrix) 1  draws 1  capped 0
A win rate 0.5000  95% Wilson [0.1500, 0.8500]
plan ms  matrix-net:nets/gen1.json  mean 11.00  median 10.00  p95 13.00
plan ms  matrix  mean 5.00  median 4.25  p95 6.00
"""


def test_plan_ms_median_b_side_with_gate_opts():
    parsed = parse_matchup(MATCHUP_WITH_OPTS_MS)
    assert parsed["b"] == "matrix@worlds=4,cands=24"
    assert "matrix" not in parsed["ms"]
    assert parsed["ms"].get("matrix", {}) == {}
    assert plan_ms_median(parsed, parsed["b"], index=1) == 7.50
    assert plan_ms_median(parsed, "missing-spec", index=1) == 7.50
    assert plan_ms_median(parsed, parsed["a"], index=0) == 9.00


def test_plan_ms_median_b_side_bare_matrix():
    parsed = parse_matchup(MATCHUP_BARE_MATRIX_MS)
    assert plan_ms_median(parsed, "matrix", index=1) == 4.25
    assert parsed["ms"]["matrix"]["median"] == 4.25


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
    assert "--arch" not in cmd


def test_build_train_cmd_arch_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(
        **_train_kwargs(tmp_path, arch="set", set_unit=16, set_loc=32, set_hand=16)
    )
    assert cmd[cmd.index("--arch") + 1] == "set"
    assert cmd[cmd.index("--set-unit") + 1] == "16"
    assert cmd[cmd.index("--set-loc") + 1] == "32"
    assert cmd[cmd.index("--set-hand") + 1] == "16"


def test_build_train_cmd_full_view_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(**_train_kwargs(tmp_path, full_view=True, arch="set"))
    assert "--full-view" in cmd
    assert cmd[cmd.index("--arch") + 1] == "set"


def test_build_train_cmd_set2_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(
        **_train_kwargs(
            tmp_path, arch="set2", set_unit=16, set_loc=32, set_hand=16, set_pair=24
        )
    )
    assert cmd[cmd.index("--arch") + 1] == "set2"
    assert cmd[cmd.index("--set-pair") + 1] == "24"


def test_policy_data_omitted_by_default():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
    )
    assert "--policy-data" not in cmd


def test_datagen_explore_omitted_by_default():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
    )
    assert "--explore" not in cmd


def test_datagen_prior_file_omitted_by_default():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
    )
    assert "--prior-file" not in cmd


def test_datagen_prior_file_passthrough():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
        prior_file="priors/closed-decks.json",
    )
    i = cmd.index("--prior-file")
    assert cmd[i : i + 2] == ["--prior-file", "priors/closed-decks.json"]


def test_datagen_explore_passthrough():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
        explore=0.1,
    )
    i = cmd.index("--explore")
    assert cmd[i : i + 2] == ["--explore", "0.1"]


def test_policy_data_passthrough():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
        policy_data=True,
    )
    assert cmd[-1] == "--policy-data"
    assert cmd.count("--policy-data") == 1


def test_datagen_siblings_omitted_by_default():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=2,
    )
    assert "--siblings" not in cmd
    assert "--sib-prob" not in cmd
    assert "--sib-search" not in cmd


def test_datagen_siblings_passthrough():
    cmd = build_datagen_cmd(
        games=10,
        threads=2,
        seed=1,
        out="data/gen0",
        a="matrix",
        b="matrix",
        worlds=8,
        cands=12,
        deck_mix="meta=0.5,themed=0.33,random=0.17",
        deck_pool="decks/meta",
        same_category=0.8,
        min_card_count=500,
        layout=3,
        siblings="3x3",
        sib_prob=0.5,
        sib_search="worlds=2,cands=8",
    )
    assert cmd[cmd.index("--siblings") + 1] == "3x3"
    assert cmd[cmd.index("--sib-prob") + 1] == "0.5"
    assert cmd[cmd.index("--sib-search") + 1] == "worlds=2,cands=8"


def test_build_train_cmd_siblings_omitted_by_default(tmp_path: Path):
    cmd, _ = build_train_cmd(**_train_kwargs(tmp_path))
    assert "--siblings" not in cmd
    assert "--sib-level" not in cmd
    assert "--sib-rank" not in cmd


def test_build_train_cmd_siblings_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(
        **_train_kwargs(
            tmp_path,
            siblings=True,
            sib_level=0.5,
            sib_rank=1.0,
            sib_ratio=2.0,
            sib_data=["data/sib-only"],
        )
    )
    assert "--siblings" in cmd
    assert cmd[cmd.index("--sib-level") + 1] == "0.5"
    assert cmd[cmd.index("--sib-rank") + 1] == "1.0"
    assert cmd[cmd.index("--sib-ratio") + 1] == "2.0"
    i = cmd.index("--sib-data")
    assert cmd[i : i + 2] == ["--sib-data", "data/sib-only"]


def test_build_train_cmd_sib_data_without_siblings_flag(tmp_path: Path):
    cmd, _ = build_train_cmd(**_train_kwargs(tmp_path, sib_data=["data/extra-sib"]))
    assert "--siblings" not in cmd
    i = cmd.index("--sib-data")
    assert cmd[i : i + 2] == ["--sib-data", "data/extra-sib"]


def test_build_train_cmd_val_data_passthrough(tmp_path: Path):
    cmd, _ = build_train_cmd(
        **_train_kwargs(tmp_path, val_data=["data/holdout", "data/holdout2"])
    )
    i = cmd.index("--val-data")
    assert cmd[i : i + 3] == ["--val-data", "data/holdout", "data/holdout2"]


def test_policy_net_omitted_from_datagen_specs_by_default(tmp_path: Path):
    a, b = build_datagen_policy_specs(0, tmp_path, require_prev_net=False)
    assert a == "matrix" and b == "matrix"
    assert "pnet=" not in a and "pnet=" not in b
    assert apply_pnet(a, None) == a


def test_build_datagen_policy_specs_gen_uses_previous_net(tmp_path: Path):
    nets = tmp_path / "nets"
    nets.mkdir()
    prev = nets / "gen2.json"
    prev.write_text("{}", encoding="utf-8")
    a, b = build_datagen_policy_specs(3, tmp_path, require_prev_net=True)
    expect = f"matrix-net:{prev}"
    assert a == expect and b == expect


def test_build_datagen_policy_specs_selfplay_net_overrides_prev(tmp_path: Path):
    nets = tmp_path / "nets"
    nets.mkdir()
    best = nets / "best.json"
    best.write_text("{}", encoding="utf-8")
    (nets / "gen2.json").write_text("{}", encoding="utf-8")
    a, b = build_datagen_policy_specs(
        3,
        tmp_path,
        require_prev_net=False,
        selfplay_net=best,
        datagen_a_opts="oracle=2",
        datagen_b_opts="worlds=4,cands=8",
    )
    assert a == f"matrix-net:{best}@oracle=2"
    assert b == f"matrix-net:{best}@worlds=4,cands=8"


def test_selfplay_net_recorded_in_datagen_specs_csv(tmp_path: Path):
    best = tmp_path / "nets" / "best.json"
    best.parent.mkdir(parents=True)
    best.write_text("{}", encoding="utf-8")
    a, b = build_datagen_policy_specs(1, tmp_path, selfplay_net=best, require_prev_net=False)
    csv_path = tmp_path / "datagen_specs.csv"
    append_datagen_specs(csv_path, [1, "2020-01-01T00:00:00+00:00", a, b, 0.1])
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == DATAGEN_SPECS_HEADER
    assert rows[1][2:4] == [str(a), str(b)]
    assert rows[1][4] == "0.1"
    assert str(best) in rows[1][2]


def test_resolve_selfplay_net_refuses_missing_file(tmp_path: Path):
    missing = tmp_path / "nope.json"
    try:
        resolve_selfplay_net(str(missing))
    except SystemExit as e:
        assert "missing self-play net" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_policy_net_appended_to_both_seats():
    a = apply_pnet("matrix@worlds=4,cands=16", "nets/pgen0.json")
    b = apply_pnet("matrix", "nets/pgen0.json")
    assert a == "matrix@worlds=4,cands=16,pnet=nets/pgen0.json"
    assert b == "matrix@pnet=nets/pgen0.json"


def test_train_policy_init_from_previous_pgen(tmp_path: Path):
    nets = tmp_path / "nets"
    nets.mkdir()
    prev = nets / "pgen0.json"
    prev.write_text("{}", encoding="utf-8")
    cmd, line = build_train_policy_cmd(
        root=tmp_path,
        gen=1,
        train_dirs=["data/gen0", "data/gen1"],
        net_path=nets / "pgen1.json",
        python="python",
        epochs=5,
        device="cpu",
        no_init=False,
        seed=1,
    )
    assert "--init" in cmd
    assert cmd[cmd.index("--init") + 1] == str(prev)
    assert "pgen0.json" in line
    assert cmd[cmd.index("--out") + 1] == str(nets / "pgen1.json")
    assert "--train-policy" not in cmd


def test_train_policy_no_init_skips_previous(tmp_path: Path):
    nets = tmp_path / "nets"
    nets.mkdir()
    (nets / "pgen0.json").write_text("{}", encoding="utf-8")
    cmd, line = build_train_policy_cmd(
        root=tmp_path,
        gen=1,
        train_dirs=["data/gen1"],
        net_path=nets / "pgen1.json",
        python="python",
        epochs=5,
        device="cpu",
        no_init=True,
    )
    assert "--init" not in cmd
    assert "--no-init" in line or "random" in line


def _mk_shard(data_dir: Path, *, policy_row: bool) -> None:
    shard = data_dir / "000000"
    shard.mkdir(parents=True)
    (shard / "dense.npy").write_bytes(b"x")
    if policy_row:
        (shard / "policy_row.npy").write_bytes(b"x")


def test_has_policy_shards(tmp_path: Path):
    _mk_shard(tmp_path, policy_row=False)
    assert not has_policy_shards(tmp_path)
    (tmp_path / "000000" / "policy_row.npy").write_bytes(b"x")
    assert has_policy_shards(tmp_path)


def test_prepare_policy_train_cmd_filters_window(tmp_path: Path):
    no_pol = tmp_path / "gen0"
    with_pol = tmp_path / "gen1"
    _mk_shard(no_pol, policy_row=False)
    _mk_shard(with_pol, policy_row=True)
    nets = tmp_path / "nets"
    nets.mkdir()
    prep = prepare_policy_train_cmd(
        train_dirs=[str(no_pol), str(with_pol)],
        root=tmp_path,
        gen=1,
        net_path=nets / "pgen1.json",
        python="python",
        epochs=3,
        device="cpu",
        no_init=True,
        seed=0,
        policy_val_data=None,
    )
    assert prep is not None
    cmd, _ = prep
    i = cmd.index("--data")
    assert cmd[i + 1] == str(with_pol)
    assert str(no_pol) not in cmd


def test_prepare_policy_train_cmd_skips_when_no_policy_in_window(tmp_path: Path):
    d = tmp_path / "gen0"
    _mk_shard(d, policy_row=False)
    nets = tmp_path / "nets"
    nets.mkdir()
    assert (
        prepare_policy_train_cmd(
            train_dirs=[str(d)],
            root=tmp_path,
            gen=0,
            net_path=nets / "pgen0.json",
            python="python",
            epochs=1,
            device="cpu",
            no_init=True,
            seed=0,
            policy_val_data=None,
        )
        is None
    )
    assert POLICY_TRAINING_SKIP_MSG == "policy training: skipped (no policy shards in window)"


def test_prepare_policy_train_cmd_no_loop_val_data_passthrough(tmp_path: Path):
    d = tmp_path / "gen0"
    _mk_shard(d, policy_row=True)
    nets = tmp_path / "nets"
    nets.mkdir()
    prep = prepare_policy_train_cmd(
        train_dirs=[str(d)],
        root=tmp_path,
        gen=0,
        net_path=nets / "pgen0.json",
        python="python",
        epochs=1,
        device="cpu",
        no_init=True,
        seed=0,
        policy_val_data=None,
    )
    cmd, _ = prep
    assert "--val-data" not in cmd


def test_prepare_policy_train_cmd_policy_val_data_passthrough(tmp_path: Path):
    d = tmp_path / "gen0"
    hold = tmp_path / "holdout"
    _mk_shard(d, policy_row=True)
    _mk_shard(hold, policy_row=True)
    nets = tmp_path / "nets"
    nets.mkdir()
    prep = prepare_policy_train_cmd(
        train_dirs=[str(d)],
        root=tmp_path,
        gen=0,
        net_path=nets / "pgen0.json",
        python="python",
        epochs=1,
        device="cpu",
        no_init=True,
        seed=0,
        policy_val_data=[str(hold), str(hold)],
    )
    cmd, _ = prep
    i = cmd.index("--val-data")
    assert cmd[i : i + 3] == ["--val-data", str(hold), str(hold)]


def test_validate_policy_val_data_dirs_refuses_missing_shards(tmp_path: Path):
    bad = tmp_path / "value_only"
    _mk_shard(bad, policy_row=False)
    try:
        validate_policy_val_data_dirs([str(bad)])
    except SystemExit as e:
        assert "--policy-val-data" in str(e)
    else:
        raise AssertionError("expected SystemExit")
