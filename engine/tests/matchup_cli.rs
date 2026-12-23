//! CLI gates for pairing (byte-identical to unpaired main) and thread identity.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn matchup() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_matchup"));
    c.current_dir(repo_root());
    c
}

fn stdout_text(args: &[&str]) -> String {
    let out = matchup()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawn matchup: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "matchup {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args
    );
    stdout
}

fn games_line(text: &str) -> &str {
    text.lines()
        .find(|l| l.contains(" games; A ("))
        .unwrap_or_else(|| panic!("no games line in:\n{text}"))
}

fn win_rate_line(text: &str) -> &str {
    text.lines()
        .find(|l| l.starts_with("A win rate "))
        .unwrap_or_else(|| panic!("no win-rate line in:\n{text}"))
}

/// `matchup --a greedy --b random --games 20 --seed 1 --threads 1 --pairing off`
/// (deal seed `seed + g`). Counts move when greedy's information set changes.
#[test]
fn pairing_off_matches_unpaired_main() {
    let text = stdout_text(&[
        "--a",
        "greedy",
        "--b",
        "random",
        "--games",
        "20",
        "--seed",
        "1",
        "--threads",
        "1",
        "--pairing",
        "off",
    ]);
    assert!(
        text.contains("20 games; A (greedy) 20  B (random) 0  draws 0  capped 0"),
        "{text}"
    );
    assert!(
        text.contains("A win rate 1.0000  95% Wilson [0.8389, 1.0000]"),
        "{text}"
    );
    assert!(text.contains("pairing off"), "{text}");
}

#[test]
fn pairing_on_rounds_odd_games_up() {
    let text = stdout_text(&[
        "--a",
        "greedy",
        "--b",
        "random",
        "--games",
        "21",
        "--seed",
        "1",
        "--threads",
        "1",
        "--pairing",
        "on",
    ]);
    assert!(
        text.contains("pairing on; rounded --games 21 -> 22"),
        "{text}"
    );
    assert!(text.contains("22 games; A (greedy)"), "{text}");
}

#[test]
fn pairing_on_identical_for_any_thread_count() {
    let args_base = [
        "--a",
        "greedy",
        "--b",
        "random",
        "--games",
        "20",
        "--seed",
        "2",
        "--pairing",
        "on",
    ];
    let t1 = stdout_text(&[&args_base[..], &["--threads", "1"]].concat());
    let t4 = stdout_text(&[&args_base[..], &["--threads", "4"]].concat());
    assert_eq!(games_line(&t1), games_line(&t4));
    assert_eq!(win_rate_line(&t1), win_rate_line(&t4));
    let pairs1 = t1.lines().find(|l| l.contains(" pairs  pair score "));
    let pairs4 = t4.lines().find(|l| l.contains(" pairs  pair score "));
    assert_eq!(pairs1, pairs4);
}

#[test]
fn results_csv_writes_header_and_row() {
    let path =
        std::env::temp_dir().join(format!("kestrel-results-{}-{}.csv", std::process::id(), 1));
    let _ = std::fs::remove_file(&path);
    let _text = stdout_text(&[
        "--a",
        "greedy",
        "--b",
        "random",
        "--games",
        "8",
        "--seed",
        "1",
        "--threads",
        "1",
        "--pairing",
        "off",
        "--results-csv",
        path.to_str().unwrap(),
    ]);
    let csv = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let mut lines = csv.lines();
    assert_eq!(
        lines.next().unwrap(),
        "timestamp,a,b,seed,pairing,deck_mode,games,a_wins,b_wins,draws,capped,pair_score,ci_lo,ci_hi,elo,elo_lo,elo_hi,sprt"
    );
    let row = lines.next().unwrap();
    assert!(row.contains(",greedy,random,1,off,starter,8,"), "{row}");
}

#[test]
fn sprt_identical_for_any_thread_count() {
    let args_base = [
        "--a",
        "greedy",
        "--b",
        "random",
        "--sprt",
        "0,20",
        "--seed",
        "3",
        "--max-games",
        "80",
        "--chunk",
        "10",
        "--pairing",
        "on",
    ];
    let t1 = stdout_text(&[&args_base[..], &["--threads", "1"]].concat());
    let t4 = stdout_text(&[&args_base[..], &["--threads", "4"]].concat());
    assert_eq!(games_line(&t1), games_line(&t4));
    assert_eq!(win_rate_line(&t1), win_rate_line(&t4));
    let v1 = t1
        .lines()
        .find(|l| l.starts_with("SPRT accept") || l.starts_with("SPRT inconclusive"));
    let v4 = t4
        .lines()
        .find(|l| l.starts_with("SPRT accept") || l.starts_with("SPRT inconclusive"));
    assert_eq!(v1, v4);
    assert!(v1.is_some(), "{t1}");
}

fn write_tiny_set_net(path: &std::path::Path) {
    use kestrel_engine::bot::encode::{
        layout_json_for, set_trunk_in_dim, LAYOUT_VERSION, SLOT_DENSE,
    };
    let e = 2usize;
    let u = 2usize;
    let l = 2usize;
    let h = 2usize;
    let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
    let z4 = vec![vec![0.0f32; e]; 4];
    let phi0 = vec![vec![0.0f32; e + SLOT_DENSE]; u];
    let phi1 = vec![vec![0.0f32; u]; u];
    let psi0 = vec![vec![0.0f32; 2 * u + e + 8]; l];
    let chi0 = vec![vec![0.0f32; e + 6]; h];
    let omega0 = vec![vec![0.0f32; e + 3]; h];
    let w1 = vec![vec![0.0f32; inn]; 2];
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(LAYOUT_VERSION),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": {
            "kind": "set",
            "emb": e,
            "hidden": [2],
            "set_unit": u,
            "set_loc": l,
            "set_hand": h
        },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "phi": [
                { "w": phi0, "b": [0.0, 0.0] },
                { "w": phi1, "b": [0.0, 0.0] },
            ],
            "psi": [{ "w": psi0, "b": [0.0, 0.0] }],
            "chi": [{ "w": chi0, "b": [0.0, 0.0] }],
            "omega": [{ "w": omega0, "b": [0.0, 0.0] }],
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    });
    std::fs::write(path, json.to_string()).unwrap();
}

fn write_tiny_set2_net(path: &std::path::Path) {
    use kestrel_engine::bot::encode::{
        layout_json_for, set_trunk_in_dim, LAYOUT_VERSION, SLOT_DENSE,
    };
    let e = 2usize;
    let u = 2usize;
    let l = 2usize;
    let h = 2usize;
    let p = 2usize;
    let inn = set_trunk_in_dim(e, l, h, LAYOUT_VERSION);
    let z4 = vec![vec![0.0f32; e]; 4];
    let phi0 = vec![vec![0.0f32; e + SLOT_DENSE]; u];
    let phi1 = vec![vec![0.0f32; u]; u];
    let psi0 = vec![vec![0.0f32; 4 * u + 2 * p + e + 8]; l];
    let rho0 = vec![vec![0.0f32; 2 * u]; p];
    let chi0 = vec![vec![0.0f32; e + 6]; h];
    let omega0 = vec![vec![0.0f32; e + 3]; h];
    let w1 = vec![vec![0.0f32; inn]; 2];
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(LAYOUT_VERSION),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": {
            "kind": "set2",
            "emb": e,
            "hidden": [2],
            "set_unit": u,
            "set_loc": l,
            "set_hand": h,
            "set_pair": p
        },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "phi": [
                { "w": phi0, "b": [0.0, 0.0] },
                { "w": phi1, "b": [0.0, 0.0] },
            ],
            "rho": [{ "w": rho0, "b": [0.0, 0.0] }],
            "psi": [{ "w": psi0, "b": [0.0, 0.0] }],
            "chi": [{ "w": chi0, "b": [0.0, 0.0] }],
            "omega": [{ "w": omega0, "b": [0.0, 0.0] }],
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    });
    std::fs::write(path, json.to_string()).unwrap();
}

fn write_tiny_net(path: &std::path::Path) {
    use kestrel_engine::bot::encode::{in_dim_for, layout_json_for, LAYOUT_VERSION};
    let e = 2usize;
    let inn = in_dim_for(e, LAYOUT_VERSION);
    let z4 = vec![vec![0.0f32; e]; 4];
    let w1 = vec![vec![0.0f32; inn]; 2];
    let json = serde_json::json!({
        "format_version": 1,
        "encoding": layout_json_for(LAYOUT_VERSION),
        "vocab": ["", "<unknown>", "<unrevealed>", "dummy"],
        "arch": { "emb": e, "hidden": [2] },
        "weights": {
            "emb_board": z4.clone(),
            "emb_loc": z4.clone(),
            "emb_hand": z4.clone(),
            "emb_deck": z4.clone(),
            "emb_own_gy": z4.clone(),
            "emb_opp_gy": z4.clone(),
            "emb_leg": z4,
            "layers": [
                { "w": w1, "b": [0.0, 0.0] },
                { "w": [[1.0, 0.0]], "b": [0.0] },
            ]
        },
        "meta": { "test": true }
    });
    std::fs::write(path, json.to_string()).unwrap();
}

fn parse_matchup_counts(text: &str) -> (u32, u32, u32, u32) {
    let line = games_line(text);
    let mut a = None;
    let mut b = None;
    let mut draws = None;
    let mut capped = None;
    let parts: Vec<&str> = line.split_whitespace().collect();
    for (i, p) in parts.iter().enumerate() {
        if *p == "A" {
            a = parts.get(i + 2).and_then(|s| s.parse().ok());
        }
        if *p == "B" {
            b = parts.get(i + 2).and_then(|s| s.parse().ok());
        }
        if *p == "draws" {
            draws = parts.get(i + 1).and_then(|s| s.parse().ok());
        }
        if *p == "capped" {
            capped = parts.get(i + 1).and_then(|s| s.parse().ok());
        }
    }
    (
        a.expect(line),
        b.expect(line),
        draws.expect(line),
        capped.expect(line),
    )
}

/// Ensemble of identical members vs the single net, same seeds, must match.
#[test]
fn matrix_net_plus_ensemble_matches_single_net() {
    let dir = std::env::temp_dir().join(format!("kestrel-matchup-ens-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let net = dir.join("tiny.json");
    write_tiny_net(&net);
    let net_s = net.to_str().unwrap();
    let single = format!("matrix-net:{net_s}@worlds=1,cands=2");
    let ens = format!("matrix-net:{net_s}+{net_s}@worlds=1,cands=2");
    let a_ens = stdout_text(&[
        "--a",
        &ens,
        "--b",
        &single,
        "--games",
        "20",
        "--seed",
        "7",
        "--threads",
        "1",
        "--pairing",
        "off",
    ]);
    let a_single = stdout_text(&[
        "--a",
        &single,
        "--b",
        &single,
        "--games",
        "20",
        "--seed",
        "7",
        "--threads",
        "1",
        "--pairing",
        "off",
    ]);
    let ens_c = parse_matchup_counts(&a_ens);
    let single_c = parse_matchup_counts(&a_single);
    assert_eq!(
        ens_c, single_c,
        "ensemble of identical members vs single must match single vs single\nens:\n{a_ens}\nsingle:\n{a_single}"
    );
}

/// Seeded matchup with a set fixture must complete (bit-identical to the
/// pre-set2 baseline when the fixture is the same zero net).
#[test]
fn seeded_matchup_set_fixture_completes() {
    let dir = std::env::temp_dir().join(format!("kestrel-matchup-set-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let net = dir.join("set.json");
    write_tiny_set_net(&net);
    let spec = format!("matrix-net:{}@worlds=1,cands=2", net.to_str().unwrap());
    let text = stdout_text(&[
        "--a",
        &spec,
        "--b",
        "greedy",
        "--games",
        "8",
        "--seed",
        "1",
        "--threads",
        "1",
        "--pairing",
        "off",
    ]);
    assert!(
        text.contains("8 games;"),
        "set fixture matchup should complete:\n{text}"
    );
}

#[test]
fn seeded_matchup_set2_fixture_completes() {
    let dir = std::env::temp_dir().join(format!("kestrel-matchup-set2-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let net = dir.join("set2.json");
    write_tiny_set2_net(&net);
    let spec = format!("matrix-net:{}@worlds=1,cands=2", net.to_str().unwrap());
    let text = stdout_text(&[
        "--a",
        &spec,
        "--b",
        "greedy",
        "--games",
        "8",
        "--seed",
        "1",
        "--threads",
        "1",
        "--pairing",
        "off",
    ]);
    assert!(
        text.contains("8 games;"),
        "set2 fixture matchup should complete:\n{text}"
    );
}

#[test]
fn prior_leave_out_rejects_open_deck_info() {
    let out = matchup()
        .args([
            "--a",
            "greedy",
            "--b",
            "random",
            "--games",
            "2",
            "--deck-info",
            "open",
            "--prior-leave-out",
            "on",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "open + leave-out must fail");
    let err = String::from_utf8_lossy(&out.stderr);
    let combined = format!("{}{}", String::from_utf8_lossy(&out.stdout), err);
    assert!(
        combined.contains("--prior-leave-out on requires --deck-info closed"),
        "{combined}"
    );
}
