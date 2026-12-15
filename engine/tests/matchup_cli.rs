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

/// Golden from origin/main: `matchup --a greedy --b random --games 20 --seed 1 --threads 1`.
/// `--pairing off` must reproduce those counts (deal seed `seed + g`).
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
        text.contains("20 games; A (greedy) 18  B (random) 2  draws 0  capped 0"),
        "{text}"
    );
    assert!(
        text.contains("A win rate 0.9000  95% Wilson [0.6990, 0.9721]"),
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
