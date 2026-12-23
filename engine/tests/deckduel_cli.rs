//! CLI gates for deckduel: thread identity, resume after a torn line, bad line.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn deckduel() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_deckduel"));
    c.current_dir(repo_root());
    c
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "kestrel-deckduel-{}-{}-{name}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

const KA: &str = "king-arthur:bagheera,musketeer,roo,shahrazad,shield-maiden,dark-omen,cowardly-lion,ali-baba,spellbook,lancelot,fairy-godmother,boitata";
const PIGS: &str = "three-not-so-little-pigs:bagheera,rumple,axe-throw,mind-palace,piglet,big-bad-wolf,wicked-witch-of-the-west,en-passant,ali-baba,frog-prince,impundulu,ellen-trechend";

fn write_sched(path: &Path, n: usize) {
    let mut body = String::new();
    for i in 0..n {
        let seed = 1000 + i as u64;
        let (a, b) = if i % 2 == 0 { (KA, PIGS) } else { (PIGS, KA) };
        body.push_str(&format!("g{i} {seed} {a} {b}\n"));
    }
    fs::write(path, body).unwrap();
}

fn run_ok(args: &[&str]) -> String {
    let out = deckduel()
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawn deckduel: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "deckduel {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        args
    );
    stdout
}

fn sorted_lines(path: &Path) -> Vec<String> {
    let mut lines: Vec<String> = fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
        .collect();
    lines.sort();
    lines
}

#[test]
fn thread_count_identity() {
    let dir = tmp("threads");
    fs::create_dir_all(&dir).unwrap();
    let sched = dir.join("sched.txt");
    let out1 = dir.join("t1.txt");
    let out4 = dir.join("t4.txt");
    write_sched(&sched, 8);
    let sched_s = sched.to_str().unwrap();
    run_ok(&[
        "--spec",
        "greedy",
        "--threads",
        "1",
        "--in",
        sched_s,
        "--out",
        out1.to_str().unwrap(),
    ]);
    run_ok(&[
        "--spec",
        "greedy",
        "--threads",
        "4",
        "--in",
        sched_s,
        "--out",
        out4.to_str().unwrap(),
    ]);
    assert_eq!(sorted_lines(&out1), sorted_lines(&out4));
    assert_eq!(sorted_lines(&out1).len(), 8);
}

#[test]
fn resume_after_torn_line() {
    let dir = tmp("resume");
    fs::create_dir_all(&dir).unwrap();
    let sched = dir.join("sched.txt");
    let complete = dir.join("complete.txt");
    let out = dir.join("games.txt");
    write_sched(&sched, 4);
    let sched_s = sched.to_str().unwrap();
    run_ok(&[
        "--spec",
        "greedy",
        "--threads",
        "1",
        "--in",
        sched_s,
        "--out",
        complete.to_str().unwrap(),
    ]);
    fs::copy(&complete, &out).unwrap();
    let mut bytes = fs::read(&out).unwrap();
    assert!(
        bytes.ends_with(&[b'\n']),
        "complete out should end with newline"
    );
    // Tear the last line: drop the trailing newline and a few payload bytes.
    bytes.pop();
    let drop_n = 4.min(bytes.len());
    bytes.truncate(bytes.len() - drop_n);
    assert!(
        !bytes.ends_with(&[b'\n']),
        "torn file must not end with newline"
    );
    fs::write(&out, &bytes).unwrap();
    run_ok(&[
        "--spec",
        "greedy",
        "--threads",
        "2",
        "--in",
        sched_s,
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(sorted_lines(&out), sorted_lines(&complete));
}

#[test]
fn bad_line_errors_before_games() {
    let dir = tmp("badline");
    fs::create_dir_all(&dir).unwrap();
    let sched = dir.join("sched.txt");
    let out = dir.join("games.txt");
    let body = format!("g0 1 {KA} {PIGS}\nthis is not a valid line\ng2 3 {PIGS} {KA}\n");
    fs::write(&sched, body).unwrap();
    let result = deckduel()
        .args([
            "--spec",
            "greedy",
            "--threads",
            "1",
            "--in",
            sched.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!result.status.success(), "bad line must fail");
    let err = format!(
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        err.contains("line 2"),
        "error should name the line number:\n{err}"
    );
    assert!(
        !out.exists() || fs::read_to_string(&out).unwrap().trim().is_empty(),
        "no game should be written before the bad line is reported"
    );
}
