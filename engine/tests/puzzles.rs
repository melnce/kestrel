//! The bundled "win this round" puzzles still hold under the current rules.
//!
//! If a rule or card change breaks one here, the position is no longer a valid
//! puzzle: `cargo run --release --bin puzzles -- --prune on` removes it.

use std::path::Path;

use kestrel_engine::db::CardDb;
use kestrel_engine::plan;
use kestrel_engine::puzzle::PuzzleSet;

fn load() -> (CardDb, PuzzleSet) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let db = CardDb::load_dir(&root.join("cards/sets")).expect("cards");
    let text = std::fs::read_to_string(root.join("puzzles/puzzles.json")).expect("puzzles");
    (db, PuzzleSet::parse(&text).expect("puzzle set"))
}

#[test]
fn every_puzzle_holds() {
    let (db, set) = load();
    assert!(!set.puzzles.is_empty());
    for p in &set.puzzles {
        if let Err(e) = set.verify(&db, p) {
            panic!("{}: {e}", p.id);
        }
    }
}

#[test]
fn ids_are_unique_and_groups_known() {
    let (_, set) = load();
    let mut ids: Vec<&str> = set.puzzles.iter().map(|p| p.id.as_str()).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), n);
    for p in &set.puzzles {
        assert!(
            ["yours", "stream", "bots"].contains(&p.group.as_str()),
            "{}",
            p.id
        );
        assert!((1..=3).contains(&p.level), "{}", p.id);
    }
}

#[test]
fn passing_never_solves_a_puzzle() {
    let (db, set) = load();
    for p in &set.puzzles {
        let wins = set.check(&db, p, &Vec::new()).unwrap();
        assert!(!p.solved(&wins), "{}", p.id);
    }
}

#[test]
fn illegal_plans_are_rejected() {
    let (db, set) = load();
    let p = &set.puzzles[0];
    let twice: plan::Plan = [p.solutions[0].clone(), p.solutions[0].clone()].concat();
    assert!(set.check(&db, p, &twice).is_err());
    assert!(set.get("no-such-puzzle").is_err());
}
