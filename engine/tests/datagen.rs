//! Datagen thread-count determinism and npy identity.

use std::path::PathBuf;
use std::sync::Arc;

use kestrel_engine::bot::datagen::{self, DatagenConfig, DeckMode, GAME_BATCH, SHARD_ROWS};
use kestrel_engine::bot::{parallel_map, play_game, DeckInfo, PolicySpec, RandomPolicy};
use kestrel_engine::db::CardDb;
use kestrel_engine::state::Outcome;

fn cards_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../cards/sets")
}

#[test]
fn parallel_map_preserves_order_and_values() {
    let f = |i: usize| i * i + 3;
    let a = parallel_map(20, 1, f);
    let b = parallel_map(20, 3, f);
    let c = parallel_map(20, 7, f);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn random_games_identical_for_any_thread_count() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let load_deck = |db: &CardDb, f: &str| {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let d0 = Arc::new(load_deck(&db, "three-pigs.json"));
    let d1 = Arc::new(load_deck(&db, "king-arthur.json"));
    let db = Arc::new(db);
    let pool = Arc::new(db.supported_locations());
    let play = |threads: usize| {
        let db = db.clone();
        let d0 = d0.clone();
        let d1 = d1.clone();
        let pool = pool.clone();
        parallel_map(6, threads, move |g| {
            let g = g as u64;
            let mut a = RandomPolicy::new(11 ^ (g * 2));
            let mut b = RandomPolicy::new(17 ^ (g * 2 + 1));
            let (_, r) = play_game(
                &db,
                [(*d0).clone(), (*d1).clone()],
                &pool,
                100 + g,
                200,
                [&mut a, &mut b],
            );
            match r.outcome {
                Some(Outcome::Win(p)) => p as i32,
                Some(Outcome::Draw) => 2,
                None => 3,
            }
        })
    };
    assert_eq!(play(1), play(2));
    assert_eq!(play(1), play(4));
}

#[test]
fn datagen_npy_byte_identical_across_thread_counts() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-{}", std::process::id()));
    let d1 = tmp.join("t1");
    let d4 = tmp.join("t4");
    let _ = std::fs::remove_dir_all(&tmp);
    let mk = |out: PathBuf, threads: usize| DatagenConfig {
        games: 2,
        threads,
        seed: 1,
        out,
        a: PolicySpec::Random,
        b: PolicySpec::Random,
        worlds: 2,
        cands: 2,
        decks: DeckMode::Starter,
        deck_info: DeckInfo::Closed,
        max_rounds: 200,
        cards: cards_dir(),
        shard_rows: SHARD_ROWS,
        batch_games: GAME_BATCH,
        only_game: None,
    };
    datagen::run(&mk(d1.clone(), 1)).unwrap();
    datagen::run(&mk(d4.clone(), 2)).unwrap();
    for name in [
        "dense.npy",
        "ids.npy",
        "game_id.npy",
        "round.npy",
        "seat.npy",
        "label.npy",
        "hand_eval.npy",
        "truncated.npy",
    ] {
        let a = std::fs::read(d1.join("000000").join(name)).unwrap();
        let b = std::fs::read(d4.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs across thread counts");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn datagen_npy_byte_identical_across_batch_sizes() {
    let tmp = std::env::temp_dir().join(format!("kestrel-datagen-b-{}", std::process::id()));
    let d_big = tmp.join("b2000");
    let d_one = tmp.join("b1");
    let _ = std::fs::remove_dir_all(&tmp);
    let mk = |out: PathBuf, batch_games: usize| DatagenConfig {
        games: 3,
        threads: 2,
        seed: 1,
        out,
        a: PolicySpec::Random,
        b: PolicySpec::Random,
        worlds: 2,
        cands: 2,
        decks: DeckMode::Starter,
        deck_info: DeckInfo::Closed,
        max_rounds: 200,
        cards: cards_dir(),
        shard_rows: SHARD_ROWS,
        batch_games,
        only_game: None,
    };
    datagen::run(&mk(d_big.clone(), GAME_BATCH)).unwrap();
    datagen::run(&mk(d_one.clone(), 1)).unwrap();
    for name in [
        "dense.npy",
        "ids.npy",
        "game_id.npy",
        "round.npy",
        "seat.npy",
        "label.npy",
        "hand_eval.npy",
        "truncated.npy",
    ] {
        let a = std::fs::read(d_big.join("000000").join(name)).unwrap();
        let b = std::fs::read(d_one.join("000000").join(name)).unwrap();
        assert_eq!(a, b, "{name} differs across batch sizes");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
