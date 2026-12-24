//! The certain-win check finds known wins and never disturbs the search.

use std::path::Path;

use kestrel_engine::bot::surewin::{find, SureWinOptions};
use kestrel_engine::bot::{resample_chance, DeckInfo, MatrixPolicy, OppPrior, Policy, PolicySpec};
use kestrel_engine::db::CardDb;
use kestrel_engine::puzzle::PuzzleSet;
use kestrel_engine::rng::Rng;

fn load() -> (CardDb, PuzzleSet) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let db = CardDb::load_dir(&root.join("cards/sets")).expect("cards");
    let text = std::fs::read_to_string(root.join("puzzles/puzzles.json")).expect("puzzles");
    (db, PuzzleSet::parse(&text).expect("puzzle set"))
}

fn policy(opts: &str, seed: u64) -> MatrixPolicy {
    let PolicySpec::Matrix(o) = PolicySpec::parse(&format!("matrix@{opts}")).unwrap() else {
        panic!("not a matrix spec");
    };
    let mut p = MatrixPolicy::new(seed);
    p.apply_options(&o);
    p.deck_info = DeckInfo::Open;
    p
}

#[test]
fn finds_most_known_wins_within_its_budget() {
    let (db, set) = load();
    let pool = db.supported_locations();
    let prior = OppPrior::from_db(&db);
    let opts = SureWinOptions::default();
    let (mut solved, mut n) = (0, 0);
    for p in set.puzzles.iter().filter(|p| p.forced) {
        let st = resample_chance(&set.position(&db, p).unwrap(), &pool, &mut Rng::new(3));
        let mut rng = Rng::new(5);
        let (plan, stats) = find(
            &st,
            &db,
            p.seat as usize,
            &pool,
            &mut rng,
            DeckInfo::Open,
            Some(&prior),
            &opts,
        );
        assert!(
            stats.resolves <= opts.plans + opts.budget + opts.answer_hands * (opts.answers + 1)
        );
        n += 1;
        if plan.is_some_and(|plan| p.solved(&set.check(&db, p, &plan).unwrap())) {
            solved += 1;
        }
    }
    assert!(solved * 100 >= n * 90, "solved {solved} of {n}");
}

#[test]
fn search_is_unchanged_when_nothing_is_found() {
    let (db, set) = load();
    let pool = db.supported_locations();
    let mut quiet = 0;
    for p in &set.puzzles {
        // The other seat of a position seldom has a certain win.
        let me = 1 - p.seat as usize;
        let st = set.position(&db, p).unwrap();
        let run = |opts: &str| {
            let mut bot = policy(opts, 11);
            let plan = bot.plan(&st, &db, me, &pool);
            let (mix, weights) = bot.last_mix().unwrap();
            let bits: Vec<u32> = weights.iter().map(|w| w.to_bits()).collect();
            let value = bot.last_value().unwrap().to_bits();
            (plan, mix, bits, value, bot.rng_state())
        };
        let off = run("worlds=2,cands=6");
        let on = run("worlds=2,cands=6,surewin=1");
        if on.2.len() == 1 && on.3 == 1.0f32.to_bits() {
            continue; // it found something
        }
        quiet += 1;
        assert_eq!(off, on, "{}", p.id);
    }
    assert!(quiet > 50, "only {quiet} positions without a find");
}
