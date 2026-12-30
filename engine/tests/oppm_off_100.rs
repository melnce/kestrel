//! 100 games of today's-shaped options with `oppm` omitted. Compared against
//! `origin/main` (same collector copied onto that worktree).
//!
//! `cargo test --release -p kestrel-engine --test oppm_off_100 -- --nocapture`

use std::sync::Arc;

use kestrel_engine::bot::{
    play_game, DeckInfo, MatrixOptions, MatrixPolicy, Policy, RandomPolicy, ValueNet,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::State;

/// Live strongest without the `top2w=64` blow-up: same oracle/cands/mutate/mull
/// as `STRONGEST_OPTS`, `top2=5,top2w=3` as in `top2_golden`.
const OPTS: &str = "oracle=2,worlds=8,cands=32,anchors=16,mutate=8,mull=256,top2=5,top2w=3";
const GAMES: u64 = 100;
/// Matched `origin/main` at `6f65ca6` (same collector copied onto that worktree).
const FNV: u64 = 0x0d2c422f2a5a238e;

fn load() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    let db = CardDb::load_dir(&dir).unwrap();
    let load_deck = |db: &CardDb, f: &str| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    (db, [pigs, arthur], pool)
}

fn fnv_new() -> u64 {
    0xcbf29ce484222325
}

fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

struct Rec<'a> {
    inner: &'a mut MatrixPolicy,
    h: &'a mut u64,
    n: &'a mut u32,
}

impl Policy for Rec<'_> {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn mulligan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> u8 {
        self.inner.mulligan(st, db, me, loc_pool)
    }
    fn plan(&mut self, st: &State, db: &CardDb, me: usize, loc_pool: &[LocId]) -> Plan {
        let p = self.inner.plan(st, db, me, loc_pool);
        let (mix, weights) = self.inner.last_mix().expect("mix");
        let v = self.inner.last_value().expect("value");
        fnv_bytes(self.h, &serde_json::to_vec(&p).unwrap());
        fnv_bytes(self.h, &serde_json::to_vec(&mix).unwrap());
        for x in &weights {
            fnv_bytes(self.h, &x.to_bits().to_le_bytes());
        }
        fnv_bytes(self.h, &v.to_bits().to_le_bytes());
        fnv_bytes(self.h, &self.inner.rng_state().to_le_bytes());
        *self.n += 1;
        p
    }
}

#[test]
#[ignore]
fn off_100_games() {
    let (db, decks, pool) = load();
    let net = Arc::new(
        ValueNet::load_with_db(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json"),
            Some(&db),
        )
        .expect("net"),
    );
    let parsed = MatrixOptions::parse(OPTS).unwrap();
    let mut h = fnv_new();
    let mut n = 0u32;
    for game in 1u64..=GAMES {
        let mut m = MatrixPolicy::new(10_000 + game);
        m.deterministic = true;
        m.deck_info = DeckInfo::Closed;
        m.apply_options(&parsed);
        m.value = Some(net.clone());
        let mut rec = Rec {
            inner: &mut m,
            h: &mut h,
            n: &mut n,
        };
        let mut rand = RandomPolicy::new(20_000 + game);
        let _ = play_game(
            &db,
            decks.clone(),
            &pool,
            400 + game,
            12,
            [&mut rec, &mut rand],
        );
    }
    eprintln!("off-100 plans={n} FNV={h:#018x}");
    if FNV != 0 {
        assert_eq!(h, FNV, "off-100 golden vs main");
    }
}
