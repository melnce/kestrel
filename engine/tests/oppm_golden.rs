//! Golden bits for opponent-view mix (`oppm`) vs the prototype commit
//! `a2ea5d51057fec4ea3f55eb61957095201bf29aa` (peek/handread off).
//!
//! Regenerated after bundling `sibD_dist` (`2ca5d7b`). Engine search options
//! unchanged; only the leaf net moved. Previous A76 pins (game data 0.9.1):
//! shorts `0xed18c70ff1263bec` / `0x5ebdc08bcf761961` / `0x47b770b6bd2f46f7` /
//! `0x5381ca5850ce9061`.
//!
//! Forty games, same seeds as `top2_golden`: game `g` in 1..=40, play seed
//! `400+g`, matrix seed `10_000+g`, random opponent `20_000+g`, 12 rounds.
//! Dump:
//!   cargo test --release -p kestrel-engine --test oppm_golden -- --nocapture dump_oppm_golden

use std::sync::Arc;

use kestrel_engine::bot::{
    play_game, DeckInfo, MatrixOptions, MatrixPolicy, Policy, RandomPolicy, ValueNet,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::State;

const BASE: &str = "oracle=1,worlds=4,cands=12,anchors=6,mutate=8";
const GAMES: u64 = 40;
/// First decisions hashed in CI (same collector as `top2_golden`).
const N: usize = 12;

/// FNV-1a of every matrix plan JSON + mix JSON + p bits + v bits + rng
/// across the 40 games. Frozen after bundling sibD_dist (`2ca5d7b`).
const FNV_OPPM_60: u64 = 0x613944f2ceb07ca1;
const FNV_OPPM_100: u64 = 0xc5cb6431f85c7fbc;
const FNV_TOP2_OPPM_60: u64 = 0x4f8b6b830a753aac;
const FNV_TOP2_OPPM_100: u64 = 0x9c898c052b41a288;
/// First 12 decisions (CI). Dump: `--nocapture oppm_golden_short`.
/// Regenerated after merging `origin/main` (`15c80c9`) onto 0.9.1 rules.
/// Proof (LEGACY=true + origin/main card JSON, not committed) reproduced
/// main's shorts `0x7cd4e9f892fef7b7` / `0xcf6d4947e7dd6380` /
/// `0x0b7458b8040e3c96` / `0x10b80298dc2962e1` and omown shorts
/// `0x72a67c6364273389` / `0xef29f9233622c037`. Non-omown shorts match the
/// pre-merge 0.9.1 pins (`omown=0` is bit-identical).
const FNV_SHORT_60: u64 = 0x5bb94d0156a6dfcb;
const FNV_SHORT_100: u64 = 0x06f794d321791d2c;
/// Item 2 (muted later keywords survive Move): `top2+oppm=60` short only.
const FNV_SHORT_TOP2_60: u64 = 0xf5971f0abe50bc9d;
const FNV_SHORT_TOP2_100: u64 = 0xf435187bbda1c0e1;
/// `omown=1` vs prototype `omfix=7` at `80c3b29` / `ca3f307` (same
/// `wasm/nets/strongest.json`). Shorts regenerated after 0.9.1 rules;
/// 40-game pins still origin/main until `dump_omown_golden`.
const FNV_TOP2_OPPM_60_OMOWN: u64 = 0x9af7c2ce8718fa54;
const FNV_TOP2_OPPM_100_OMOWN: u64 = 0x2b2a66e6feef6c92;
const FNV_SHORT_TOP2_60_OMOWN: u64 = 0x7cfc7ab5e868b51c;
const FNV_SHORT_TOP2_100_OMOWN: u64 = 0x9ace04daab3d95cf;
/// `lean=1` vs prototype `lean=7` at `a4797bb6` (same `wasm/nets/strongest.json`).
const FNV_SHORT_LEAN: u64 = 0xc9b7219b74ebf75f;
const FNV_SHORT_LEAN_W16: u64 = 0x116f228ccabd2b09;
const FNV_LEAN: u64 = 0xee3733f154f10d2a;
const FNV_LEAN_W16: u64 = 0x022e76cffb063718;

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

fn bundled_net(db: &CardDb) -> Arc<ValueNet> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json");
    Arc::new(ValueNet::load_with_db(&p, Some(db)).expect("bundled strongest.json"))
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
    plans: &'a mut Vec<Plan>,
    mixes: &'a mut Vec<(Vec<Plan>, Vec<f32>)>,
    v_bits: &'a mut Vec<u32>,
    rngs: &'a mut Vec<u64>,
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
        self.plans.push(p.clone());
        self.mixes.push((mix, weights));
        self.v_bits.push(v.to_bits());
        self.rngs.push(self.inner.rng_state());
        p
    }
}

fn collect(
    opts: &str,
    games: u64,
    want: usize,
) -> (Vec<Plan>, Vec<(Vec<Plan>, Vec<f32>)>, Vec<u32>, Vec<u64>) {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let parsed = MatrixOptions::parse(opts).unwrap();
    let mut plans = Vec::new();
    let mut mixes = Vec::new();
    let mut v_bits = Vec::new();
    let mut rngs = Vec::new();
    for game in 1u64..=games {
        if want > 0 && plans.len() >= want {
            break;
        }
        let mut m = MatrixPolicy::new(10_000 + game);
        m.deterministic = true;
        m.deck_info = DeckInfo::Closed;
        m.apply_options(&parsed);
        m.value = Some(net.clone());
        let mut rec = Rec {
            inner: &mut m,
            plans: &mut plans,
            mixes: &mut mixes,
            v_bits: &mut v_bits,
            rngs: &mut rngs,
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
    if want > 0 {
        plans.truncate(want);
        mixes.truncate(want);
        v_bits.truncate(want);
        rngs.truncate(want);
    }
    (plans, mixes, v_bits, rngs)
}

fn hash_all(plans: &[Plan], mixes: &[(Vec<Plan>, Vec<f32>)], v_bits: &[u32], rngs: &[u64]) -> u64 {
    let mut h = fnv_new();
    for i in 0..plans.len() {
        fnv_bytes(&mut h, &serde_json::to_vec(&plans[i]).unwrap());
        fnv_bytes(&mut h, &serde_json::to_vec(&mixes[i].0).unwrap());
        for p in &mixes[i].1 {
            fnv_bytes(&mut h, &p.to_bits().to_le_bytes());
        }
        fnv_bytes(&mut h, &v_bits[i].to_le_bytes());
        fnv_bytes(&mut h, &rngs[i].to_le_bytes());
    }
    h
}

fn check(label: &str, opts: &str, games: u64, want_n: usize, want: u64) {
    let (plans, mixes, v_bits, rngs) = collect(opts, games, want_n);
    let h = hash_all(&plans, &mixes, &v_bits, &rngs);
    eprintln!("{label} n={} FNV={h:#018x}", plans.len());
    assert_eq!(h, want, "{label} golden hash");
}

#[test]
fn oppm_golden_short() {
    check(
        "oppm=60 short",
        &format!("{BASE},oppm=60"),
        GAMES,
        N,
        FNV_SHORT_60,
    );
    check(
        "oppm=100 short",
        &format!("{BASE},oppm=100"),
        GAMES,
        N,
        FNV_SHORT_100,
    );
    check(
        "top2+oppm=60 short",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=60"),
        GAMES,
        N,
        FNV_SHORT_TOP2_60,
    );
    check(
        "top2+oppm=100 short",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100"),
        GAMES,
        N,
        FNV_SHORT_TOP2_100,
    );
}

#[test]
fn omown_golden_short() {
    check(
        "top2+oppm=60 omown short",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=60,omown=1"),
        GAMES,
        N,
        FNV_SHORT_TOP2_60_OMOWN,
    );
    check(
        "top2+oppm=100 omown short",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100,omown=1"),
        GAMES,
        N,
        FNV_SHORT_TOP2_100_OMOWN,
    );
}

/// Full 40-game hashes vs prototype `a2ea5d5`. Slow (~28 min); run with
/// `cargo test --release -p kestrel-engine --test oppm_golden -- --ignored --nocapture`.
#[test]
#[ignore]
fn dump_oppm_golden() {
    check("oppm=60", &format!("{BASE},oppm=60"), GAMES, 0, FNV_OPPM_60);
    check(
        "oppm=100",
        &format!("{BASE},oppm=100"),
        GAMES,
        0,
        FNV_OPPM_100,
    );
    check(
        "top2+oppm=60",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=60"),
        GAMES,
        0,
        FNV_TOP2_OPPM_60,
    );
    check(
        "top2+oppm=100",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100"),
        GAMES,
        0,
        FNV_TOP2_OPPM_100,
    );
}

#[test]
fn lean_golden_short() {
    check(
        "top2+oppm=100 omown lean short",
        &format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100,omown=1,lean=1"),
        GAMES,
        N,
        FNV_SHORT_LEAN,
    );
    check(
        "worlds=16 top2=6 lean short",
        "oracle=1,worlds=16,cands=12,anchors=6,mutate=8,top2=6,top2w=16,top2sw=1,oppm=100,omown=1,lean=1",
        GAMES,
        N,
        FNV_SHORT_LEAN_W16,
    );
}

/// Full 40-game `omown=1` hashes vs prototype `omfix=7`. Slow (~14 min);
/// `cargo test --release -p kestrel-engine --test oppm_golden -- --ignored --nocapture dump_omown_golden`.
#[test]
#[ignore]
fn dump_omown_golden() {
    let configs = [
        (
            "top2+oppm=60 omown",
            format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=60,omown=1"),
            FNV_TOP2_OPPM_60_OMOWN,
        ),
        (
            "top2+oppm=100 omown",
            format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100,omown=1"),
            FNV_TOP2_OPPM_100_OMOWN,
        ),
    ];
    let mut failed = false;
    for (label, opts, want) in configs {
        let (plans, mixes, v_bits, rngs) = collect(&opts, GAMES, 0);
        let h = hash_all(&plans, &mixes, &v_bits, &rngs);
        eprintln!("{label} n={} FNV={h:#018x}", plans.len());
        if h != want {
            eprintln!("{label} golden hash mismatch want={want:#018x}");
            failed = true;
        }
    }
    assert!(!failed, "omown 40-game golden hash");
}

/// Full 40-game `lean=1` hashes vs prototype `lean=7` at `a4797bb6`.
/// `cargo test --release -p kestrel-engine --test oppm_golden -- --ignored --nocapture dump_lean_golden`.
#[test]
#[ignore]
fn dump_lean_golden() {
    let configs = [
        (
            "top2+oppm=100 omown lean",
            format!("{BASE},top2=5,top2w=4,top2sw=1,oppm=100,omown=1,lean=1"),
            FNV_LEAN,
        ),
        (
            "worlds=16 top2=6 lean",
            "oracle=1,worlds=16,cands=12,anchors=6,mutate=8,top2=6,top2w=16,top2sw=1,oppm=100,omown=1,lean=1"
                .into(),
            FNV_LEAN_W16,
        ),
    ];
    let mut failed = false;
    for (label, opts, want) in configs {
        let (plans, mixes, v_bits, rngs) = collect(&opts, GAMES, 0);
        let h = hash_all(&plans, &mixes, &v_bits, &rngs);
        eprintln!("{label} n={} FNV={h:#018x}", plans.len());
        if h != want {
            eprintln!("{label} golden hash mismatch want={want:#018x}");
            failed = true;
        }
    }
    assert!(!failed, "lean 40-game golden hash");
}
