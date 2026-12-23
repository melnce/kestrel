//! Golden bits for `top2=5,top2w=3` on fixed decisions.
//!
//! Produced by running the same collector against prototype commit
//! `ac51937421c4ac4f560786619699431ce7154bb4` (`a12e988` is the prototype
//! patch) with:
//!   cargo test --release -p kestrel-engine --test top2_golden -- --nocapture dump_top2_golden
//! then freezing `FNV` / `DECISIONS`. Regenerating on this branch must match.

use std::sync::Arc;

use kestrel_engine::bot::{
    play_game, DeckInfo, MatrixOptions, MatrixPolicy, Policy, RandomPolicy, ValueNet,
};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::plan::Plan;
use kestrel_engine::state::State;

const OPTS: &str = "oracle=2,worlds=4,cands=16,anchors=8,mutate=8,top2=5,top2w=3";
const N: usize = 12;
/// FNV-1a of plan JSON + mix JSON + p bits + v bits + rng, little-endian.
/// Frozen from prototype `ac51937` (see module docs).
const FNV: u64 = 0x72505b569c3464c8;
const DECISIONS: [DecisionBits; N] = [
    DecisionBits {
        v_bits: 0x3f2fae02,
        rng: 0x71084c243bf7606c,
        p_len: 7,
    },
    DecisionBits {
        v_bits: 0x3f6ad8f5,
        rng: 0xaf3e5ae9563c6b00,
        p_len: 14,
    },
    DecisionBits {
        v_bits: 0x3f664539,
        rng: 0x4b91077e7e0339a2,
        p_len: 13,
    },
    DecisionBits {
        v_bits: 0x3f7469c0,
        rng: 0xc23c636c985a3770,
        p_len: 13,
    },
    DecisionBits {
        v_bits: 0x3f7d7247,
        rng: 0xc1056c1e6b1d2324,
        p_len: 13,
    },
    DecisionBits {
        v_bits: 0x3f800000,
        rng: 0xcc10280db034e5b4,
        p_len: 15,
    },
    DecisionBits {
        v_bits: 0x3f42ea24,
        rng: 0x31b8f7e33048dc98,
        p_len: 11,
    },
    DecisionBits {
        v_bits: 0x3f52fc97,
        rng: 0x5366a2403f35a87c,
        p_len: 17,
    },
    DecisionBits {
        v_bits: 0x3f59a511,
        rng: 0x709cdc7e74d48053,
        p_len: 16,
    },
    DecisionBits {
        v_bits: 0x3f757687,
        rng: 0x93461a8539572a71,
        p_len: 15,
    },
    DecisionBits {
        v_bits: 0x3f5e2648,
        rng: 0x2dd1abc8456de6a9,
        p_len: 16,
    },
    DecisionBits {
        v_bits: 0x3f7a1559,
        rng: 0x85444e8196cec424,
        p_len: 16,
    },
];

#[derive(Clone, Debug, PartialEq, Eq)]
struct DecisionBits {
    v_bits: u32,
    rng: u64,
    p_len: usize,
}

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
    want: usize,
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
        if self.plans.len() < self.want {
            let (mix, weights) = self.inner.last_mix().expect("mix");
            let v = self.inner.last_value().expect("value");
            self.plans.push(p.clone());
            self.mixes.push((mix, weights));
            self.v_bits.push(v.to_bits());
            self.rngs.push(self.inner.rng_state());
        }
        p
    }
}

fn collect(want: usize) -> (Vec<Plan>, Vec<(Vec<Plan>, Vec<f32>)>, Vec<u32>, Vec<u64>) {
    let (db, decks, pool) = load();
    let net = bundled_net(&db);
    let parsed = MatrixOptions::parse(OPTS).unwrap();
    let mut plans = Vec::new();
    let mut mixes = Vec::new();
    let mut v_bits = Vec::new();
    let mut rngs = Vec::new();
    let mut game = 1u64;
    while plans.len() < want {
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
            want,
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
        game += 1;
        if game > 40 {
            break;
        }
    }
    assert!(plans.len() >= want, "only {} / {want}", plans.len());
    plans.truncate(want);
    mixes.truncate(want);
    v_bits.truncate(want);
    rngs.truncate(want);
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

#[test]
fn dump_top2_golden() {
    let (plans, mixes, v_bits, rngs) = collect(N);
    let h = hash_all(&plans, &mixes, &v_bits, &rngs);
    eprintln!("FNV={h:#018x}");
    for i in 0..N {
        eprintln!(
            "d{i}: v_bits={:#010x} rng={:#018x} p_len={}",
            v_bits[i],
            rngs[i],
            mixes[i].1.len()
        );
    }
    assert_eq!(h, FNV, "top2 golden hash");
    assert_eq!(DECISIONS.len(), N);
    for i in 0..N {
        assert_eq!(v_bits[i], DECISIONS[i].v_bits, "decision {i} v_bits");
        assert_eq!(rngs[i], DECISIONS[i].rng, "decision {i} rng");
        assert_eq!(mixes[i].1.len(), DECISIONS[i].p_len, "decision {i} mix len");
    }
}
