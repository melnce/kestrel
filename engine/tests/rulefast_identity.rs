//! Bit-identity gate for rules + matrix search.
//!
//! Golden hashes regenerated after A76 weighted location draws (game data
//! 0.9.1). Every game remaps. Prior-rule identity seed lists (A74/A75) are
//! ignored.
//!
//! Uniform-draw proof (local `UNIFORM_LOCATION_DRAW = true`, not committed):
//! origin/main `GAMES_HASH=0x9335f92514dd5f7c` rounds=17427
//! `DECISIONS_HASH=0x79fcb5dabe62c131` does **not** reproduce. Uniform-on in
//! this code: `0xbd8043ae237594f9` / 17437 / `0x8a02392eda211978`. Mix uses
//! `random_legal_deck`, so Gargoyle / Phantom / Blue Knight / Forest appear.
//! 10 extra rounds = games lasting longer under items 1–3. New hashes are
//! items 1–3 plus A76, not a draw-function bug.
//! Method:
//!   cargo test --release -p kestrel-engine --test rulefast_identity -- --nocapture
//! On mismatch this test writes `tests/rulefast_identity.expected` with the
//! computed constants (same pattern as `statics_exactness`).
//!
//! Hashing is a length-prefixed FNV-1a over little-endian integers, not
//! `HashMap` iteration and not `usize`, so it is independent of hash-map order
//! and pointer width.
//!
//! Coverage: `cards/sets` (the committed card db the rest of the tests use)
//! and `decks/meta`. The identity mix does not load a value net, so net
//! arithmetic is not in this hash (out of scope; PR #93).

use kestrel_engine::bot::datagen::random_legal_deck;
use kestrel_engine::bot::decks::load_deck_pool;
use kestrel_engine::bot::{play_game, MatrixPolicy, Policy, PolicySpec, RandomPolicy};
use kestrel_engine::card::{Ability, Effect, Trigger};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::game::{self, Setup};
use kestrel_engine::plan::{Plan, Play, Target};
use kestrel_engine::rng::Rng;
use kestrel_engine::state::{HandCard, Phase, State, Unit};

/// FNV-1a of (a) post-round state + accepted counts + both plans, 2000 games.
/// Regenerated after batches A+B 0.9.1 card rules (LEGACY switch removed).
/// origin/main `0xedfea314141bb5f7` rounds=17499 `DECISIONS_HASH=0x08f91fb4ebd574d8`
/// with origin/main card JSON. Batch-A pin was `0xa978ffc8598a24c9` / 17385 /
/// `0xa4f3328e7f86353e`. LEGACY=true + 0.9.1 JSON (local, previous commit):
/// `0x0f32451e16ad0358` / 17499 / `0x22667d31006bff13`.
/// Method: `cargo test --release -p kestrel-engine --test rulefast_identity`.
const GAMES_HASH: u64 = 0x7318571fda83d32d;
/// Number of rounds mixed into `GAMES_HASH` (extra check).
const GAMES_ROUNDS: u64 = 17449;
/// FNV-1a of (b) plan + mix index/weight bits + value bits, 200 decisions.
const DECISIONS_HASH: u64 = 0xa516f7d03a107cf3;
const DECISIONS_N: usize = 200;

const N_GAMES: u64 = 2000;
const N_DECISIONS: usize = 200;
const META_GAMES: u64 = 1000;

fn fnv_new() -> u64 {
    0xcbf29ce484222325
}

fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn fnv_u8(h: &mut u64, x: u8) {
    fnv_bytes(h, &[x]);
}

fn fnv_u16(h: &mut u64, x: u16) {
    fnv_bytes(h, &x.to_le_bytes());
}

fn fnv_u32(h: &mut u64, x: u32) {
    fnv_bytes(h, &x.to_le_bytes());
}

fn fnv_u64(h: &mut u64, x: u64) {
    fnv_bytes(h, &x.to_le_bytes());
}

fn fnv_i32(h: &mut u64, x: i32) {
    fnv_bytes(h, &x.to_le_bytes());
}

fn fnv_usize_as_u64(h: &mut u64, x: usize) {
    fnv_u64(h, x as u64);
}

fn load_db() -> CardDb {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    CardDb::load_dir(&dir).expect("cards/sets")
}

fn hash_unit(h: &mut u64, u: &Unit) {
    fnv_u32(h, u.uid);
    fnv_u16(h, u.card);
    fnv_u8(h, u.owner);
    fnv_i32(h, u.power);
    fnv_i32(h, u.health);
    fnv_i32(h, u.damage);
    fnv_u8(h, u.traits.first_strike as u8);
    fnv_u8(h, u.traits.double_attack as u8);
    fnv_u8(h, u.traits.trample as u8);
    fnv_u8(h, u.traits.deathtouch as u8);
    fnv_u8(h, u.traits.defender as u8);
    fnv_u8(h, u.traits.shield as u8);
    fnv_u8(h, u.traits.rebirth as u8);
    fnv_u8(h, u.traits.movable as u8);
    fnv_u8(h, u.traits.stun as u8);
    match u.traits.snipe {
        Some(n) => {
            fnv_u8(h, 1);
            fnv_u32(h, n);
        }
        None => fnv_u8(h, 0),
    }
    fnv_u8(h, u.traits.temporary as u8);
    fnv_u8(h, u.moved_this_round as u8);
    fnv_u8(h, u.move_used as u8);
    fnv_u8(h, u.played_this_round as u8);
    fnv_u8(h, u.doomed as u8);
    fnv_u8(h, u.muted as u8);
    fnv_i32(h, u.eor_power);
    fnv_i32(h, u.eor_health);
    fnv_u8(h, u.eor_grant.first_strike as u8);
    fnv_u8(h, u.eor_grant.double_attack as u8);
    fnv_u8(h, u.eor_grant.trample as u8);
    fnv_u8(h, u.eor_grant.deathtouch as u8);
    fnv_u8(h, u.eor_grant.defender as u8);
    fnv_u8(h, u.eor_grant.shield as u8);
    fnv_u8(h, u.eor_grant.rebirth as u8);
    fnv_u8(h, u.eor_grant.movable as u8);
    fnv_u8(h, u.eor_grant.stun as u8);
    match u.eor_grant.snipe {
        Some(n) => {
            fnv_u8(h, 1);
            fnv_u32(h, n);
        }
        None => fnv_u8(h, 0),
    }
    fnv_u8(h, u.eor_grant.temporary as u8);
}

fn hash_hand(h: &mut u64, c: &HandCard) {
    fnv_u32(h, c.uid);
    fnv_u16(h, c.card);
    fnv_i32(h, c.cost_delta);
    fnv_u8(h, c.temporary as u8);
    match c.discard_before_combat {
        Some(n) => {
            fnv_u8(h, 1);
            fnv_u32(h, n);
        }
        None => fnv_u8(h, 0),
    }
    fnv_u8(h, c.muted as u8);
    // paid_cost is 0 at rest (prepaid only while set aside). Hashing it would
    // mix an extra zero into every hand and drift every identity game.
}

/// Canonical state hash: every rules-visible field plus `known_hand` /
/// `known_deck` (search-visible) and `rng`. Lengths are `u64`, never `usize`.
fn hash_state(h: &mut u64, st: &State) {
    fnv_u32(h, st.round);
    fnv_u8(h, st.priority);
    fnv_u8(
        h,
        match st.phase {
            Phase::Mulligan => 0,
            Phase::Plan => 1,
            Phase::Over => 2,
        },
    );
    for p in 0..2 {
        let pl = &st.players[p];
        fnv_usize_as_u64(h, pl.hand.len());
        for c in &pl.hand {
            hash_hand(h, c);
        }
        fnv_usize_as_u64(h, pl.deck.len());
        for &id in &pl.deck {
            fnv_u16(h, id);
        }
        fnv_usize_as_u64(h, pl.graveyard.len());
        for &id in &pl.graveyard {
            fnv_u16(h, id);
        }
        fnv_i32(h, pl.mana);
        fnv_i32(h, pl.max_mana);
        fnv_i32(h, pl.bonus_next_round);
        fnv_i32(h, pl.mana_perm);
        for b in &pl.barriers {
            fnv_i32(h, b.hp);
            fnv_i32(h, b.max);
            fnv_u8(h, b.respawned as u8);
            fnv_u8(h, b.shield as u8);
        }
        fnv_u8(h, pl.destroyed);
        fnv_i32(h, pl.fatigue);
        fnv_u16(h, pl.legendary);
        fnv_usize_as_u64(h, pl.emblems.len());
        for e in &pl.emblems {
            fnv_u16(h, e.card);
            fnv_u8(h, e.until_end_of_round as u8);
        }
        fnv_u8(h, pl.mulliganed as u8);
    }
    for p in 0..2 {
        for l in 0..3 {
            for s in 0..3 {
                match &st.board[p][l][s] {
                    Some(u) => {
                        fnv_u8(h, 1);
                        hash_unit(h, u);
                    }
                    None => fnv_u8(h, 0),
                }
            }
        }
    }
    for loc in &st.locations {
        fnv_u16(h, loc.id);
        fnv_u8(h, loc.revealed as u8);
        fnv_u8(h, loc.ruined as u8);
    }
    fnv_u64(h, st.rng.state());
    fnv_u32(h, st.next_uid);
    match st.outcome {
        None => fnv_u8(h, 0),
        Some(kestrel_engine::state::Outcome::Win(p)) => {
            fnv_u8(h, 1);
            fnv_u8(h, p);
        }
        Some(kestrel_engine::state::Outcome::Draw) => fnv_u8(h, 2),
    }
    fnv_u32(h, st.moves_this_game[0]);
    fnv_u32(h, st.moves_this_game[1]);
    for p in 0..2 {
        for l in 0..3 {
            fnv_u8(h, st.played_this_round[p][l] as u8);
        }
    }
    fnv_usize_as_u64(h, st.played_chars_this_round.len());
    for &(uid, owner, loc) in &st.played_chars_this_round {
        fnv_u32(h, uid);
        fnv_u8(h, owner);
        fnv_u8(h, loc);
    }
    fnv_u8(h, st.any_moved_this_round as u8);
    fnv_u32(h, st.returned_to_hand_this_game);
    fnv_u8(h, st.discarded_this_round);
    fnv_u32(h, st.times_discarded_this_game[0]);
    fnv_u32(h, st.times_discarded_this_game[1]);
    for x in st.loc_first_only {
        fnv_u8(h, x);
    }
    fnv_usize_as_u64(h, st.first_only_fired.len());
    for &(uid, i) in &st.first_only_fired {
        fnv_u32(h, uid);
        fnv_u16(h, i);
    }
    fnv_usize_as_u64(h, st.once_per_round.len());
    for &(uid, i) in &st.once_per_round {
        fnv_u32(h, uid);
        fnv_u16(h, i);
    }
    fnv_usize_as_u64(h, st.hand_deltas.len());
    for &(uid, a, b) in &st.hand_deltas {
        fnv_u32(h, uid);
        fnv_i32(h, a);
        fnv_i32(h, b);
    }
    for p in 0..2 {
        fnv_usize_as_u64(h, st.gy_delta[p].len());
        for &(a, b) in &st.gy_delta[p] {
            fnv_i32(h, a);
            fnv_i32(h, b);
        }
        fnv_usize_as_u64(h, st.gy_muted[p].len());
        for &m in &st.gy_muted[p] {
            fnv_u8(h, m as u8);
        }
        fnv_usize_as_u64(h, st.deck_delta[p].len());
        for &(a, b) in &st.deck_delta[p] {
            fnv_i32(h, a);
            fnv_i32(h, b);
        }
        fnv_usize_as_u64(h, st.deck_muted[p].len());
        for &m in &st.deck_muted[p] {
            fnv_u8(h, m as u8);
        }
        fnv_u8(h, st.known_first_char[p].is_some() as u8);
        if let Some(i) = st.known_first_char[p] {
            fnv_u16(h, i);
        }
        fnv_u8(h, st.repeat_next_spell[p]);
        fnv_u8(h, st.spells_this_round[p]);
        fnv_usize_as_u64(h, st.known_hand[p].len());
        for &(uid, card) in &st.known_hand[p] {
            fnv_u32(h, uid);
            fnv_u16(h, card);
        }
        fnv_usize_as_u64(h, st.known_deck[p].len());
        for &card in &st.known_deck[p] {
            fnv_u16(h, card);
        }
        fnv_usize_as_u64(h, st.planned_aside[p].len());
        for c in &st.planned_aside[p] {
            hash_hand(h, c);
        }
    }
    fnv_usize_as_u64(h, st.repeat_first_spell_used.len());
    for &uid in &st.repeat_first_spell_used {
        fnv_u32(h, uid);
    }
    for p in 0..2 {
        for l in 0..3 {
            for s in 0..3 {
                fnv_u8(h, st.face_down[p][l][s] as u8);
            }
        }
    }
}

fn hash_target(h: &mut u64, t: &Target) {
    match *t {
        Target::Char { p, l, s } => {
            fnv_u8(h, 0);
            fnv_u8(h, p);
            fnv_u8(h, l);
            fnv_u8(h, s);
        }
        Target::Barrier { p, l } => {
            fnv_u8(h, 1);
            fnv_u8(h, p);
            fnv_u8(h, l);
        }
        Target::Space { l, s } => {
            fnv_u8(h, 2);
            fnv_u8(h, l);
            fnv_u8(h, s);
        }
    }
}

fn hash_play(h: &mut u64, play: &Play) {
    match play {
        Play::Unit {
            hand,
            l,
            s,
            targets,
            choices,
        } => {
            fnv_u8(h, 0);
            fnv_u32(h, *hand);
            fnv_u8(h, *l);
            fnv_u8(h, *s);
            fnv_usize_as_u64(h, targets.len());
            for t in targets {
                hash_target(h, t);
            }
            fnv_usize_as_u64(h, choices.len());
            for &c in choices {
                fnv_u8(h, c);
            }
        }
        Play::Spell {
            hand,
            targets,
            choices,
        } => {
            fnv_u8(h, 1);
            fnv_u32(h, *hand);
            fnv_usize_as_u64(h, targets.len());
            for t in targets {
                hash_target(h, t);
            }
            fnv_usize_as_u64(h, choices.len());
            for &c in choices {
                fnv_u8(h, c);
            }
        }
        Play::Move { unit, l, s } => {
            fnv_u8(h, 2);
            fnv_u32(h, *unit);
            fnv_u8(h, *l);
            fnv_u8(h, *s);
        }
    }
}

fn hash_plan(h: &mut u64, plan: &Plan) {
    fnv_usize_as_u64(h, plan.len());
    for p in plan {
        hash_play(h, p);
    }
}

fn write_expected(games: u64, rounds: u64, decisions: u64, n: usize) {
    let body = format!(
        "const GAMES_HASH: u64 = 0x{games:016x};\n\
         const GAMES_ROUNDS: u64 = {rounds};\n\
         const DECISIONS_HASH: u64 = 0x{decisions:016x};\n\
         const DECISIONS_N: usize = {n};\n"
    );
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rulefast_identity.expected");
    std::fs::write(&path, &body).unwrap();
    eprintln!("wrote {}", path.display());
}

fn pair_decks(
    meta: &[kestrel_engine::bot::NamedDeck],
    db: &CardDb,
    rng: &mut Rng,
    game: u64,
) -> [Vec<CardId>; 2] {
    if game < META_GAMES {
        let n = meta.len();
        let a = &meta[(game as usize) % n];
        let b = &meta[(game as usize / n) % n];
        [a.cards.clone(), b.cards.clone()]
    } else {
        [random_legal_deck(db, rng), random_legal_deck(db, rng)]
    }
}

fn mix_game_round(h: &mut u64, st: &State, accepted: [usize; 2], a: &Plan, b: &Plan) {
    fnv_u32(h, st.round);
    fnv_u8(h, st.priority);
    fnv_usize_as_u64(h, accepted[0]);
    fnv_usize_as_u64(h, accepted[1]);
    hash_plan(h, a);
    hash_plan(h, b);
    hash_state(h, st);
}

fn games_hash(db: &CardDb, meta: &[kestrel_engine::bot::NamedDeck], pool: &[LocId]) -> (u64, u64) {
    let mut h = fnv_new();
    let mut rounds = 0u64;
    let mut rng = Rng::new(0xA70F_A57);
    let mut dump = std::env::var("KE_DUMP_GAME_HASHES")
        .ok()
        .map(|p| std::fs::File::create(&p).unwrap_or_else(|e| panic!("dump {p}: {e}")));
    for game in 0..N_GAMES {
        let decks = pair_decks(meta, db, &mut rng, game);
        let mut st = game::new_game(
            db,
            &Setup {
                decks,
                location_pool: pool.to_vec(),
                seed: 10_000 + game,
            },
        );
        let mut prng = Rng::new(0xC0FFEE ^ game.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for p in 0..2 {
            let mask = prng.below(16) as u8;
            game::mulligan(db, &mut st, p, mask);
        }
        let mut gh = fnv_new();
        while st.phase == Phase::Plan && st.round <= 40 {
            let a = kestrel_engine::sim::random_plan(&st, db, 0, &mut prng);
            let b = kestrel_engine::sim::random_plan(&st, db, 1, &mut prng);
            let accepted = game::resolve_round(db, &mut st, [&a, &b]);
            mix_game_round(&mut h, &st, accepted, &a, &b);
            mix_game_round(&mut gh, &st, accepted, &a, &b);
            rounds += 1;
        }
        if let Some(f) = dump.as_mut() {
            use std::io::Write;
            writeln!(f, "{game} {gh:016x}").expect("dump game hash");
        }
    }
    (h, rounds)
}

fn make_matrix(seed: u64, opts: &str) -> MatrixPolicy {
    let spec = PolicySpec::parse(&format!("matrix@{opts}")).expect("spec");
    let mut m = MatrixPolicy::new(seed);
    m.deterministic = true;
    m.deck_info = kestrel_engine::bot::DeckInfo::Closed;
    match spec {
        PolicySpec::Matrix(o) => m.apply_options(&o),
        _ => unreachable!(),
    }
    m
}

fn decisions_hash(
    db: &CardDb,
    meta: &[kestrel_engine::bot::NamedDeck],
    pool: &[LocId],
) -> (u64, usize) {
    let mut h = fnv_new();
    let mut n = 0usize;
    let mut rng = Rng::new(0xDEC1510);
    let mut game = 1u64;
    while n < N_DECISIONS {
        let mutate = if n < N_DECISIONS / 2 { 0 } else { 8 };
        let opts = format!("oracle=2,worlds=4,cands=16,anchors=8,mutate={mutate}");
        let decks = pair_decks(meta, db, &mut rng, game % N_GAMES);
        struct Rec<'a> {
            inner: &'a mut MatrixPolicy,
            h: &'a mut u64,
            n: &'a mut usize,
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
                if st.round >= 2 && *self.n < self.want {
                    let (mix, weights) = self.inner.last_mix().expect("mix");
                    let v = self.inner.last_value().expect("value");
                    fnv_u32(self.h, st.round);
                    fnv_u8(self.h, me as u8);
                    hash_plan(self.h, &p);
                    fnv_usize_as_u64(self.h, mix.len());
                    for pl in &mix {
                        hash_plan(self.h, pl);
                    }
                    fnv_usize_as_u64(self.h, weights.len());
                    for w in &weights {
                        fnv_u32(self.h, w.to_bits());
                    }
                    fnv_u32(self.h, v.to_bits());
                    fnv_u64(self.h, self.inner.rng_state());
                    *self.n += 1;
                }
                p
            }
        }
        let mut m = make_matrix(50_000 + game, &opts);
        let mut rec = Rec {
            inner: &mut m,
            h: &mut h,
            n: &mut n,
            want: N_DECISIONS,
        };
        let mut rand = RandomPolicy::new(70_000 + game);
        let _ = play_game(db, decks, pool, 400 + game, 12, [&mut rec, &mut rand]);
        game += 1;
        if game > 400 {
            break;
        }
    }
    (h, n)
}

#[test]
fn rulefast_identity_matches_origin_main() {
    let db = load_db();
    let meta_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../decks/meta");
    let meta = load_deck_pool(&db, &meta_dir).expect("decks/meta");
    assert!(
        meta.len() >= 20,
        "expected a real meta pool, got {}",
        meta.len()
    );
    let pool = db.supported_locations();
    assert!(pool.len() >= 20, "location pool {}", pool.len());

    let (games, rounds) = games_hash(&db, &meta, &pool);
    let (decisions, n) = decisions_hash(&db, &meta, &pool);

    let dump = GAMES_HASH == 0
        || games != GAMES_HASH
        || rounds != GAMES_ROUNDS
        || decisions != DECISIONS_HASH
        || n != DECISIONS_N;
    if dump {
        write_expected(games, rounds, decisions, n);
        if GAMES_HASH == 0 {
            panic!(
                "dumped hashes from this build (fill constants from tests/rulefast_identity.expected): \
                 games=0x{games:016x} rounds={rounds} decisions=0x{decisions:016x} n={n}"
            );
        }
        panic!(
            "identity drifted from previous main: \
             games got 0x{games:016x} want 0x{GAMES_HASH:016x}, \
             rounds got {rounds} want {GAMES_ROUNDS}, \
             decisions got 0x{decisions:016x} want 0x{DECISIONS_HASH:016x}, n {n} vs {DECISIONS_N}; \
             wrote tests/rulefast_identity.expected"
        );
    }
    assert!(n >= 200, "need ≥200 decisions, got {n}");
    assert!(rounds >= 2000, "need ≥2000 rounds mixed, got {rounds}");
}

const DESTROY_THEN_IDENTITY_DRIFT_GAMES: [u64; 360] = [
    2, 10, 31, 33, 60, 61, 88, 101, 105, 113, 125, 127, 161, 163, 191, 208, 218, 241, 244, 245,
    259, 271, 273, 283, 285, 293, 316, 317, 318, 319, 322, 323, 327, 330, 333, 337, 345, 349, 350,
    351, 352, 363, 365, 366, 368, 375, 377, 386, 391, 397, 404, 408, 411, 417, 420, 422, 426, 429,
    436, 439, 441, 442, 443, 444, 445, 452, 454, 455, 463, 464, 465, 466, 471, 476, 479, 489, 491,
    496, 499, 501, 505, 506, 511, 513, 516, 521, 523, 524, 526, 533, 534, 535, 536, 538, 539, 543,
    544, 545, 548, 552, 553, 557, 559, 561, 562, 565, 572, 573, 574, 580, 582, 583, 585, 590, 592,
    598, 601, 605, 609, 620, 625, 627, 634, 637, 665, 682, 684, 692, 693, 711, 720, 724, 733, 747,
    753, 757, 759, 761, 783, 792, 794, 795, 802, 803, 805, 806, 807, 808, 809, 810, 812, 813, 814,
    819, 821, 823, 829, 831, 832, 834, 835, 836, 838, 840, 842, 844, 849, 850, 851, 853, 856, 857,
    859, 860, 861, 862, 869, 873, 878, 879, 884, 885, 886, 888, 891, 892, 894, 897, 898, 899, 905,
    906, 908, 909, 915, 917, 919, 921, 932, 933, 934, 936, 937, 943, 948, 950, 952, 955, 956, 957,
    959, 960, 966, 968, 971, 972, 977, 978, 980, 981, 982, 983, 985, 988, 989, 992, 994, 995, 998,
    1000, 1001, 1006, 1015, 1025, 1029, 1036, 1042, 1045, 1051, 1071, 1078, 1090, 1091, 1098, 1099,
    1138, 1145, 1152, 1163, 1167, 1186, 1204, 1206, 1226, 1238, 1242, 1248, 1269, 1273, 1274, 1278,
    1282, 1286, 1295, 1312, 1313, 1317, 1352, 1353, 1357, 1359, 1360, 1376, 1384, 1386, 1387, 1391,
    1395, 1408, 1410, 1421, 1422, 1443, 1451, 1465, 1468, 1479, 1498, 1501, 1529, 1531, 1536, 1552,
    1556, 1557, 1564, 1567, 1569, 1570, 1574, 1586, 1590, 1591, 1595, 1597, 1598, 1619, 1621, 1630,
    1632, 1639, 1641, 1646, 1655, 1657, 1658, 1668, 1672, 1682, 1700, 1704, 1707, 1710, 1712, 1716,
    1724, 1728, 1733, 1734, 1751, 1752, 1755, 1764, 1770, 1772, 1786, 1787, 1791, 1798, 1805, 1831,
    1840, 1851, 1867, 1874, 1875, 1886, 1889, 1897, 1916, 1931, 1937, 1949, 1963, 1969, 1975, 1977,
    1990, 1991, 1997,
];

fn effects_destroy_then_more(db: &CardDb, effects: &[Effect]) -> bool {
    effects.iter().enumerate().any(|(i, e)| match e {
        Effect::Destroy { .. } => i + 1 < effects.len(),
        Effect::Choose { options } => options.iter().any(|o| effects_destroy_then_more(db, o)),
        Effect::If {
            then, otherwise, ..
        } => {
            effects_destroy_then_more(db, then)
                || otherwise
                    .as_ref()
                    .is_some_and(|o| effects_destroy_then_more(db, o))
        }
        Effect::Chance { effects, .. } | Effect::Delayed { effects, .. } => {
            effects_destroy_then_more(db, effects)
        }
        Effect::Cast { card } => db
            .id(card)
            .ok()
            .is_some_and(|cid| card_play_destroy_then_more(db, cid)),
        _ => false,
    })
}

fn card_play_destroy_then_more(db: &CardDb, cid: CardId) -> bool {
    let c = db.card(cid);
    if let Some(sp) = &c.spell {
        if effects_destroy_then_more(db, &sp.effects) {
            return true;
        }
    }
    for ab in &c.abilities {
        if let Ability::Triggered {
            on: Trigger::Reveal,
            effects,
            ..
        } = ab
        {
            if effects_destroy_then_more(db, effects) {
                return true;
            }
        }
    }
    false
}

fn plan_has_destroy_then_more(db: &CardDb, st: &State, p: usize, plan: &Plan) -> bool {
    for play in plan {
        let uid = match play {
            Play::Unit { hand, .. } | Play::Spell { hand, .. } => *hand,
            Play::Move { .. } => continue,
        };
        if let Some(h) = st.players[p].hand.iter().find(|h| h.uid == uid) {
            if card_play_destroy_then_more(db, h.card) {
                return true;
            }
        }
    }
    false
}

#[test]
#[ignore = "A76 remapped every identity game; this list documented A74 drift"]
fn destroy_then_identity_drift_games_have_post_destroy_effect() {
    let db = load_db();
    let meta_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../decks/meta");
    let meta = load_deck_pool(&db, &meta_dir).expect("decks/meta");
    let pool = db.supported_locations();
    let want: std::collections::HashSet<u64> =
        DESTROY_THEN_IDENTITY_DRIFT_GAMES.iter().copied().collect();
    let mut rng = Rng::new(0xA70F_A57);
    let mut empty = Vec::new();
    let mut sample = Vec::new();
    for game in 0..N_GAMES {
        let decks = pair_decks(&meta, &db, &mut rng, game);
        if !want.contains(&game) {
            continue;
        }
        let mut st = game::new_game(
            &db,
            &Setup {
                decks,
                location_pool: pool.to_vec(),
                seed: 10_000 + game,
            },
        );
        let mut prng = Rng::new(0xC0FFEE ^ game.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for p in 0..2 {
            let mask = prng.below(16) as u8;
            game::mulligan(&db, &mut st, p, mask);
        }
        let mut hits = Vec::new();
        while st.phase == Phase::Plan && st.round <= 40 {
            let a = kestrel_engine::sim::random_plan(&st, &db, 0, &mut prng);
            let b = kestrel_engine::sim::random_plan(&st, &db, 1, &mut prng);
            for (p, plan) in [(0, &a), (1, &b)] {
                if plan_has_destroy_then_more(&db, &st, p, plan) {
                    hits.push(format!("r{} p{p}", st.round));
                }
            }
            let _ = game::resolve_round(&db, &mut st, [&a, &b]);
        }
        if hits.is_empty() {
            empty.push(game);
        } else if sample.len() < 12 {
            sample.push(format!("game {game}: {}", hits.join(", ")));
        }
    }
    for line in &sample {
        eprintln!("{line}");
    }
    assert!(
        empty.is_empty(),
        "A74 identity games with no play whose list has an effect after destroy: {empty:?}"
    );
}

/// Games whose `GAMES_HASH` drifted vs previous main because Ahab discarded a token.
const AHAB_TOKEN_IDENTITY_DRIFT_GAMES: [u64; 2] = [1167, 1794];

fn token_names(db: &CardDb) -> Vec<String> {
    db.cards
        .iter()
        .filter(|c| c.token)
        .map(|c| c.name.clone())
        .collect()
}

fn ahab_token_discard_labels(db: &CardDb, steps: &[game::Step]) -> Vec<String> {
    let tokens = token_names(db);
    steps
        .iter()
        .filter(|s| s.label.contains("Captain Ahab") && s.label.contains("discarded"))
        .filter(|s| tokens.iter().any(|n| s.label.contains(n)))
        .map(|s| s.label.clone())
        .collect()
}

#[test]
#[ignore = "A76 remapped every identity game; this list documented A75 drift"]
fn ahab_token_identity_drift_games_discard_a_token() {
    let db = load_db();
    let meta_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../decks/meta");
    let meta = load_deck_pool(&db, &meta_dir).expect("decks/meta");
    let pool = db.supported_locations();
    let want: std::collections::HashSet<u64> =
        AHAB_TOKEN_IDENTITY_DRIFT_GAMES.iter().copied().collect();
    let mut rng = Rng::new(0xA70F_A57);
    let mut empty = Vec::new();
    for game in 0..N_GAMES {
        let decks = pair_decks(&meta, &db, &mut rng, game);
        if !want.contains(&game) {
            continue;
        }
        let mut st = game::new_game(
            &db,
            &Setup {
                decks,
                location_pool: pool.to_vec(),
                seed: 10_000 + game,
            },
        );
        let mut prng = Rng::new(0xC0FFEE ^ game.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for p in 0..2 {
            let mask = prng.below(16) as u8;
            game::mulligan(&db, &mut st, p, mask);
        }
        let mut hits = Vec::new();
        while st.phase == Phase::Plan && st.round <= 40 {
            let a = kestrel_engine::sim::random_plan(&st, &db, 0, &mut prng);
            let b = kestrel_engine::sim::random_plan(&st, &db, 1, &mut prng);
            let (_acc, steps) = game::resolve_round_steps(&db, &mut st, [&a, &b]);
            hits.extend(ahab_token_discard_labels(&db, &steps));
        }
        if hits.is_empty() {
            empty.push(game);
        } else {
            eprintln!("game {game}: {}", hits.join(" | "));
        }
    }
    assert!(
        empty.is_empty(),
        "A75 identity games with no Ahab token discard: {empty:?}"
    );
}
