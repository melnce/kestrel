//! Meta pool legality, themed random decks, and mix parsing.

use std::collections::BTreeSet;
use std::path::PathBuf;

use kestrel_engine::bot::datagen::random_legal_deck;
use kestrel_engine::bot::decks::{
    card_roles, card_tags, is_payoff_event, load_deck_pool, matchup_pool_pair,
    playable_random_deck, themed_deck, Coverage, DeckMix, EVENT_ENABLERS,
};
use kestrel_engine::db::{CardDb, Deck};
use kestrel_engine::rng::Rng;

fn cards_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../cards/sets")
}

fn meta_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../decks/meta")
}

#[test]
fn meta_decks_load_and_are_legal() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let dir = meta_dir();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 158,
        "expected 158 meta decks, found {}",
        files.len()
    );
    for p in &files {
        let text = std::fs::read_to_string(p).unwrap();
        let d: Deck = serde_json::from_str(&text).unwrap_or_else(|e| {
            panic!("{}: parse {e}", p.display());
        });
        db.deck(&d).unwrap_or_else(|e| {
            panic!("{}: {}", p.display(), e);
        });
    }
    let pool = load_deck_pool(&db, &dir).unwrap();
    assert_eq!(pool.len(), files.len());
}

#[test]
fn themed_deck_is_always_legal() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    for seed in 0..80u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let pick = themed_deck(&db, &mut rng, None);
        assert_eq!(pick.deck.len(), 25, "seed {seed}");
        let leg = db.card(pick.deck[0]);
        assert!(leg.legendary, "seed {seed} first card not legendary");
        assert_eq!(leg.id, pick.legendary);
        let mut seen = BTreeSet::new();
        for &id in pick.deck.iter().skip(1) {
            let c = db.card(id);
            assert!(!c.legendary && !c.token, "seed {seed} {}", c.id);
            seen.insert(id);
        }
        assert_eq!(seen.len(), 12, "seed {seed} distinct cards");
        assert!(!pick.theme.is_empty(), "seed {seed} empty theme");
        let uniques: Vec<_> = pick
            .deck
            .iter()
            .skip(1)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let le2 = uniques.iter().filter(|&&id| db.card(id).cost <= 2).count();
        let ge7 = uniques.iter().filter(|&&id| db.card(id).cost >= 7).count();
        assert!(le2 >= 4, "seed {seed} curve ≤2 got {le2}");
        assert!(ge7 <= 3, "seed {seed} curve ≥7 got {ge7}");
        for (event, p) in &pick.payoff {
            let e = pick.enabler.get(event).copied().unwrap_or(0);
            let need = (*p).max(3);
            if e < need {
                assert_eq!(
                    *p, 1,
                    "seed {seed} event {event}: {e} enablers < max(3, {p}) and payoff is not legendary-only"
                );
            }
        }
    }
}

#[test]
fn playable_random_deck_meets_curve() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    for seed in 0..40u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let d = playable_random_deck(&db, &mut rng, None);
        assert_eq!(d.len(), 25, "seed {seed}");
        let uniques: Vec<_> = d
            .iter()
            .skip(1)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let le2 = uniques.iter().filter(|&&id| db.card(id).cost <= 2).count();
        let ge7 = uniques.iter().filter(|&&id| db.card(id).cost >= 7).count();
        assert!(le2 >= 4, "seed {seed} ≤2={le2}");
        assert!(ge7 <= 3, "seed {seed} ≥7={ge7}");
    }
}

#[test]
fn event_enablers_table_covers_discard_death_move() {
    let by: std::collections::BTreeMap<&str, &[&str]> = EVENT_ENABLERS.iter().copied().collect();
    assert_eq!(by["discard"], &["discard"][..]);
    assert!(by["death"].contains(&"destroy") && by["death"].contains(&"damage"));
    assert_eq!(by["moved"], &["move"][..]);
    assert!(is_payoff_event("discard") && is_payoff_event("death"));
    assert!(!is_payoff_event("good") && !is_payoff_event("trample"));
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let mut saw_pay = false;
    let mut saw_en = false;
    for i in 0..db.cards.len() as u16 {
        let r = card_roles(&db, i);
        if r.payoffs.contains("discard") {
            saw_pay = true;
        }
        if r.enablers.contains("discard") {
            saw_en = true;
        }
    }
    assert!(saw_pay && saw_en, "need discard payoff and enabler cards");
}

#[test]
fn coverage_weight_prefers_unseen() {
    let mut cov = Coverage::default();
    cov.seen.insert("seen-a-lot".into(), 99.0);
    assert!((cov.weight("never") - 1.0).abs() < 1e-6);
    assert!((cov.weight("seen-a-lot") - 0.1).abs() < 1e-5);
}

#[test]
fn same_category_pairs() {
    let mix = DeckMix::parse("meta=0.5,themed=0.33,random=0.17").unwrap();
    let mut rng = Rng::new(1);
    let mut same = 0u32;
    for _ in 0..200 {
        let (a, b) = mix.sample_pair(1.0, &mut rng);
        assert_eq!(a, b);
        same += 1;
    }
    assert_eq!(same, 200);
    let mut mixed = 0u32;
    let mut rng = Rng::new(2);
    for _ in 0..400 {
        let (a, b) = mix.sample_pair(0.0, &mut rng);
        if a != b {
            mixed += 1;
        }
    }
    assert!(
        mixed > 50,
        "independent draws should mix categories, got {mixed}"
    );
}

#[test]
fn random_legal_deck_unchanged_shape() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let mut rng = Rng::new(7);
    let d = random_legal_deck(&db, &mut rng);
    assert_eq!(d.len(), 25);
    assert!(db.card(d[0]).legendary);
}

#[test]
fn tags_cover_alignment_trigger_op_and_trait() {
    let db = CardDb::load_dir(&cards_dir()).unwrap();
    let mut saw_align = false;
    let mut saw_reveal = false;
    let mut saw_op = false;
    let mut saw_trait = false;
    for i in 0..db.cards.len() as u16 {
        let c = db.card(i);
        if c.token || c.unsupported().is_some() {
            continue;
        }
        let t = card_tags(&db, i);
        if t.alignment == "good" || t.alignment == "evil" || t.alignment == "neutral" {
            saw_align = true;
        }
        if t.mechanic.contains("reveal") {
            saw_reveal = true;
        }
        if t.mechanic.contains("discard")
            || t.mechanic.contains("summon")
            || t.mechanic.contains("draw")
        {
            saw_op = true;
        }
        if t.mechanic.contains("trample")
            || t.mechanic.contains("defender")
            || t.mechanic.contains("snipe")
        {
            saw_trait = true;
        }
    }
    assert!(saw_align, "no alignment tags");
    assert!(saw_reveal, "no reveal trigger tags");
    assert!(saw_op, "no op tags");
    assert!(saw_trait, "no trait tags");
}

#[test]
fn deck_mix_parses_and_normalises() {
    let m = DeckMix::parse("meta=0.5,themed=0.33,random=0.17").unwrap();
    let s = m.meta + m.themed + m.random + m.starter;
    assert!((s - 1.0).abs() < 1e-5, "{s}");
    assert!(m.starter.abs() < 1e-6);
    assert!(DeckMix::parse("meta=1,nope=1").is_err());
    assert!(DeckMix::parse("").is_err());
    let z = DeckMix::parse("meta=0,themed=0,random=0,starter=2").unwrap();
    assert!((z.starter - 1.0).abs() < 1e-5);
}

#[test]
fn matchup_pool_pair_is_seat_swapped_and_thread_free() {
    let a = matchup_pool_pair(1, 0, 158);
    let b = matchup_pool_pair(1, 1, 158);
    assert_eq!(a, b, "odd/even pair must share decks");
    let c = matchup_pool_pair(1, 2, 158);
    assert_ne!(a, c);
    assert_eq!(matchup_pool_pair(9, 10, 50), matchup_pool_pair(9, 11, 50));
}
