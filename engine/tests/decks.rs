//! Meta pool legality, themed random decks, and mix parsing.

use std::collections::BTreeSet;
use std::path::PathBuf;

use kestrel_engine::bot::datagen::random_legal_deck;
use kestrel_engine::bot::decks::{
    card_tags, load_deck_pool, matchup_pool_pair, themed_deck, DeckMix,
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
        let pick = themed_deck(&db, &mut rng);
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
    }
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
