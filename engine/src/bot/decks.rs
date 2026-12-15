//! Deck loading, tag extraction, and themed random decks for self-play.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::card::{
    Ability, Alignment, Amount, Body, CardDef, Condition, Effect, Filter, HealAmount, Modifier,
    Selector, Traits, Trigger,
};
use crate::db::{CardDb, CardId, Deck};
use crate::rng::Rng;

/// One loaded decklist: filename (for `meta:<file>`), display name, engine ids.
#[derive(Clone, Debug)]
pub struct NamedDeck {
    pub file: String,
    pub name: String,
    pub cards: Vec<CardId>,
}

/// Normalised mix weights. Missing keys parse as 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeckMix {
    pub meta: f32,
    pub themed: f32,
    pub random: f32,
    pub starter: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixBucket {
    Meta,
    Themed,
    Random,
    Starter,
}

impl DeckMix {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut mix = Self {
            meta: 0.0,
            themed: 0.0,
            random: 0.0,
            starter: 0.0,
        };
        let t = s.trim();
        if t.is_empty() {
            return Err("--deck-mix: empty".into());
        }
        for part in t.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (k, v) = part.split_once('=').ok_or_else(|| {
                format!("--deck-mix {part}: want key=weight (meta|themed|random|starter)")
            })?;
            let w: f32 = v
                .trim()
                .parse()
                .map_err(|_| format!("--deck-mix {k}={v}: not a number"))?;
            if !w.is_finite() || w < 0.0 {
                return Err(format!("--deck-mix {k}: weight must be >= 0"));
            }
            match k.trim() {
                "meta" => mix.meta = w,
                "themed" => mix.themed = w,
                "random" => mix.random = w,
                "starter" => mix.starter = w,
                other => {
                    return Err(format!(
                        "--deck-mix unknown key {other} (want meta|themed|random|starter)"
                    ))
                }
            }
        }
        mix.normalize()?;
        Ok(mix)
    }

    fn normalize(&mut self) -> Result<(), String> {
        let t = self.meta + self.themed + self.random + self.starter;
        if t <= 0.0 {
            return Err("--deck-mix weights sum to 0".into());
        }
        self.meta /= t;
        self.themed /= t;
        self.random /= t;
        self.starter /= t;
        Ok(())
    }

    pub fn sample(self, rng: &mut Rng) -> MixBucket {
        let probs = [self.meta, self.themed, self.random, self.starter];
        match crate::bot::sample_discrete(rng, &probs) {
            0 => MixBucket::Meta,
            1 => MixBucket::Themed,
            2 => MixBucket::Random,
            _ => MixBucket::Starter,
        }
    }

    pub fn as_arg(self) -> String {
        format!(
            "meta={:.4},themed={:.4},random={:.4},starter={:.4}",
            self.meta, self.themed, self.random, self.starter
        )
    }
}

/// A themed random deck: legal 25-card list plus the theme used to pick it.
#[derive(Clone, Debug)]
pub struct ThemedPick {
    pub deck: Vec<CardId>,
    pub legendary: String,
    pub theme: Vec<String>,
}

pub fn decks_root() -> PathBuf {
    let candidates = [
        PathBuf::from("decks"),
        PathBuf::from("../decks"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../decks"),
    ];
    for p in candidates {
        if p.join("three-pigs.json").is_file() {
            return p;
        }
    }
    PathBuf::from("decks")
}

/// Resolve `--deck-pool DIR` against cwd and the repo `decks/` folder.
pub fn resolve_pool_dir(explicit: &Path) -> PathBuf {
    if explicit.is_dir() {
        return explicit.to_path_buf();
    }
    let root = decks_root();
    let under_root = if explicit == Path::new("decks/meta") {
        root.join("meta")
    } else {
        root.join(explicit)
    };
    if under_root.is_dir() {
        return under_root;
    }
    let parented = root.join(explicit.file_name().unwrap_or_default());
    if parented.is_dir() {
        return parented;
    }
    explicit.to_path_buf()
}

pub fn load_starter_decks(db: &CardDb) -> Result<Vec<NamedDeck>, Box<dyn std::error::Error>> {
    let root = decks_root();
    let files = ["three-pigs.json", "king-arthur.json"];
    let mut out = Vec::new();
    for f in files {
        out.push(load_named(db, &root.join(f), f)?);
    }
    Ok(out)
}

/// Every `*.json` in `dir`, sorted by filename (deterministic).
pub fn load_deck_pool(
    db: &CardDb,
    dir: &Path,
) -> Result<Vec<NamedDeck>, Box<dyn std::error::Error>> {
    if !dir.is_dir() {
        return Err(format!("deck pool {} is not a directory", dir.display()).into());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("deck pool {} has no .json files", dir.display()).into());
    }
    let mut out = Vec::new();
    for p in files {
        let file = p
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("{}: not utf-8", p.display()))?
            .to_string();
        out.push(load_named(db, &p, &file)?);
    }
    Ok(out)
}

fn load_named(
    db: &CardDb,
    path: &Path,
    file: &str,
) -> Result<NamedDeck, Box<dyn std::error::Error>> {
    let d: Deck = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let name = d.name.clone();
    Ok(NamedDeck {
        file: file.to_string(),
        name,
        cards: db.deck(&d)?,
    })
}

/// Supported Legendaries, in db order (same as `random_legal_deck`).
pub fn legendary_ids(db: &CardDb) -> Vec<CardId> {
    (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            c.legendary && c.unsupported().is_none()
        })
        .collect()
}

/// Supported non-Legendary, non-token cards, in db order.
pub fn deck_card_ids(db: &CardDb) -> Vec<CardId> {
    (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            !c.token && !c.legendary && c.unsupported().is_none()
        })
        .collect()
}

pub fn collectible_ids(db: &CardDb) -> Vec<CardId> {
    (0..db.cards.len() as CardId)
        .filter(|&id| {
            let c = db.card(id);
            !c.token && c.unsupported().is_none()
        })
        .collect()
}

/// Tags derived from card data: own alignment, trigger events, ops, keywords,
/// and alignments mentioned by selectors.
#[derive(Clone, Debug)]
pub struct CardTags {
    pub alignment: String,
    pub mechanic: BTreeSet<String>,
}

impl CardTags {
    pub fn all(&self) -> BTreeSet<String> {
        let mut s = self.mechanic.clone();
        s.insert(self.alignment.clone());
        s
    }
}

pub fn alignment_tag(a: Alignment) -> &'static str {
    match a {
        Alignment::Good => "good",
        Alignment::Evil => "evil",
        Alignment::Neutral => "neutral",
    }
}

pub fn card_tags(db: &CardDb, id: CardId) -> CardTags {
    let c = db.card(id);
    let alignment = alignment_tag(c.alignment).to_string();
    let mut mechanic = BTreeSet::new();
    walk_card(c, &mut mechanic);
    mechanic.remove(&alignment);
    CardTags {
        alignment,
        mechanic,
    }
}

fn walk_card(c: &CardDef, out: &mut BTreeSet<String>) {
    trait_tags(&c.traits, out);
    for ab in &c.abilities {
        walk_ability(ab, out);
    }
    for b in c.spell.iter().chain(c.game_start.iter()) {
        walk_body(b, out);
    }
}

fn walk_ability(ab: &Ability, out: &mut BTreeSet<String>) {
    match ab {
        Ability::Triggered { on, effects, .. } => {
            if let Some(t) = trigger_tag(on) {
                out.insert(t.into());
            }
            walk_trigger_filters(on, out);
            for e in effects {
                walk_effect(e, out);
            }
        }
        Ability::Static { modifier, .. } => walk_modifier(modifier, out),
    }
}

fn walk_body(b: &Body, out: &mut BTreeSet<String>) {
    for e in &b.effects {
        walk_effect(e, out);
    }
}

fn trigger_tag(t: &Trigger) -> Option<&'static str> {
    Some(match t {
        Trigger::Reveal => "reveal",
        Trigger::Death => "death",
        Trigger::Attack => "attack",
        Trigger::AfterCombat => "afterCombat",
        Trigger::RoundStart => "roundStart",
        Trigger::SurvivedDamage => "survivedDamage",
        Trigger::DamagesBarrier => "damagesBarrier",
        Trigger::EntersHand { .. } => "entersHand",
        Trigger::EntersPlay { .. } => "entersPlay",
        Trigger::Played { .. } => "played",
        Trigger::SpellPlayed { .. } => "spellPlayed",
        Trigger::Discard { .. } => "discard",
        Trigger::Discarded => "discarded",
        Trigger::FirstDiscardEachRound { .. } => "firstDiscardEachRound",
        Trigger::DeathOrDiscarded => "deathOrDiscarded",
        Trigger::Damaged => "damaged",
        Trigger::Healed { .. } => "healed",
        Trigger::Kill => "kill",
        Trigger::Moved => "moved",
        Trigger::BeforeCombat => "beforeCombat",
        Trigger::BarrierDamaged { .. } => "barrierDamaged",
        Trigger::AtRound { .. } => "atRound",
        Trigger::Filled { .. } => "filled",
        Trigger::EnterFromGraveyard => "enterFromGraveyard",
        Trigger::WouldBeDrawn => "wouldBeDrawn",
        Trigger::Unknown => return None,
    })
}

fn walk_trigger_filters(t: &Trigger, out: &mut BTreeSet<String>) {
    let filter = match t {
        Trigger::EntersPlay { filter, .. }
        | Trigger::Played { filter, .. }
        | Trigger::SpellPlayed { filter, .. }
        | Trigger::Discard { filter, .. }
        | Trigger::FirstDiscardEachRound { filter, .. }
        | Trigger::Healed { filter, .. }
        | Trigger::BarrierDamaged { filter, .. }
        | Trigger::Filled { filter, .. } => filter.as_ref(),
        _ => None,
    };
    if let Some(f) = filter {
        walk_filter(f, out);
    }
}

fn effect_op(e: &Effect) -> Option<&'static str> {
    Some(match e {
        Effect::Damage { .. } => "damage",
        Effect::Destroy { .. } => "destroy",
        Effect::Heal { .. } => "heal",
        Effect::Buff { .. } => "buff",
        Effect::Grant { .. } => "grant",
        Effect::Summon { .. } => "summon",
        Effect::AddToHand { .. } => "addToHand",
        Effect::Draw { .. } => "draw",
        Effect::Discard { .. } => "discard",
        Effect::Move { .. } => "move",
        Effect::ReturnToHand { .. } => "returnToHand",
        Effect::Mana { .. } => "mana",
        Effect::Transform { .. } => "transform",
        Effect::DestroyDeck { .. } => "destroyDeck",
        Effect::RuinLocation { .. } => "ruinLocation",
        Effect::RemoveAbilities { .. } => "removeAbilities",
        Effect::Repeat { .. } => "repeat",
        Effect::ShuffleIntoDeck { .. } => "shuffleIntoDeck",
        Effect::Cast { .. } => "cast",
        Effect::Choose { .. }
        | Effect::If { .. }
        | Effect::Delayed { .. }
        | Effect::Chance { .. }
        | Effect::Emblem { .. }
        | Effect::Unknown => return None,
    })
}

fn walk_effect(e: &Effect, out: &mut BTreeSet<String>) {
    if let Some(op) = effect_op(e) {
        out.insert(op.into());
    }
    match e {
        Effect::Damage {
            target,
            amount,
            source,
            ..
        } => {
            walk_selector(target, out);
            walk_amount(amount, out);
            if let Some(s) = source {
                walk_selector(s, out);
            }
        }
        Effect::Destroy { target, .. }
        | Effect::ReturnToHand { target }
        | Effect::RuinLocation { target }
        | Effect::RemoveAbilities { target } => walk_selector(target, out),
        Effect::Heal { target, amount } => {
            walk_selector(target, out);
            if let HealAmount::Amount(a) = amount {
                walk_amount(a, out);
            }
        }
        Effect::Buff {
            target,
            power_amount,
            health_amount,
            ..
        } => {
            walk_selector(target, out);
            if let Some(a) = power_amount {
                walk_amount(a, out);
            }
            if let Some(a) = health_amount {
                walk_amount(a, out);
            }
        }
        Effect::Grant { target, traits, .. } => {
            walk_selector(target, out);
            trait_tags(traits, out);
        }
        Effect::Summon {
            copy_of,
            from_graveyard,
            traits,
            ..
        } => {
            if let Some(s) = copy_of {
                walk_selector(s, out);
            }
            if let Some(s) = from_graveyard {
                walk_selector(s, out);
            }
            if let Some(t) = traits {
                trait_tags(t, out);
            }
        }
        Effect::AddToHand {
            random,
            from_graveyard,
            traits,
            ..
        } => {
            if let Some(f) = random {
                walk_filter(f, out);
            }
            if let Some(s) = from_graveyard {
                walk_selector(s, out);
            }
            if let Some(t) = traits {
                trait_tags(t, out);
            }
        }
        Effect::Draw { filter, .. } => {
            if let Some(f) = filter {
                walk_filter(f, out);
            }
        }
        Effect::Discard { target, .. } | Effect::Move { target, .. } => {
            walk_selector(target, out);
        }
        Effect::Choose { options } => {
            for branch in options {
                for e in branch {
                    walk_effect(e, out);
                }
            }
        }
        Effect::If {
            cond,
            then,
            otherwise,
        } => {
            walk_condition(cond, out);
            for e in then {
                walk_effect(e, out);
            }
            if let Some(el) = otherwise {
                for e in el {
                    walk_effect(e, out);
                }
            }
        }
        Effect::Delayed { effects, .. } | Effect::Chance { effects, .. } => {
            for e in effects {
                walk_effect(e, out);
            }
        }
        Effect::Emblem { ability, .. } => walk_ability(ability, out),
        Effect::Transform {
            target, copy_of, ..
        } => {
            walk_selector(target, out);
            if let Some(s) = copy_of {
                walk_selector(s, out);
            }
        }
        _ => {}
    }
}

fn walk_condition(c: &Condition, out: &mut BTreeSet<String>) {
    match c {
        Condition::Exists { what } => walk_selector(what, out),
        Condition::BoundMatches { filter, .. } => walk_filter(filter, out),
        _ => {}
    }
}

fn walk_modifier(m: &Modifier, out: &mut BTreeSet<String>) {
    match m {
        Modifier::Traits { target, traits } => {
            walk_selector(target, out);
            trait_tags(traits, out);
        }
        Modifier::Stats {
            target,
            power_amount,
            health_amount,
            ..
        } => {
            walk_selector(target, out);
            if let Some(a) = power_amount {
                walk_amount(a, out);
            }
            if let Some(a) = health_amount {
                walk_amount(a, out);
            }
        }
        Modifier::Cost { cards, .. } => {
            if let Some(f) = cards {
                walk_filter(f, out);
            }
        }
        Modifier::AcrossHasTraits { traits } => trait_tags(traits, out),
        _ => {}
    }
}

fn walk_selector(s: &Selector, out: &mut BTreeSet<String>) {
    if let Some(f) = &s.filter {
        walk_filter(f, out);
    }
}

fn walk_filter(f: &Filter, out: &mut BTreeSet<String>) {
    if let Some(a) = f.alignment {
        out.insert(alignment_tag(a).into());
    }
}

fn walk_amount(a: &Amount, out: &mut BTreeSet<String>) {
    match a {
        Amount::Stat { of, .. } => walk_selector(of, out),
        Amount::Count { count, .. } => walk_selector(count, out),
        _ => {}
    }
}

fn trait_tags(t: &Traits, out: &mut BTreeSet<String>) {
    if t.first_strike {
        out.insert("firstStrike".into());
    }
    if t.double_attack {
        out.insert("doubleAttack".into());
    }
    if t.trample {
        out.insert("trample".into());
    }
    if t.deathtouch {
        out.insert("deathtouch".into());
    }
    if t.defender {
        out.insert("defender".into());
    }
    if t.shield {
        out.insert("shield".into());
    }
    if t.rebirth {
        out.insert("rebirth".into());
    }
    if t.movable {
        out.insert("movable".into());
    }
    if t.stun {
        out.insert("stun".into());
    }
    if t.snipe.is_some() {
        out.insert("snipe".into());
    }
    if t.temporary {
        out.insert("temporary".into());
    }
}

/// tag → number of collectible cards that have it (own alignment or mechanic).
pub fn tag_card_counts(db: &CardDb) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for id in collectible_ids(db) {
        for t in card_tags(db, id).all() {
            *counts.entry(t).or_insert(0) += 1;
        }
    }
    counts
}

pub fn print_tag_table(db: &CardDb) {
    let counts = tag_card_counts(db);
    let mut rows: Vec<(String, usize)> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!("{:<28} {:>5}", "tag", "cards");
    for (tag, n) in rows {
        println!("{:<28} {:>5}", tag, n);
    }
}

fn mechanic_counts(db: &CardDb) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for id in deck_card_ids(db) {
        for t in card_tags(db, id).mechanic {
            *counts.entry(t).or_insert(0) += 1;
        }
    }
    counts
}

/// Random Legendary + 8 theme-weighted cards + 4 uniform fillers. Always legal.
pub fn themed_deck(db: &CardDb, rng: &mut Rng) -> ThemedPick {
    let legs = legendary_ids(db);
    let pool = deck_card_ids(db);
    let leg = legs[rng.below(legs.len())];
    let tags = card_tags(db, leg);
    let mut theme = tags.mechanic;
    if theme.is_empty() {
        let counts = mechanic_counts(db);
        let mut cands: Vec<String> = counts
            .iter()
            .filter(|(_, n)| **n >= 6)
            .map(|(t, _)| t.clone())
            .collect();
        if cands.is_empty() {
            cands = counts.into_keys().collect();
        }
        cands.sort();
        if !cands.is_empty() {
            theme.insert(cands[rng.below(cands.len())].clone());
        }
    }
    theme.insert(tags.alignment);
    let theme_vec: Vec<String> = theme.iter().cloned().collect();

    let mut weighted: Vec<(CardId, u32)> = Vec::new();
    let mut rest: Vec<CardId> = Vec::new();
    for &id in &pool {
        let n = card_tags(db, id).all().intersection(&theme).count();
        if n > 0 {
            weighted.push((id, 1 + n as u32));
        } else {
            rest.push(id);
        }
    }

    let mut picked: Vec<CardId> = Vec::with_capacity(12);
    for _ in 0..8 {
        if let Some(id) = take_weighted(&mut weighted, rng) {
            picked.push(id);
        } else {
            break;
        }
    }
    rest.extend(weighted.into_iter().map(|(id, _)| id));
    while picked.len() < 12 && !rest.is_empty() {
        let i = rng.below(rest.len());
        picked.push(rest.swap_remove(i));
    }

    let mut deck = vec![leg];
    for id in picked {
        deck.push(id);
        deck.push(id);
    }
    ThemedPick {
        deck,
        legendary: db.card(leg).id.clone(),
        theme: theme_vec,
    }
}

fn take_weighted(pool: &mut Vec<(CardId, u32)>, rng: &mut Rng) -> Option<CardId> {
    if pool.is_empty() {
        return None;
    }
    let total: u32 = pool.iter().map(|(_, w)| w).sum();
    if total == 0 {
        return Some(pool.swap_remove(rng.below(pool.len())).0);
    }
    let mut x = rng.below(total as usize) as u32;
    for i in 0..pool.len() {
        if x < pool[i].1 {
            return Some(pool.swap_remove(i).0);
        }
        x -= pool[i].1;
    }
    Some(pool.pop().unwrap().0)
}

/// Independent uniform indices into a pool, shared by seat-swapped game pair `g` / `g^1`.
pub fn matchup_pool_pair(seed: u64, g: u64, n: usize) -> (usize, usize) {
    let pair = g / 2;
    let mut rng = Rng::new(
        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
            .wrapping_add(pair.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    (rng.below(n), rng.below(n))
}
