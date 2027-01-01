//! Deck loading, tag extraction, and themed random decks for self-play.

use std::collections::{BTreeMap, BTreeSet, HashSet};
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

impl MixBucket {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Meta => "meta",
            Self::Themed => "themed",
            Self::Random => "random",
            Self::Starter => "starter",
        }
    }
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

    /// First seat from the mix; second seat matches with probability `same_category`.
    pub fn sample_pair(self, same_category: f32, rng: &mut Rng) -> (MixBucket, MixBucket) {
        let c0 = self.sample(rng);
        let p = same_category.clamp(0.0, 1.0);
        let c1 = if super::unit_f32(rng) < p {
            c0
        } else {
            self.sample(rng)
        };
        (c0, c1)
    }
}

/// A themed random deck: legal 25-card list plus the theme used to pick it.
#[derive(Clone, Debug)]
pub struct ThemedPick {
    pub deck: Vec<CardId>,
    pub legendary: String,
    pub theme: Vec<String>,
    /// Payoff-event → copies in the 25-card list (legendary 1, others 2).
    pub payoff: BTreeMap<String, u32>,
    /// Same events → enabler copies.
    pub enabler: BTreeMap<String, u32>,
    /// Of the 12 non-Legendary cards, how many cost ≤ 2 / ≥ 7.
    pub curve_le2: usize,
    pub curve_ge7: usize,
}

/// Per-card "seen" counts from a previous `report.json`, used to up-weight
/// least-seen cards when sampling random/themed lists.
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    pub seen: BTreeMap<String, f64>,
}

impl Coverage {
    pub fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut seen = BTreeMap::new();
        if let Some(cards) = v.get("cards").and_then(|c| c.as_array()) {
            for c in cards {
                let Some(id) = c.get("id").and_then(|x| x.as_str()) else {
                    continue;
                };
                let n = c
                    .get("positions_in_hand_or_board")
                    .and_then(|x| x.as_f64())
                    .or_else(|| c.get("games_in_deck").and_then(|x| x.as_f64()))
                    .unwrap_or(0.0);
                seen.insert(id.to_string(), n.max(0.0));
            }
        }
        Ok(Self { seen })
    }

    pub fn weight(&self, card_id: &str) -> f32 {
        let n = self.seen.get(card_id).copied().unwrap_or(0.0);
        (1.0 / (1.0 + n).sqrt()) as f32
    }
}

/// Payoff trigger event → ops that cause it. Derived from the engine's
/// trigger/effect vocabulary (what an op actually does in play).
///
/// `damage` counts as a death enabler: lethal damage is how most units die.
pub const EVENT_ENABLERS: &[(&str, &[&str])] = &[
    ("discard", &["discard"]),
    ("discarded", &["discard"]),
    ("firstDiscardEachRound", &["discard"]),
    ("death", &["destroy", "damage"]),
    ("deathOrDiscarded", &["destroy", "damage", "discard"]),
    ("moved", &["move"]),
    ("damaged", &["damage"]),
    ("survivedDamage", &["damage"]),
    ("healed", &["heal"]),
    ("kill", &["destroy", "damage"]),
    ("barrierDamaged", &["damage"]),
    ("damagesBarrier", &["damage"]),
    ("entersHand", &["addToHand", "draw", "returnToHand"]),
    ("entersPlay", &["summon"]),
    ("enterFromGraveyard", &["summon"]),
    ("wouldBeDrawn", &["draw"]),
    ("filled", &["summon"]),
    ("returnedToHand", &["returnToHand"]),
];

pub fn is_payoff_event(tag: &str) -> bool {
    EVENT_ENABLERS.iter().any(|(e, _)| *e == tag)
}

pub fn enabler_ops(event: &str) -> &'static [&'static str] {
    EVENT_ENABLERS
        .iter()
        .find(|(e, _)| *e == event)
        .map(|(_, ops)| *ops)
        .unwrap_or(&[])
}

/// Payoff events a card triggers on, and events its ops enable.
#[derive(Clone, Debug, Default)]
pub struct CardRoles {
    pub payoffs: BTreeSet<String>,
    pub enablers: BTreeSet<String>,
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
        Trigger::SurvivedDamage { .. } => "survivedDamage",
        Trigger::DamagesBarrier => "damagesBarrier",
        Trigger::EntersHand { .. } => "entersHand",
        Trigger::EntersPlay { .. } | Trigger::Summoned { .. } => "entersPlay",
        Trigger::Played { .. } => "played",
        Trigger::SpellPlayed { .. } => "spellPlayed",
        Trigger::Discard { .. } => "discard",
        Trigger::Discarded => "discarded",
        Trigger::FirstDiscardEachRound { .. } => "firstDiscardEachRound",
        Trigger::DeathOrDiscarded => "deathOrDiscarded",
        Trigger::Damaged => "damaged",
        Trigger::Healed { .. } => "healed",
        Trigger::Kill => "kill",
        Trigger::Moved { .. } => "moved",
        Trigger::ReturnedToHand { .. } => "returnedToHand",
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
        | Trigger::Summoned { filter, .. }
        | Trigger::Played { filter, .. }
        | Trigger::SpellPlayed { filter, .. }
        | Trigger::Discard { filter, .. }
        | Trigger::FirstDiscardEachRound { filter, .. }
        | Trigger::Healed { filter, .. }
        | Trigger::BarrierDamaged { filter, .. }
        | Trigger::Filled { filter, .. }
        | Trigger::SurvivedDamage { filter, .. }
        | Trigger::Moved { filter, .. }
        | Trigger::ReturnedToHand { filter, .. } => filter.as_ref(),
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
        Effect::Destroy { target, then, .. } => {
            walk_selector(target, out);
            if let Some(t) = then {
                for x in t {
                    walk_effect(x, out);
                }
            }
        }
        Effect::ReturnToHand { target, .. }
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
    println!();
    println!("payoff event                 enabler ops");
    for (event, ops) in EVENT_ENABLERS {
        println!("{:<28} {}", event, ops.join(", "));
    }
}

/// Walk a card's triggered abilities (payoffs) and ops (enablers).
pub fn card_roles(db: &CardDb, id: CardId) -> CardRoles {
    let c = db.card(id);
    let mut payoffs = BTreeSet::new();
    let mut ops = BTreeSet::new();
    collect_roles(c, &mut payoffs, &mut ops);
    let mut enablers = BTreeSet::new();
    for (event, cause) in EVENT_ENABLERS {
        if cause.iter().any(|op| ops.contains(*op)) {
            enablers.insert((*event).to_string());
        }
    }
    CardRoles { payoffs, enablers }
}

fn collect_roles(c: &CardDef, payoffs: &mut BTreeSet<String>, ops: &mut BTreeSet<String>) {
    for ab in &c.abilities {
        match ab {
            Ability::Triggered { on, effects, .. } => {
                if let Some(t) = trigger_tag(on) {
                    if is_payoff_event(t) {
                        payoffs.insert(t.into());
                    }
                }
                for e in effects {
                    collect_ops(e, ops);
                }
            }
            Ability::Static { modifier, .. } => {
                // Statics do not fire on an event; skip as payoffs. Nested
                // effects are not present on statics.
                let _ = modifier;
            }
        }
    }
    for b in c.spell.iter().chain(c.game_start.iter()) {
        for e in &b.effects {
            collect_ops(e, ops);
        }
    }
}

fn collect_ops(e: &Effect, ops: &mut BTreeSet<String>) {
    if let Some(op) = effect_op(e) {
        ops.insert(op.into());
    }
    match e {
        Effect::Choose { options } => {
            for branch in options {
                for e in branch {
                    collect_ops(e, ops);
                }
            }
        }
        Effect::If {
            then, otherwise, ..
        } => {
            for e in then {
                collect_ops(e, ops);
            }
            if let Some(el) = otherwise {
                for e in el {
                    collect_ops(e, ops);
                }
            }
        }
        Effect::Delayed { effects, .. } | Effect::Chance { effects, .. } => {
            for e in effects {
                collect_ops(e, ops);
            }
        }
        Effect::Emblem { ability, .. } => match &**ability {
            Ability::Triggered { effects, on, .. } => {
                if let Some(t) = trigger_tag(on) {
                    // emblem payoffs live on the emblem, not this card
                    let _ = t;
                }
                for e in effects {
                    collect_ops(e, ops);
                }
            }
            Ability::Static { .. } => {}
        },
        _ => {}
    }
}

fn cov_weight(cov: Option<&Coverage>, db: &CardDb, id: CardId) -> f32 {
    match cov {
        Some(c) => c.weight(&db.card(id).id),
        None => 1.0,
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

const THEME_CORE: usize = 8;
const THEME_FILL: usize = 4;
const DECK_UNIQUES: usize = 12;
const CURVE_LE2: usize = 4;
const CURVE_GE7: usize = 3;

/// Random Legendary + 8 theme-weighted cards + 4 fillers, then enabler and
/// mana-curve repair. Always a legal 1+12 list.
pub fn themed_deck(db: &CardDb, rng: &mut Rng, cov: Option<&Coverage>) -> ThemedPick {
    let legs = legendary_ids(db);
    let pool = deck_card_ids(db);
    let roles: Vec<CardRoles> = (0..db.cards.len() as CardId)
        .map(|id| card_roles(db, id))
        .collect();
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

    let mut weighted: Vec<(CardId, f32)> = Vec::new();
    let mut rest: Vec<CardId> = Vec::new();
    for &id in &pool {
        let n = card_tags(db, id).all().intersection(&theme).count();
        let w = cov_weight(cov, db, id);
        if n > 0 {
            weighted.push((id, (1 + n as u32) as f32 * w));
        } else {
            rest.push(id);
        }
    }

    let mut picked: Vec<CardId> = Vec::with_capacity(DECK_UNIQUES);
    for _ in 0..THEME_CORE {
        if let Some(id) = take_weighted_f32(&mut weighted, rng) {
            picked.push(id);
        } else {
            break;
        }
    }
    let mut fill_pool: Vec<(CardId, f32)> = weighted
        .into_iter()
        .chain(rest.into_iter().map(|id| (id, cov_weight(cov, db, id))))
        .collect();
    while picked.len() < DECK_UNIQUES && !fill_pool.is_empty() {
        if let Some(id) = take_weighted_f32(&mut fill_pool, rng) {
            picked.push(id);
        } else {
            break;
        }
    }
    let mut rest: Vec<CardId> = fill_pool.into_iter().map(|(id, _)| id).collect();
    for _ in 0..12 {
        let keep = protected_ids(leg, &picked, &roles);
        force_curve(db, &mut picked, &mut rest, rng, &keep);
        enforce_enablers(db, leg, &mut picked, &mut rest, rng, &roles);
        if curve_ok(db, &picked) && enablers_ok(leg, &picked, &roles) {
            break;
        }
    }
    hard_drop_unsatisfied(leg, &mut picked, &mut rest, &roles);
    let keep = protected_ids(leg, &picked, &roles);
    force_curve(db, &mut picked, &mut rest, rng, &keep);
    hard_drop_unsatisfied(leg, &mut picked, &mut rest, &roles);

    let (payoff, enabler) = event_copy_counts(leg, &picked, &roles);
    let curve_le2 = picked.iter().filter(|&&id| db.card(id).cost <= 2).count();
    let curve_ge7 = picked.iter().filter(|&&id| db.card(id).cost >= 7).count();
    ThemedPick {
        deck: assemble_deck(leg, &picked),
        legendary: db.card(leg).id.clone(),
        theme: theme_vec,
        payoff,
        enabler,
        curve_le2,
        curve_ge7,
    }
}

/// Coverage-weighted 12-card random list with the same mana curve as themed.
/// Legacy `--decks mix` still uses [`crate::bot::datagen::random_legal_deck`].
pub fn playable_random_deck(db: &CardDb, rng: &mut Rng, cov: Option<&Coverage>) -> Vec<CardId> {
    let legs = legendary_ids(db);
    let mut pool: Vec<(CardId, f32)> = deck_card_ids(db)
        .into_iter()
        .map(|id| (id, cov_weight(cov, db, id)))
        .collect();
    let leg = legs[rng.below(legs.len())];
    let mut picked = Vec::with_capacity(DECK_UNIQUES);
    while picked.len() < DECK_UNIQUES && !pool.is_empty() {
        if let Some(id) = take_weighted_f32(&mut pool, rng) {
            picked.push(id);
        } else {
            break;
        }
    }
    let mut rest: Vec<CardId> = pool.into_iter().map(|(id, _)| id).collect();
    force_curve(db, &mut picked, &mut rest, rng, &HashSet::new());
    assemble_deck(leg, &picked)
}

fn assemble_deck(leg: CardId, picked: &[CardId]) -> Vec<CardId> {
    let mut deck = vec![leg];
    for &id in picked {
        deck.push(id);
        deck.push(id);
    }
    deck
}

fn curve_ok(db: &CardDb, picks: &[CardId]) -> bool {
    let le2 = picks.iter().filter(|&&id| db.card(id).cost <= 2).count();
    let ge7 = picks.iter().filter(|&&id| db.card(id).cost >= 7).count();
    le2 >= CURVE_LE2 && ge7 <= CURVE_GE7
}

fn force_curve(
    db: &CardDb,
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    rng: &mut Rng,
    protect: &HashSet<CardId>,
) {
    for _ in 0..80 {
        if curve_ok(db, picks) {
            return;
        }
        let le2 = picks.iter().filter(|&&id| db.card(id).cost <= 2).count();
        let ge7 = picks.iter().filter(|&&id| db.card(id).cost >= 7).count();
        let swapped = if le2 < CURVE_LE2 {
            swap_for_pred(
                picks,
                rest,
                rng,
                protect,
                |id| db.card(id).cost > 2,
                |id| db.card(id).cost <= 2,
            )
        } else if ge7 > CURVE_GE7 {
            swap_for_pred(
                picks,
                rest,
                rng,
                protect,
                |id| db.card(id).cost >= 7,
                |id| db.card(id).cost < 7,
            )
        } else {
            false
        };
        if !swapped {
            return;
        }
    }
}

fn swap_for_pred(
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    rng: &mut Rng,
    protect: &HashSet<CardId>,
    from_pick: impl Fn(CardId) -> bool,
    from_rest: impl Fn(CardId) -> bool,
) -> bool {
    let mut pick_idx: Vec<usize> = (0..picks.len())
        .filter(|&i| from_pick(picks[i]) && !protect.contains(&picks[i]))
        .collect();
    if pick_idx.is_empty() {
        pick_idx = (0..picks.len()).filter(|&i| from_pick(picks[i])).collect();
    }
    let rest_idx: Vec<usize> = (0..rest.len()).filter(|&i| from_rest(rest[i])).collect();
    if pick_idx.is_empty() || rest_idx.is_empty() {
        return false;
    }
    let i = pick_idx[rng.below(pick_idx.len())];
    let j = rest_idx[rng.below(rest_idx.len())];
    std::mem::swap(&mut picks[i], &mut rest[j]);
    true
}

fn copies(is_leg: bool) -> u32 {
    if is_leg {
        1
    } else {
        2
    }
}

fn event_copy_counts(
    leg: CardId,
    picks: &[CardId],
    roles: &[CardRoles],
) -> (BTreeMap<String, u32>, BTreeMap<String, u32>) {
    let mut payoff = BTreeMap::new();
    let mut enabler = BTreeMap::new();
    let bump = |m: &mut BTreeMap<String, u32>, id: CardId, n: u32, pay: bool| {
        let r = &roles[id as usize];
        let set = if pay { &r.payoffs } else { &r.enablers };
        for e in set {
            *m.entry(e.clone()).or_insert(0) += n;
        }
    };
    bump(&mut payoff, leg, copies(true), true);
    bump(&mut enabler, leg, copies(true), false);
    for &id in picks {
        bump(&mut payoff, id, copies(false), true);
        bump(&mut enabler, id, copies(false), false);
    }
    (payoff, enabler)
}

fn enablers_ok(leg: CardId, picks: &[CardId], roles: &[CardRoles]) -> bool {
    let (payoff, enabler) = event_copy_counts(leg, picks, roles);
    for (event, p) in &payoff {
        let e = enabler.get(event).copied().unwrap_or(0);
        let need = (*p).max(3);
        if e >= need {
            continue;
        }
        if *p == 1 {
            continue;
        }
        let _ = event;
        return false;
    }
    true
}

fn protected_ids(leg: CardId, picks: &[CardId], roles: &[CardRoles]) -> HashSet<CardId> {
    let (payoff, enabler) = event_copy_counts(leg, picks, roles);
    let mut keep = HashSet::new();
    for (event, p) in &payoff {
        let need = (*p).max(3);
        let have = enabler.get(event).copied().unwrap_or(0);
        if have < need {
            continue;
        }
        for &id in picks {
            let r = &roles[id as usize];
            if r.payoffs.contains(event) || r.enablers.contains(event) {
                keep.insert(id);
            }
        }
    }
    keep
}

fn enforce_enablers(
    db: &CardDb,
    leg: CardId,
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    rng: &mut Rng,
    roles: &[CardRoles],
) {
    let _ = db;
    for _ in 0..64 {
        let (payoff, enabler) = event_copy_counts(leg, picks, roles);
        let mut events: Vec<String> = payoff.keys().cloned().collect();
        events.sort();
        let mut progressed = false;
        for event in events {
            let p = payoff.get(&event).copied().unwrap_or(0);
            let e = enabler.get(&event).copied().unwrap_or(0);
            let need = p.max(3);
            if e >= need {
                continue;
            }
            if add_enabler(picks, rest, rng, roles, &event) {
                progressed = true;
                break;
            }
            if drop_payoff(picks, rest, rng, roles, &event) {
                progressed = true;
                break;
            }
        }
        if !progressed {
            return;
        }
    }
}

fn add_enabler(
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    rng: &mut Rng,
    roles: &[CardRoles],
    event: &str,
) -> bool {
    let rest_idx: Vec<usize> = (0..rest.len())
        .filter(|&i| roles[rest[i] as usize].enablers.contains(event))
        .collect();
    if rest_idx.is_empty() {
        return false;
    }
    // Prefer swapping a filler (tail) that is not a payoff/enabler for this event.
    let n = picks.len();
    let fill_start = n.saturating_sub(THEME_FILL);
    let mut cand: Vec<usize> = (fill_start..n)
        .filter(|&i| {
            let r = &roles[picks[i] as usize];
            !r.payoffs.contains(event) && !r.enablers.contains(event)
        })
        .collect();
    if cand.is_empty() {
        cand = (0..n)
            .filter(|&i| {
                let r = &roles[picks[i] as usize];
                !r.payoffs.contains(event) && !r.enablers.contains(event)
            })
            .collect();
    }
    if cand.is_empty() {
        cand = (fill_start..n)
            .filter(|&i| !roles[picks[i] as usize].enablers.contains(event))
            .collect();
    }
    if cand.is_empty() {
        return false;
    }
    let i = cand[rng.below(cand.len())];
    let j = rest_idx[rng.below(rest_idx.len())];
    std::mem::swap(&mut picks[i], &mut rest[j]);
    true
}

fn hard_drop_unsatisfied(
    leg: CardId,
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    roles: &[CardRoles],
) {
    for _ in 0..24 {
        let (payoff, enabler) = event_copy_counts(leg, picks, roles);
        let mut events: Vec<String> = payoff.keys().cloned().collect();
        events.sort();
        let mut did = false;
        for event in events {
            let p = payoff.get(&event).copied().unwrap_or(0);
            let e = enabler.get(&event).copied().unwrap_or(0);
            if e >= p.max(3) || p <= 1 {
                continue;
            }
            let Some(i) = picks
                .iter()
                .position(|&id| roles[id as usize].payoffs.contains(&event))
            else {
                continue;
            };
            // Prefer a rest card with no payoffs so swapping does not
            // introduce a different unsatisfied event (the pool grew).
            let j = rest
                .iter()
                .position(|&id| roles[id as usize].payoffs.is_empty())
                .or_else(|| {
                    rest.iter()
                        .position(|&id| !roles[id as usize].payoffs.contains(&event))
                });
            let Some(j) = j else {
                continue;
            };
            std::mem::swap(&mut picks[i], &mut rest[j]);
            did = true;
            break;
        }
        if !did {
            return;
        }
    }
}

fn drop_payoff(
    picks: &mut Vec<CardId>,
    rest: &mut Vec<CardId>,
    rng: &mut Rng,
    roles: &[CardRoles],
    event: &str,
) -> bool {
    let pick_idx: Vec<usize> = (0..picks.len())
        .filter(|&i| roles[picks[i] as usize].payoffs.contains(event))
        .collect();
    if pick_idx.is_empty() {
        return false;
    }
    let rest_idx: Vec<usize> = (0..rest.len())
        .filter(|&i| !roles[rest[i] as usize].payoffs.contains(event))
        .collect();
    if rest_idx.is_empty() {
        return false;
    }
    let i = pick_idx[rng.below(pick_idx.len())];
    let j = rest_idx[rng.below(rest_idx.len())];
    std::mem::swap(&mut picks[i], &mut rest[j]);
    true
}

fn take_weighted_f32(pool: &mut Vec<(CardId, f32)>, rng: &mut Rng) -> Option<CardId> {
    if pool.is_empty() {
        return None;
    }
    let total: f32 = pool.iter().map(|(_, w)| *w).sum();
    if !(total > 0.0) {
        return Some(pool.swap_remove(rng.below(pool.len())).0);
    }
    let mut x = super::unit_f32(rng) * total;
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
