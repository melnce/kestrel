//! Card database: every authored card and location, indexed.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use serde::Deserialize;

use crate::card::{Ability, CardDef, Kind, LocationDef, Modifier};

pub type CardId = u16;
pub type LocId = u16;

/// Assigned to each `CardDb` at construction. Not a pointer (addresses reuse).
static NEXT_INSTANCE_ID: AtomicU32 = AtomicU32::new(1);

#[derive(Debug)]
pub struct CardDb {
    pub cards: Vec<CardDef>,
    pub locations: Vec<LocationDef>,
    by_id: HashMap<String, CardId>,
    loc_by_id: HashMap<String, LocId>,
    /// Collectible, non-Legendary spells: the pool for "add a random spell".
    pub random_spells: Vec<CardId>,
    /// Cards whose data uses a construct the engine cannot run yet.
    pub unsupported: HashMap<CardId, String>,
    /// Some unit card has a BoardView-affecting static (skip unit walks if not).
    pub any_unit_view_statics: bool,
    /// Some location has a BoardView-affecting static.
    pub any_loc_view_statics: bool,
    /// Some unit card has `mod:removeAbilities`.
    pub any_unit_silence: bool,
    /// Some unit card has `mod:damageMultiplier`.
    pub any_unit_damage_mult: bool,
    /// Some unit card has `mod:redirectBarrierDamage`.
    pub any_unit_redirect: bool,
    /// Identity for thread-local statics caches. Unique per constructed db.
    instance_id: u32,
}

impl Default for CardDb {
    fn default() -> Self {
        Self {
            cards: Vec::new(),
            locations: Vec::new(),
            by_id: HashMap::new(),
            loc_by_id: HashMap::new(),
            random_spells: Vec::new(),
            unsupported: HashMap::new(),
            any_unit_view_statics: false,
            any_loc_view_statics: false,
            any_unit_silence: false,
            any_unit_damage_mult: false,
            any_unit_redirect: false,
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Deck {
    pub name: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub patch: Option<String>,
    pub legendary: String,
    pub cards: Vec<String>,
}

#[derive(Debug)]
pub enum LoadError {
    Io(String),
    Parse(String),
    Duplicate(String),
    Unknown(String),
    Deck(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LoadError {}

impl CardDb {
    /// Load every `*.json` file under `dir` (one object or an array of objects).
    pub fn load_dir(dir: &Path) -> Result<Self, LoadError> {
        let mut db = CardDb::default();
        let mut files = Vec::new();
        collect(dir, &mut files).map_err(|e| LoadError::Io(e.to_string()))?;
        files.sort();
        for f in files {
            let text = std::fs::read_to_string(&f).map_err(|e| LoadError::Io(format!("{}: {e}", f.display())))?;
            db.add_json(&text).map_err(|e| match e {
                LoadError::Parse(m) => LoadError::Parse(format!("{}: {m}", f.display())),
                other => other,
            })?;
        }
        db.finish();
        Ok(db)
    }

    /// Add cards/locations from a JSON string (object or array).
    pub fn add_json(&mut self, text: &str) -> Result<(), LoadError> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| LoadError::Parse(e.to_string()))?;
        let items = match v {
            serde_json::Value::Array(a) => a,
            o => vec![o],
        };
        for item in items {
            let reason = crate::support::unhandled(&item);
            let is_loc = item.get("kind").is_none();
            if is_loc {
                let mut l: LocationDef = serde_json::from_value(item).map_err(|e| LoadError::Parse(e.to_string()))?;
                l.unhandled = reason;
                if self.loc_by_id.contains_key(&l.id) {
                    return Err(LoadError::Duplicate(l.id));
                }
                self.loc_by_id.insert(l.id.clone(), self.locations.len() as LocId);
                self.locations.push(l);
            } else {
                let mut c: CardDef = serde_json::from_value(item).map_err(|e| LoadError::Parse(e.to_string()))?;
                c.unhandled = reason;
                if self.by_id.contains_key(&c.id) {
                    return Err(LoadError::Duplicate(c.id));
                }
                self.by_id.insert(c.id.clone(), self.cards.len() as CardId);
                self.cards.push(c);
            }
        }
        Ok(())
    }

    pub fn finish(&mut self) {
        self.random_spells = (0..self.cards.len() as CardId)
            .filter(|&i| {
                let c = &self.cards[i as usize];
                c.kind == Kind::Spell && !c.token && !c.legendary
            })
            .collect();
        self.unsupported = (0..self.cards.len() as CardId)
            .filter_map(|i| self.cards[i as usize].unsupported().map(|m| (i, m)))
            .collect();
        for c in &mut self.cards {
            let f = static_flags(&c.abilities);
            c.has_statics = f.has;
            c.has_view_statics = f.view;
            c.has_silence = f.silence;
            c.has_damage_mult = f.damage_mult;
            c.has_redirect = f.redirect;
            c.has_triggered = c.abilities.iter().any(|a| matches!(a, Ability::Triggered { .. }));
        }
        for l in &mut self.locations {
            let f = static_flags(&l.abilities);
            l.has_statics = f.has;
            l.has_view_statics = f.view;
            l.has_silence = f.silence;
            l.has_damage_mult = f.damage_mult;
        }
        self.any_unit_view_statics = self.cards.iter().any(|c| c.has_view_statics);
        self.any_loc_view_statics = self.locations.iter().any(|l| l.has_view_statics);
        self.any_unit_silence = self.cards.iter().any(|c| c.has_silence);
        self.any_unit_damage_mult = self.cards.iter().any(|c| c.has_damage_mult);
        self.any_unit_redirect = self.cards.iter().any(|c| c.has_redirect);
    }

    pub fn id(&self, name: &str) -> Result<CardId, LoadError> {
        self.by_id.get(name).copied().ok_or_else(|| LoadError::Unknown(name.to_string()))
    }

    pub fn loc_id(&self, name: &str) -> Result<LocId, LoadError> {
        self.loc_by_id.get(name).copied().ok_or_else(|| LoadError::Unknown(name.to_string()))
    }

    pub fn card(&self, id: CardId) -> &CardDef {
        &self.cards[id as usize]
    }

    /// Cheap identity for thread-local statics / `view_is_empty` memos.
    pub fn instance_id(&self) -> u32 {
        self.instance_id
    }

    pub fn location(&self, id: LocId) -> &LocationDef {
        &self.locations[id as usize]
    }

    /// Locations whose every ability the engine can run (includes switched-off).
    pub fn supported_locations(&self) -> Vec<LocId> {
        (0..self.locations.len() as LocId)
            .filter(|&i| self.locations[i as usize].unsupported().is_none())
            .collect()
    }

    /// Default random pool: supported locations that are in the game's main
    /// ranked pool (`inRankedPool` not false).
    pub fn default_location_pool(&self) -> Vec<LocId> {
        (0..self.locations.len() as LocId)
            .filter(|&i| {
                let loc = &self.locations[i as usize];
                loc.unsupported().is_none() && loc.in_ranked_pool
            })
            .collect()
    }

    pub fn location_abilities(&self, id: LocId) -> &[Ability] {
        &self.locations[id as usize].abilities
    }

    /// Resolve a deck file into 25 card ids (Legendary first) and check the deck rules.
    pub fn deck(&self, deck: &Deck) -> Result<Vec<CardId>, LoadError> {
        let leg = self.id(&deck.legendary)?;
        if !self.card(leg).legendary {
            return Err(LoadError::Deck(format!("{} is not a Legendary", deck.legendary)));
        }
        if deck.cards.len() != 12 {
            return Err(LoadError::Deck(format!("{}: {} cards, need 12", deck.name, deck.cards.len())));
        }
        let mut out = vec![leg];
        let mut seen = std::collections::HashSet::new();
        for n in &deck.cards {
            let id = self.id(n)?;
            let c = self.card(id);
            if c.legendary || c.token {
                return Err(LoadError::Deck(format!("{n} cannot be in a deck")));
            }
            if !seen.insert(id) {
                return Err(LoadError::Deck(format!("{n} listed twice")));
            }
            out.push(id);
            out.push(id);
        }
        Ok(out)
    }
}

struct StaticFlags {
    has: bool,
    view: bool,
    silence: bool,
    damage_mult: bool,
    redirect: bool,
}

fn static_flags(abilities: &[Ability]) -> StaticFlags {
    let mut f = StaticFlags { has: false, view: false, silence: false, damage_mult: false, redirect: false };
    for a in abilities {
        if let Ability::Static { modifier, .. } = a {
            f.has = true;
            match modifier {
                Modifier::RemoveAbilities { .. } => {
                    f.view = true;
                    f.silence = true;
                }
                Modifier::DamageMultiplier { .. } => f.damage_mult = true,
                Modifier::RedirectBarrierDamage => f.redirect = true,
                Modifier::Stats { .. }
                | Modifier::Traits { .. }
                | Modifier::AcrossHasTraits { .. }
                | Modifier::Cost { .. }
                | Modifier::HealBecomesDamage { .. }
                | Modifier::RepeatAbilities { .. }
                | Modifier::RepeatFirstSpellEachRound
                | Modifier::Suppress { .. } => f.view = true,
                _ => {}
            }
        }
    }
    f
}

fn collect(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            collect(&p, out)?;
        } else if p.extension().is_some_and(|x| x == "json") {
            out.push(p);
        }
    }
    Ok(())
}
