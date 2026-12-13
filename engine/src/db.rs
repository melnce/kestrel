//! Card database: every authored card and location, indexed.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::card::{Ability, CardDef, Kind, LocationDef};

pub type CardId = u16;
pub type LocId = u16;

#[derive(Debug, Default)]
pub struct CardDb {
    pub cards: Vec<CardDef>,
    pub locations: Vec<LocationDef>,
    by_id: HashMap<String, CardId>,
    loc_by_id: HashMap<String, LocId>,
    /// Collectible, non-Legendary spells: the pool for "add a random spell".
    pub random_spells: Vec<CardId>,
    /// Cards whose data uses a construct the engine cannot run yet.
    pub unsupported: HashMap<CardId, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Deck {
    pub name: String,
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

    pub fn location(&self, id: LocId) -> &LocationDef {
        &self.locations[id as usize]
    }

    /// Locations whose every ability the engine can run.
    pub fn supported_locations(&self) -> Vec<LocId> {
        (0..self.locations.len() as LocId)
            .filter(|&i| self.locations[i as usize].unsupported().is_none())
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
