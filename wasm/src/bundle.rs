//! Baked card bundle (`build.rs` → `OUT_DIR/bundle.json`).

use std::collections::HashMap;
use std::sync::OnceLock;

use kestrel_engine::db::{CardDb, Deck};
use serde_json::{json, Map, Value};

const BUNDLE_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/bundle.json"));
const VERSION: &str = include_str!(concat!(env!("OUT_DIR"), "/version.txt"));
pub const CLOSED_DECKS_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/closed-decks.json"));

pub struct Bundle {
    pub db: CardDb,
    pub cards_raw: HashMap<String, Value>,
    pub locs_raw: HashMap<String, Value>,
    pub decks: Vec<DeckFile>,
}

#[derive(Clone)]
pub struct DeckFile {
    pub file: String,
    /// Bundle path, e.g. `decks/king-arthur.json` or `decks/meta/100punkte-c5c3.json`.
    pub path: String,
    /// True for files under `decks/meta/`.
    pub meta: bool,
    /// True for files under `decks/clash/` (sandbox picker only; not bot known decks).
    pub clash: bool,
    /// True for files under `decks/mine/` (sandbox picker only; not bot known decks).
    pub mine: bool,
    pub deck: Deck,
    pub raw: Value,
}

pub fn version() -> &'static str {
    VERSION.trim()
}

pub fn bundle() -> &'static Bundle {
    static B: OnceLock<Bundle> = OnceLock::new();
    B.get_or_init(load)
}

fn load() -> Bundle {
    let map: Map<String, Value> = serde_json::from_str(BUNDLE_JSON).expect("card bundle json");
    let mut db = CardDb::default();
    let mut cards_raw = HashMap::new();
    let mut locs_raw = HashMap::new();
    let mut decks = Vec::new();
    let mut paths: Vec<(String, Value)> = map.into_iter().collect();
    paths.sort_by(|a, b| a.0.cmp(&b.0));
    for (path, value) in paths {
        if path.starts_with("decks/") || path.contains("/decks/") {
            let deck: Deck =
                serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{path}: {e}"));
            let file = path.rsplit('/').next().unwrap_or(&path).to_string();
            decks.push(DeckFile {
                file,
                path: path.clone(),
                meta: is_meta_deck_path(&path),
                clash: is_clash_deck_path(&path),
                mine: is_mine_deck_path(&path),
                deck,
                raw: value,
            });
            continue;
        }
        let text = serde_json::to_string(&value).expect("re-serialize");
        db.add_json(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
        ingest_raw(&value, &mut cards_raw, &mut locs_raw);
    }
    // Starters (`decks/*.json`), then `decks/mine/*`, `decks/clash/*`, `decks/meta/*`.
    // Each group stays sorted by path; the bundle map is already path-sorted.
    decks.sort_by(|a, b| {
        deck_sort_tier(a)
            .cmp(&deck_sort_tier(b))
            .then_with(|| a.path.cmp(&b.path))
    });
    db.finish();
    Bundle {
        db,
        cards_raw,
        locs_raw,
        decks,
    }
}

fn deck_rel(path: &str) -> &str {
    match path.find("decks/") {
        Some(i) => &path[i + "decks/".len()..],
        None => path,
    }
}

fn is_meta_deck_path(path: &str) -> bool {
    deck_rel(path).starts_with("meta/")
}

fn is_clash_deck_path(path: &str) -> bool {
    deck_rel(path).starts_with("clash/")
}

fn is_mine_deck_path(path: &str) -> bool {
    deck_rel(path).starts_with("mine/")
}

fn deck_sort_tier(d: &DeckFile) -> u8 {
    if d.meta {
        3
    } else if d.clash {
        2
    } else if d.mine {
        1
    } else {
        0
    }
}

fn ingest_raw(
    value: &Value,
    cards: &mut HashMap<String, Value>,
    locs: &mut HashMap<String, Value>,
) {
    let items: Box<dyn Iterator<Item = &Value>> = match value {
        Value::Array(a) => Box::new(a.iter()),
        o => Box::new(std::iter::once(o)),
    };
    for item in items {
        let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        if item.get("kind").is_some() {
            cards.insert(id.to_string(), item.clone());
        } else {
            locs.insert(id.to_string(), item.clone());
        }
    }
}

pub fn catalog_json() -> String {
    let b = bundle();
    let cards: Vec<Value> = b
        .cards_raw
        .values()
        .map(|c| {
            json!({
                "id": c.get("id"),
                "name": c.get("name"),
                "kind": c.get("kind"),
                "cost": c.get("cost").cloned().unwrap_or(json!(0)),
                "power": c.get("power").cloned().unwrap_or(json!(0)),
                "health": c.get("health").cloned().unwrap_or(json!(0)),
                "alignment": c.get("alignment"),
                "legendary": c.get("legendary").cloned().unwrap_or(json!(false)),
                "token": c.get("token").cloned().unwrap_or(json!(false)),
                "text": c.get("text").cloned().unwrap_or(json!("")),
                "traits": c.get("traits").cloned().unwrap_or(json!({})),
                "gameStart": c
                    .get("gameStart")
                    .and_then(|g| g.get("printed"))
                    .cloned(),
            })
        })
        .collect();
    let locations: Vec<Value> = b
        .locs_raw
        .values()
        .map(|l| {
            json!({
                "id": l.get("id"),
                "name": l.get("name"),
                "text": l.get("text").cloned().unwrap_or(json!("")),
            })
        })
        .collect();
    let decks: Vec<Value> = b
        .decks
        .iter()
        .map(|d| {
            json!({
                "file": d.file,
                "name": d.deck.name,
                "legendary": d.deck.legendary,
                "cards": d.deck.cards,
                "meta": d.meta,
                "clash": d.clash,
                "mine": d.mine,
            })
        })
        .collect();
    let unsupported: Vec<Value> =
        b.db.unsupported
            .iter()
            .map(|(id, reason)| {
                json!({
                    "id": b.db.card(*id).id,
                    "reason": reason,
                })
            })
            .collect();
    serde_json::to_string(&json!({
        "cards": cards,
        "locations": locations,
        "decks": decks,
        "unsupported": unsupported,
        "version": version(),
    }))
    .expect("catalog json")
}

pub fn card_text(id: &str) -> String {
    bundle()
        .cards_raw
        .get(id)
        .and_then(|c| c.get("text"))
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string()
}

pub fn loc_text(id: &str) -> String {
    bundle()
        .locs_raw
        .get(id)
        .and_then(|c| c.get("text"))
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string()
}
