//! Save and load game states ("load the missed-lethal turn 7").
//!
//! A snapshot stores card and location ids by name, so it survives card-data
//! reordering, and refuses to load against a database that lacks a card.

use serde::{Deserialize, Serialize};

use crate::db::CardDb;
use crate::state::State;

pub const VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: u32,
    /// Index i = the name of engine card id i when the snapshot was taken.
    pub cards: Vec<String>,
    pub locations: Vec<String>,
    pub state: State,
}

pub fn save(db: &CardDb, st: &State) -> String {
    let snap = Snapshot {
        version: VERSION,
        cards: db.cards.iter().map(|c| c.id.clone()).collect(),
        locations: db.locations.iter().map(|l| l.id.clone()).collect(),
        state: st.clone(),
    };
    serde_json::to_string(&snap).expect("state serialises")
}

pub fn load(db: &CardDb, text: &str) -> Result<State, String> {
    let snap: Snapshot = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if snap.version != VERSION {
        return Err(format!("snapshot version {} (engine reads {VERSION})", snap.version));
    }
    let card_map: Vec<u16> = snap.cards.iter().map(|n| db.id(n).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let loc_map: Vec<u16> = snap.locations.iter().map(|n| db.loc_id(n).unwrap_or(u16::MAX)).collect();
    let mut st = snap.state;
    let c = |id: &mut u16| *id = card_map[*id as usize];
    for p in st.players.iter_mut() {
        p.hand.iter_mut().for_each(|h| c(&mut h.card));
        p.deck.iter_mut().for_each(c);
        p.graveyard.iter_mut().for_each(c);
        p.emblems.iter_mut().for_each(|e| c(&mut e.card));
        c(&mut p.legendary);
    }
    for u in st.board.iter_mut().flatten().flatten().flatten() {
        c(&mut u.card);
    }
    for l in st.locations.iter_mut() {
        let id = *loc_map.get(l.id as usize).ok_or("location index out of range")?;
        if id == u16::MAX {
            return Err(format!("unknown location {}", snap.locations[l.id as usize]));
        }
        l.id = id;
    }
    crate::game::invalidate_statics();
    Ok(st)
}
