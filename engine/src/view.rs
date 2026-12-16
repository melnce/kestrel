//! JSON fragments for sandbox UI: effective stats include continuous statics.

use crate::card::Traits;
use crate::db::{CardDb, CardId};
use crate::game::{self};
use crate::state::{HandCard, State, Unit};
use serde_json::{json, Value};

/// One board unit for export: effective power/health/traits, plus stamped bases.
pub fn board_unit(db: &CardDb, st: &State, p: usize, l: usize, s: usize, text: &str) -> Value {
    let u = st.board[p][l][s].as_ref().expect("occupied space");
    board_unit_from(db, st, p, l, s, u, text)
}

pub fn board_unit_from(db: &CardDb, st: &State, p: usize, l: usize, s: usize, u: &Unit, text: &str) -> Value {
    let def = db.card(u.card);
    json!({
        "uid": u.uid,
        "id": def.id,
        "name": def.name,
        "power": game::unit_power(db, st, p, l, s),
        "health": game::unit_health(db, st, p, l, s),
        "basePower": u.power,
        "baseHealth": u.health,
        "damage": u.damage,
        "remaining": game::unit_remaining(db, st, p, l, s),
        "traits": traits_json(&game::unit_traits(db, st, p, l, s)),
        "owner": u.owner,
        "movedThisRound": u.moved_this_round,
        "text": text,
        "silenced": game::unit_silenced(db, st, p, l, s),
    })
}

/// Hand or catalog card object; `player` is the hand owner's seat when `hand` is `Some`.
pub fn hand_card(
    db: &CardDb,
    st: &State,
    player: usize,
    card: CardId,
    uid: Option<u32>,
    hand: Option<&HandCard>,
    cost_delta: i32,
    temporary: bool,
    text: &str,
) -> Value {
    let c = db.card(card);
    let cost = hand
        .map(|h| game::card_cost(st, db, player, h))
        .unwrap_or_else(|| (c.cost + cost_delta).max(0));
    let (pd, hd) = hand
        .and_then(|h| st.hand_deltas.iter().find(|(u, _, _)| *u == h.uid))
        .map(|(_, p, h)| (*p, *h))
        .unwrap_or((0, 0));
    // `Effect::Buff` clamps power at 0; health is the printed value plus delta.
    let power = (c.power + pd).max(0);
    let health = c.health + hd;
    json!({
        "uid": uid,
        "id": c.id,
        "name": c.name,
        "kind": c.kind,
        "cost": cost,
        "printedCost": c.cost,
        "costDelta": cost_delta,
        "power": power,
        "health": health,
        "basePower": c.power,
        "baseHealth": c.health,
        "alignment": c.alignment,
        "legendary": c.legendary,
        "token": c.token,
        "text": text,
        "traits": traits_json(&c.traits),
        "temporary": temporary,
        "discardBeforeCombat": hand.and_then(|h| h.discard_before_combat),
    })
}

fn traits_json(t: &Traits) -> Value {
    serde_json::to_value(t).expect("traits json")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> CardDb {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        CardDb::load_dir(&dir).expect("cards/sets")
    }

    fn blank_game(db: &CardDb) -> State {
        use crate::game::Setup;
        use crate::state::Phase;
        let leg = db.id("king-arthur").unwrap();
        let v = db.id("musketeer").unwrap();
        let deck: Vec<u16> = std::iter::once(leg).chain(std::iter::repeat(v).take(24)).collect();
        let blank = db.loc_id("loc-the-well").unwrap();
        let mut st = game::new_game(
            db,
            &Setup {
                decks: [deck.clone(), deck],
                location_pool: vec![blank; 3],
                seed: 1,
            },
        );
        game::mulligan(db, &mut st, 0, 0);
        game::mulligan(db, &mut st, 1, 0);
        for p in 0..2 {
            st.players[p].hand.clear();
        }
        for loc in st.locations.iter_mut() {
            loc.id = blank;
            loc.revealed = true;
        }
        st.phase = Phase::Plan;
        st
    }

    fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
        st.locations[l].id = db.loc_id(name).expect(name);
        st.locations[l].revealed = true;
    }

    fn put(db: &CardDb, st: &mut State, p: usize, l: usize, s: usize, name: &str) {
        let id = db.id(name).unwrap();
        let c = db.card(id);
        let uid = st.alloc_uid();
        st.board[p][l][s] = Some(crate::state::Unit {
            uid,
            card: id,
            owner: p as u8,
            power: c.power,
            health: c.health,
            damage: 0,
            traits: c.traits,
            moved_this_round: false,
            doomed: false,
            muted: false,
            eor_power: 0,
            eor_health: 0,
            eor_grant: Traits::default(),
        });
    }

    #[test]
    fn export_vacant_armory_power_bonus() {
        let db = load();
        let mut st = blank_game(&db);
        loc(&db, &mut st, 0, "loc-vacant-armory");
        put(&db, &mut st, 0, 0, 0, "bagheera");
        {
            let u = st.board[0][0][0].as_mut().unwrap();
            u.power = 3;
            u.health = 3;
        }
        let v = board_unit(&db, &st, 0, 0, 0, "");
        assert_eq!(v["power"], 4);
        assert_eq!(v["basePower"], 3);
    }

    #[test]
    fn export_don_quixote_grants_defender() {
        let db = load();
        let mut st = blank_game(&db);
        put(&db, &mut st, 0, 0, 0, "don-quixote");
        st.board[0][0][0].as_mut().unwrap().traits.stun = true;
        put(&db, &mut st, 1, 0, 2, "musketeer");
        let v = board_unit(&db, &st, 1, 0, 2, "");
        assert!(v["traits"]["defender"].as_bool().unwrap());
    }

    #[test]
    fn export_sandman_spell_cost() {
        let db = load();
        let mut st = blank_game(&db);
        put(&db, &mut st, 0, 0, 0, "sandman");
        let spell_id = db.id("mind-palace").unwrap();
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: spell_id,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        let h = &st.players[0].hand[0];
        let v = hand_card(&db, &st, 0, spell_id, Some(uid), Some(h), 0, false, "");
        assert_eq!(v["cost"], 2);
        assert_eq!(v["printedCost"], 3);
        assert!(v["discardBeforeCombat"].is_null());
    }

    #[test]
    fn export_hand_discard_before_combat_round() {
        let db = load();
        let mut st = blank_game(&db);
        let spell_id = db.id("mind-palace").unwrap();
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: spell_id,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: Some(3),
        });
        let h = &st.players[0].hand[0];
        let v = hand_card(&db, &st, 0, spell_id, Some(uid), Some(h), 0, false, "");
        assert_eq!(v["discardBeforeCombat"], 3);
    }

    #[test]
    fn export_hand_includes_koschei_deltas() {
        let db = load();
        let mut st = blank_game(&db);
        let id = db.id("koschei").unwrap();
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: id,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        st.hand_deltas.push((uid, 2, 2));
        let h = &st.players[0].hand[0];
        let v = hand_card(&db, &st, 0, id, Some(uid), Some(h), 0, false, "");
        assert_eq!(v["power"], 5);
        assert_eq!(v["health"], 5);
        assert_eq!(v["basePower"], 3);
        assert_eq!(v["baseHealth"], 3);
    }

    #[test]
    fn export_hand_includes_stacked_koschei_deltas() {
        let db = load();
        let mut st = blank_game(&db);
        let id = db.id("koschei").unwrap();
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: id,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        st.hand_deltas.push((uid, 4, 4));
        let h = &st.players[0].hand[0];
        let v = hand_card(&db, &st, 0, id, Some(uid), Some(h), 0, false, "");
        assert_eq!(v["power"], 7, "stacked +4/+4 is 7/7");
        assert_eq!(v["health"], 7);
        assert_eq!(v["basePower"], 3);
        assert_eq!(v["baseHealth"], 3);
    }

    #[test]
    fn export_hand_bounced_buffed_unit() {
        // ReturnToHand copies (board − printed) into hand_deltas. A 4/4 Musketeer
        // (printed 2/1) must show 4/4 in hand, not the printed stats.
        let db = load();
        let mut st = blank_game(&db);
        let id = db.id("musketeer").unwrap();
        let uid = st.alloc_uid();
        st.players[0].hand.push(HandCard {
            uid,
            card: id,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
        });
        st.hand_deltas.push((uid, 2, 3));
        let h = &st.players[0].hand[0];
        let v = hand_card(&db, &st, 0, id, Some(uid), Some(h), 0, false, "");
        assert_eq!(v["power"], 4);
        assert_eq!(v["health"], 4);
        assert_eq!(v["basePower"], 2);
        assert_eq!(v["baseHealth"], 1);
    }
}