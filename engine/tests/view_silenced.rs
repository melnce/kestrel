//! View-only `silenced` flag for units whose abilities are stripped (A33).
//! Rule behaviour is unchanged; this only asserts the sandbox export and the
//! existing Anti-Magic Vault strip of Brides of Dracula.

mod common;

use common::*;
use kestrel_engine::db::CardDb;
use kestrel_engine::plan::Play;
use kestrel_engine::state::*;
use kestrel_engine::view;

fn loc(db: &CardDb, st: &mut State, l: usize, name: &str) {
    st.locations[l].id = db.loc_id(name).expect(name);
    st.locations[l].revealed = true;
    st.locations[l].ruined = false;
}

#[test]
fn brides_silenced_at_vault_not_elsewhere() {
    let db = load_sets();
    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-anti-magic-vault");
    loc(&db, &mut st, 1, "loc-the-well");
    put_named(&db, &mut st, 0, 0, 0, "brides-of-dracula");
    put_named(&db, &mut st, 0, 1, 0, "brides-of-dracula");

    let vault = view::board_unit_from(&db, &st, 0, 0, 0, unit(&st, 0, 0, 0), "");
    let other = view::board_unit_from(&db, &st, 0, 1, 0, unit(&st, 0, 1, 0), "");
    assert_eq!(vault["silenced"], true);
    assert_eq!(other["silenced"], false);

    let mut st = board(&db);
    loc(&db, &mut st, 0, "loc-anti-magic-vault");
    put_named(&db, &mut st, 0, 0, 0, "brides-of-dracula");
    st.players[0].graveyard.push(db.id("dracula").unwrap());
    st.gy_delta[0].push((0, 0));
    st.players[0].mana = 10;
    let necro = into_hand(&mut st, 0, db.id("necromancer").unwrap());
    let _junk = into_hand(&mut st, 0, db.id("musketeer").unwrap());
    stun_blockers(&db, &mut st);
    resolve(&db, &mut st, &[Play::Unit { hand: necro, l: 1, s: 0, targets: vec![], choices: vec![] }], &[]);
    assert_eq!(unit(&st, 0, 0, 0).health, 2, "vault strips Brides discard trigger");
    assert_eq!(hp(&st, 1, 0), 20, "enemy barrier here is untouched");
}
