//! Neighbourhood of a plan for `mutate=K`: drop, move a unit, retarget,
//! replace a card, insert, swap adjacent. All opt-in from [`super::matrix`].

use std::collections::HashSet;

use crate::db::CardDb;
use crate::plan::{legal_plays, validate, Plan, PlanState, Play};
use crate::rng::Rng;
use crate::state::{State, Uid};

/// How a neighbour was produced from its base plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NeighbourKind {
    Drop,
    MoveUnit,
    Retarget,
    ReplaceCard,
    Insert,
    SwapAdj,
}

impl NeighbourKind {
    pub const ALL: [NeighbourKind; 6] = [
        NeighbourKind::Drop,
        NeighbourKind::MoveUnit,
        NeighbourKind::Retarget,
        NeighbourKind::ReplaceCard,
        NeighbourKind::Insert,
        NeighbourKind::SwapAdj,
    ];
}

/// Every one-edit neighbour of `base` that [`validate`] accepts as a whole.
///
/// Legal plays are generated at the prefix before the edited index (or the
/// insert point). Duplicates of `base` are omitted; duplicates within the
/// returned list are possible across kinds and are dropped by
/// [`mutate_neighbour_pool`].
pub fn mutate_neighbours(
    st: &State,
    db: &CardDb,
    p: usize,
    base: &Plan,
) -> Vec<(Plan, NeighbourKind)> {
    let mut out = Vec::new();
    let n = base.len();

    for i in 0..n {
        let mut pl = base.clone();
        pl.remove(i);
        consider(st, db, p, base, pl, NeighbourKind::Drop, &mut out);
    }

    for i in 0..n {
        let legal = legal_at(st, db, p, base, i);
        match &base[i] {
            Play::Unit { hand, l, s, .. } => {
                for cand in &legal {
                    if let Play::Unit {
                        hand: h2,
                        l: l2,
                        s: s2,
                        ..
                    } = cand
                    {
                        if h2 == hand && (*l2, *s2) != (*l, *s) {
                            let mut pl = base.clone();
                            pl[i] = cand.clone();
                            consider(st, db, p, base, pl, NeighbourKind::MoveUnit, &mut out);
                        }
                    }
                }
            }
            Play::Move { unit, l, s } => {
                for cand in &legal {
                    if let Play::Move {
                        unit: u2,
                        l: l2,
                        s: s2,
                        ..
                    } = cand
                    {
                        if u2 == unit && (*l2, *s2) != (*l, *s) {
                            let mut pl = base.clone();
                            pl[i] = cand.clone();
                            consider(st, db, p, base, pl, NeighbourKind::MoveUnit, &mut out);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for i in 0..n {
        let legal = legal_at(st, db, p, base, i);
        match &base[i] {
            Play::Unit {
                hand,
                l,
                s,
                targets,
                choices,
            } => {
                for cand in &legal {
                    if let Play::Unit {
                        hand: h2,
                        l: l2,
                        s: s2,
                        targets: t2,
                        choices: c2,
                    } = cand
                    {
                        if h2 == hand && l2 == l && s2 == s && (t2 != targets || c2 != choices) {
                            let mut pl = base.clone();
                            pl[i] = cand.clone();
                            consider(st, db, p, base, pl, NeighbourKind::Retarget, &mut out);
                        }
                    }
                }
            }
            Play::Spell {
                hand,
                targets,
                choices,
            } => {
                for cand in &legal {
                    if let Play::Spell {
                        hand: h2,
                        targets: t2,
                        choices: c2,
                    } = cand
                    {
                        if h2 == hand && (t2 != targets || c2 != choices) {
                            let mut pl = base.clone();
                            pl[i] = cand.clone();
                            consider(st, db, p, base, pl, NeighbourKind::Retarget, &mut out);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for i in 0..n {
        let orig_hand = play_hand(&base[i]);
        for cand in legal_at(st, db, p, base, i) {
            let new_hand = play_hand(&cand);
            if new_hand.is_some() && new_hand != orig_hand {
                let mut pl = base.clone();
                pl[i] = cand;
                consider(st, db, p, base, pl, NeighbourKind::ReplaceCard, &mut out);
            }
        }
    }

    for i in 0..=n {
        for cand in legal_at(st, db, p, base, i) {
            let mut pl = Vec::with_capacity(n + 1);
            pl.extend(base[..i].iter().cloned());
            pl.push(cand);
            pl.extend(base[i..].iter().cloned());
            consider(st, db, p, base, pl, NeighbourKind::Insert, &mut out);
        }
    }

    if n >= 2 {
        for i in 0..n - 1 {
            let mut pl = base.clone();
            pl.swap(i, i + 1);
            consider(st, db, p, base, pl, NeighbourKind::SwapAdj, &mut out);
        }
    }

    out
}

/// Unique neighbours of `bases` that are not already in `existing`, capped at
/// `cap` by uniform sampling without replacement (`rng`) when there are more.
pub fn mutate_neighbour_pool(
    st: &State,
    db: &CardDb,
    p: usize,
    bases: &[Plan],
    existing: &[Plan],
    cap: usize,
    rng: &mut Rng,
) -> Vec<Plan> {
    if cap == 0 {
        return Vec::new();
    }
    let mut seen: HashSet<Plan> = existing.iter().cloned().collect();
    let mut out = Vec::new();
    for base in bases {
        for (pl, _) in mutate_neighbours(st, db, p, base) {
            if seen.insert(pl.clone()) {
                out.push(pl);
            }
        }
    }
    sample_cap(out, cap, rng)
}

/// Fisher–Yates prefix: keep `cap` items uniformly, shuffling the kept prefix.
pub(crate) fn sample_cap<T>(mut items: Vec<T>, cap: usize, rng: &mut Rng) -> Vec<T> {
    if cap == 0 {
        return Vec::new();
    }
    if items.len() <= cap {
        return items;
    }
    for i in 0..cap {
        let j = i + rng.below(items.len() - i);
        items.swap(i, j);
    }
    items.truncate(cap);
    items
}

fn play_hand(play: &Play) -> Option<Uid> {
    match play {
        Play::Unit { hand, .. } | Play::Spell { hand, .. } => Some(*hand),
        Play::Move { .. } => None,
    }
}

fn legal_at(st: &State, db: &CardDb, p: usize, plan: &Plan, i: usize) -> Vec<Play> {
    let mut ps = PlanState::new(st, p);
    for play in &plan[..i] {
        ps.apply(st, db, p, play);
    }
    legal_plays(st, db, p, &ps)
}

fn consider(
    st: &State,
    db: &CardDb,
    p: usize,
    base: &Plan,
    plan: Plan,
    kind: NeighbourKind,
    out: &mut Vec<(Plan, NeighbourKind)>,
) {
    if plan == *base {
        return;
    }
    if validate(st, db, p, &plan).is_ok() {
        out.push((plan, kind));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{self, Setup};
    use crate::plan::{Play, Target};
    use crate::state::{HandCard, Unit, LOCATIONS, SPACES};

    fn load_db() -> crate::db::CardDb {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
        crate::db::CardDb::load_dir(&dir).unwrap()
    }

    fn blank_state(db: &crate::db::CardDb) -> State {
        let v = db.id("musketeer").unwrap();
        let leg = db.id("king-arthur").unwrap();
        let deck: Vec<_> = std::iter::once(leg)
            .chain(std::iter::repeat(v).take(24))
            .collect();
        let well = db.loc_id("loc-the-well").unwrap();
        let mut st = game::new_game(
            db,
            &Setup {
                decks: [deck.clone(), deck],
                location_pool: vec![well; 3],
                seed: 7,
            },
        );
        game::mulligan(db, &mut st, 0, 0);
        game::mulligan(db, &mut st, 1, 0);
        for p in 0..2 {
            st.players[p].hand.clear();
            st.players[p].graveyard.clear();
            st.gy_delta[p].clear();
            st.players[p].mana = 10;
            st.players[p].max_mana = 10;
            for l in 0..LOCATIONS {
                for s in 0..SPACES {
                    st.board[p][l][s] = None;
                }
            }
        }
        st.priority = 0;
        for loc in st.locations.iter_mut() {
            loc.id = well;
            loc.revealed = true;
        }
        st
    }

    fn give(st: &mut State, db: &crate::db::CardDb, p: usize, name: &str) -> Uid {
        let card = db.id(name).unwrap();
        let uid = st.alloc_uid();
        st.players[p].hand.push(HandCard {
            uid,
            card,
            cost_delta: 0,
            temporary: false,
            discard_before_combat: None,
            muted: false,
            paid_cost: 0,
        });
        uid
    }

    fn place(
        st: &mut State,
        db: &crate::db::CardDb,
        p: usize,
        l: usize,
        s: usize,
        name: &str,
    ) -> Uid {
        let card = db.id(name).unwrap();
        let c = db.card(card);
        let uid = st.alloc_uid();
        st.board[p][l][s] = Some(Unit {
            uid,
            card,
            owner: p as u8,
            power: c.power,
            health: c.health,
            damage: 0,
            traits: c.traits.clone(),
            moved_this_round: false,
            move_used: false,
            played_this_round: false,
            doomed: false,
            muted: false,
            eor_power: 0,
            eor_health: 0,
            eor_grant: Default::default(),
        });
        uid
    }

    fn unit(hand: Uid, l: u8, s: u8) -> Play {
        Play::Unit {
            hand,
            l,
            s,
            targets: vec![],
            choices: vec![],
        }
    }

    fn spell(hand: Uid, targets: Vec<Target>) -> Play {
        Play::Spell {
            hand,
            targets,
            choices: vec![],
        }
    }

    fn kinds_of(neigh: &[(Plan, NeighbourKind)]) -> HashSet<NeighbourKind> {
        neigh.iter().map(|(_, k)| *k).collect()
    }

    #[test]
    fn neighbours_all_validate_and_are_not_the_base() {
        let db = load_db();
        let mut st = blank_state(&db);
        let pig = give(&mut st, &db, 0, "little-pig");
        let musk = give(&mut st, &db, 0, "musketeer");
        let base = vec![unit(pig, 0, 0), unit(musk, 1, 0)];
        assert_eq!(validate(&st, &db, 0, &base), Ok(()));
        let neigh = mutate_neighbours(&st, &db, 0, &base);
        assert!(!neigh.is_empty());
        for (pl, kind) in &neigh {
            assert_eq!(
                validate(&st, &db, 0, pl),
                Ok(()),
                "{kind:?} invalid: {pl:?}"
            );
            assert_ne!(pl, &base);
        }
    }

    #[test]
    fn each_neighbour_kind_occurs() {
        let db = load_db();

        // Drop, move, replace, insert, swap: two units in the plan, a third
        // card still in hand so replace/insert have a legal other card.
        let mut st = blank_state(&db);
        let pig = give(&mut st, &db, 0, "little-pig");
        let musk = give(&mut st, &db, 0, "musketeer");
        let _ls = give(&mut st, &db, 0, "lightning-strike");
        let two = vec![unit(pig, 0, 0), unit(musk, 1, 0)];
        let k2 = kinds_of(&mutate_neighbours(&st, &db, 0, &two));
        assert!(k2.contains(&NeighbourKind::Drop), "drop {k2:?}");
        assert!(k2.contains(&NeighbourKind::MoveUnit), "move {k2:?}");
        assert!(k2.contains(&NeighbourKind::ReplaceCard), "replace {k2:?}");
        assert!(k2.contains(&NeighbourKind::Insert), "insert {k2:?}");
        assert!(k2.contains(&NeighbourKind::SwapAdj), "swap {k2:?}");

        // Retarget: lightning can hit either of two enemy units, or a barrier.
        let mut st = blank_state(&db);
        let ls = give(&mut st, &db, 0, "lightning-strike");
        place(&mut st, &db, 1, 0, 0, "cowardly-lion");
        place(&mut st, &db, 1, 1, 0, "cowardly-lion");
        let zap = vec![spell(ls, vec![Target::Char { p: 1, l: 0, s: 0 }])];
        assert_eq!(validate(&st, &db, 0, &zap), Ok(()));
        let kzap = kinds_of(&mutate_neighbours(&st, &db, 0, &zap));
        assert!(
            kzap.contains(&NeighbourKind::Retarget),
            "retarget {kzap:?} base={zap:?}"
        );
    }

    #[test]
    fn pool_has_no_duplicates_and_skips_existing() {
        let db = load_db();
        let mut st = blank_state(&db);
        let pig = give(&mut st, &db, 0, "little-pig");
        let musk = give(&mut st, &db, 0, "musketeer");
        let base = vec![unit(pig, 0, 0)];
        let existing = vec![base.clone(), vec![unit(musk, 1, 0)]];
        let mut rng = Rng::new(1);
        let pool = mutate_neighbour_pool(&st, &db, 0, &[base.clone()], &existing, 128, &mut rng);
        let mut seen = HashSet::new();
        for pl in &pool {
            assert!(seen.insert(pl.clone()), "duplicate {pl:?}");
            assert!(!existing.contains(pl), "existing leaked {pl:?}");
            assert_eq!(validate(&st, &db, 0, pl), Ok(()));
        }
    }

    #[test]
    fn cap_holds_and_same_seed_is_identical() {
        let db = load_db();
        let mut st = blank_state(&db);
        let pig = give(&mut st, &db, 0, "little-pig");
        let musk = give(&mut st, &db, 0, "musketeer");
        let ls = give(&mut st, &db, 0, "lightning-strike");
        let bases = vec![
            vec![unit(pig, 0, 0)],
            vec![
                unit(musk, 1, 0),
                spell(ls, vec![Target::Barrier { p: 1, l: 0 }]),
            ],
        ];
        let mut rng_a = Rng::new(42);
        let mut rng_b = Rng::new(42);
        let mut rng_c = Rng::new(43);
        let a = mutate_neighbour_pool(&st, &db, 0, &bases, &[], 7, &mut rng_a);
        let b = mutate_neighbour_pool(&st, &db, 0, &bases, &[], 7, &mut rng_b);
        let c = mutate_neighbour_pool(&st, &db, 0, &bases, &[], 7, &mut rng_c);
        assert!(a.len() <= 7, "cap {}", a.len());
        assert_eq!(a, b, "same seed");
        let uncapped = mutate_neighbour_pool(&st, &db, 0, &bases, &[], 10_000, &mut Rng::new(1));
        assert!(
            uncapped.len() > 7,
            "fixture must overflow cap; got {}",
            uncapped.len()
        );
        assert_ne!(a, c, "different seed should resample the cap");
    }

    #[test]
    fn sample_cap_is_uniform_subset_size() {
        let mut rng = Rng::new(9);
        let items: Vec<u32> = (0..20).collect();
        let got = sample_cap(items, 5, &mut rng);
        assert_eq!(got.len(), 5);
        let mut seen = HashSet::new();
        for x in got {
            assert!(seen.insert(x));
            assert!(x < 20);
        }
    }
}
