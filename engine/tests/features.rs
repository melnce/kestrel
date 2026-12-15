//! Static card/location features: shared mechanics and load-order stability.

mod common;

use kestrel_engine::bot::features::{
    card_features, feature_names, location_features, nonzero_features, FeatureLayout,
};
use kestrel_engine::db::CardDb;

#[test]
fn death_mechanics_are_shared() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    let death_i = layout
        .card_names
        .iter()
        .position(|n| n == "trig_death")
        .expect("trig_death");
    let a = card_features(&db, db.id("baby-bear").unwrap());
    let b = card_features(&db, db.id("papa-bear").unwrap());
    assert!(a[death_i] > 0.0, "Baby Bear should have On Death");
    assert!(b[death_i] > 0.0, "Papa Bear should have On Death");
    let musk = card_features(&db, db.id("musketeer").unwrap());
    assert_eq!(musk[death_i], 0.0);
}

#[test]
fn features_independent_of_db_load_order() {
    let db = common::load_sets();
    let a = card_features(&db, db.id("jill").unwrap());
    let names_a = feature_names(&db).card_names;
    let db2 = common::load_sets();
    let b = card_features(&db2, db2.id("jill").unwrap());
    let names_b = feature_names(&db2).card_names;
    assert_eq!(names_a, names_b);
    assert_eq!(a, b);

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    files.reverse();
    let mut db_rev = CardDb::default();
    for f in files {
        db_rev
            .add_json(&std::fs::read_to_string(&f).unwrap())
            .unwrap();
    }
    db_rev.finish();
    let c = card_features(&db_rev, db_rev.id("jill").unwrap());
    let names_c = feature_names(&db_rev).card_names;
    assert_eq!(names_a, names_c, "feature names must not depend on load order");
    assert_eq!(a, c, "Jill features must not depend on load order");
}

#[test]
fn puck_has_heal_becomes_damage() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    let i = layout
        .card_names
        .iter()
        .position(|n| n == "mod_heal_becomes_damage")
        .unwrap();
    let f = card_features(&db, db.id("puck").unwrap());
    assert!(f[i] > 0.0);
}

#[test]
fn location_features_cover_statics() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    let i = layout
        .loc_names
        .iter()
        .position(|n| n == "mod_keep_mana")
        .unwrap();
    let id = db.loc_id("loc-mana-battery").unwrap();
    let f = location_features(&db, id);
    assert!(f[i] > 0.0);
    let nz = nonzero_features(&layout.loc_names, &f);
    assert!(nz.iter().any(|(n, _)| n == "mod_keep_mana"));
}

#[test]
fn dump_feature_report() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    println!("F_card {}  F_loc {}  text_vocab {}", layout.f_card(), layout.f_loc(), layout.text_words.len());
    println!("card_names: {}", layout.card_names.join(", "));
    println!("loc_names: {}", layout.loc_names.join(", "));
    let mut counts = vec![0usize; layout.f_card()];
    for c in &db.cards {
        for (i, v) in layout.encode_card(c).iter().enumerate() {
            if *v != 0.0 {
                counts[i] += 1;
            }
        }
    }
    let mut freq: Vec<(String, usize)> = layout
        .card_names
        .iter()
        .zip(counts.iter())
        .map(|(n, c)| (n.clone(), *c))
        .collect();
    freq.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!("top 30 card features by #cards nonzero:");
    for (name, n) in freq.iter().take(30) {
        println!("  {n:4}  {name}");
    }
    for id in ["baby-bear", "jill", "puck"] {
        let feat = card_features(&db, db.id(id).unwrap());
        let nz = nonzero_features(&layout.card_names, &feat);
        println!("{id}:");
        for (n, v) in nz {
            println!("  {n}={v}");
        }
    }
}

#[test]
fn feature_dimension_is_stable_for_a_db() {
    let db = common::load_sets();
    let layout = FeatureLayout::from_db(&db);
    assert_eq!(card_features(&db, db.id("baby-bear").unwrap()).len(), layout.f_card());
    assert_eq!(
        location_features(&db, db.loc_id("loc-mana-battery").unwrap()).len(),
        layout.f_loc()
    );
    assert!(layout.f_card() > 50);
    assert!(layout.f_loc() > 50);
    assert!(!layout.text_words.is_empty());
}
