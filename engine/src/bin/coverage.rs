//! Print which authored cards and locations the engine can actually run.
//!
//! cargo run --release --bin coverage -- [--cards DIR]

use std::path::PathBuf;

use kestrel_engine::db::CardDb;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cards = PathBuf::from("cards/sets");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--cards" => cards = v.into(),
            a => return Err(format!("unknown argument {a}").into()),
        }
        i += 2;
    }
    let db = CardDb::load_dir(&cards)?;
    let n_cards = db.cards.len();
    let n_loc = db.locations.len();
    let mut card_reasons: Vec<(String, String)> = db
        .unsupported
        .iter()
        .map(|(&id, why)| (db.card(id).id.clone(), why.clone()))
        .collect();
    card_reasons.sort_by(|a, b| a.0.cmp(&b.0));
    let mut loc_reasons: Vec<(String, String)> = db
        .locations
        .iter()
        .filter_map(|l| l.unsupported().map(|why| (l.id.clone(), why)))
        .collect();
    loc_reasons.sort_by(|a, b| a.0.cmp(&b.0));
    println!(
        "supported {}/{} cards, {}/{} locations",
        n_cards - card_reasons.len(),
        n_cards,
        n_loc - loc_reasons.len(),
        n_loc
    );
    for (id, why) in &card_reasons {
        println!("  card {id}: {why}");
    }
    for (id, why) in &loc_reasons {
        println!("  location {id}: {why}");
    }
    Ok(())
}
